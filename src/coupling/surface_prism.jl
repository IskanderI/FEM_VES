"""
    solve_prism_surface_coupling(; nξ, nη, n_out, n_strike, half_length, half_width, angle, maxiter, ω)

Viscous nested coupling on the rotated prism with a `surface_layers` lid.
The inner block stops at the lid base. The moving layers stay in the outer
FEM mesh. If the rectangle would enter those layers, the prism is cropped to
the extruded polygon whose top lies on the lid base, and that top is part of
the cut.
"""
function solve_prism_surface_coupling(;
        nξ::Integer = 4,
        nη::Integer = 2,
        n_out::Integer = 2,
        n_strike::Integer = 2,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 2,
        maxiter::Integer = 40,
        ω::Real = 0.4,
        verbose::Bool = false,
    )
    split = prism_surface_split(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        n_strike = n_strike,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
        layers = layers,
    )
    geometry = _prism_surface_geometry(split.mesh)
    materials = _rectangle_materials()
    monolithic = prism_surface_inclusion(split.mesh)
    solve_stokes!(monolithic)
    zero_velocity = _ -> VectorValue(0.0, 0.0, 0.0)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, _ -> 2, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = ["boundary", "interface"],
        zero_pressure_mean = true,
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    outer.traction.f = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    keys = _cut_force_keys3(split.outer, geometry)
    force = _prism_surface_hydrostatic_force!(inner, monolithic.model, materials, geometry, keys)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_force = copy(force)
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        _set_nodal_force!(outer, keys, force)
        solve_stokes!(outer)
        table, flux = _flux_corrected_cut3(outer, split.inner, geometry)
        _bind_cut_velocity3!(inner, geometry, table)
        solve_stokes!(inner)
        shift = _mean_pressure_shift(inner, outer)
        proposed = _shifted_interface_force3(inner, keys, shift)
        velocity_error = _prism_surface_error(monolithic, outer, inner, geometry)
        residual = norm(proposed .- force) / max(norm(force), eps())
        verbose && println(
            "couple ", iter, "  |ΔV|/|V| = ", velocity_error,
            "  force residual = ", residual, "  pressure shift = ", shift,
            "  cut flux = ", flux,
        )
        if velocity_error < best_error
            best_error = velocity_error
            best_force = copy(force)
        end
        residual < 1.0e-3 && (force = proposed; break)
        force = _anderson(
            history_g, history_r, force, proposed .- force; depth = 8, β = float(ω),
        )
    end
    if best_error < velocity_error
        force = best_force
    end
    _set_nodal_force!(outer, keys, force)
    solve_stokes!(outer)
    table, _ = _flux_corrected_cut3(outer, split.inner, geometry)
    _bind_cut_velocity3!(inner, geometry, table)
    solve_stokes!(inner)
    velocity_error = _prism_surface_error(monolithic, outer, inner, geometry)
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
end

function _prism_surface_geometry(mesh)
    polygon = mesh.polygon
    cropped = !_slab_fits(mesh.frame)
    inside_section = cropped ?
        (point -> in_convex_polygon(polygon, point)) :
        (point -> in_slab(mesh.frame, point))
    on_cut_section = cropped ?
        (point -> on_polygon_boundary(polygon, point) && !on_surface_wall(point)) :
        (point -> on_slab_boundary(mesh.frame, point))
    normal_section = cropped ?
        (point -> polygon_normal(polygon, point)) :
        (point -> slab_normal(mesh.frame, point))
    pin2 = cropped ? _surface_pin(polygon) : (mesh.frame.center - mesh.frame.b * mesh.frame.ey)
    return CutGeometry(
        point -> 0.0 < point[2] < 1.0 && inside_section(_cross_section(point)),
        point -> begin
            normal = normal_section(_cross_section(point))
            VectorValue(normal[1], 0.0, normal[2])
        end,
        point -> !on_prism_surface_wall(point) && on_cut_section(_cross_section(point)),
        VectorValue(pin2[1], 0.5, pin2[2]),
    )
end

function _prism_surface_error(monolithic, outer, inner, geometry)
    reference = HexCache(monolithic)
    inside = HexCache(inner)
    outside = HexCache(outer)
    coupled(point) = geometry.inside(point) ? hex_velocity(inside, point) : hex_velocity(outside, point)
    return _velocity_mismatch3(point -> hex_velocity(reference, point), coupled)
end

function _cut_force_keys3(model, geometry)
    reffe = ReferenceFE(lagrangian, VectorValue{3, Float64}, 2)
    volume = TestFESpace(model, reffe; conformity = :H1)
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    nodes = NTuple{3, Float64}[]
    seen = Set{NTuple{3, Float64}}()
    for point in coords
        geometry.on_boundary(point) || continue
        node = _traction_key3(point)
        node in seen && continue
        push!(seen, node)
        push!(nodes, node)
    end
    keys = Tuple{NTuple{3, Float64}, Int}[]
    for node in nodes, component in 1:3
        push!(keys, (node, component))
    end
    isempty(keys) && throw(ArgumentError("the prism cut has no velocity nodes"))
    return keys
end

function _shifted_interface_force3(inner, keys, shift)
    reffe = ReferenceFE(lagrangian, VectorValue{3, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, 0 * inner.ph)) - l((v, 0 * inner.ph)) +
            ∫(shift * (∇ ⋅ v)) * inner.dΩ
    end
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    force = Dict{Tuple{NTuple{3, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        force[(_traction_key3(coords[i]), (i - 1) % 3 + 1)] = -residual[i]
    end
    values = Vector{Float64}(undef, length(keys))
    for (i, key) in enumerate(keys)
        haskey(force, key) || throw(ArgumentError("inner residual is missing cut dof $key"))
        values[i] = force[key]
    end
    return values
end

function _prism_surface_hydrostatic_force!(inner, parent, materials, geometry, keys)
    uniform = StokesProblem(
        parent, materials, _ -> 1, _ -> VectorValue(0.0, 0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
    solve_stokes!(uniform)
    rebind_dirichlet!(inner, _ -> VectorValue(0.0, 0.0, 0.0))
    solve_stokes!(inner)
    pin = geometry.pin
    shift = hex_pressure(HexCache(inner), _nudge(pin, geometry, true)) -
        hex_pressure(HexCache(uniform), _nudge(pin, geometry, false))
    return _shifted_interface_force3(inner, keys, shift)
end

function _outer_cut_table3(outer, geometry)
    coords = Gridap.FESpaces.get_free_dof_coordinates(outer.trial[1])
    values = get_free_dof_values(outer.uh)
    components = Dict{NTuple{3, Float64}, Vector{Float64}}()
    for i in eachindex(coords)
        key = _traction_key3(coords[i])
        geometry.on_boundary(VectorValue(key...)) || continue
        push!(get!(components, key, Float64[]), values[i])
    end
    table = Dict{NTuple{3, Float64}, VectorValue{3, Float64}}()
    for (key, component) in components
        length(component) == 3 || throw(
            ArgumentError("cut node $key has $(length(component)) free velocity components"),
        )
        table[key] = VectorValue(component[1], component[2], component[3])
    end
    isempty(table) && throw(ArgumentError("the outer cut has no velocity nodes"))
    return table
end

function _cut_flux3(inner_model, table)
    Γ = BoundaryTriangulation(inner_model, tags = "interface")
    normal = get_normal_vector(Γ)
    dΓ = Measure(Γ, 4)
    reffe = ReferenceFE(lagrangian, VectorValue{3, Float64}, 2)
    volume = TestFESpace(inner_model, reffe; conformity = :H1)
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    values = zeros(length(coords))
    seen = Dict{NTuple{3, Float64}, Int}()
    for i in eachindex(coords)
        key = _traction_key3(coords[i])
        component = get(seen, key, 0) + 1
        seen[key] = component
        haskey(table, key) || continue
        values[i] = table[key][component]
    end
    velocity = FEFunction(volume, values)
    return sum(∫(velocity ⋅ normal) * dΓ), sum(∫(1) * dΓ)
end

function _flux_corrected_cut3(outer, inner_model, geometry)
    table = _outer_cut_table3(outer, geometry)
    flux, cut_area = _cut_flux3(inner_model, table)
    cut_area > 0 || throw(ArgumentError("the inner cut has zero area"))
    corrected = Dict{NTuple{3, Float64}, VectorValue{3, Float64}}()
    for (key, velocity) in table
        normal = geometry.normal(VectorValue(key...))
        corrected[key] = velocity - (flux / cut_area) * normal
    end
    return corrected, flux
end

function _bind_cut_velocity3!(inner, geometry, table)
    rebind_dirichlet!(inner, point -> begin
        geometry.on_boundary(point) || return VectorValue(0.0, 0.0, 0.0)
        key = _traction_key3(point)
        haskey(table, key) || throw(ArgumentError("the cut velocity is missing node $key"))
        return table[key]
    end)
    return inner
end

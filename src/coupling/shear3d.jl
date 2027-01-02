"""
    solve_shear_band_coupling_3d(; n = 8, steps = 10, maxiter = 60, ω = 0.5)

Plastic shear band on the unit cube, split into an outer frame and an inner
brick `[0.25, 0.75]³`. Both pieces are cut from the same `n³` mesh. The outer
walls are free slip. Each time step iterates the Dirichlet–Neumann exchange
until the interface traction stops changing, then both histories advance
together. The interface load is the consistent residual of the inner solve.
Pressure is not shifted: Drucker–Prager yield uses absolute pressure.
`n` must be a multiple of 4 so the brick limits fall on grid lines.
"""
function solve_shear_band_coupling_3d(;
        n::Integer = 8,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.25, 0.75),
        z::NTuple{2, <:Real} = (0.25, 0.75),
        steps::Integer = 10,
        maxiter::Integer = 60,
        ω::Real = 0.5,
        verbose::Bool = true,
        markers = nothing,
    )
    n % 4 == 0 || throw(ArgumentError("n must be a multiple of 4 so the cut lies on grid lines, got $n"))
    split = brick_split(n; x = x, y = y, z = z)
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    materials = (
        _shear_band_material(1.0, C, ϕ, true),
        _shear_band_material(0.5, C, ϕ, true),
    )
    _, phase_at, udiri = _shear_setup(Val(3), n)
    marker_opts = marker_kwargs(markers)
    monolithic = shear_band(; n = n, dimension = 3, markers = marker_opts)
    tags, masks = tag_box_free_slip!(split.outer)
    outer_phase = marker_opts === nothing ? (_ -> 1) : phase_at
    outer = StokesProblem(
        split.outer, materials, outer_phase, udiri;
        dt = 0.25, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
        shared = false,
    )
    inner = StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0, 0.0);
        dt = 0.25, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
        shared = false,
    )
    if marker_opts !== nothing
        share_markers!(
            marker_vertices(split.model), phase_at, 2, (outer, inner);
            nxcell = get(marker_opts, :nxcell, 4),
            history = Bool(get(marker_opts, :history, true)),
            rotate = Bool(get(marker_opts, :rotate, true)),
        )
    end
    picard_stol = 5.0e-5
    picard_maxit = 400
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    geometry = _brick_geometry(split.box)

    monolithic_s = 0.0
    coupled_s = 0.0
    step_iterations = Int[]
    step_error = Float64[]
    for step in 1:steps
        monolithic_s += @elapsed solve_stokes!(
            monolithic; picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        coupled_s += @elapsed begin
            iterations, velocity_error = _couple_shear_step_3d!(
                monolithic, outer, inner, geometry, coordinates, samples;
                maxiter, ω, verbose, step, picard_stol, picard_maxit,
            )
            outer.markers !== nothing && commit_nested_markers!(outer, inner, geometry)
            push!(step_iterations, iterations)
            push!(step_error, velocity_error)
        end
        verbose && println(
            "shear couple step ", step, "  t=", 0.25 * step,
            "  iterations=", step_iterations[end],
            "  |ΔV|/|V|=", step_error[end],
        )
    end
    return (;
        monolithic, outer, inner, split, geometry,
        monolithic_s, coupled_s, step_iterations, step_error,
    )
end

function _couple_shear_step_3d!(
        monolithic, outer, inner, geometry, coordinates, samples;
        maxiter, ω, verbose, step, picard_stol, picard_maxit,
    )
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(
            outer; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(
            inner,
            point -> geometry.on_boundary(point) ? outer_velocity(point) : VectorValue(0.0, 0.0, 0.0),
        )
        solve_stokes!(
            inner; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        applied = _flatten_traction3(samples)
        proposed = _consistent_interface_traction3(inner, coordinates)
        velocity_error = _velocity_error_fem3(monolithic, outer, inner, geometry)
        residual = norm(proposed .- applied) / max(norm(applied), eps())
        verbose && println(
            "  step ", step, " couple ", iter,
            "  |ΔV|/|V| = ", velocity_error, "  traction residual = ", residual,
        )
        residual < 1.0e-4 && break
        updated = _anderson(
            history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω),
        )
        _scatter_traction3!(samples, updated)
    end
    if outer.markers === nothing
        update_stress!(outer, outer.uh)
        update_stress!(inner, inner.uh)
    end
    return iterations, velocity_error
end

function _traction_key3(point)
    return (
        round(Float64(point[1]), digits = 10),
        round(Float64(point[2]), digits = 10),
        round(Float64(point[3]), digits = 10),
    )
end

"""
Consistent traction on the outer side of a 3D cut.

Same construction as the 2D residual projection. A 3D boundary FEFunction
cannot be evaluated at ambient points, so the traction is sampled on the
interface quadrature and matched by coordinate.
"""
function _consistent_interface_traction3(inner, coordinates)
    refresh_plastic!(inner)
    reffe = ReferenceFE(lagrangian, VectorValue{3, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    zero_pressure = 0 * inner.ph
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, zero_pressure)) - l((v, zero_pressure))
    end
    volume_coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    force = Dict{Tuple{NTuple{3, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        component = (i - 1) % 3 + 1
        force[(_traction_key3(volume_coords[i]), component)] = -residual[i]
    end
    Γ = Boundary(inner.model, tags = "interface")
    dΓ = Measure(Γ, inner.degree)
    interface = TrialFESpace(FESpace(Γ, reffe; conformity = :H1))
    mass = assemble_matrix(interface, interface) do trial, test
        return ∫(trial ⋅ test) * dΓ
    end
    interface_coords = Gridap.FESpaces.get_free_dof_coordinates(interface)
    rhs = zeros(length(interface_coords))
    for i in eachindex(interface_coords)
        component = (i - 1) % 3 + 1
        rhs[i] = force[(_traction_key3(interface_coords[i]), component)]
    end
    traction = FEFunction(interface, mass \ rhs)
    field = CellField(traction, Γ)
    inner_coords = get_physical_coordinate(Γ)(get_cell_points(dΓ))
    inner_values = field(get_cell_points(dΓ))
    lookup = Dict{NTuple{3, Float64}, VectorValue{3, Float64}}()
    for cell in eachindex(inner_coords), q in eachindex(inner_coords[cell])
        lookup[_traction_key3(inner_coords[cell][q])] = inner_values[cell][q]
    end
    proposed = Float64[]
    for cell in coordinates, point in cell
        value = lookup[_traction_key3(point)]
        push!(proposed, value[1], value[2], value[3])
    end
    return proposed
end

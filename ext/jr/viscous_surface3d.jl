# JustRelax inside the rotated prism with a surface_layers lid.
# Coordinates are (x, strike, z) with +z up. The inner block stops at the lid
# base. The JustRelax grid is the rotated prism of that rectangle. Strike ends
# stay Dirichlet and take the outer FEM velocity. The outer load is the
# shifted nodal force of a FEM inner solve on the same cut.
#
# Loaded by `FEM_VESJustRelaxExt.Prism3D` after `viscous_prism.jl`.

import FEM_VES: HexCache, hex_velocity, on_prism_surface_wall

const SURFACE3_WARM = Ref{Any}(nothing)
const SURFACE3_NI = Ref((8, 4, 4))

function sample_outer_velocity3(outer, geometry; flux = 0.0, cut_area = 1.0)
    cache = HexCache(outer)
    coords = Gridap.Geometry.get_node_coordinates(outer.model)
    xmin = minimum(point[1] for point in coords)
    xmax = maximum(point[1] for point in coords)
    ymin = minimum(point[2] for point in coords)
    ymax = maximum(point[2] for point in coords)
    zmin = minimum(point[3] for point in coords)
    zmax = maximum(point[3] for point in coords)
    correction = cut_area > 0 ? flux / cut_area : 0.0
    return function (point)
        on_prism_surface_wall(point) && return VectorValue(0.0, 0.0, 0.0)
        x = clamp(Float64(point[1]), xmin, xmax)
        y = clamp(Float64(point[2]), ymin, ymax)
        z = clamp(Float64(point[3]), zmin, zmax)
        sample_at = VectorValue(x, y, z)
        on_prism_surface_wall(sample_at) && return VectorValue(0.0, 0.0, 0.0)
        on_cut = geometry.on_boundary(point) || geometry.on_boundary(sample_at)
        if on_cut
            sample_at = sample_at + 1.0e-5 * geometry.normal(sample_at)
            x = clamp(Float64(sample_at[1]), xmin, xmax)
            y = clamp(Float64(sample_at[2]), ymin, ymax)
            z = clamp(Float64(sample_at[3]), zmin, zmax)
            sample_at = VectorValue(x, y, z)
        end
        velocity = hex_velocity(cache, sample_at)
        on_cut || return velocity
        return velocity - correction * geometry.normal(sample_at)
    end
end

function fill_surface_prism_boundary!(bc, axes, velocity, frame, component)
    xs, ys, zs = axes
    for k in eachindex(zs), j in eachindex(ys), i in eachindex(xs)
        on_face = i == 1 || i == lastindex(xs) ||
            j == 1 || j == lastindex(ys) ||
            k == 1 || k == lastindex(zs)
        on_face || continue
        point = geographic_point(frame, xs[i], ys[j], zs[k])
        bc[i, j, k] = slab_components(frame, velocity(point))[component]
    end
    return bc
end

function solve_surface_inner_jr3(split, geometry, outer; flux = 0.0, cut_area = 1.0)
    mesh = split.mesh
    frame = mesh.frame
    FEM_VES._slab_fits(frame) || throw(
        ArgumentError("the rotated prism surface inclusion must fit in the unit square"),
    )
    ni = SURFACE3_NI[]
    all(n -> n >= 4, ni) || throw(ArgumentError("each JustRelax direction needs at least four cells"))
    velocity = sample_outer_velocity3(outer, geometry; flux, cut_area)
    previous = SURFACE3_WARM[]
    rheology = prism_rheology(frame)
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_box_phases!(phases, ni)
    lengths = (2 * frame.a, 2 * frame.b, 1.0)
    _, _, xi_vx, xi_vy, xi_vz = staggered_axes(ni, lengths)
    bcx = zeros(length.(xi_vx))
    bcy = zeros(length.(xi_vy))
    bcz = zeros(length.(xi_vz))
    fill_surface_prism_boundary!(bcx, xi_vx, velocity, frame, 1)
    fill_surface_prism_boundary!(bcy, xi_vy, velocity, frame, 2)
    fill_surface_prism_boundary!(bcz, xi_vz, velocity, frame, 3)
    BOUNDARY[] = (bcx, bcy, bcz)
    WARM[] = previous
    faces = (
        left = false, right = false, front = false, back = false, top = false, bot = false,
    )
    flow = VelocityBoundaryConditions(;
        free_slip = faces, no_slip = faces, periodic = faces,
    )
    field = solve_brick(
        rheology, phases, flow, ni, lengths;
        initial_pressure = previous === nothing ? nothing : previous.P,
    )
    field.out.converged || field.out.err < 1.0e-8 ||
        @warn "inner DYREL did not meet its tolerance" field.out.iter field.out.err
    SURFACE3_WARM[] = (Vx = field.Vx, Vy = field.Vy, Vz = field.Vz, P = field.P)
    WARM[] = SURFACE3_WARM[]
    return point -> prism_interior(field, frame, point)
end

function _surface_ninner3(ninner, nξ, nη, n_strike)
    n_strike >= 4 || throw(ArgumentError("JustRelax strike needs at least four cells"))
    if ninner === nothing
        return (Int(nξ), Int(n_strike), Int(nη))
    elseif ninner isa Integer
        return (Int(ninner), Int(n_strike), Int(ninner))
    end
    length(ninner) == 3 || throw(ArgumentError("ninner must be one integer or a triple"))
    return (Int(ninner[1]), Int(ninner[2]), Int(ninner[3]))
end

"""
    couple_justrelax_surface_3d(; nξ, nη, n_out, n_strike, half_length, half_width, angle, layers, ninner)

JustRelax inside the rotated prism with a `surface_layers` lid. The outer FEM
mesh keeps the lid. The inner block stops at the lid base. The JustRelax grid
is the rotated prism of that rectangle.
"""
function couple_justrelax_surface_3d(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        n_strike::Integer = 4,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 4,
        ninner = nothing,
        maxiter::Integer = 40,
        ω::Real = 0.4,
        verbose::Bool = false,
        reference::Bool = true,
    )
    SURFACE3_WARM[] = nothing
    WARM[] = nothing
    SURFACE3_NI[] = _surface_ninner3(ninner, nξ, nη, n_strike)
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
    geometry = FEM_VES._prism_surface_geometry(split.mesh)
    materials = FEM_VES._rectangle_materials()
    monolithic = nothing
    if reference
        monolithic = prism_surface_inclusion(split.mesh)
        solve_stokes!(monolithic)
    end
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
    keys = FEM_VES._cut_force_keys3(split.outer, geometry)
    parent = reference ? monolithic.model : prism_surface_inclusion(split.mesh).model
    force = FEM_VES._prism_surface_hydrostatic_force!(inner, parent, materials, geometry, keys)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_force = copy(force)
    iterations = 0
    interior_velocity = point -> VectorValue(0.0, 0.0, 0.0)
    for iter in 1:maxiter
        iterations = iter
        FEM_VES._set_nodal_force!(outer, keys, force)
        solve_stokes!(outer; commit = false)
        table, flux = FEM_VES._flux_corrected_cut3(outer, split.inner, geometry)
        _, cut_area = FEM_VES._cut_flux3(split.inner, FEM_VES._outer_cut_table3(outer, geometry))
        FEM_VES._bind_cut_velocity3!(inner, geometry, table)
        interior_velocity = solve_surface_inner_jr3(
            split, geometry, outer; flux, cut_area,
        )
        solve_stokes!(inner; commit = false)
        shift = FEM_VES._mean_pressure_shift(inner, outer)
        proposed = FEM_VES._shifted_interface_force3(inner, keys, shift)
        velocity_error = reference ? FEM_VES._prism_surface_error(
            monolithic, outer, inner, geometry,
        ) : norm(proposed .- force) / max(norm(force), eps())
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
        force = FEM_VES._anderson(
            history_g, history_r, force, proposed .- force; depth = 8, β = float(ω),
        )
    end
    if best_error < velocity_error
        force = best_force
    end
    function resolve!(force)
        FEM_VES._set_nodal_force!(outer, keys, force)
        solve_stokes!(outer; commit = false)
        table, flux = FEM_VES._flux_corrected_cut3(outer, split.inner, geometry)
        _, cut_area = FEM_VES._cut_flux3(split.inner, FEM_VES._outer_cut_table3(outer, geometry))
        FEM_VES._bind_cut_velocity3!(inner, geometry, table)
        interior_velocity = solve_surface_inner_jr3(
            split, geometry, outer; flux, cut_area,
        )
        solve_stokes!(inner; commit = false)
        velocity_error = reference ? FEM_VES._prism_surface_error(
            monolithic, outer, inner, geometry,
        ) : 0.0
        return interior_velocity, velocity_error
    end
    SURFACE3_WARM[] = nothing
    interior_velocity, velocity_error = resolve!(force)
    if best_error < velocity_error
        SURFACE3_WARM[] = nothing
        interior_velocity, velocity_error = resolve!(best_force)
    end
    return (;
        monolithic, outer, inner, split, iterations, velocity_error, interior_velocity,
        force, keys, geometry,
    )
end

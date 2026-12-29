# JustRelax inside the rotated prism with a surface_layers lid.
# Coordinates are (x, strike, z) with +z up. The inner block stops at the lid
# base. A Cartesian JustRelax grid covers the polygon box; nodes outside the
# polygon or on the strike walls stay Dirichlet and take the outer FEM
# velocity. The outer load is the shifted nodal force of a FEM inner solve
# on the same cut.
#
# Loaded by `FEM_VESJustRelaxExt.Prism3D` after `viscous_prism.jl`.

import FEM_VES: in_convex_polygon, on_polygon_boundary, inner_dirichlet_tags,
    HexCache, hex_velocity, on_prism_surface_wall

const SURFACE3_WARM = Ref{Any}(nothing)
const SURFACE3_NI = Ref((8, 4, 4))

function surface_prism_rheology(ρ_inner = 2.0)
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, ρ_inner))
end

function polygon_bounds3(polygon)
    xs = Float64[point[1] for point in polygon]
    zs = Float64[point[2] for point in polygon]
    return minimum(xs), maximum(xs), minimum(zs), maximum(zs)
end

function section_point(point)
    return VectorValue(Float64(point[1]), Float64(point[3]))
end

function strictly_inside_prism(polygon, point; margin = 1.0e-6)
    y = Float64(point[2])
    (y > margin && y < 1.0 - margin) || return false
    section = section_point(point)
    in_convex_polygon(polygon, section) || return false
    return !on_polygon_boundary(polygon, section; tol = margin)
end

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

@parallel_indices (i, j, k) function fill_polygon_phase3!(phases, mask)
    inside = mask[i, j, k] == 1
    @index phases[1, i, j, k] = ifelse(inside, 0.0, 1.0)
    @index phases[2, i, j, k] = ifelse(inside, 1.0, 0.0)
    return nothing
end

function polygon_mask3(polygon, xs, ys, zs, origin)
    mask = zeros(Int, length(xs), length(ys), length(zs))
    for k in eachindex(zs), j in eachindex(ys), i in eachindex(xs)
        point = VectorValue(origin[1] + xs[i], origin[2] + ys[j], origin[3] + zs[k])
        section = section_point(point)
        inside = 0.0 <= point[2] <= 1.0 && in_convex_polygon(polygon, section)
        mask[i, j, k] = inside ? 1 : 0
    end
    return mask
end

function fill_polygon_phases3!(phases, polygon, xvi, xci, origin)
    nx, ny, nz = length(xci[1]), length(xci[2]), length(xci[3])
    center = polygon_mask3(polygon, xci[1], xci[2], xci[3], origin)
    vertex = polygon_mask3(polygon, xvi[1], xvi[2], xvi[3], origin)
    xy = polygon_mask3(polygon, xvi[1], xvi[2], xci[3], origin)
    yz = polygon_mask3(polygon, xci[1], xvi[2], xvi[3], origin)
    xz = polygon_mask3(polygon, xvi[1], xci[2], xvi[3], origin)
    @parallel (@idx size(center)) fill_polygon_phase3!(phases.center, center)
    @parallel (@idx size(vertex)) fill_polygon_phase3!(phases.vertex, vertex)
    @parallel (@idx size(xy)) fill_polygon_phase3!(phases.xy, xy)
    @parallel (@idx size(yz)) fill_polygon_phase3!(phases.yz, yz)
    @parallel (@idx size(xz)) fill_polygon_phase3!(phases.xz, xz)
    return nothing
end

function fill_polygon_dirichlet3!(vx, vy, vz, xi_vx, xi_vy, xi_vz, polygon, origin, velocity, previous)
    mask_x = zeros(size(vx))
    mask_y = zeros(size(vy))
    mask_z = zeros(size(vz))
    for k in axes(vx, 3), j in axes(vx, 2), i in axes(vx, 1)
        point = VectorValue(
            origin[1] + xi_vx[1][i], origin[2] + xi_vx[2][j], origin[3] + xi_vx[3][k],
        )
        if strictly_inside_prism(polygon, point)
            vx[i, j, k] = previous === nothing ? 0.0 : previous.Vx[i, j, k]
        else
            mask_x[i, j, k] = 1
            vx[i, j, k] = velocity(point)[1]
        end
    end
    for k in axes(vy, 3), j in axes(vy, 2), i in axes(vy, 1)
        point = VectorValue(
            origin[1] + xi_vy[1][i], origin[2] + xi_vy[2][j], origin[3] + xi_vy[3][k],
        )
        if strictly_inside_prism(polygon, point)
            vy[i, j, k] = previous === nothing ? 0.0 : previous.Vy[i, j, k]
        else
            mask_y[i, j, k] = 1
            vy[i, j, k] = velocity(point)[2]
        end
    end
    for k in axes(vz, 3), j in axes(vz, 2), i in axes(vz, 1)
        point = VectorValue(
            origin[1] + xi_vz[1][i], origin[2] + xi_vz[2][j], origin[3] + xi_vz[3][k],
        )
        if strictly_inside_prism(polygon, point)
            vz[i, j, k] = previous === nothing ? 0.0 : previous.Vz[i, j, k]
        else
            mask_z[i, j, k] = 1
            vz[i, j, k] = velocity(point)[3]
        end
    end
    return mask_x, mask_y, mask_z
end

function cartesian_velocity3(field, origin, point)
    xp = Float64(point[1]) - origin[1]
    yp = Float64(point[2]) - origin[2]
    zp = Float64(point[3]) - origin[3]
    vx, vy, vz = velocity_at(field, xp, yp, zp)
    return VectorValue(vx, vy, vz)
end

function solve_polygon3(rheology, phases, flow, ni, lengths; initial_pressure = nothing)
    parentmodule(@__MODULE__).APPLY_3D[] = nothing
    nx, ny, nz = ni
    igg = IGG(init_global_grid(nx, ny, nz; init_MPI = !MPI.Initialized(), quiet = true)...)
    local out_fields
    try
        grid = Geometry(ni, lengths)
        stokes = StokesArrays(backend, ni)
        for (velocity, condition) in (
                (stokes.V.Vx, flow.dirichlet.Vx),
                (stokes.V.Vy, flow.dirichlet.Vy),
                (stokes.V.Vz, flow.dirichlet.Vz),
            )
            condition isa JustRelax.DirichletBoundaryCondition &&
                condition.value isa AbstractArray &&
                copyto!(velocity, condition.value)
        end
        previous = SURFACE3_WARM[]
        if previous !== nothing
            copyto!(stokes.V.Vx, previous.Vx)
            copyto!(stokes.V.Vy, previous.Vy)
            copyto!(stokes.V.Vz, previous.Vz)
        end
        ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
        T = @zeros(ni .+ 2)
        args = (; T = T, P = stokes.P, dt = 1.0)
        compute_viscosity!(stokes, phases, args, rheology, (1.0e-8, 1.0e8))
        initial_pressure === nothing || copyto!(stokes.P, initial_pressure)
        flow_bcs!(stokes, flow)
        update_halo!(@velocity(stokes)...)
        dyrel = DYREL(
            backend, stokes, rheology, phases, grid.di, 1.0; ϵ = 1.0e-4, γfact = 20.0,
        )
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow, phases, rheology, args, grid, 1.0, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 2.0e4,
                total_iterMax = 1.0e5,
                nout = 2_000,
                rel_drop = 1.0e-2,
                linear_viscosity = true,
                viscosity_cutoff = (1.0e-8, 1.0e8),
            ),
        )
        out_fields = (
            out = out,
            Vx = Array(stokes.V.Vx),
            Vy = Array(stokes.V.Vy),
            Vz = Array(stokes.V.Vz),
            P = Array(stokes.P),
            xci = collect.(grid.xci),
            xvi = collect.(grid.xvi),
            xi_vx = collect.(grid.xi_vel[1]),
            xi_vy = collect.(grid.xi_vel[2]),
            xi_vz = collect.(grid.xi_vel[3]),
        )
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
    return out_fields
end

function solve_surface_inner_jr3(split, geometry, outer; flux = 0.0, cut_area = 1.0)
    mesh = split.mesh
    polygon = mesh.polygon
    xmin, xmax, zmin, zmax = polygon_bounds3(polygon)
    origin = (xmin, 0.0, zmin)
    lengths = (xmax - xmin, 1.0, zmax - zmin)
    ni = SURFACE3_NI[]
    all(n -> n >= 4, ni) || throw(ArgumentError("each JustRelax direction needs at least four cells"))
    velocity = sample_outer_velocity3(outer, geometry; flux, cut_area)
    previous = SURFACE3_WARM[]
    rheology = surface_prism_rheology()
    phases = PhaseRatios(backend_JP, 2, ni)
    xvi, xci, xi_vx, xi_vy, xi_vz = staggered_axes(ni, lengths)
    xvi_c = collect.(xvi)
    xci_c = collect.(xci)
    fill_polygon_phases3!(phases, polygon, xvi_c, xci_c, origin)
    vx = zeros(size(xi_vx[1], 1), size(xi_vx[2], 1), size(xi_vx[3], 1))
    vy = zeros(size(xi_vy[1], 1), size(xi_vy[2], 1), size(xi_vy[3], 1))
    vz = zeros(size(xi_vz[1], 1), size(xi_vz[2], 1), size(xi_vz[3], 1))
    # staggered_axes returns LinRange axes; copy them for integer indexing.
    xi_vx_c = collect.(xi_vx)
    xi_vy_c = collect.(xi_vy)
    xi_vz_c = collect.(xi_vz)
    mask_x, mask_y, mask_z = fill_polygon_dirichlet3!(
        vx, vy, vz, xi_vx_c, xi_vy_c, xi_vz_c, polygon, origin, velocity, previous,
    )
    flow = VelocityBoundaryConditions(;
        free_slip = (
            left = false, right = false, front = false, back = false, top = false, bot = false,
        ),
        no_slip = (
            left = false, right = false, front = false, back = false, top = false, bot = false,
        ),
        dirichlet = (;
            Vx = JustRelax.DirichletBoundaryCondition(vx, JustRelax.Mask(mask_x)),
            Vy = JustRelax.DirichletBoundaryCondition(vy, JustRelax.Mask(mask_y)),
            Vz = JustRelax.DirichletBoundaryCondition(vz, JustRelax.Mask(mask_z)),
        ),
    )
    field = solve_polygon3(
        rheology, phases, flow, ni, lengths;
        initial_pressure = previous === nothing ? nothing : previous.P,
    )
    field.out.converged || field.out.err < 1.0e-8 ||
        @warn "inner DYREL did not meet its tolerance" field.out.iter field.out.err
    SURFACE3_WARM[] = (Vx = field.Vx, Vy = field.Vy, Vz = field.Vz, P = field.P)
    return point -> cartesian_velocity3(field, origin, point)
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
mesh keeps the lid. The inner block stops at the lid base. A cropped polygon
uses a Cartesian JustRelax grid on the polygon box.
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
        dt = 1.0, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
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

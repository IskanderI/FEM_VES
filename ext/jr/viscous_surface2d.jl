# JustRelax inside the rotated inclusion with a surface_layers lid.
# The inner block stops at the lid base. The JustRelax grid is the rotated
# slab of that rectangle. The outer load is the shifted nodal force of a FEM
# inner solve on the same cut.
#
# Loaded by `FEM_VESJustRelaxExt.Viscous2D` after `viscous2d.jl`.

import FEM_VES: inner_dirichlet_tags

const SURFACE_WARM = Ref{Any}(nothing)
const SURFACE_LAST = Ref{Any}(nothing)
const SURFACE_MARKERS = Ref{Any}(nothing)
const SURFACE_BALL_RHO = Ref(1.2)
const SURFACE_NI = Ref((8, 8))

function surface_box_rheology(ρ_inner = 2.0)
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

function surface_slab_rheology(frame, ρ_inner = 2.0)
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = dipped_gravity(frame),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, ρ_inner))
end

function ball_phase_at(center, radius)
    cx, cy = Float64(center[1]), Float64(center[2])
    r2 = Float64(radius)^2
    return x -> (Float64(x[1]) - cx)^2 + (Float64(x[2]) - cy)^2 <= r2 ? 2 : 1
end

@parallel_indices (i, j) function fill_ratio_phase!(phases, r1, r2)
    @index phases[1, i, j] = r1[i, j]
    @index phases[2, i, j] = r2[i, j]
    return nothing
end

function write_ratio_phases!(phases, r1, r2)
    @parallel (@idx size(r1)) fill_ratio_phase!(phases, r1, r2)
    return phases
end

function fill_marker_phases_slab!(phases, markers, xs, ys, frame)
    FEM_VES.project_phase_ratios!(markers)
    nx, ny = length(xs), length(ys)
    r1 = zeros(nx, ny)
    r2 = zeros(nx, ny)
    for j in 1:ny, i in 1:nx
        point = geo_from_slab(frame, xs[i], ys[j])
        ratios = FEM_VES.phase_ratios_at(markers, (Float64(point[1]), Float64(point[2])))
        r1[i, j] = ratios[1]
        r2[i, j] = ratios[2]
    end
    return write_ratio_phases!(phases, r1, r2)
end

function sample_outer_velocity(outer, geometry; flux = 0.0, cut_length = 1.0, box = (0.0, 1.0, 0.0, 1.0))
    sampler = FEM_VES._sampler(outer.uh)
    coords = Gridap.Geometry.get_node_coordinates(outer.model)
    xmin = minimum(point[1] for point in coords)
    xmax = maximum(point[1] for point in coords)
    ymin = minimum(point[2] for point in coords)
    ymax = maximum(point[2] for point in coords)
    correction = cut_length > 0 ? flux / cut_length : 0.0
    return function (point)
        FEM_VES.on_surface_wall(point; box) && return VectorValue(0.0, 0.0)
        x = clamp(Float64(point[1]), xmin, xmax)
        y = clamp(Float64(point[2]), ymin, ymax)
        sample_at = VectorValue(x, y)
        FEM_VES.on_surface_wall(sample_at; box) && return VectorValue(0.0, 0.0)
        on_cut = geometry.on_boundary(point) || geometry.on_boundary(sample_at)
        if on_cut
            sample_at = sample_at + 1.0e-5 * geometry.normal(sample_at)
            x = clamp(Float64(sample_at[1]), xmin, xmax)
            y = clamp(Float64(sample_at[2]), ymin, ymax)
            sample_at = VectorValue(x, y)
        end
        velocity = sampler(sample_at)
        on_cut || return velocity
        return velocity - correction * geometry.normal(sample_at)
    end
end

function solve_surface_inner_jr(
        split, geometry, outer; flux = 0.0, cut_length = 1.0, velocity = nothing,
    )
    mesh = split.mesh
    FEM_VES._slab_fits(mesh.frame, mesh.box) || throw(
        ArgumentError("the rotated surface inclusion must fit in the body box"),
    )
    velocity === nothing && (
        velocity = sample_outer_velocity(outer, geometry; flux, cut_length, box = mesh.box)
    )
    previous = SURFACE_WARM[]
    frame = mesh.frame
    markers = SURFACE_MARKERS[]
    rheology = surface_slab_rheology(frame, markers === nothing ? 2.0 : SURFACE_BALL_RHO[])
    ni = (SURFACE_NI[][1], SURFACE_NI[][2])
    lengths = (2 * frame.a, 2 * frame.b)
    phases = PhaseRatios(backend_JP, 2, ni)
    L, W = lengths
    nx, ny = ni
    dx, dy = L / nx, W / ny
    xvi = (
        collect(range(0.0, L; length = nx + 1)),
        collect(range(0.0, W; length = ny + 1)),
    )
    xci = (
        collect(range(dx / 2, L - dx / 2; length = nx)),
        collect(range(dy / 2, W - dy / 2; length = ny)),
    )
    if markers === nothing
        fill_uniform!(phases.center, true, ni)
        fill_uniform!(phases.vertex, true, ni .+ 1)
    else
        fill_marker_phases_slab!(phases.center, markers, xci[1], xci[2], frame)
        fill_marker_phases_slab!(phases.vertex, markers, xvi[1], xvi[2], frame)
    end
    xi_vx = (xvi[1], collect(range(xci[2][1] - dy, xci[2][end] + dy; length = ny + 2)))
    xi_vy = (collect(range(xci[1][1] - dx, xci[1][end] + dx; length = nx + 2)), xvi[2])
    vx = zeros(nx + 1, ny + 2)
    vy = zeros(nx + 2, ny + 1)
    mask_x, mask_y = fill_dirichlet!(vx, vy, xi_vx, xi_vy, frame, velocity, previous)
    GHOSTS[] = tangential_ghosts(frame, velocity, xi_vx, xi_vy)
    flow = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
        dirichlet = (;
            Vx = JustRelax.DirichletBoundaryCondition(vx, JustRelax.Mask(mask_x)),
            Vy = JustRelax.DirichletBoundaryCondition(vy, JustRelax.Mask(mask_y)),
        ),
    )
    field = solve_slab(
        rheology, phases, flow, ni, lengths;
        initial_pressure = previous === nothing ? nothing : previous.P,
    )
    field.out.converged || field.out.err < 1.0e-8 ||
        @warn "inner DYREL did not meet its tolerance" field.out.iter field.out.err
    SURFACE_WARM[] = (Vx = field.Vx, Vy = field.Vy, P = field.P)
    SURFACE_LAST[] = merge(field, (; frame, origin = nothing))
    return point -> interior_velocity(field, frame, point)
end

function _surface_ninner(ninner, nξ, nη)
    ninner === nothing && return (Int(nξ), Int(nη))
    ninner isa Integer && return (Int(ninner), Int(ninner))
    length(ninner) == 2 || throw(ArgumentError("ninner must be one integer or a pair"))
    return (Int(ninner[1]), Int(ninner[2]))
end

"""
    couple_justrelax_surface(; nξ, nη, n_out, half_length, half_width, angle, layers, ninner, maxiter, ω)

JustRelax inside the rotated inclusion with a `surface_layers` lid. The outer
FEM mesh keeps the lid. The inner block stops at the lid base. The JustRelax
grid is the rotated slab of that rectangle. The interface load is the shifted
nodal force of a FEM inner solve on the same cut. `ninner` sets the JustRelax
grid. `xmin`, `xmax`, and `ymin` can widen the body box. The rectangle must
fit below the lid and inside that box.
"""
function couple_justrelax_surface(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 4,
        ninner = nothing,
        maxiter::Integer = 40,
        ω::Real = 0.4,
        verbose::Bool = false,
        dt::Real = 1.0,
        markers = nothing,
        phase_at = nothing,
        ρ_inner::Real = 2.0,
        reference::Bool = true,
        split = nothing,
        force0 = nothing,
        outer = nothing,
        inner = nothing,
        xmin::Real = 0,
        xmax::Real = 1,
        ymin::Real = 0,
    )
    SURFACE_WARM[] = nothing
    SURFACE_LAST[] = nothing
    SURFACE_MARKERS[] = markers
    SURFACE_BALL_RHO[] = float(ρ_inner)
    SURFACE_NI[] = _surface_ninner(ninner, nξ, nη)
    split === nothing && (split = rotated_surface_split(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
        layers = layers,
        xmin = xmin,
        xmax = xmax,
        ymin = ymin,
    ))
    geometry = FEM_VES._surface_geometry(split.mesh)
    materials = markers === nothing && phase_at === nothing ?
        FEM_VES._rectangle_materials() : surface_box_rheology(ρ_inner)
    monolithic = nothing
    if reference
        monolithic = rotated_surface_inclusion(split.mesh)
        solve_stokes!(monolithic)
    end
    outer_phase = phase_at === nothing ? (_ -> 1) : phase_at
    inner_phase = phase_at === nothing ? (_ -> 2) : phase_at
    if outer === nothing
        outer = StokesProblem(
            split.outer, materials, outer_phase, _ -> VectorValue(0.0, 0.0);
            dt = dt, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
            neumann_tag = "interface",
        )
        markers !== nothing && FEM_VES._attach_markers!(outer, markers)
    else
        outer.dt = float(dt)
        markers !== nothing && markers !== outer.markers && FEM_VES._attach_markers!(outer, markers)
        markers !== nothing && FEM_VES.refresh_marker_quadrature!(outer)
    end
    if inner === nothing
        inner = StokesProblem(
            split.inner, materials, inner_phase, _ -> VectorValue(0.0, 0.0);
            dt = dt, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
            zero_pressure_mean = true,
        )
        markers !== nothing && FEM_VES._attach_markers!(inner, markers)
    else
        inner.dt = float(dt)
        markers !== nothing && markers !== inner.markers && FEM_VES._attach_markers!(inner, markers)
        markers !== nothing && FEM_VES.refresh_marker_quadrature!(inner)
    end
    keys = FEM_VES._cut_force_keys(outer.model, geometry)
    parent = reference ? monolithic.model : rotated_surface_inclusion(split.mesh).model
    force = force0 !== nothing ? copy(force0) :
        FEM_VES._surface_hydrostatic_force!(inner, parent, materials, geometry, keys)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_force = copy(force)
    iterations = 0
    interior_velocity = point -> VectorValue(0.0, 0.0)
    for iter in 1:maxiter
        iterations = iter
        FEM_VES._set_nodal_force!(outer, keys, force)
        solve_stokes!(outer; commit = false)
        raw = FEM_VES._outer_cut_table(outer, geometry)
        flux, cut_length = FEM_VES._cut_flux(inner.model, raw)
        table, _ = FEM_VES._flux_corrected_cut(outer, inner.model, geometry)
        FEM_VES._bind_cut_velocity!(inner, geometry, table)
        interior_velocity = solve_surface_inner_jr(
            split, geometry, outer; flux, cut_length,
        )
        solve_stokes!(inner; commit = false)
        shift = FEM_VES._mean_pressure_shift(inner, outer)
        proposed = FEM_VES._shifted_interface_force(inner, keys, shift)
        velocity_error = reference ? FEM_VES._velocity_error_from(
            monolithic, outer, interior_velocity, geometry,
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
        raw = FEM_VES._outer_cut_table(outer, geometry)
        flux, cut_length = FEM_VES._cut_flux(inner.model, raw)
        table, _ = FEM_VES._flux_corrected_cut(outer, inner.model, geometry)
        FEM_VES._bind_cut_velocity!(inner, geometry, table)
        interior_velocity = solve_surface_inner_jr(
            split, geometry, outer; flux, cut_length,
        )
        solve_stokes!(inner; commit = false)
        velocity_error = reference ? FEM_VES._velocity_error_from(
            monolithic, outer, interior_velocity, geometry,
        ) : 0.0
        return interior_velocity, velocity_error
    end
    SURFACE_WARM[] = nothing
    interior_velocity, velocity_error = resolve!(force)
    if best_error < velocity_error
        SURFACE_WARM[] = nothing
        interior_velocity, velocity_error = resolve!(best_force)
    end
    return (;
        monolithic, outer, inner, split, iterations, velocity_error, interior_velocity,
        force, keys, geometry,
    )
end

function _pad_marker_vertices(vertices; pad = 0.05)
    xs, ys = vertices
    ymax = last(ys) + pad
    n = length(ys)
    return (xs, collect(range(first(ys), ymax; length = n)))
end

function _composite_surface_velocity(outer, geometry, interior_velocity)
    outer_velocity = FEM_VES._sampler(outer.uh)
    return function (x)
        point = x isa VectorValue ? x : VectorValue(Float64(x[1]), Float64(x[2]))
        if geometry.inside(point) && point[2] <= 1.0 + 1.0e-8
            return interior_velocity(point)
        end
        return outer_velocity(point)
    end
end

function _write_surface_vtk(path, problem, markers, interior_velocity, geometry)
    Ω = problem.Ω
    sample = FEM_VES._sampler(problem.uh)
    velocity = CellField(Ω) do x
        point = VectorValue(Float64(x[1]), Float64(x[2]))
        if geometry.inside(point) && point[2] <= 1.0 + 1.0e-8
            return interior_velocity(point)
        end
        return sample(point)
    end
    density = if markers === nothing
        CellField(Ω) do x
            return problem.phase_at(x) == 2 ? 2.0 : 1.0
        end
    else
        CellField(Ω) do x
            ratios = FEM_VES.phase_ratios_at(markers, (Float64(x[1]), Float64(x[2])))
            return ratios[1] * 1.0 + ratios[2] * SURFACE_BALL_RHO[]
        end
    end
    fields = FEM_VES.fem_vtk_fields(problem)
    fields["velocity"] = velocity
    fields["density"] = density
    writevtk(Ω, path; cellfields = fields)
    return path
end

"""
    run_justrelax_surface_ball(; n_half, steps, dt, ...)

Time-step a slightly denser ball through the rotated JustRelax block with a
moving `surface_layers` lid. Markers carry the ball across the cut. Each step
writes VTK and updates `outer.pvd`, `inner.pvd`, and `markers.pvd`.
"""
function _write_ball_pvds(output, outer_frames, inner_frames, marker_frames)
    FEM_VES.write_pvd(joinpath(output, "outer.pvd"), outer_frames)
    FEM_VES.write_pvd(joinpath(output, "inner.pvd"), inner_frames)
    FEM_VES.write_pvd(joinpath(output, "markers.pvd"), marker_frames)
    return nothing
end

function run_justrelax_surface_ball(;
        n_half::Integer = 50,
        steps::Integer = 36,
        dt::Real = 2.0,
        half_length::Real = 0.32,
        half_width::Real = 0.32,
        angle::Real = 45,
        layers::Integer = 10,
        ninner = nothing,
        radius::Real = 0.10,
        center = (0.50, 0.92),
        ρ_ball::Real = 1.2,
        maxiter::Integer = 20,
        ω::Real = 0.4,
        nxcell::Integer = 4,
        xmin::Real = -0.25,
        xmax::Real = 1.25,
        ymin::Real = -0.25,
        output = joinpath("output", "jr_surface_ball"),
        verbose::Bool = true,
    )
    nξ = 2 * Int(n_half)
    nη = 2 * Int(n_half)
    n_out = Int(n_half)
    ninner === nothing && (ninner = 2 * Int(n_half))
    split = rotated_surface_split(;
        nξ, nη, n_out, half_length, half_width, angle, layers, xmin, xmax, ymin,
    )
    phase_at = ball_phase_at(center, radius)
    vertices = _pad_marker_vertices(
        FEM_VES.surface_marker_vertices(split.model; nx = nξ, ny = nη + Int(layers)),
    )
    markers = MarkerSet(
        vertices, phase_at, 2; nxcell, history = false, rotate = false,
        surface = x -> FEM_VES.mesh_surface_height(split.model, x[1]),
    )
    vtk = joinpath(output, "vtk")
    mkpath(vtk)
    logpath = joinpath(output, "run.log")
    force = nothing
    outer = nothing
    inner = nothing
    geometry = FEM_VES._surface_geometry(split.mesh)
    side_x = Float64(xmin) + 0.1
    outer_frames = Tuple{Float64, String}[]
    inner_frames = Tuple{Float64, String}[]
    marker_frames = Tuple{Float64, String}[]
    open(logpath, "w") do log
        println(log, "jr surface ball  n_half=$n_half  steps=$steps  dt=$dt  ρ=$ρ_ball  box=($xmin,$xmax,$ymin,1)")
        for step in 0:steps
            time = step * float(dt)
            if step > 0
                coupling = couple_justrelax_surface(;
                    nξ, nη, n_out, half_length, half_width, angle, layers, ninner,
                    maxiter, ω, verbose, dt, markers, phase_at, ρ_inner = ρ_ball,
                    reference = false, split, force0 = force, outer, inner,
                )
                force = coupling.force
                outer = coupling.outer
                inner = coupling.inner
                interior_velocity = coupling.interior_velocity
                geometry = coupling.geometry
                outer.ale || FEM_VES.enable_ale!(outer; base_y = 1.0)
                centroid = FEM_VES.marker_centroid(markers, 2)
                top = FEM_VES.mesh_surface_height(outer.model, 0.5)
                side = FEM_VES.mesh_surface_height(outer.model, side_x)
                line = @sprintf(
                    "step %d  iterations %d  ball (%.5f, %.5f)  surface mid %.5f  side %.5f",
                    step, coupling.iterations, centroid[1], centroid[2], top, side,
                )
                println(line)
                flush(stdout)
                println(log, line)
                outer_name = @sprintf("outer_%03d", step)
                inner_name = @sprintf("inner_%03d", step)
                marker_name = @sprintf("markers_%03d", step)
                _write_surface_vtk(
                    joinpath(vtk, outer_name),
                    outer, markers, interior_velocity, geometry,
                )
                inner_density = CellField(inner.Ω) do x
                    ratios = FEM_VES.phase_ratios_at(
                        markers, (Float64(x[1]), Float64(x[2])),
                    )
                    return ratios[1] * 1.0 + ratios[2] * SURFACE_BALL_RHO[]
                end
                inner_fields = FEM_VES.fem_vtk_fields(inner)
                inner_fields["density"] = inner_density
                writevtk(inner.Ω, joinpath(vtk, inner_name); cellfields = inner_fields)
                FEM_VES.write_marker_vtk(markers, joinpath(vtk, marker_name))
                push!(outer_frames, (time, joinpath("vtk", outer_name * ".vtu")))
                push!(inner_frames, (time, joinpath("vtk", inner_name * ".vtu")))
                push!(marker_frames, (time, joinpath("vtk", marker_name * ".vtp")))
                _write_ball_pvds(output, outer_frames, inner_frames, marker_frames)
                velocity = _composite_surface_velocity(outer, geometry, interior_velocity)
                FEM_VES.advect_markers!(markers, velocity, dt)
                FEM_VES.move_ale!(outer)
                markers.surface = x -> FEM_VES.mesh_surface_height(outer.model, x[1])
                if step == steps
                    centroid = FEM_VES.marker_centroid(markers, 2)
                    top = FEM_VES.mesh_surface_height(outer.model, 0.5)
                    side = FEM_VES.mesh_surface_height(outer.model, side_x)
                    line = @sprintf(
                        "final  ball (%.5f, %.5f)  surface mid %.5f  side %.5f",
                        centroid[1], centroid[2], top, side,
                    )
                    println(line)
                    flush(stdout)
                    println(log, line)
                    FEM_VES.write_marker_vtk(markers, joinpath(vtk, "markers_final"))
                    push!(marker_frames, ((steps + 1) * float(dt), joinpath("vtk", "markers_final.vtp")))
                    _write_ball_pvds(output, outer_frames, inner_frames, marker_frames)
                end
            else
                centroid = FEM_VES.marker_centroid(markers, 2)
                top = FEM_VES.mesh_surface_height(split.model, 0.5)
                side = FEM_VES.mesh_surface_height(split.model, side_x)
                line = @sprintf(
                    "step 0  ball (%.4f, %.4f)  surface mid %.5f  side %.5f",
                    centroid[1], centroid[2], top, side,
                )
                println(line)
                flush(stdout)
                println(log, line)
                FEM_VES.write_marker_vtk(markers, joinpath(vtk, "markers_000"))
                push!(marker_frames, (0.0, joinpath("vtk", "markers_000.vtp")))
                _write_ball_pvds(output, outer_frames, inner_frames, marker_frames)
            end
            flush(log)
        end
    end
    return (; split, markers, output)
end

const couple_justrelax_surface_2d = couple_justrelax_surface
const run_justrelax_surface_ball_2d = run_justrelax_surface_ball

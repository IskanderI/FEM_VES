# JustRelax DYREL inside an axis-aligned brick, FEM on the frame.
# Closed unit cube, viscosity 1, density 1 outside and 2 inside, gravity 1, +z up.
# The reference is one FEM solve of the same mesh.
#
# Loaded by `FEM_VESJustRelaxExt.Brick3D` and `Prism3D`.
#
# n must be a multiple of 4, and at least 8. The brick then has at least four
# cells on a side; the 3D staggered solver has no interior velocity unknown on
# a two-cell grid and its momentum residual is infinite.

import FEM_VES: brick_normal, on_brick_boundary

const WARM = Ref{Any}(nothing)
const BOUNDARY = Ref{Any}(nothing)

function apply_box!(Vx, Vy, Vz)
    boundary = BOUNDARY[]
    boundary === nothing && return nothing
    bcx, bcy, bcz = boundary
    for i in 2:(size(Vx, 1) - 1)
        for k in axes(Vx, 3)
            Vx[i, 1, k] = 2 * bcx[i, 1, k] - Vx[i, 2, k]
            Vx[i, end, k] = 2 * bcx[i, end, k] - Vx[i, end - 1, k]
        end
        for j in axes(Vx, 2)
            Vx[i, j, 1] = 2 * bcx[i, j, 1] - Vx[i, j, 2]
            Vx[i, j, end] = 2 * bcx[i, j, end] - Vx[i, j, end - 1]
        end
    end
    for j in 2:(size(Vy, 2) - 1)
        for k in axes(Vy, 3)
            Vy[1, j, k] = 2 * bcy[1, j, k] - Vy[2, j, k]
            Vy[end, j, k] = 2 * bcy[end, j, k] - Vy[end - 1, j, k]
        end
        for i in axes(Vy, 1)
            Vy[i, j, 1] = 2 * bcy[i, j, 1] - Vy[i, j, 2]
            Vy[i, j, end] = 2 * bcy[i, j, end] - Vy[i, j, end - 1]
        end
    end
    for k in 2:(size(Vz, 3) - 1)
        for j in axes(Vz, 2)
            Vz[1, j, k] = 2 * bcz[1, j, k] - Vz[2, j, k]
            Vz[end, j, k] = 2 * bcz[end, j, k] - Vz[end - 1, j, k]
        end
        for i in axes(Vz, 1)
            Vz[i, 1, k] = 2 * bcz[i, 1, k] - Vz[i, 2, k]
            Vz[i, end, k] = 2 * bcz[i, end, k] - Vz[i, end - 1, k]
        end
    end
    Vx[1, :, :] .= bcx[1, :, :]
    Vx[end, :, :] .= bcx[end, :, :]
    Vy[:, 1, :] .= bcy[:, 1, :]
    Vy[:, end, :] .= bcy[:, end, :]
    Vz[:, :, 1] .= bcz[:, :, 1]
    Vz[:, :, end] .= bcz[:, :, end]
    return nothing
end

@parallel_indices (i, j, k) function _fill_phase!(phases, slab::Bool)
    @index phases[1, i, j, k] = ifelse(slab, 0.0, 1.0)
    @index phases[2, i, j, k] = ifelse(slab, 1.0, 0.0)
    return nothing
end

function fill_uniform!(phases, slab::Bool, ni)
    @parallel (@idx ni) _fill_phase!(phases, slab)
    return nothing
end

"Cell centers carry the normal stress; the three edge grids carry the shear stress."
function fill_box_phases!(phases, ni)
    nx, ny, nz = ni
    fill_uniform!(phases.center, true, ni)
    fill_uniform!(phases.vertex, true, ni .+ 1)
    fill_uniform!(phases.xy, true, (nx + 1, ny + 1, nz))
    fill_uniform!(phases.yz, true, (nx, ny + 1, nz + 1))
    fill_uniform!(phases.xz, true, (nx + 1, ny, nz + 1))
    return nothing
end

function brick_rheology()
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, 2.0))
end

function staggered_axes(ni, lengths)
    dx, dy, dz = lengths ./ ni
    nx, ny, nz = ni
    xvi = (
        LinRange(0.0, lengths[1], nx + 1),
        LinRange(0.0, lengths[2], ny + 1),
        LinRange(0.0, lengths[3], nz + 1),
    )
    xci = (
        LinRange(dx / 2, lengths[1] - dx / 2, nx),
        LinRange(dy / 2, lengths[2] - dy / 2, ny),
        LinRange(dz / 2, lengths[3] - dz / 2, nz),
    )
    xghost = (
        LinRange(xci[1][1] - dx, xci[1][end] + dx, nx + 2),
        LinRange(xci[2][1] - dy, xci[2][end] + dy, ny + 2),
        LinRange(xci[3][1] - dz, xci[3][end] + dz, nz + 2),
    )
    return xvi, xci,
        (xvi[1], xghost[2], xghost[3]),
        (xghost[1], xvi[2], xghost[3]),
        (xghost[1], xghost[2], xvi[3])
end

function solve_brick(rheology, phases, flow, ni, lengths; initial_pressure = nothing)
    parentmodule(@__MODULE__).APPLY_3D[] = apply_box!
    nx, ny, nz = ni
    igg = IGG(init_global_grid(nx, ny, nz; init_MPI = !MPI.Initialized(), quiet = true)...)
    local out_fields
    try
        grid = Geometry(ni, lengths)
        stokes = StokesArrays(backend, ni)
        previous = WARM[]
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
        local out
        try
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
        catch err
            @printf(
                "failed η %.3e..%.3e nanV %s nanP %s nanρg %s %s %s\n",
                minimum(stokes.viscosity.η), maximum(stokes.viscosity.η),
                any(isnan, stokes.V.Vx) || any(isnan, stokes.V.Vy) || any(isnan, stokes.V.Vz),
                any(isnan, stokes.P),
                any(isnan, ρg[1]), any(isnan, ρg[2]), any(isnan, ρg[3]),
            )
            rethrow(err)
        end
        @printf(
            "inner iter=%d err=%.3e converged=%s  mean ρg (%.3e, %.3e, %.3e)  max|V|=(%.3e, %.3e, %.3e)\n",
            out.iter, out.err, out.converged,
            mean(ρg[1]), mean(ρg[2]), mean(ρg[3]),
            maximum(abs, stokes.V.Vx), maximum(abs, stokes.V.Vy), maximum(abs, stokes.V.Vz),
        )
        out_fields = (
            out = out,
            Vx = Array(stokes.V.Vx),
            Vy = Array(stokes.V.Vy),
            Vz = Array(stokes.V.Vz),
            P = Array(stokes.P),
            τxx = Array(stokes.τ.xx),
            τyy = Array(stokes.τ.yy),
            τzz = Array(stokes.τ.zz),
            τxy = Array(stokes.τ.xy),
            τyz = Array(stokes.τ.yz),
            τxz = Array(stokes.τ.xz),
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

function interp3(xs, ys, zs, values, x, y, z)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
    k = clamp(searchsortedlast(zs, z), 1, length(zs) - 1)
    tx = xs[i + 1] == xs[i] ? 0.0 : clamp((x - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0)
    ty = ys[j + 1] == ys[j] ? 0.0 : clamp((y - ys[j]) / (ys[j + 1] - ys[j]), 0.0, 1.0)
    tz = zs[k + 1] == zs[k] ? 0.0 : clamp((z - zs[k]) / (zs[k + 1] - zs[k]), 0.0, 1.0)
    c000 = values[i, j, k]
    c100 = values[i + 1, j, k]
    c010 = values[i, j + 1, k]
    c110 = values[i + 1, j + 1, k]
    c001 = values[i, j, k + 1]
    c101 = values[i + 1, j, k + 1]
    c011 = values[i, j + 1, k + 1]
    c111 = values[i + 1, j + 1, k + 1]
    c00 = (1 - tx) * c000 + tx * c100
    c10 = (1 - tx) * c010 + tx * c110
    c01 = (1 - tx) * c001 + tx * c101
    c11 = (1 - tx) * c011 + tx * c111
    c0 = (1 - ty) * c00 + ty * c10
    c1 = (1 - ty) * c01 + ty * c11
    return (1 - tz) * c0 + tz * c1
end

function outer_fields(outer)
    search = KDTreeSearch(; num_nearest_vertices = 16, tol = 1.0e-10)
    return Interpolable(outer.uh; searchmethod = search),
        Interpolable(outer.ph; searchmethod = search)
end

"Velocity of the frame at a brick-local point. Boundary points are nudged into the frame."
function frame_velocity(velocity, box, x, y, z, lengths)
    x = clamp(x, 0.0, lengths[1])
    y = clamp(y, 0.0, lengths[2])
    z = clamp(z, 0.0, lengths[3])
    point = VectorValue(box[1] + x, box[3] + y, box[5] + z)
    if on_brick_boundary(point, box)
        point = point + 1.0e-5 * brick_normal(point, box)
    end
    return velocity(point)
end

function fill_boundary!(bc, axes, velocity, box, lengths, component)
    xs, ys, zs = axes
    for k in eachindex(zs), j in eachindex(ys), i in eachindex(xs)
        on_face = i == 1 || i == lastindex(xs) ||
            j == 1 || j == lastindex(ys) ||
            k == 1 || k == lastindex(zs)
        on_face || continue
        value = frame_velocity(velocity, box, xs[i], ys[j], zs[k], lengths)
        bc[i, j, k] = value[component]
    end
    return bc
end

function local_point(box, point)
    return point[1] - box[1], point[2] - box[3], point[3] - box[5]
end

function velocity_at(field, x, y, z)
    return interp3(field.xi_vx[1], field.xi_vx[2], field.xi_vx[3], field.Vx, x, y, z),
        interp3(field.xi_vy[1], field.xi_vy[2], field.xi_vy[3], field.Vy, x, y, z),
        interp3(field.xi_vz[1], field.xi_vz[2], field.xi_vz[3], field.Vz, x, y, z)
end

function pressure_shift(field, pressure, box, pin)
    normal = brick_normal(pin, box)
    outer_pressure = pressure(pin + 1.0e-5 * normal)
    x, y, z = local_point(box, pin - 1.0e-5 * normal)
    inner_pressure = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x, y, z)
    return inner_pressure - outer_pressure
end

"Traction on the outer side of the cut: -(τ - p_shifted I) · n_brick."
function outer_traction(field, box, point, shift)
    normal = brick_normal(point, box)
    x, y, z = local_point(box, point - 1.0e-5 * normal)
    τxx = interp3(field.xci[1], field.xci[2], field.xci[3], field.τxx, x, y, z)
    τyy = interp3(field.xci[1], field.xci[2], field.xci[3], field.τyy, x, y, z)
    τzz = interp3(field.xci[1], field.xci[2], field.xci[3], field.τzz, x, y, z)
    τxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.τxy, x, y, z)
    τyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.τyz, x, y, z)
    τxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.τxz, x, y, z)
    p = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x, y, z) - shift
    tx = (τxx - p) * normal[1] + τxy * normal[2] + τxz * normal[3]
    ty = τxy * normal[1] + (τyy - p) * normal[2] + τyz * normal[3]
    tz = τxz * normal[1] + τyz * normal[2] + (τzz - p) * normal[3]
    return -tx, -ty, -tz
end

function interior_velocity(field, box, point)
    x, y, z = local_point(box, point)
    vx, vy, vz = velocity_at(field, x, y, z)
    return VectorValue(vx, vy, vz)
end

function exchange(outer, coordinates, geometry, rheology, phases, ni, lengths, box)
    parentmodule(@__MODULE__).APPLY_3D[] = apply_box!
    _, _, xi_vx, xi_vy, xi_vz = staggered_axes(ni, lengths)
    velocity, pressure = outer_fields(outer)
    bcx = zeros(length.(xi_vx))
    bcy = zeros(length.(xi_vy))
    bcz = zeros(length.(xi_vz))
    fill_boundary!(bcx, xi_vx, velocity, box, lengths, 1)
    fill_boundary!(bcy, xi_vy, velocity, box, lengths, 2)
    fill_boundary!(bcz, xi_vz, velocity, box, lengths, 3)
    BOUNDARY[] = (bcx, bcy, bcz)
    faces = (
        left = false, right = false, front = false, back = false, top = false, bot = false,
    )
    flow = VelocityBoundaryConditions(;
        free_slip = faces, no_slip = faces, periodic = faces,
    )
    previous = WARM[]
    field = solve_brick(
        rheology, phases, flow, ni, lengths;
        initial_pressure = previous === nothing ? nothing : previous.P,
    )
    field.out.converged || @warn "inner DYREL did not meet its tolerance" field.out.iter field.out.err
    WARM[] = (Vx = field.Vx, Vy = field.Vy, Vz = field.Vz, P = field.P)
    shift = pressure_shift(field, pressure, box, geometry.pin)
    proposed = Float64[]
    for cell in coordinates
        for point in cell
            tx, ty, tz = outer_traction(field, box, point, shift)
            push!(proposed, tx, ty, tz)
        end
    end
    return proposed, point -> interior_velocity(field, box, point)
end

function main(; n = 8, maxiter = 20, ω = 0.5, verbose = true, output = nothing, log = nothing)
    (n % 4 == 0 && n >= 8) ||
        error("n must be a multiple of 4 and at least 8 so the brick has four cells on a side, got $n")
    WARM[] = nothing
    BOUNDARY[] = nothing
    box = (0.25, 0.75, 0.25, 0.75, 0.25, 0.75)
    rheology = brick_rheology()
    nbrick = n ÷ 2
    ni = (nbrick, nbrick, nbrick)
    lengths = (box[2] - box[1], box[4] - box[3], box[6] - box[5])
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_box_phases!(phases, ni)
    result = couple_brick_exchange(;
        n = n,
        x = (box[1], box[2]),
        y = (box[3], box[4]),
        z = (box[5], box[6]),
        maxiter = maxiter,
        ω = ω,
        verbose = verbose,
        exchange = (outer, coordinates, geometry) ->
            exchange(outer, coordinates, geometry, rheology, phases, ni, lengths, box),
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = sample_velocity(result.monolithic, (0.5, 0.5, 0.5))
    coupled = result.interior_velocity(center)
    @printf("iterations = %d\n", result.iterations)
    @printf("|ΔV|/|V| = %.3e\n", result.velocity_error)
    @printf(
        "center Vz monolithic = %.6e  JustRelax = %.6e\n", monolithic[3], coupled[3],
    )
    coupled[3] < 0 || error("JustRelax center Vz is not downward: $(coupled[3])")
    result.velocity_error < 0.75 ||
        error("velocity error is not a discretization gap: $(result.velocity_error)")
    return result
end

const couple_justrelax_brick_3d = main

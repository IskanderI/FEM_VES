# JustRelax DYREL inside the rotated rectangle, FEM on the frame.
# Closed unit box, viscosity 1, density 1 outside and 2 inside, gravity 1.
# The reference is one FEM solve of the same mesh.
#
# Loaded by `FEM_VESJustRelaxExt.Viscous2D`.

import FEM_VES: in_slab, on_slab_boundary, slab_normal, slab_offset
import Gridap.FESpaces: get_cell_dof_values
import Gridap.Geometry: get_cell_coordinates

const Nξ = 8
const Nη = 4
const NOUT = 3
const WARM = Ref{Any}(nothing)
const LAST = Ref{Any}(nothing)

struct TangentialGhosts
    vx_bottom::Vector{Float64}
    vx_top::Vector{Float64}
    vy_left::Vector{Float64}
    vy_right::Vector{Float64}
end

const GHOSTS = Ref{Any}(nothing)

function apply_slab_ghosts!(Vx, Vy)
    ghosts = GHOSTS[]
    ghosts === nothing && return nothing
    for i in axes(Vx, 1)
        Vx[i, 1] = 2 * ghosts.vx_bottom[i] - Vx[i, 2]
        Vx[i, end] = 2 * ghosts.vx_top[i] - Vx[i, end - 1]
    end
    for j in axes(Vy, 2)
        Vy[1, j] = 2 * ghosts.vy_left[j] - Vy[2, j]
        Vy[end, j] = 2 * ghosts.vy_right[j] - Vy[end - 1, j]
    end
    return nothing
end

@parallel_indices (i, j) function _fill_phase!(phases, slab::Bool)
    @index phases[1, i, j] = ifelse(slab, 0.0, 1.0)
    @index phases[2, i, j] = ifelse(slab, 1.0, 0.0)
    return nothing
end

function fill_uniform!(phases, slab::Bool, ni)
    @parallel (@idx ni) _fill_phase!(phases, slab)
    return nothing
end

function dipped_gravity(frame; g = 1.0)
    down = (0.0, -1.0)
    fx = down[1] * frame.ex[1] + down[2] * frame.ex[2]
    fy = down[1] * frame.ey[1] + down[2] * frame.ey[2]
    return DippingGravity(; g = g, gx = -g * fx, gy = 0.0, gz = -g * fy)
end

function slab_rheology(frame)
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = dipped_gravity(frame),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, 2.0))
end

function solve_slab(
        rheology, phases, flow, ni, lengths;
        initial_pressure = nothing,
        verbose_PH::Bool = false,
        total_iterMax = 1.0e5,
        iterMax = 2.0e4,
    )
    parentmodule(@__MODULE__).APPLY_2D[] = apply_slab_ghosts!
    nx, ny = ni
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = !MPI.Initialized(), quiet = true)...)
    local out_fields
    try
        grid = Geometry(ni, lengths)
        stokes = StokesArrays(backend, ni)
        for (velocity, condition) in
            ((stokes.V.Vx, flow.dirichlet.Vx), (stokes.V.Vy, flow.dirichlet.Vy))
            condition isa JustRelax.DirichletBoundaryCondition &&
                condition.value isa AbstractArray &&
                copyto!(velocity, condition.value)
        end
        ρg = @zeros(ni...), @zeros(ni...)
        T = @zeros(ni .+ 2...)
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
                verbose_PH = verbose_PH,
                verbose_DR = false,
                iterMax = iterMax,
                total_iterMax = total_iterMax,
                nout = 2_000,
                rel_drop = 1.0e-2,
                linear_viscosity = true,
                viscosity_cutoff = (1.0e-8, 1.0e8),
            ),
        )
        if verbose_PH
            @printf(
                "η %.3e..%.3e  mean ρg (%.3e, %.3e)  max|Vx|=%.3e max|Vy|=%.3e max|P|=%.3e\n",
                minimum(stokes.viscosity.η), maximum(stokes.viscosity.η),
                sum(ρg[1]) / length(ρg[1]), sum(ρg[2]) / length(ρg[2]),
                maximum(abs, stokes.V.Vx), maximum(abs, stokes.V.Vy), maximum(abs, stokes.P),
            )
        end
        tensor_invariant!(stokes.τ)
        out_fields = (
            out = out,
            Vx = Array(stokes.V.Vx),
            Vy = Array(stokes.V.Vy),
            P = Array(stokes.P),
            τxx = Array(stokes.τ.xx),
            τyy = Array(stokes.τ.yy),
            τxy = Array(stokes.τ.xy),
            εxx = Array(stokes.ε.xx),
            εyy = Array(stokes.ε.yy),
            εxy = Array(stokes.ε.xy),
            Rx = Array(stokes.R.Rx),
            Ry = Array(stokes.R.Ry),
            η = Array(stokes.viscosity.η),
            ρgx = Array(ρg[1]),
            ρgy = Array(ρg[2]),
            xci = collect.(grid.xci),
            xvi = collect.(grid.xvi),
            xi_vx = collect.(grid.xi_vel[1]),
            xi_vy = collect.(grid.xi_vel[2]),
        )
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
    return out_fields
end

function interp2(xs, ys, values, x, y)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
    x1, x2 = xs[i], xs[i + 1]
    y1, y2 = ys[j], ys[j + 1]
    tx = x2 == x1 ? 0.0 : clamp((x - x1) / (x2 - x1), 0.0, 1.0)
    ty = y2 == y1 ? 0.0 : clamp((y - y1) / (y2 - y1), 0.0, 1.0)
    return (1 - tx) * (1 - ty) * values[i, j] +
        tx * (1 - ty) * values[i + 1, j] +
        (1 - tx) * ty * values[i, j + 1] +
        tx * ty * values[i + 1, j + 1]
end

function velocity_at(field, xp, yp)
    return interp2(field.xi_vx[1], field.xi_vx[2], field.Vx, xp, yp),
        interp2(field.xi_vy[1], field.xi_vy[2], field.Vy, xp, yp)
end

"σ_geo = R σ_slab Rᵀ, with the columns of R equal to the slab basis."
function rotate_stress(τxx, τyy, τxy, ex, ey)
    r11, r21 = ex[1], ex[2]
    r12, r22 = ey[1], ey[2]
    b11 = τxx * r11 + τxy * r12
    b12 = τxx * r21 + τxy * r22
    b21 = τxy * r11 + τyy * r12
    b22 = τxy * r21 + τyy * r22
    return r11 * b11 + r12 * b21, r21 * b12 + r22 * b22, r11 * b12 + r12 * b22
end

function geo_from_slab(frame, xp, yp)
    return frame.center + (xp - frame.a) * frame.ex + (yp - frame.b) * frame.ey
end

function outer_fields(outer)
    search = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10)
    return Interpolable(outer.uh; searchmethod = search),
        Interpolable(outer.ph; searchmethod = search)
end

function slab_velocity_from_outer(velocity, frame, point)
    normal = slab_normal(frame, point)
    sample_at = on_slab_boundary(frame, point) ? point + 1.0e-5 * normal : point
    geographic = velocity(sample_at)
    along = geographic[1] * frame.ex[1] + geographic[2] * frame.ex[2]
    across = geographic[1] * frame.ey[1] + geographic[2] * frame.ey[2]
    return along, across
end

"Boundary value of the tangential component. The ghost is mirrored about it."
function tangential_ghosts(frame, velocity, xi_vx, xi_vy)
    width = 2 * frame.b
    span = 2 * frame.a
    vx_bottom = zeros(length(xi_vx[1]))
    vx_top = zeros(length(xi_vx[1]))
    for i in eachindex(vx_bottom)
        x = xi_vx[1][i]
        vx_bottom[i], _ = slab_velocity_from_outer(velocity, frame, geo_from_slab(frame, x, 0.0))
        vx_top[i], _ = slab_velocity_from_outer(velocity, frame, geo_from_slab(frame, x, width))
    end
    vy_left = zeros(length(xi_vy[2]))
    vy_right = zeros(length(xi_vy[2]))
    for j in eachindex(vy_left)
        y = xi_vy[2][j]
        _, vy_left[j] = slab_velocity_from_outer(velocity, frame, geo_from_slab(frame, 0.0, y))
        _, vy_right[j] = slab_velocity_from_outer(velocity, frame, geo_from_slab(frame, span, y))
    end
    return TangentialGhosts(vx_bottom, vx_top, vy_left, vy_right)
end

function strictly_inside(frame, point)
    ξ, η = slab_offset(frame, point)
    return abs(ξ) < frame.a - 1.0e-6 && abs(η) < frame.b - 1.0e-6
end

function fill_dirichlet!(vx, vy, xi_vx, xi_vy, frame, velocity, previous)
    for j in axes(vx, 2), i in axes(vx, 1)
        point = geo_from_slab(frame, xi_vx[1][i], xi_vx[2][j])
        if strictly_inside(frame, point)
            vx[i, j] = previous === nothing ? 0.0 : previous.Vx[i, j]
        else
            vx[i, j], _ = slab_velocity_from_outer(velocity, frame, point)
        end
    end
    for j in axes(vy, 2), i in axes(vy, 1)
        point = geo_from_slab(frame, xi_vy[1][i], xi_vy[2][j])
        if strictly_inside(frame, point)
            vy[i, j] = previous === nothing ? 0.0 : previous.Vy[i, j]
        else
            _, vy[i, j] = slab_velocity_from_outer(velocity, frame, point)
        end
    end
    # The residual updates Vx[2:end, 2:end-1] and Vy[2:end-1, 2:end]. Hold only the
    # normal component on the faces that residual actually writes. The opposite
    # normals sit outside that range and keep the seeded value. Ghosts are also
    # outside it. The half-cell nodes just inside those faces stay free: masking
    # them fixes every face of the corner cells, so the divergence cannot reach
    # zero and the pressure update integrates that residual without bound.
    mask_x = zeros(size(vx))
    mask_y = zeros(size(vy))
    mask_x[end, :] .= 1
    mask_y[:, end] .= 1
    return mask_x, mask_y
end

function pressure_shift(field, pressure, frame, pin)
    normal = slab_normal(frame, pin)
    outer_pressure = pressure(pin + 1.0e-5 * normal)
    inside = pin - 1.0e-5 * normal
    ξ, η = slab_offset(frame, inside)
    inner_pressure = interp2(field.xci[1], field.xci[2], field.P, ξ + frame.a, η + frame.b)
    return inner_pressure - outer_pressure
end

function outer_traction(field, frame, point, shift)
    normal = slab_normal(frame, point)
    inside = point - 1.0e-5 * normal
    ξ, η = slab_offset(frame, inside)
    xp = ξ + frame.a
    yp = η + frame.b
    τxx = interp2(field.xci[1], field.xci[2], field.τxx, xp, yp)
    τyy = interp2(field.xci[1], field.xci[2], field.τyy, xp, yp)
    τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, xp, yp)
    pressure = interp2(field.xci[1], field.xci[2], field.P, xp, yp) - shift
    txx, tyy, txy = rotate_stress(τxx, τyy, τxy, frame.ex, frame.ey)
    tx = (txx - pressure) * normal[1] + txy * normal[2]
    ty = txy * normal[1] + (tyy - pressure) * normal[2]
    return -tx, -ty
end

function interior_velocity(field, frame, point)
    ξ, η = slab_offset(frame, point)
    along, across = velocity_at(field, ξ + frame.a, η + frame.b)
    return VectorValue(
        along * frame.ex[1] + across * frame.ey[1],
        along * frame.ex[2] + across * frame.ey[2],
    )
end

function exchange(outer, coordinates, geometry, frame, rheology, phases, ni, lengths)
    parentmodule(@__MODULE__).APPLY_2D[] = apply_slab_ghosts!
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
    xi_vx = (
        xvi[1],
        collect(range(xci[2][1] - dy, xci[2][end] + dy; length = ny + 2)),
    )
    xi_vy = (
        collect(range(xci[1][1] - dx, xci[1][end] + dx; length = nx + 2)),
        xvi[2],
    )
    previous = WARM[]
    velocity, pressure = outer_fields(outer)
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
    field.out.converged || @warn "inner DYREL did not meet its tolerance" field.out.iter field.out.err
    WARM[] = (Vx = field.Vx, Vy = field.Vy, P = field.P)
    LAST[] = field
    shift = pressure_shift(field, pressure, frame, geometry.pin)
    proposed = Float64[]
    for cell in coordinates
        for point in cell
            tx, ty = outer_traction(field, frame, point, shift)
            push!(proposed, tx, ty)
        end
    end
    return proposed, point -> interior_velocity(field, frame, point)
end

function fem_box_materials()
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

function outward_flux(vx, vy, dx, dy)
    left = -sum(vx[1, 2:(end - 1)]) * dy
    right = sum(vx[end, 2:(end - 1)]) * dy
    bottom = -sum(vy[2:(end - 1), 1]) * dx
    top = sum(vy[2:(end - 1), end]) * dx
    return left + right + bottom + top
end

"One JustRelax solve with the monolithic velocity as Dirichlet, cold and warm."
function probe()
    split = rotated_split(; nξ = Nξ, nη = Nη, n_out = NOUT)
    frame = split.frame
    inside(point) = in_slab(frame, point) ? 2 : 1
    monolithic = StokesProblem(
        split.model, fem_box_materials(), inside, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)
    velocity = Interpolable(
        monolithic.uh; searchmethod = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10),
    )
    pressure = Interpolable(
        monolithic.ph; searchmethod = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10),
    )
    rheology = slab_rheology(frame)
    ni = (Nξ, Nη)
    lengths = (2 * frame.a, 2 * frame.b)
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_uniform!(phases.center, true, ni)
    fill_uniform!(phases.vertex, true, ni .+ 1)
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
    xi_vx = (xvi[1], collect(range(xci[2][1] - dy, xci[2][end] + dy; length = ny + 2)))
    xi_vy = (collect(range(xci[1][1] - dx, xci[1][end] + dx; length = nx + 2)), xvi[2])
    center_fem = velocity(VectorValue(0.5, 0.5))[2]
    @printf("monolithic center Vy = %.6e\n", center_fem)
    for warm in (false, true)
        vx = zeros(nx + 1, ny + 2)
        vy = zeros(nx + 2, ny + 1)
        mask_x, mask_y = fill_dirichlet!(vx, vy, xi_vx, xi_vy, frame, velocity, nothing)
        if warm
            for j in axes(vx, 2), i in axes(vx, 1)
                point = geo_from_slab(frame, xi_vx[1][i], xi_vx[2][j])
                strictly_inside(frame, point) || continue
                vx[i, j], _ = slab_velocity_from_outer(velocity, frame, point)
            end
            for j in axes(vy, 2), i in axes(vy, 1)
                point = geo_from_slab(frame, xi_vy[1][i], xi_vy[2][j])
                strictly_inside(frame, point) || continue
                _, vy[i, j] = slab_velocity_from_outer(velocity, frame, point)
            end
        end
        @printf(
            "warm=%s  outward flux=%.3e  mask (%d, %d)\n",
            warm, outward_flux(vx, vy, dx, dy), count(!iszero, mask_x), count(!iszero, mask_y),
        )
        P0 = warm ? [pressure(geo_from_slab(frame, xci[1][i], xci[2][j])) for i in 1:nx, j in 1:ny] : nothing
        flow = VelocityBoundaryConditions(;
            free_slip = (left = false, right = false, top = false, bot = false),
            no_slip = (left = false, right = false, top = false, bot = false),
            dirichlet = (;
                Vx = JustRelax.DirichletBoundaryCondition(vx, JustRelax.Mask(mask_x)),
                Vy = JustRelax.DirichletBoundaryCondition(vy, JustRelax.Mask(mask_y)),
            ),
        )
        GHOSTS[] = tangential_ghosts(frame, velocity, xi_vx, xi_vy)
        field = solve_slab(
            rheology, phases, flow, ni, lengths;
            initial_pressure = P0, verbose_PH = false, total_iterMax = 4.0e4,
        )
        along, across = velocity_at(field, L / 2, W / 2)
        geographic = along * frame.ex + across * frame.ey
        @printf(
            "warm=%s  iter=%d err=%.3e converged=%s  center Vy=%.6e  max|P|=%.3e\n",
            warm, field.out.iter, field.out.err, field.out.converged, geographic[2],
            maximum(abs, field.P),
        )
    end
    return nothing
end

"Second invariant used by JustRelax: the out-of-plane component is minus the in-plane trace."
function second_invariant(xx, yy, xy)
    value = (xx^2 + yy^2 + (xx + yy)^2) / 2 + xy^2
    return sqrt(max(value, 0.0))
end

"Second invariant of the deviatoric part of a velocity gradient. `g[i, j]` is ∂j ui."
function strain_second_invariant(g)
    xx = g[1, 1]
    yy = g[2, 2]
    xy = 0.5 * (g[1, 2] + g[2, 1])
    third = (xx + yy) / 3
    return second_invariant(xx - third, yy - third, xy)
end

const _Q2_NODE = (
    (1, 1), (3, 1), (1, 3), (3, 3), (2, 1), (2, 3), (1, 2), (3, 2), (2, 2),
)

function _lagrange(t)
    return ((1 - t) * (1 - 2t), 4t * (1 - t), t * (2t - 1)),
        (-3 + 4t, 4 - 8t, 4t - 1)
end

function _q2_ref(u, v)
    φu, du = _lagrange(u)
    φv, dv = _lagrange(v)
    N = ntuple(k -> φu[_Q2_NODE[k][1]] * φv[_Q2_NODE[k][2]], 9)
    Nu = ntuple(k -> du[_Q2_NODE[k][1]] * φv[_Q2_NODE[k][2]], 9)
    Nv = ntuple(k -> φu[_Q2_NODE[k][1]] * dv[_Q2_NODE[k][2]], 9)
    return N, Nu, Nv
end

function _dot9(weights, values, offset)
    total = 0.0
    for k in 1:9
        total += weights[k] * values[offset + k]
    end
    return total
end

function _jacobian(c00, c10, c01, c11, u, v)
    dxdu = (1 - v) * (c10 - c00) + v * (c11 - c01)
    dxdv = (1 - u) * (c01 - c00) + u * (c11 - c10)
    return dxdu, dxdv
end

function _physical_grad(wu, wv, dxdu, dxdv)
    det = dxdu[1] * dxdv[2] - dxdu[2] * dxdv[1]
    inverse = 1 / det
    return inverse * (dxdv[2] * wu - dxdu[2] * wv),
        inverse * (-dxdv[1] * wu + dxdu[1] * wv)
end

function _component_grad(values, offset, corners, u, v)
    _, Nu, Nv = _q2_ref(u, v)
    wu = _dot9(Nu, values, offset)
    wv = _dot9(Nv, values, offset)
    c00, c10, c01, c11 = corners
    return _physical_grad(wu, wv, _jacobian(c00, c10, c01, c11, u, v)...)
end

function _component_hessian(values, offset, corners, u, v)
    step = 1.0e-6
    gx_p, gy_p = _component_grad(values, offset, corners, u + step, v)
    gx_m, gy_m = _component_grad(values, offset, corners, u - step, v)
    gx_u = (gx_p - gx_m) / (2step)
    gy_u = (gy_p - gy_m) / (2step)
    gx_p, gy_p = _component_grad(values, offset, corners, u, v + step)
    gx_m, gy_m = _component_grad(values, offset, corners, u, v - step)
    gx_v = (gx_p - gx_m) / (2step)
    gy_v = (gy_p - gy_m) / (2step)
    c00, c10, c01, c11 = corners
    dxdu, dxdv = _jacobian(c00, c10, c01, c11, u, v)
    wxx, wxy = _physical_grad(gx_u, gx_v, dxdu, dxdv)
    wyx, wyy = _physical_grad(gy_u, gy_v, dxdu, dxdv)
    return wxx, wxy, wyx, wyy
end

function _invert_bilinear(c00, c10, c01, c11, x)
    u = 0.5
    v = 0.5
    for _ in 1:14
        here = (1 - u) * (1 - v) * c00 + u * (1 - v) * c10 +
            (1 - u) * v * c01 + u * v * c11
        miss = here - x
        dxdu, dxdv = _jacobian(c00, c10, c01, c11, u, v)
        det = dxdu[1] * dxdv[2] - dxdu[2] * dxdv[1]
        abs(det) < 1.0e-18 && return nothing
        u -= (dxdv[2] * miss[1] - dxdv[1] * miss[2]) / det
        v -= (-dxdu[2] * miss[1] + dxdu[1] * miss[2]) / det
        (isfinite(u) && isfinite(v)) || return nothing
        (abs(u) > 5 || abs(v) > 5) && return nothing
    end
    return u, v
end

"Gridap's inverse starts at a corner and misses points of these quads. This map starts at the center."
function _locate_outer(frame_mesh, point)
    x, y = point[1], point[2]
    best = nothing
    best_dist = Inf
    for cell in eachindex(frame_mesh.corners)
        xmin, xmax, ymin, ymax = frame_mesh.boxes[cell]
        (xmin - 1.0e-7 <= x <= xmax + 1.0e-7 && ymin - 1.0e-7 <= y <= ymax + 1.0e-7) ||
            continue
        c00, c10, c01, c11 = frame_mesh.corners[cell]
        uv = _invert_bilinear(c00, c10, c01, c11, point)
        uv === nothing && continue
        u, v = uv
        dist = max(max(-u, u - 1, 0.0), max(-v, v - 1, 0.0))
        if dist < best_dist
            best_dist = dist
            best = (cell, u, v)
        end
        dist <= 1.0e-7 && return best
    end
    best_dist <= 1.0e-4 || return nothing
    return best
end

function _pressure_gradient(values, corners, u, v)
    wu = -(1 - v) * values[1] + (1 - v) * values[2] - v * values[3] + v * values[4]
    wv = -(1 - u) * values[1] - u * values[2] + (1 - u) * values[3] + u * values[4]
    c00, c10, c01, c11 = corners
    px, py = _physical_grad(wu, wv, _jacobian(c00, c10, c01, c11, u, v)...)
    return VectorValue(px, py)
end

function _direct_outer(frame_mesh, point)
    located = _locate_outer(frame_mesh, point)
    located === nothing && return nothing
    cell, u, v = located
    u = clamp(u, 0.0, 1.0)
    v = clamp(v, 0.0, 1.0)
    dofs = frame_mesh.velocity_dofs[cell]
    corners = frame_mesh.corners[cell]
    N, _, _ = _q2_ref(u, v)
    velocity = VectorValue(_dot9(N, dofs, 0), _dot9(N, dofs, 9))
    g11, g12 = _component_grad(dofs, 0, corners, u, v)
    g21, g22 = _component_grad(dofs, 9, corners, u, v)
    gradient = TensorValue(g11, g21, g12, g22)
    pressure_dofs = frame_mesh.pressure_dofs[cell]
    n1 = (1 - u) * (1 - v)
    n2 = u * (1 - v)
    n3 = (1 - u) * v
    n4 = u * v
    pressure = n1 * pressure_dofs[1] + n2 * pressure_dofs[2] +
        n3 * pressure_dofs[3] + n4 * pressure_dofs[4]
    pgrad = _pressure_gradient(pressure_dofs, corners, u, v)
    hux = _component_hessian(dofs, 0, corners, u, v)
    huy = _component_hessian(dofs, 9, corners, u, v)
    # h = (∂xx, ∂yx, ∂xy, ∂yy) of one component. div(2ε) = Δu + ∇(∇·u).
    divergence = g11 + g22
    dx_div = hux[1] + huy[3]
    dy_div = hux[2] + huy[4]
    laplace_x = hux[1] + hux[4]
    laplace_y = huy[1] + huy[4]
    div_two_eps = VectorValue(laplace_x + dx_div, laplace_y + dy_div)
    return (; velocity, gradient, pressure, pgrad, div_two_eps)
end

function _frame_boxes(corners)
    boxes = Vector{NTuple{4, Float64}}(undef, length(corners))
    for cell in eachindex(corners)
        c00, c10, c01, c11 = corners[cell]
        xs = (c00[1], c10[1], c01[1], c11[1])
        ys = (c00[2], c10[2], c01[2], c11[2])
        boxes[cell] = (minimum(xs), maximum(xs), minimum(ys), maximum(ys))
    end
    return boxes
end

function _search()
    return KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10)
end

function frame_sampler(outer)
    search = _search()
    velocity_dofs = get_cell_dof_values(outer.uh)
    pressure_dofs = get_cell_dof_values(outer.ph)
    corners = collect(get_cell_coordinates(get_grid(outer.model)))
    length(velocity_dofs) == length(corners) ||
        error("velocity degrees of freedom are not one block per frame cell")
    length(pressure_dofs) == length(corners) ||
        error("pressure degrees of freedom are not one block per frame cell")
    length(velocity_dofs[1]) == 18 ||
        error("expected 18 quadratic velocity degrees of freedom per cell")
    length(pressure_dofs[1]) == 4 ||
        error("expected 4 linear pressure degrees of freedom per cell")
    mesh = (;
        corners = corners,
        boxes = _frame_boxes(corners),
        velocity_dofs = velocity_dofs,
        pressure_dofs = pressure_dofs,
    )
    fast_velocity = Interpolable(outer.uh; searchmethod = search)
    fast_gradient = Interpolable(∇(outer.uh); searchmethod = search)
    fast_pressure = Interpolable(outer.ph; searchmethod = search)
    fast_pgrad = Interpolable(∇(outer.ph); searchmethod = search)
    fast_div = Interpolable(divergence(ε(outer.uh)); searchmethod = search)
    return function (point)
        try
            gradient = fast_gradient(point)
            return (;
                velocity = fast_velocity(point),
                gradient = gradient,
                pressure = fast_pressure(point),
                pgrad = fast_pgrad(point),
                div_two_eps = 2.0 * fast_div(point),
            )
        catch
        end
        return _direct_outer(mesh, point)
    end
end

function _on_wall(point)
    x, y = point[1], point[2]
    return x <= 1.0e-8 || y <= 1.0e-8 || x >= 1.0 - 1.0e-8 || y >= 1.0 - 1.0e-8
end

function _inward(point)
    x, y = point[1], point[2]
    return VectorValue(
        x <= 1.0e-8 ? 1.0 : (x >= 1.0 - 1.0e-8 ? -1.0 : 0.0),
        y <= 1.0e-8 ? 1.0 : (y >= 1.0 - 1.0e-8 ? -1.0 : 0.0),
    )
end

function slab_pair(field, point, frame)
    ξ, η = slab_offset(frame, point)
    xp = ξ + frame.a
    yp = η + frame.b
    τxx = interp2(field.xci[1], field.xci[2], field.τxx, xp, yp)
    τyy = interp2(field.xci[1], field.xci[2], field.τyy, xp, yp)
    τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, xp, yp)
    εxx = interp2(field.xci[1], field.xci[2], field.εxx, xp, yp)
    εyy = interp2(field.xci[1], field.xci[2], field.εyy, xp, yp)
    εxy = interp2(field.xvi[1], field.xvi[2], field.εxy, xp, yp)
    return second_invariant(τxx, τyy, τxy), second_invariant(εxx, εyy, εxy)
end

function slab_momentum(field, point, frame)
    ξ, η = slab_offset(frame, point)
    xp = ξ + frame.a
    yp = η + frame.b
    rx = field.xi_vx[1][2:(end - 1)]
    ry = field.xi_vx[2][2:(end - 1)]
    sx = field.xi_vy[1][2:(end - 1)]
    sy = field.xi_vy[2][2:(end - 1)]
    size(field.Rx) == (length(rx), length(ry)) ||
        error("Rx does not sit on the interior x-velocity nodes")
    size(field.Ry) == (length(sx), length(sy)) ||
        error("Ry does not sit on the interior y-velocity nodes")
    Rx = interp2(rx, ry, field.Rx, xp, yp)
    Ry = interp2(sx, sy, field.Ry, xp, yp)
    ex, ey = frame.ex, frame.ey
    return VectorValue(Rx * ex[1] + Ry * ey[1], Rx * ex[2] + Ry * ey[2])
end

function main(;
        nξ = Nξ,
        nη = Nη,
        n_out = NOUT,
        angle = 45.0,
        maxiter = 20,
        ω = 0.5,
        verbose = true,
        output = nothing,
        log = nothing,
    )
    WARM[] = nothing
    GHOSTS[] = nothing
    LAST[] = nothing
    frame = rotated_split(; nξ = nξ, nη = nη, n_out = n_out, angle = angle).frame
    rheology = slab_rheology(frame)
    ni = (nξ, nη)
    lengths = (2 * frame.a, 2 * frame.b)
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_uniform!(phases.center, true, ni)
    fill_uniform!(phases.vertex, true, ni .+ 1)
    result = couple_rotated_exchange(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        angle = angle,
        maxiter = maxiter,
        ω = ω,
        verbose = verbose,
        exchange = (outer, coordinates, geometry) ->
        exchange(outer, coordinates, geometry, frame, rheology, phases, ni, lengths),
    )
    center_fem = sample_velocity(result.monolithic, (0.5, 0.5))[2]
    center_inner = result.interior_velocity(VectorValue(0.5, 0.5))[2]
    @printf("iterations = %d\n", result.iterations)
    @printf("|ΔV|/|V| = %.3e\n", result.velocity_error)
    @printf("center Vy monolithic = %.6e  JustRelax = %.6e\n", center_fem, center_inner)
    field = LAST[]
    field === nothing && error("the inner JustRelax solve did not keep its fields")
    stem = "coupled_$(nξ)x$(nη)"
    out = output === nothing ? joinpath(@__DIR__, "..", "..", "output", "rotated_justrelax") : output
    mkpath(joinpath(out, "vtk"))
    path = joinpath(out, "vtk", stem)
    sampler = frame_sampler(result.outer)
    missed = Ref(0)
    cached = Ref{Any}(nothing)
    function state(point)
        hit = cached[]
        if hit !== nothing && hit.point[1] == point[1] && hit.point[2] == point[2]
            return hit
        end
        if in_slab(frame, point)
            tau, eps = slab_pair(field, point, frame)
            value = (;
                point = point,
                velocity = result.interior_velocity(point),
                eps = eps,
                tau = tau,
                residual = slab_momentum(field, point, frame),
            )
        else
            sample_at = _on_wall(point) ? point + 1.0e-5 * _inward(point) : point
            sampled = sampler(sample_at)
            if sampled === nothing
                missed[] += 1
                value = (;
                    point = point,
                    velocity = VectorValue(0.0, 0.0),
                    eps = 0.0,
                    tau = 0.0,
                    residual = VectorValue(0.0, 0.0),
                )
            else
                eps = strain_second_invariant(sampled.gradient)
                value = (;
                    point = point,
                    velocity = _on_wall(point) ? VectorValue(0.0, 0.0) : sampled.velocity,
                    eps = eps,
                    tau = 2.0 * eps,
                    residual = -sampled.div_two_eps + sampled.pgrad - VectorValue(0.0, -1.0),
                )
            end
        end
        cached[] = value
        return value
    end
    # These ParaView ids were exact zeros in coupled_32x16.vtu. They sit in the
    # frame; the monolithic velocity there is the smooth field around them.
    holes = (
        (12018, 0.150789, 0.711247),
        (12010, 0.165868, 0.698920),
        (12123, 0.148487, 0.698219),
        (12106, 0.193033, 0.662846),
        (12100, 0.219278, 0.628916),
        (12207, 0.226531, 0.598038),
        (12304, 0.236776, 0.578579),
        (13982, 0.051108, 0.120947),
        (13990, 0.038331, 0.110005),
    )
    mono_sampler = frame_sampler(result.monolithic)
    println("frame points that were zero in the 32×16 file:")
    for (id, x, y) in holes
        point = VectorValue(x, y)
        coupled_v = state(point).velocity
        mono_v = mono_sampler(point)
        mono_v === nothing && error("monolithic velocity could not be sampled at id $id")
        mono_v = mono_v.velocity
        @printf(
            "  32×16 id %d  (%.6f, %.6f)  |V|=%.6e  |Vmono|=%.6e  V=(%.4e, %.4e)\n",
            id, x, y, hypot(coupled_v[1], coupled_v[2]), hypot(mono_v[1], mono_v[2]),
            coupled_v[1], coupled_v[2],
        )
    end
    peak = 0.0
    for i in 1:9, j in 1:9
        residual = state(VectorValue(i / 10, j / 10)).residual
        peak = max(peak, hypot(residual[1], residual[2]))
    end
    @printf("momentum residual peak on the 9×9 sample = %.3e\n", peak)
    Ω = result.monolithic.Ω
    force = CellField(Ω) do x
        ρ = in_slab(frame, x) ? 2.0 : 1.0
        return VectorValue(0.0, -ρ)
    end
    eps_mono = Operation(strain_second_invariant)(∇(result.monolithic.uh))
    tau_mono = Operation(e -> 2.0 * e)(eps_mono)
    residual_mono = -2.0 * divergence(ε(result.monolithic.uh)) + ∇(result.monolithic.ph) - force
    mono_fields = FEM_VES.fem_vtk_fields(result.monolithic)
    writevtk(
        Ω, path;
        nsubcells = 2,
        cellfields = Dict(
            "Velocity" => CellField(Ω) do x
                return state(x).velocity
            end,
            "Velocity_monolithic" => result.monolithic.uh,
            "strain_rate" => mono_fields["strain_rate"],
            "stress" => mono_fields["stress"],
            "eps_II" => CellField(Ω) do x
                return state(x).eps
            end,
            "eps_II_monolithic" => eps_mono,
            "tau_II" => CellField(Ω) do x
                return state(x).tau
            end,
            "tau_II_monolithic" => tau_mono,
            "momentum_residual" => CellField(Ω) do x
                residual = state(x).residual
                return hypot(residual[1], residual[2])
            end,
            "momentum_residual_monolithic" => Operation(r -> hypot(r[1], r[2]))(residual_mono),
            "MomentumResidual" => CellField(Ω) do x
                return state(x).residual
            end,
            "MomentumResidual_monolithic" => residual_mono,
        ),
    )
    println("wrote ", path, ".vtu")
    missed[] == 0 || println("frame samples that fell back to zero: ", missed[])
    result.velocity_error < 0.35 ||
        error("coupled velocity misses the monolithic FEM solve by $(result.velocity_error)")
    center_inner < 0 || error("the inner rectangle is not sinking")
    return result.velocity_error
end

function oneshot(; nξ = Nξ, nη = Nη, n_out = NOUT)
    split = rotated_split(; nξ = nξ, nη = nη, n_out = n_out)
    frame = split.frame
    inside(point) = in_slab(frame, point) ? 2 : 1
    monolithic = StokesProblem(
        split.model, fem_box_materials(), inside, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)
    search = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10)
    velocity = Interpolable(monolithic.uh; searchmethod = search)
    fem_pressure = Interpolable(monolithic.ph; searchmethod = search)
    gradient = Interpolable(∇(monolithic.uh); searchmethod = search)
    rheology = slab_rheology(frame)
    ni = (nξ, nη)
    lengths = (2 * frame.a, 2 * frame.b)
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_uniform!(phases.center, true, ni)
    fill_uniform!(phases.vertex, true, ni .+ 1)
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
    xi_vx = (xvi[1], collect(range(xci[2][1] - dy, xci[2][end] + dy; length = ny + 2)))
    xi_vy = (collect(range(xci[1][1] - dx, xci[1][end] + dx; length = nx + 2)), xvi[2])
    vx = zeros(nx + 1, ny + 2)
    vy = zeros(nx + 2, ny + 1)
    mask_x, mask_y = fill_dirichlet!(vx, vy, xi_vx, xi_vy, frame, velocity, nothing)
    GHOSTS[] = tangential_ghosts(frame, velocity, xi_vx, xi_vy)
    flow = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
        dirichlet = (;
            Vx = JustRelax.DirichletBoundaryCondition(vx, JustRelax.Mask(mask_x)),
            Vy = JustRelax.DirichletBoundaryCondition(vy, JustRelax.Mask(mask_y)),
        ),
    )
    field = solve_slab(rheology, phases, flow, ni, lengths; verbose_PH = false)
    pin = frame.center - frame.b * frame.ey
    shift = pressure_shift(field, fem_pressure, frame, pin)
    center = VectorValue(0.5, 0.5)
    ξ, η = slab_offset(frame, center)
    τxx = interp2(field.xci[1], field.xci[2], field.τxx, ξ + frame.a, η + frame.b)
    τyy = interp2(field.xci[1], field.xci[2], field.τyy, ξ + frame.a, η + frame.b)
    τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, ξ + frame.a, η + frame.b)
    txx, tyy, txy = rotate_stress(τxx, τyy, τxy, frame.ex, frame.ey)
    g = gradient(center)
    strain = 0.5 * (g + transpose(g))
    @printf("shift = %.6e\n", shift)
    @printf("center JR  τ = (%.6e, %.6e, %.6e)\n", txx, tyy, txy)
    @printf("center FEM 2ε = %s\n", 2 * strain)
    @printf(
        "center P  JR = %.6e  FEM = %.6e\n",
        interp2(field.xci[1], field.xci[2], field.P, ξ + frame.a, η + frame.b),
        fem_pressure(center),
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, 4))),
    )
    errors = Float64[]
    scale = 0.0
    for cell in coordinates, point in cell
        tx, ty = outer_traction(field, frame, point, shift)
        normal = slab_normal(frame, point)
        inside = point - 1.0e-5 * normal
        gs = gradient(inside)
        εs = 0.5 * (gs + transpose(gs))
        σn = (2 * εs - fem_pressure(inside) * one(εs)) ⋅ normal
        push!(errors, hypot(tx + σn[1], ty + σn[2]))
        scale = max(scale, hypot(σn[1], σn[2]))
    end
    sorted = sort(errors)
    @printf(
        "nξ=%d nη=%d n_out=%d  traction rel median=%.3e  max=%.3e  |σn|max=%.3e\n",
        nξ, nη, n_out,
        sorted[(end + 1) ÷ 2] / max(scale, eps()),
        sorted[end] / max(scale, eps()),
        scale,
    )
    return nothing
end

const couple_justrelax_rotated_2d = main

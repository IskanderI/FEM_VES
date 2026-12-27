# Plastic shear band: FEM_VES on the outer brick frame, JustRelax DYREL inside
# [0.25, 0.75]³. The rheology is the FEM shear band (`C = 1.6 / cos(30°)`,
# `dt = 0.25`, `η_vp = 0.01`). Pressure is not shifted. JustRelax history is
# restored before every inner solve of a time step and kept only after the
# interface traction has settled.
#
# Sampled JustRelax stress is enough for a coarse smoke, but the closed
# plastic loop needs the same hybrid load as 2D: a FEM inner solve whose
# step-start history is copied from JustRelax, then the consistent residual
# of that solve. JustRelax still supplies the inner velocity, stress, and
# plastic history.
#
# Loaded by `FEM_VESJustRelaxExt.Shear3D`.
#
# n must be a multiple of 4 and at least 8, so the brick has four JustRelax
# cells on a side.

import FEM_VES: brick_normal, on_brick_boundary, update_stress!, refresh_plastic!, stokes_forms
import Gridap.FESpaces: get_free_dof_coordinates

include("igg.jl")

const BOX = (0.25, 0.75, 0.25, 0.75, 0.25, 0.75)
const DT = 0.25
const BOUNDARY = Ref{Any}(nothing)

mutable struct InnerState
    ni
    nglobal
    grid
    axes
    rheology
    phases
    stokes
    ρg
    args
    dyrel
    igg
    warm
    field
end

function apply_box!(Vx, Vy, Vz)
    boundary = BOUNDARY[]
    boundary === nothing && return nothing
    bcx, bcy, bcz, igg = boundary
    for i in 2:(size(Vx, 1) - 1)
        if owns_wall(igg, :bottom)
            for k in axes(Vx, 3)
                Vx[i, 1, k] = 2 * bcx[i, 1, k] - Vx[i, 2, k]
            end
        end
        if owns_wall(igg, :top)
            for k in axes(Vx, 3)
                Vx[i, end, k] = 2 * bcx[i, end, k] - Vx[i, end - 1, k]
            end
        end
        if owns_wall(igg, :front)
            for j in axes(Vx, 2)
                Vx[i, j, 1] = 2 * bcx[i, j, 1] - Vx[i, j, 2]
            end
        end
        if owns_wall(igg, :back)
            for j in axes(Vx, 2)
                Vx[i, j, end] = 2 * bcx[i, j, end] - Vx[i, j, end - 1]
            end
        end
    end
    for j in 2:(size(Vy, 2) - 1)
        if owns_wall(igg, :left)
            for k in axes(Vy, 3)
                Vy[1, j, k] = 2 * bcy[1, j, k] - Vy[2, j, k]
            end
        end
        if owns_wall(igg, :right)
            for k in axes(Vy, 3)
                Vy[end, j, k] = 2 * bcy[end, j, k] - Vy[end - 1, j, k]
            end
        end
        if owns_wall(igg, :front)
            for i in axes(Vy, 1)
                Vy[i, j, 1] = 2 * bcy[i, j, 1] - Vy[i, j, 2]
            end
        end
        if owns_wall(igg, :back)
            for i in axes(Vy, 1)
                Vy[i, j, end] = 2 * bcy[i, j, end] - Vy[i, j, end - 1]
            end
        end
    end
    for k in 2:(size(Vz, 3) - 1)
        if owns_wall(igg, :left)
            for j in axes(Vz, 2)
                Vz[1, j, k] = 2 * bcz[1, j, k] - Vz[2, j, k]
            end
        end
        if owns_wall(igg, :right)
            for j in axes(Vz, 2)
                Vz[end, j, k] = 2 * bcz[end, j, k] - Vz[end - 1, j, k]
            end
        end
        if owns_wall(igg, :bottom)
            for i in axes(Vz, 1)
                Vz[i, 1, k] = 2 * bcz[i, 1, k] - Vz[i, 2, k]
            end
        end
        if owns_wall(igg, :top)
            for i in axes(Vz, 1)
                Vz[i, end, k] = 2 * bcz[i, end, k] - Vz[i, end - 1, k]
            end
        end
    end
    owns_wall(igg, :left) && (Vx[1, :, :] .= bcx[1, :, :])
    owns_wall(igg, :right) && (Vx[end, :, :] .= bcx[end, :, :])
    owns_wall(igg, :bottom) && (Vy[:, 1, :] .= bcy[:, 1, :])
    owns_wall(igg, :top) && (Vy[:, end, :] .= bcy[:, end, :])
    owns_wall(igg, :front) && (Vz[:, :, 1] .= bcz[:, :, 1])
    owns_wall(igg, :back) && (Vz[:, :, end] .= bcz[:, :, end])
    return nothing
end

function shear_rheology()
    ϕ = 30.0
    visc = LinearViscous(; η = 1.0)
    pl = DruckerPrager_regularised(; C = 1.6 / cosd(ϕ), ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0)
    el_bg = ConstantElasticity(; G = 1.0, Kb = 5)
    el_inc = ConstantElasticity(; G = 0.5, Kb = 5)
    phase = function (id, elasticity)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, elasticity, pl)),
            Elasticity = elasticity,
        )
    end
    return (phase(1, el_bg), phase(2, el_inc))
end

function fem_materials()
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    material = function (G)
        return SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((
                LinearViscous(; η = 1.0),
                ConstantElasticity(; G = G, Kb = 5.0),
                DruckerPrager_regularised(; C = C, ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0.0),
            )),
        )
    end
    return (material(1.0), material(0.5))
end

function in_sphere(x, y, z)
    return (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2 <= 0.1^2
end

"True when the sphere reaches the axis-aligned cell around a node."
function sphere_overlaps_cell(x, y, z, dx, dy, dz)
    cx = clamp(0.5, x - dx / 2, x + dx / 2)
    cy = clamp(0.5, y - dy / 2, y + dy / 2)
    cz = clamp(0.5, z - dz / 2, z + dz / 2)
    return in_sphere(cx, cy, cz)
end

@parallel_indices (i, j, k) function _fill_phase!(phases, xc, yc, zc, dx, dy, dz)
    inside = in_sphere(xc[i], yc[j], zc[k]) ||
        sphere_overlaps_cell(xc[i], yc[j], zc[k], dx, dy, dz)
    @index phases[1, i, j, k] = ifelse(inside, 0.0, 1.0)
    @index phases[2, i, j, k] = ifelse(inside, 1.0, 0.0)
    return nothing
end

function fill_phases!(phases, grid, ni)
    nx, ny, nz = ni
    dx = (BOX[2] - BOX[1]) / nx
    dy = (BOX[4] - BOX[3]) / ny
    dz = (BOX[6] - BOX[5]) / nz
    @parallel (@idx ni) _fill_phase!(
        phases.center, grid.xci[1], grid.xci[2], grid.xci[3], dx, dy, dz,
    )
    @parallel (@idx ni .+ 1) _fill_phase!(
        phases.vertex, grid.xvi[1], grid.xvi[2], grid.xvi[3], dx, dy, dz,
    )
    @parallel (@idx (nx + 1, ny + 1, nz)) _fill_phase!(
        phases.xy, grid.xvi[1], grid.xvi[2], grid.xci[3], dx, dy, dz,
    )
    @parallel (@idx (nx, ny + 1, nz + 1)) _fill_phase!(
        phases.yz, grid.xci[1], grid.xvi[2], grid.xvi[3], dx, dy, dz,
    )
    @parallel (@idx (nx + 1, ny, nz + 1)) _fill_phase!(
        phases.xz, grid.xvi[1], grid.xci[2], grid.xvi[3], dx, dy, dz,
    )
    return nothing
end

function in_box(point, box = BOX)
    return box[1] < point[1] < box[2] &&
        box[3] < point[2] < box[4] &&
        box[5] < point[3] < box[6]
end

function in_closed_box(point, box = BOX)
    x, y, z = point[1], point[2], point[3]
    return box[1] <= x <= box[2] && box[3] <= y <= box[4] && box[5] <= z <= box[6]
end

function fill_phases_from_markers!(phases, markers, grid)
    project_phase_ratios!(markers)
    xci = collect.(grid.xci)
    nx, ny, nz = length(xci[1]), length(xci[2]), length(xci[3])
    phase1 = zeros(nx, ny, nz)
    phase2 = zeros(nx, ny, nz)
    for k in 1:nz, j in 1:ny, i in 1:nx
        ratios = phase_ratios_at(markers, (xci[1][i], xci[2][j], xci[3][k]))
        phase1[i, j, k] = ratios[1]
        phase2[i, j, k] = ratios[2]
    end
    update_phase_ratios_3D!(phases, (phase1, phase2), grid.xci, grid.xvi)
    return nothing
end

function _fill_centered!(dst, xs, ys, zs, sampler)
    values = Array(dst)
    nx, ny, nz = size(values)
    for k in 1:nz, j in 1:ny, i in 1:nx
        i <= length(xs) && j <= length(ys) && k <= length(zs) || continue
        values[i, j, k] = sampler(xs[i], ys[j], zs[k])
    end
    copyto!(dst, values)
    return nothing
end

function project_markers_to_inner!(inner, markers)
    fill_phases_from_markers!(inner.phases, markers, inner.grid)
    compute_viscosity!(inner.stokes, inner.phases, inner.args, inner.rheology, (-Inf, Inf))
    markers.history || return nothing
    nodes = marker_history_nodes(markers)
    xci = collect.(inner.grid.xci)
    xvi = collect.(inner.grid.xvi)
    stokes = inner.stokes
    stress(c) = (x, y, z) -> marker_stress_at(nodes, markers, (x, y, z))[c]
    _fill_centered!(stokes.τ.xx, xci[1], xci[2], xci[3], stress(1))
    _fill_centered!(stokes.τ.yy, xci[1], xci[2], xci[3], stress(2))
    _fill_centered!(stokes.τ.zz, xci[1], xci[2], xci[3], stress(3))
    _fill_centered!(stokes.τ.yz, xci[1], xvi[2], xvi[3], stress(4))
    _fill_centered!(stokes.τ.xz, xvi[1], xci[2], xvi[3], stress(5))
    _fill_centered!(stokes.τ.xy, xvi[1], xvi[2], xci[3], stress(6))
    _fill_centered!(stokes.τ_o.xx, xci[1], xci[2], xci[3], stress(1))
    _fill_centered!(stokes.τ_o.yy, xci[1], xci[2], xci[3], stress(2))
    _fill_centered!(stokes.τ_o.zz, xci[1], xci[2], xci[3], stress(3))
    _fill_centered!(stokes.τ_o.yz, xci[1], xvi[2], xvi[3], stress(4))
    _fill_centered!(stokes.τ_o.xz, xvi[1], xci[2], xvi[3], stress(5))
    _fill_centered!(stokes.τ_o.xy, xvi[1], xvi[2], xci[3], stress(6))
    hasproperty(stokes.τ, :xx_v) && _fill_centered!(stokes.τ.xx_v, xvi[1], xvi[2], xvi[3], stress(1))
    hasproperty(stokes.τ, :yy_v) && _fill_centered!(stokes.τ.yy_v, xvi[1], xvi[2], xvi[3], stress(2))
    hasproperty(stokes.τ, :zz_v) && _fill_centered!(stokes.τ.zz_v, xvi[1], xvi[2], xvi[3], stress(3))
    hasproperty(stokes.τ_o, :xx_v) && _fill_centered!(stokes.τ_o.xx_v, xvi[1], xvi[2], xvi[3], stress(1))
    hasproperty(stokes.τ_o, :yy_v) && _fill_centered!(stokes.τ_o.yy_v, xvi[1], xvi[2], xvi[3], stress(2))
    hasproperty(stokes.τ_o, :zz_v) && _fill_centered!(stokes.τ_o.zz_v, xvi[1], xvi[2], xvi[3], stress(3))
    hasproperty(stokes.τ, :xy_c) && _fill_centered!(stokes.τ.xy_c, xci[1], xci[2], xci[3], stress(6))
    hasproperty(stokes.τ, :xz_c) && _fill_centered!(stokes.τ.xz_c, xci[1], xci[2], xci[3], stress(5))
    hasproperty(stokes.τ, :yz_c) && _fill_centered!(stokes.τ.yz_c, xci[1], xci[2], xci[3], stress(4))
    hasproperty(stokes.τ_o, :xy_c) && _fill_centered!(stokes.τ_o.xy_c, xci[1], xci[2], xci[3], stress(6))
    hasproperty(stokes.τ_o, :xz_c) && _fill_centered!(stokes.τ_o.xz_c, xci[1], xci[2], xci[3], stress(5))
    hasproperty(stokes.τ_o, :yz_c) && _fill_centered!(stokes.τ_o.yz_c, xci[1], xci[2], xci[3], stress(4))
    _fill_centered!(stokes.EII_pl, xci[1], xci[2], xci[3], (x, y, z) -> marker_plastic_at(nodes, markers, (x, y, z)))
    return nothing
end

function _jr_velocity(field, x, y, z)
    vx = interp3(field.xi_vx[1], field.xi_vx[2], field.xi_vx[3], field.Vx, x, y, z)
    vy = interp3(field.xi_vy[1], field.xi_vy[2], field.xi_vy[3], field.Vy, x, y, z)
    vz = interp3(field.xi_vz[1], field.xi_vz[2], field.xi_vz[3], field.Vz, x, y, z)
    return (vx, vy, vz)
end

function _jr_gradient(field, x, y, z)
    h = 1.0e-4
    vp = _jr_velocity(field, x + h, y, z)
    vm = _jr_velocity(field, x - h, y, z)
    wp = _jr_velocity(field, x, y + h, z)
    wm = _jr_velocity(field, x, y - h, z)
    up = _jr_velocity(field, x, y, z + h)
    um = _jr_velocity(field, x, y, z - h)
    return (
        (vp[1] - vm[1]) / (2h), (wp[1] - wm[1]) / (2h), (up[1] - um[1]) / (2h),
        (vp[2] - vm[2]) / (2h), (wp[2] - wm[2]) / (2h), (up[2] - um[2]) / (2h),
        (vp[3] - vm[3]) / (2h), (wp[3] - wm[3]) / (2h), (up[3] - um[3]) / (2h),
    )
end

function _jr_vorticity(G)
    return (G[8] - G[6], G[3] - G[7], G[4] - G[2])
end

function update_jr_marker_history!(outer, field, markers)
    markers.history || return nothing
    outer.uh === nothing && return nothing
    strain_outer = FEM_VES._fe_field(ε(outer.uh))
    pressure_outer = outer.ph === nothing ? (_ -> 0.0) : FEM_VES._fe_field(outer.ph)
    gradient_outer = markers.rotate ? FEM_VES._fe_field(∇(outer.uh)) : nothing
    dt = outer.dt
    foreach_marker(markers) do ip, I, x
        phase = outer.phases[marker_phase(markers, ip, I)]
        if in_closed_box(x)
            εxx = interp3(field.xci[1], field.xci[2], field.xci[3], field.εxx, x[1], x[2], x[3])
            εyy = interp3(field.xci[1], field.xci[2], field.xci[3], field.εyy, x[1], x[2], x[3])
            εzz = interp3(field.xci[1], field.xci[2], field.xci[3], field.εzz, x[1], x[2], x[3])
            εxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.εxy, x[1], x[2], x[3])
            εxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.εxz, x[1], x[2], x[3])
            εyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.εyz, x[1], x[2], x[3])
            εq = SymTensorValue(εxx, εxy, εxz, εyy, εyz, εzz)
            pressure = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x[1], x[2], x[3])
            ω = markers.rotate ? _jr_vorticity(_jr_gradient(field, x[1], x[2], x[3])) : (0.0, 0.0, 0.0)
        else
            εq = strain_outer(x)
            pressure = Float64(pressure_outer(x))
            ω = gradient_outer === nothing ? (0.0, 0.0, 0.0) : FEM_VES._vorticity(gradient_outer(x), Val(3))
        end
        τ_old = FEM_VES._voigt_tensor(FEM_VES._marker_stress(markers, ip, I))
        trial = FEM_VES.maxwell_stress(εq, τ_old, phase.η, phase.G, dt)
        if outer.plastic
            correction = drucker_prager_return(trial, Float64(pressure), phase, dt)
            trial = correction.α * trial
            FEM_VES._pset!(
                markers.εpl, Float64(FEM_VES._pget(markers.εpl, ip, I)) + correction.λ * dt, ip, I,
            )
        end
        τ_new = FEM_VES._tensor_voigt(trial)
        markers.rotate && (τ_new = FEM_VES._rotate_marker_stress(τ_new, ω, dt))
        FEM_VES._set_marker_stress!(markers, ip, I, τ_new)
    end
    return nothing
end

function commit_jr_markers!(outer, fem, inner, markers)
    field = inner.field
    field === nothing && return nothing
    update_jr_marker_history!(outer, field, markers)
    outer_velocity = FEM_VES._fe_velocity(outer.uh)
    velocity(x) = if in_closed_box(x)
        _jr_velocity(field, x[1], x[2], x[3])
    else
        value = outer_velocity(x)
        (Float64(value[1]), Float64(value[2]), Float64(value[3]))
    end
    advect_markers!(markers, velocity, outer.dt)
    project_phase_ratios!(markers)
    FEM_VES._refresh_marker_problem!(outer)
    fem.markers === markers && FEM_VES._refresh_marker_problem!(fem)
    project_markers_to_inner!(inner, markers)
    return nothing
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

function snapshot_array(field)
    return Array(field)
end

function snapshot_history(inner)
    stokes = inner.stokes
    τo = stokes.τ_o
    return (
        xx = snapshot_array(τo.xx),
        yy = snapshot_array(τo.yy),
        zz = snapshot_array(τo.zz),
        xx_v = snapshot_array(τo.xx_v),
        yy_v = snapshot_array(τo.yy_v),
        zz_v = snapshot_array(τo.zz_v),
        xy = snapshot_array(τo.xy),
        xz = snapshot_array(τo.xz),
        yz = snapshot_array(τo.yz),
        xy_c = snapshot_array(τo.xy_c),
        xz_c = snapshot_array(τo.xz_c),
        yz_c = snapshot_array(τo.yz_c),
        EII_pl = snapshot_array(stokes.EII_pl),
        EVol_pl = snapshot_array(stokes.EVol_pl),
        P = snapshot_array(stokes.P),
    )
end

function restore_history!(inner, history)
    stokes = inner.stokes
    τo = stokes.τ_o
    copyto!(τo.xx, history.xx)
    copyto!(τo.yy, history.yy)
    copyto!(τo.zz, history.zz)
    copyto!(τo.xx_v, history.xx_v)
    copyto!(τo.yy_v, history.yy_v)
    copyto!(τo.zz_v, history.zz_v)
    copyto!(τo.xy, history.xy)
    copyto!(τo.xz, history.xz)
    copyto!(τo.yz, history.yz)
    copyto!(τo.xy_c, history.xy_c)
    copyto!(τo.xz_c, history.xz_c)
    copyto!(τo.yz_c, history.yz_c)
    copyto!(stokes.EII_pl, history.EII_pl)
    copyto!(stokes.EVol_pl, history.EVol_pl)
    copyto!(stokes.P, history.P)
    return nothing
end

function sampler(field)
    return Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = 16, tol = 1.0e-10))
end

function outer_velocity(velocity, point)
    try
        return velocity(point)
    catch
        normal = brick_normal(point, BOX)
        return velocity(point + 1.0e-5 * normal)
    end
end

function fill_boundary!(bc, axes, velocity, component)
    xs, ys, zs = axes
    for k in eachindex(zs), j in eachindex(ys), i in eachindex(xs)
        on_face = !in_box(VectorValue(xs[i], ys[j], zs[k]))
        on_face || continue
        value = outer_velocity(velocity, VectorValue(xs[i], ys[j], zs[k]))
        bc[i, j, k] = value[component]
    end
    return bc
end

function fill_dirichlet!(inner, velocity)
    grid = inner.grid
    previous = inner.warm
    xi_vx = collect.(grid.xi_vel[1])
    xi_vy = collect.(grid.xi_vel[2])
    xi_vz = collect.(grid.xi_vel[3])
    bcx = zeros(length.(xi_vx))
    bcy = zeros(length.(xi_vy))
    bcz = zeros(length.(xi_vz))
    fill_boundary!(bcx, xi_vx, velocity, 1)
    fill_boundary!(bcy, xi_vy, velocity, 2)
    fill_boundary!(bcz, xi_vz, velocity, 3)
    if previous !== nothing
        # Keep the last interior velocity as a warm start; faces stay Dirichlet.
        for k in 2:(size(bcx, 3) - 1), j in 2:(size(bcx, 2) - 1), i in 2:(size(bcx, 1) - 1)
            bcx[i, j, k] = previous.Vx[i, j, k]
        end
        for k in 2:(size(bcy, 3) - 1), j in 2:(size(bcy, 2) - 1), i in 2:(size(bcy, 1) - 1)
            bcy[i, j, k] = previous.Vy[i, j, k]
        end
        for k in 2:(size(bcz, 3) - 1), j in 2:(size(bcz, 2) - 1), i in 2:(size(bcz, 1) - 1)
            bcz[i, j, k] = previous.Vz[i, j, k]
        end
    end
    BOUNDARY[] = (bcx, bcy, bcz, inner.igg)
    return bcx, bcy, bcz
end

function solve_inner!(inner, velocity)
    parentmodule(@__MODULE__).APPLY_3D[] = apply_box!
    vx, vy, vz = fill_dirichlet!(inner, velocity)
    faces = (
        left = false, right = false, front = false, back = false, top = false, bot = false,
    )
    flow = VelocityBoundaryConditions(;
        free_slip = faces, no_slip = faces, periodic = faces,
    )
    copyto!(inner.stokes.V.Vx, vx)
    copyto!(inner.stokes.V.Vy, vy)
    copyto!(inner.stokes.V.Vz, vz)
    flow_bcs!(inner.stokes, flow)
    update_halo!(@velocity(inner.stokes)...)
    out = solve_DYREL!(
        inner.stokes, inner.ρg, inner.dyrel, flow, inner.phases, inner.rheology,
        inner.args, inner.grid, DT, inner.igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 50.0e3,
            total_iterMax = 50.0e3,
            nout = 50,
            rel_drop = 0.5,
            λ_relaxation_PH = 1,
            λ_relaxation_DR = 1,
            viscosity_relaxation = 1,
            linear_viscosity = true,
            viscosity_cutoff = (-Inf, Inf),
        ),
    )
    out.converged || @warn "inner DYREL did not meet its tolerance" out.iter out.err
    inner.warm = (
        Vx = Array(inner.stokes.V.Vx),
        Vy = Array(inner.stokes.V.Vy),
        Vz = Array(inner.stokes.V.Vz),
        P = Array(inner.stokes.P),
    )
    inner.field = inner_fields(inner)
    return out
end

function inner_fields(inner)
    stokes = inner.stokes
    grid = inner.grid
    axes = inner.axes
    local_xci = collect.(grid.xci)
    local_xvi = collect.(grid.xvi)
    local_vx = collect.(grid.xi_vel[1])
    local_vy = collect.(grid.xi_vel[2])
    local_vz = collect.(grid.xi_vel[3])
    local_xy = (local_xvi[1], local_xvi[2], local_xci[3])
    local_xz = (local_xvi[1], local_xci[2], local_xvi[3])
    local_yz = (local_xci[1], local_xvi[2], local_xvi[3])
    return (
        Vx = stitch_array(stokes.V.Vx, local_vx, axes.xi_vx),
        Vy = stitch_array(stokes.V.Vy, local_vy, axes.xi_vy),
        Vz = stitch_array(stokes.V.Vz, local_vz, axes.xi_vz),
        P = stitch_array(stokes.P, local_xci, axes.xci),
        τxx = stitch_array(stokes.τ.xx, local_xci, axes.xci),
        τyy = stitch_array(stokes.τ.yy, local_xci, axes.xci),
        τzz = stitch_array(stokes.τ.zz, local_xci, axes.xci),
        τxy = stitch_array(stokes.τ.xy, local_xy, axes.xi_xy),
        τxz = stitch_array(stokes.τ.xz, local_xz, axes.xi_xz),
        τyz = stitch_array(stokes.τ.yz, local_yz, axes.xi_yz),
        εxx = stitch_array(stokes.ε.xx, local_xci, axes.xci),
        εyy = stitch_array(stokes.ε.yy, local_xci, axes.xci),
        εzz = stitch_array(stokes.ε.zz, local_xci, axes.xci),
        εxy = stitch_array(stokes.ε.xy, local_xy, axes.xi_xy),
        εxz = stitch_array(stokes.ε.xz, local_xz, axes.xi_xz),
        εyz = stitch_array(stokes.ε.yz, local_yz, axes.xi_yz),
        xci = axes.xci,
        xvi = axes.xvi,
        xi_vx = axes.xi_vx,
        xi_vy = axes.xi_vy,
        xi_vz = axes.xi_vz,
    )
end

function local_point(point)
    return point[1] - BOX[1], point[2] - BOX[3], point[3] - BOX[5]
end

function inner_traction(field, point)
    normal = brick_normal(point, BOX)
    # Geometry origin already places the JustRelax axes in the unit cube.
    inside = point - 1.0e-5 * normal
    x, y, z = inside[1], inside[2], inside[3]
    τxx = interp3(field.xci[1], field.xci[2], field.xci[3], field.τxx, x, y, z)
    τyy = interp3(field.xci[1], field.xci[2], field.xci[3], field.τyy, x, y, z)
    τzz = interp3(field.xci[1], field.xci[2], field.xci[3], field.τzz, x, y, z)
    τxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.τxy, x, y, z)
    τyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.τyz, x, y, z)
    τxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.τxz, x, y, z)
    pressure = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x, y, z)
    tx = (τxx - pressure) * normal[1] + τxy * normal[2] + τxz * normal[3]
    ty = τxy * normal[1] + (τyy - pressure) * normal[2] + τyz * normal[3]
    tz = τxz * normal[1] + τyz * normal[2] + (τzz - pressure) * normal[3]
    return -tx, -ty, -tz
end

function proposed_traction(field, coordinates)
    proposed = Float64[]
    for cell in coordinates, point in cell
        tx, ty, tz = inner_traction(field, point)
        push!(proposed, tx, ty, tz)
    end
    return proposed
end

function traction_key(point)
    return (
        round(Float64(point[1]), digits = 10),
        round(Float64(point[2]), digits = 10),
        round(Float64(point[3]), digits = 10),
    )
end

function consistent_interface_traction(inner, coordinates)
    refresh_plastic!(inner)
    reffe = ReferenceFE(lagrangian, VectorValue{3, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    zero_pressure = 0 * inner.ph
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, zero_pressure)) - l((v, zero_pressure))
    end
    volume_coords = get_free_dof_coordinates(volume)
    force = Dict{Tuple{NTuple{3, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        component = (i - 1) % 3 + 1
        force[(traction_key(volume_coords[i]), component)] = -residual[i]
    end
    Γ = Boundary(inner.model, tags = "interface")
    dΓ = Measure(Γ, inner.degree)
    interface = TrialFESpace(FESpace(Γ, reffe; conformity = :H1))
    mass = assemble_matrix(interface, interface) do trial, test
        return ∫(trial ⋅ test) * dΓ
    end
    interface_coords = get_free_dof_coordinates(interface)
    rhs = zeros(length(interface_coords))
    for i in eachindex(interface_coords)
        component = (i - 1) % 3 + 1
        rhs[i] = force[(traction_key(interface_coords[i]), component)]
    end
    traction = FEFunction(interface, mass \ rhs)
    # A 3D boundary FEFunction cannot be evaluated at ambient points. Sample
    # the same quadrature as the outer Neumann load and match by coordinate.
    field = CellField(traction, Γ)
    inner_coords = get_physical_coordinate(Γ)(get_cell_points(dΓ))
    inner_values = field(get_cell_points(dΓ))
    lookup = Dict{NTuple{3, Float64}, VectorValue{3, Float64}}()
    for cell in eachindex(inner_coords), q in eachindex(inner_coords[cell])
        lookup[traction_key(inner_coords[cell][q])] = inner_values[cell][q]
    end
    proposed = Float64[]
    for cell in coordinates, point in cell
        value = lookup[traction_key(point)]
        push!(proposed, value[1], value[2], value[3])
    end
    return proposed
end

function gather_history(inner, history)
    jr_nprocs() <= 1 && return history
    grid = inner.grid
    axes = inner.axes
    local_xci = collect.(grid.xci)
    local_xvi = collect.(grid.xvi)
    local_xy = (local_xvi[1], local_xvi[2], local_xci[3])
    local_xz = (local_xvi[1], local_xci[2], local_xvi[3])
    local_yz = (local_xci[1], local_xvi[2], local_xvi[3])
    xvi3 = (local_xvi[1], local_xvi[2], local_xvi[3])
    gxyz = (axes.xvi[1], axes.xvi[2], axes.xvi[3])
    return (
        xx = stitch_array(history.xx, local_xci, axes.xci),
        yy = stitch_array(history.yy, local_xci, axes.xci),
        zz = stitch_array(history.zz, local_xci, axes.xci),
        xx_v = stitch_array(history.xx_v, xvi3, gxyz),
        yy_v = stitch_array(history.yy_v, xvi3, gxyz),
        zz_v = stitch_array(history.zz_v, xvi3, gxyz),
        xy = stitch_array(history.xy, local_xy, axes.xi_xy),
        xz = stitch_array(history.xz, local_xz, axes.xi_xz),
        yz = stitch_array(history.yz, local_yz, axes.xi_yz),
        xy_c = stitch_array(history.xy_c, local_xci, axes.xci),
        xz_c = stitch_array(history.xz_c, local_xci, axes.xci),
        yz_c = stitch_array(history.yz_c, local_xci, axes.xci),
        EII_pl = stitch_array(history.EII_pl, local_xci, axes.xci),
        EVol_pl = stitch_array(history.EVol_pl, local_xci, axes.xci),
        P = stitch_array(history.P, local_xci, axes.xci),
    )
end

function copy_jr_history!(fem, history, inner)
    axes = inner.axes
    xci = axes.xci
    xvi = axes.xvi
    for cell in eachindex(fem.τ)
        xs = fem.coords[cell]
        for q in eachindex(xs)
            x, y, z = xs[q][1], xs[q][2], xs[q][3]
            τxx = interp3(xci[1], xci[2], xci[3], history.xx, x, y, z)
            τyy = interp3(xci[1], xci[2], xci[3], history.yy, x, y, z)
            τzz = interp3(xci[1], xci[2], xci[3], history.zz, x, y, z)
            τxy = interp3(xvi[1], xvi[2], xci[3], history.xy, x, y, z)
            τxz = interp3(xvi[1], xci[2], xvi[3], history.xz, x, y, z)
            τyz = interp3(xci[1], xvi[2], xvi[3], history.yz, x, y, z)
            fem.τ[cell][q] = SymTensorValue(τxx, τxy, τxz, τyy, τyz, τzz)
        end
    end
    return fem
end

function inner_dirichlet(velocity, point)
    try
        return velocity(point)
    catch
        # The outer mesh is the frame. Interior points of the inner brick are
        # unused by the Dirichlet space, which only reads the interface.
        return VectorValue(0.0, 0.0, 0.0)
    end
end

function hybrid_traction(fem, history, inner, velocity, coordinates)
    copy_jr_history!(fem, gather_history(inner, history), inner)
    rebind_dirichlet!(fem, point -> inner_dirichlet(velocity, point))
    solve_stokes!(fem; commit = false, picard_stol = 5.0e-5, picard_maxit = 400)
    return consistent_interface_traction(fem, coordinates)
end

function make_fem_inner(split; markers = nothing)
    materials = fem_materials()
    phase_at(x) = in_sphere(x[1], x[2], x[3]) ? 2 : 1
    fem = StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0, 0.0);
        dt = DT, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
    )
    markers === nothing || FEM_VES._attach_markers!(fem, markers)
    return fem
end

function flatten_traction(samples)
    values = Float64[]
    for cell in samples, value in cell
        push!(values, value[1], value[2], value[3])
    end
    return values
end

function scatter_traction!(samples, values)
    index = 1
    for cell in samples, q in eachindex(cell)
        cell[q] = VectorValue(values[index], values[index + 1], values[index + 2])
        index += 3
    end
    return samples
end

function anderson(gs, rs, g, residual; depth, β)
    push!(gs, copy(g))
    push!(rs, copy(residual))
    while length(gs) > depth + 1
        popfirst!(gs)
        popfirst!(rs)
    end
    step = g .+ β .* residual
    cols = length(rs) - 1
    cols == 0 && return step
    ΔR = zeros(length(residual), cols)
    ΔG = zeros(length(g), cols)
    for column in 1:cols
        ΔR[:, column] = rs[column + 1] .- rs[column]
        ΔG[:, column] = gs[column + 1] .- gs[column]
    end
    gram = ΔR' * ΔR
    rhs = ΔR' * residual
    ridge = 1.0e-10 * (maximum(abs, gram) + 1)
    for i in 1:cols
        gram[i, i] += ridge
    end
    coefficients = gram \ rhs
    return step .- (ΔG .+ β .* ΔR) * coefficients
end

function interior_velocity(field, point)
    x, y, z = point[1], point[2], point[3]
    vx = interp3(field.xi_vx[1], field.xi_vx[2], field.xi_vx[3], field.Vx, x, y, z)
    vy = interp3(field.xi_vy[1], field.xi_vy[2], field.xi_vy[3], field.Vy, x, y, z)
    vz = interp3(field.xi_vz[1], field.xi_vz[2], field.xi_vz[3], field.Vz, x, y, z)
    return VectorValue(vx, vy, vz)
end

function velocity_error(monolithic, outer, field)
    reference = sampler(monolithic.uh)
    outer_velocity_field = sampler(outer.uh)
    scale = 0.0
    mismatch = 0.0
    for i in 1:4, j in 1:4, k in 1:4
        point = VectorValue(i / 5, j / 5, k / 5)
        reference_value = reference(point)
        coupled = in_box(point) ? interior_velocity(field, point) : outer_velocity_field(point)
        scale = max(scale, sqrt(reference_value ⋅ reference_value))
        difference = coupled - reference_value
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

function make_inner(n; ninner = n ÷ 2, markers = nothing)
    nglobal = (Int(ninner), Int(ninner), Int(ninner))
    lengths = (BOX[2] - BOX[1], BOX[4] - BOX[3], BOX[6] - BOX[5])
    origin = (BOX[1], BOX[3], BOX[5])
    igg, ni = init_inner_igg(nglobal)
    grid = Geometry(ni, lengths; origin = origin)
    axes = global_axes_3d(ninner, BOX)
    rheology = shear_rheology()
    phases = PhaseRatios(backend_JP, 2, ni)
    if markers === nothing
        fill_phases!(phases, grid, ni)
    else
        fill_phases_from_markers!(phases, markers, grid)
    end
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = DT)
    compute_viscosity!(stokes, phases, args, rheology, (-Inf, Inf))
    dyrel = DYREL(backend, stokes, rheology, phases, grid.di, DT; ϵ = 1.0e-4)
    return InnerState(ni, nglobal, grid, axes, rheology, phases, stokes, ρg, args, dyrel, igg, nothing, nothing)
end

function close_inner!(inner)
    finalize_global_grid(; finalize_MPI = false)
    return nothing
end

function couple_step!(
        monolithic, outer, inner, fem, coordinates, samples;
        maxiter, ω, verbose, step,
    )
    history = snapshot_history(inner)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity, residual, iterations = Inf, Inf, 0
    picard_stol = 5.0e-5
    picard_maxit = 400
    for iter in 1:maxiter
        iterations = iter
        restore_history!(inner, history)
        solve_stokes!(outer; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit)
        velocity_field = sampler(outer.uh)
        solve_inner!(inner, velocity_field)
        applied = flatten_traction(samples)
        proposed = hybrid_traction(fem, history, inner, velocity_field, coordinates)
        velocity = velocity_error(monolithic, outer, inner.field)
        residual = norm(proposed .- applied) / max(norm(applied), eps())
        verbose && jr_root() && println(
            "  step ", step, " couple ", iter,
            "  |ΔV|/|V| = ", velocity, "  traction residual = ", residual,
        )
        residual < 1.0e-4 && break
        updated = anderson(history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω))
        scatter_traction!(samples, updated)
    end
    outer.markers === nothing && update_stress!(outer, outer.uh)
    return iterations, velocity, residual
end

function fem_dev_invariant(A)
    contraction = 0.0
    mean_trace = (A[1, 1] + A[2, 2] + A[3, 3]) / 3
    for j in 1:3, i in 1:3
        value = A[i, j] - (i == j ? mean_trace : 0.0)
        contraction += value^2
    end
    return sqrt(contraction / 2)
end

function cell_means(problem)
    strains = collect(ε(problem.uh)(problem.points))
    rows = NamedTuple[]
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        cz = mean(point -> point[3], points)
        push!(
            rows,
            (
                x = cx, y = cy, z = cz,
                tauII = mean(stress_invariant, problem.τ[cell]),
                epsII = mean(fem_dev_invariant, strains[cell]),
            ),
        )
    end
    return rows
end

function write_problem(problem, path)
    rows = cell_means(problem)
    τ = [row.tauII for row in rows]
    εII = [row.epsII for row in rows]
    space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "velocity" => problem.uh,
            "pressure" => problem.ph,
            "tauII" => FEFunction(space, τ),
            "epsII" => FEFunction(space, εII),
        ),
    )
    return rows
end

function write_inner_vtk(path, field)
    nx, ny, nz = size(field.P)
    xs, ys, zs = field.xci
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, "jr_inner")
        println(io, "ASCII")
        println(io, "DATASET STRUCTURED_GRID")
        println(io, "DIMENSIONS $nx $ny $nz")
        println(io, "POINTS $(nx * ny * nz) float")
        for k in 1:nz, j in 1:ny, i in 1:nx
            @printf(io, "%.8f %.8f %.8f\n", xs[i], ys[j], zs[k])
        end
        println(io, "POINT_DATA $(nx * ny * nz)")
        println(io, "SCALARS pressure float 1")
        println(io, "LOOKUP_TABLE default")
        for k in 1:nz, j in 1:ny, i in 1:nx
            @printf(io, "%.8f\n", field.P[i, j, k])
        end
        println(io, "SCALARS tauII float 1")
        println(io, "LOOKUP_TABLE default")
        for k in 1:nz, j in 1:ny, i in 1:nx
            τxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.τxy, xs[i], ys[j], zs[k])
            τxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.τxz, xs[i], ys[j], zs[k])
            τyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.τyz, xs[i], ys[j], zs[k])
            contraction = field.τxx[i, j, k]^2 + field.τyy[i, j, k]^2 + field.τzz[i, j, k]^2 +
                2 * (τxy^2 + τxz^2 + τyz^2)
            @printf(io, "%.8f\n", sqrt(max(contraction / 2, 0.0)))
        end
    end
    return path
end

function corr_pair(reference, other; field = :epsII)
    lookup = Dict(
        (round(row.x; digits = 8), round(row.y; digits = 8), round(row.z; digits = 8)) => getfield(row, field)
        for row in reference
    )
    a = Float64[]
    b = Float64[]
    for row in other
        key = (round(row.x; digits = 8), round(row.y; digits = 8), round(row.z; digits = 8))
        haskey(lookup, key) || continue
        push!(a, lookup[key])
        push!(b, getfield(row, field))
    end
    isempty(a) && error("no overlapping cells")
    da = a .- mean(a)
    db = b .- mean(b)
    denom = sqrt(sum(abs2, da) * sum(abs2, db))
    return denom == 0 ? 1.0 : sum(da .* db) / denom
end

function inner_sample(field, x, y, z)
    τxx = interp3(field.xci[1], field.xci[2], field.xci[3], field.τxx, x, y, z)
    τyy = interp3(field.xci[1], field.xci[2], field.xci[3], field.τyy, x, y, z)
    τzz = interp3(field.xci[1], field.xci[2], field.xci[3], field.τzz, x, y, z)
    τxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.τxy, x, y, z)
    τxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.τxz, x, y, z)
    τyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.τyz, x, y, z)
    εxx = interp3(field.xci[1], field.xci[2], field.xci[3], field.εxx, x, y, z)
    εyy = interp3(field.xci[1], field.xci[2], field.xci[3], field.εyy, x, y, z)
    εzz = interp3(field.xci[1], field.xci[2], field.xci[3], field.εzz, x, y, z)
    εxy = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.εxy, x, y, z)
    εxz = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.εxz, x, y, z)
    εyz = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.εyz, x, y, z)
    τ = SymTensorValue(τxx, τxy, τxz, τyy, τyz, τzz)
    ε = SymTensorValue(εxx, εxy, εxz, εyy, εyz, εzz)
    return stress_invariant(τ), fem_dev_invariant(ε)
end

function inner_rows(field, n)
    dx = 1 / n
    rows = NamedTuple[]
    for k in 1:n, j in 1:n, i in 1:n
        x = (i - 0.5) * dx
        y = (j - 0.5) * dx
        z = (k - 0.5) * dx
        in_box(VectorValue(x, y, z)) || continue
        tauII, epsII = inner_sample(field, x, y, z)
        push!(rows, (x = x, y = y, z = z, tauII = tauII, epsII = epsII))
    end
    return rows
end

function fill_volume(rows, n, field)
    values = fill(NaN, n, n, n)
    dx = 1 / n
    for row in rows
        i = clamp(round(Int, row.x / dx + 0.5), 1, n)
        j = clamp(round(Int, row.y / dx + 0.5), 1, n)
        k = clamp(round(Int, row.z / dx + 0.5), 1, n)
        values[i, j, k] = getfield(row, field)
    end
    return values
end

function write_hexes(path, values, name)
    n = size(values, 1)
    dx = 1 / n
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, name)
        println(io, "ASCII")
        println(io, "DATASET STRUCTURED_POINTS")
        println(io, "DIMENSIONS $n $n $n")
        println(io, "ORIGIN $(dx / 2) $(dx / 2) $(dx / 2)")
        println(io, "SPACING $dx $dx $dx")
        println(io, "POINT_DATA $(n^3)")
        println(io, "SCALARS $name float 1")
        println(io, "LOOKUP_TABLE default")
        for k in 1:n, j in 1:n, i in 1:n
            @printf(io, "%.8f\n", values[i, j, k])
        end
    end
    return path
end

function write_midplane(path, values, name)
    n = size(values, 1)
    dx = 1 / n
    j = clamp(round(Int, 0.5 / dx + 0.5), 1, n)
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, name)
        println(io, "ASCII")
        println(io, "DATASET STRUCTURED_POINTS")
        println(io, "DIMENSIONS $n 1 $n")
        println(io, "ORIGIN $(dx / 2) 0.5 $(dx / 2)")
        println(io, "SPACING $dx 1 $dx")
        println(io, "POINT_DATA $(n * n)")
        println(io, "SCALARS $name float 1")
        println(io, "LOOKUP_TABLE default")
        for k in 1:n, i in 1:n
            @printf(io, "%.8f\n", values[i, j, k])
        end
    end
    return path
end

function peak_row(rows)
    return rows[argmax(row.epsII for row in rows)]
end

function main(;
        n = 8,
        steps = 10,
        maxiter = 60,
        ω = 0.5,
        ninner = n ÷ 2,
        output = nothing,
        verbose = true,
        log = nothing,
        markers = nothing,
    )
    (n % 4 == 0 && n >= 8) ||
        error("n must be a multiple of 4 and at least 8 so the brick has four cells on a side, got $n")
    out = output === nothing ? joinpath(@__DIR__, "..", "..", "output", "shear_band_3d_justrelax") : output
    vtk = joinpath(out, "vtk")
    jr_root() && mkpath(vtk)
    logpath = joinpath(out, "jr_nested.log")
    split = brick_split(n; x = (BOX[1], BOX[2]), y = (BOX[3], BOX[4]), z = (BOX[5], BOX[6]))
    materials = fem_materials()
    udiri(x) = VectorValue(x[1], 0.0, -x[3])
    tags, masks = tag_box_free_slip!(split.outer)
    marker_opts = FEM_VES.marker_kwargs(markers)
    phase_at(x) = in_sphere(x[1], x[2], x[3]) ? 2 : 1
    outer_phase = marker_opts === nothing ? (_ -> 1) : phase_at
    outer = StokesProblem(
        split.outer, materials, outer_phase, udiri;
        dt = DT, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
    )
    monolithic = shear_band(; n = n, dimension = 3, markers = marker_opts)
    shared = nothing
    if marker_opts !== nothing
        shared = MarkerSet(
            stretched_marker_vertices(;
                n, ninner, box = BOX, domain = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
            ),
            phase_at, 2;
            nxcell = get(marker_opts, :nxcell, 4),
            history = Bool(get(marker_opts, :history, true)),
            rotate = Bool(get(marker_opts, :rotate, true)),
        )
        FEM_VES._attach_markers!(outer, shared)
    end
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    inner = make_inner(n; ninner, markers = shared)
    fem = make_fem_inner(split; markers = shared)
    picard_stol = 5.0e-5
    picard_maxit = 400
    log = jr_root() ? open(logpath, "w") : devnull
    result = try
            monolithic_s = 0.0
            coupled_s = 0.0
            step_iterations = Int[]
            step_error = Float64[]
            for step in 1:steps
                shared !== nothing && project_markers_to_inner!(inner, shared)
                monolithic_s += @elapsed solve_stokes!(
                    monolithic; picard_stol = picard_stol, picard_maxit = picard_maxit,
                )
                coupled_s += @elapsed begin
                    iterations, velocity, residual = couple_step!(
                        monolithic, outer, inner, fem, coordinates, samples;
                        maxiter, ω, verbose, step,
                    )
                    shared !== nothing && commit_jr_markers!(outer, fem, inner, shared)
                    push!(step_iterations, iterations)
                    push!(step_error, velocity)
                end
                line = @sprintf(
                    "shear couple step %d  t=%.2f  iterations=%d  |ΔV|/|V|=%.3e",
                    step, DT * step, step_iterations[end], step_error[end],
                )
                jr_root() && println(line)
                println(log, line)
                jr_root() && flush(stdout)
            end
            mono = cell_means(monolithic)
            outer_rows = cell_means(outer)
            coupled = vcat(outer_rows, inner_rows(inner.field, n))
            coupled_tau = fill_volume(coupled, n, :tauII)
            coupled_eps = fill_volume(coupled, n, :epsII)
            all(isfinite, coupled_tau) || error("coupled tauII volume has holes")
            all(isfinite, coupled_eps) || error("coupled epsII volume has holes")
            mono_peak = peak_row(mono)
            coupled_peak = peak_row(coupled)
            lines = String[
                @sprintf("n %d  inner JR %d  steps %d  hybrid", n, ninner, steps),
                @sprintf("monolithic wall %.3f s", monolithic_s),
                @sprintf("coupled wall %.3f s", coupled_s),
                @sprintf("coupled / monolithic %.2f", coupled_s / max(monolithic_s, eps())),
                @sprintf("iterations %s", step_iterations),
                @sprintf("velocity error %s", step_error),
                @sprintf(
                    "monolithic tauII %.4f … %.4f",
                    minimum(row.tauII for row in mono), maximum(row.tauII for row in mono),
                ),
                @sprintf(
                    "coupled tauII %.4f … %.4f",
                    minimum(coupled_tau), maximum(coupled_tau),
                ),
                @sprintf(
                    "monolithic epsII %.4f … %.4f",
                    minimum(row.epsII for row in mono), maximum(row.epsII for row in mono),
                ),
                @sprintf(
                    "coupled epsII %.4f … %.4f",
                    minimum(coupled_eps), maximum(coupled_eps),
                ),
                @sprintf(
                    "monolithic max epsII %.4f at (%.3f, %.3f, %.3f)",
                    mono_peak.epsII, mono_peak.x, mono_peak.y, mono_peak.z,
                ),
                @sprintf(
                    "coupled max epsII %.4f at (%.3f, %.3f, %.3f)",
                    coupled_peak.epsII, coupled_peak.x, coupled_peak.y, coupled_peak.z,
                ),
                @sprintf("full epsII corr %.4f", corr_pair(mono, coupled)),
                @sprintf("full tauII corr %.4f", corr_pair(mono, coupled; field = :tauII)),
                @sprintf("outer epsII corr %.4f", corr_pair(
                    [row for row in mono if !in_box(VectorValue(row.x, row.y, row.z))],
                    outer_rows,
                )),
            ]
            for line in lines
                jr_root() && println(line)
                println(log, line)
            end
            if jr_root()
                write_problem(outer, joinpath(vtk, "jr_outer"))
                write_inner_vtk(joinpath(vtk, "jr_inner.vtk"), inner.field)
                write_problem(monolithic, joinpath(vtk, "jr_monolithic"))
                write_hexes(joinpath(vtk, "jr_coupled_epsII.vtk"), coupled_eps, "epsII")
                write_hexes(joinpath(vtk, "jr_coupled_tauII.vtk"), coupled_tau, "tauII")
                write_hexes(joinpath(vtk, "jr_monolithic_epsII.vtk"), fill_volume(mono, n, :epsII), "epsII")
                write_hexes(joinpath(vtk, "jr_monolithic_tauII.vtk"), fill_volume(mono, n, :tauII), "tauII")
                write_midplane(joinpath(vtk, "jr_coupled_epsII_mid.vtk"), coupled_eps, "epsII")
                write_midplane(joinpath(vtk, "jr_monolithic_epsII_mid.vtk"), fill_volume(mono, n, :epsII), "epsII")
                println("wrote jr_nested VTK")
                println(log, "wrote jr_nested VTK")
                if shared !== nothing
                    write_marker_vtk(shared, joinpath(vtk, "markers"))
                    monolithic.markers !== nothing &&
                        write_marker_vtk(monolithic.markers, joinpath(vtk, "markers_monolithic"))
                end
            end
            return (;
                monolithic, outer, fem, markers = shared,
                monolithic_s, coupled_s, step_iterations, step_error,
            )
        finally
            close_inner!(inner)
            jr_root() && close(log)
        end
    return result
end

const solve_justrelax_shear_band_3d = main

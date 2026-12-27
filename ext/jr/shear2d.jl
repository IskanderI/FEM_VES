# Plastic shear band: FEM_VES on the outer frame, JustRelax DYREL inside
# the axis-aligned square [0.25, 0.75]². Pressure is not shifted: the
# Drucker–Prager yield stress uses absolute pressure. JustRelax history
# (τ_o, EII_pl, P) is restored before every inner solve of a time step and
# kept only after the interface traction has settled. Velocity stays as a
# warm start. Pressure is restored because Drucker–Prager yield uses the
# absolute pressure, and each discarded DYREL solve absorbs ΔPψ into P.
#
# Sampled JustRelax stress is an accurate one-way load, but the closed
# Dirichlet–Neumann loop at n=100 leaves the yielded branch. The outer
# Neumann problem therefore carries the consistent residual of a FEM inner
# solve whose step-start history is copied from JustRelax. JustRelax still
# supplies the inner velocity, stress, and plastic history.
#
# Loaded by `FEM_VESJustRelaxExt.Shear2D`. The parent module supplies JustRelax,
# ParallelStencil, Gridap, and FEM_VES.
#
# The third argument is the JustRelax cell count on a side. The default
# `n÷2` matches the FEM spacing on the inner square.

import FEM_VES: update_stress!, rebind_dirichlet!, _consistent_interface_traction

include("igg.jl")
include(joinpath(@__DIR__, "..", "..", "compare_shear_band", "n100", "vtk_grid.jl"))

const BOX = (0.25, 0.75, 0.25, 0.75)
const DT = 0.25
const GHOSTS = Ref{Any}(nothing)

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

struct TangentialGhosts
    vx_bottom::Vector{Float64}
    vx_top::Vector{Float64}
    vy_left::Vector{Float64}
    vy_right::Vector{Float64}
    igg::Any
end

function apply_box_ghosts!(Vx, Vy)
    ghosts = GHOSTS[]
    ghosts === nothing && return nothing
    igg = ghosts.igg
    if owns_wall(igg, :bottom)
        for i in axes(Vx, 1)
            Vx[i, 1] = 2 * ghosts.vx_bottom[i] - Vx[i, 2]
        end
    end
    if owns_wall(igg, :top)
        for i in axes(Vx, 1)
            Vx[i, end] = 2 * ghosts.vx_top[i] - Vx[i, end - 1]
        end
    end
    if owns_wall(igg, :left)
        for j in axes(Vy, 2)
            Vy[1, j] = 2 * ghosts.vy_left[j] - Vy[2, j]
        end
    end
    if owns_wall(igg, :right)
        for j in axes(Vy, 2)
            Vy[end, j] = 2 * ghosts.vy_right[j] - Vy[end - 1, j]
        end
    end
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

@parallel_indices (i, j) function _fill_phase!(phases, xc, yc)
    x, y = xc[i], yc[j]
    inside = (x - 0.5)^2 + (y - 0.5)^2 <= 0.1^2
    @index phases[1, i, j] = ifelse(inside, 0.0, 1.0)
    @index phases[2, i, j] = ifelse(inside, 1.0, 0.0)
    return nothing
end

function fill_phases!(phases, xci, xvi, ni)
    @parallel (@idx ni) _fill_phase!(phases.center, xci[1], xci[2])
    @parallel (@idx ni .+ 1) _fill_phase!(phases.vertex, xvi[1], xvi[2])
    return nothing
end

function fill_phases_from_markers!(phases, markers, grid)
    project_phase_ratios!(markers)
    xci = collect.(grid.xci)
    nx, ny = length(xci[1]), length(xci[2])
    phase1 = zeros(nx, ny)
    phase2 = zeros(nx, ny)
    for j in 1:ny, i in 1:nx
        ratios = phase_ratios_at(markers, (xci[1][i], xci[2][j]))
        phase1[i, j] = ratios[1]
        phase2[i, j] = ratios[2]
    end
    update_phase_ratios_2D!(phases, (phase1, phase2), grid.xci, grid.xvi)
    return nothing
end

function _fill_centered!(dst, xs, ys, sampler)
    values = Array(dst)
    nx, ny = size(values)
    for j in 1:ny, i in 1:nx
        i <= length(xs) && j <= length(ys) || continue
        values[i, j] = sampler(xs[i], ys[j])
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
    _fill_centered!(stokes.τ.xx, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[1])
    _fill_centered!(stokes.τ.yy, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[2])
    _fill_centered!(stokes.τ.xy, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[3])
    _fill_centered!(stokes.τ_o.xx, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[1])
    _fill_centered!(stokes.τ_o.yy, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[2])
    _fill_centered!(stokes.τ_o.xy, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[3])
    hasproperty(stokes.τ, :xx_v) && _fill_centered!(
        stokes.τ.xx_v, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[1],
    )
    hasproperty(stokes.τ, :yy_v) && _fill_centered!(
        stokes.τ.yy_v, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[2],
    )
    hasproperty(stokes.τ_o, :xx_v) && _fill_centered!(
        stokes.τ_o.xx_v, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[1],
    )
    hasproperty(stokes.τ_o, :yy_v) && _fill_centered!(
        stokes.τ_o.yy_v, xvi[1], xvi[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[2],
    )
    hasproperty(stokes.τ, :xy_c) && _fill_centered!(
        stokes.τ.xy_c, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[3],
    )
    hasproperty(stokes.τ_o, :xy_c) && _fill_centered!(
        stokes.τ_o.xy_c, xci[1], xci[2], (x, y) -> marker_stress_at(nodes, markers, (x, y))[3],
    )
    _fill_centered!(stokes.EII_pl, xci[1], xci[2], (x, y) -> marker_plastic_at(nodes, markers, (x, y)))
    return nothing
end

function _jr_velocity(field, x, y)
    vx = interp2(field.xi_vx[1], field.xi_vx[2], field.Vx, x, y)
    vy = interp2(field.xi_vy[1], field.xi_vy[2], field.Vy, x, y)
    return (vx, vy)
end

function _jr_gradient(field, x, y)
    h = 1.0e-4
    vp = _jr_velocity(field, x + h, y)
    vm = _jr_velocity(field, x - h, y)
    wp = _jr_velocity(field, x, y + h)
    wm = _jr_velocity(field, x, y - h)
    return (
        (vp[1] - vm[1]) / (2h), (wp[1] - wm[1]) / (2h),
        (vp[2] - vm[2]) / (2h), (wp[2] - wm[2]) / (2h),
    )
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
            εxx = interp2(field.xci[1], field.xci[2], field.εxx, x[1], x[2])
            εyy = interp2(field.xci[1], field.xci[2], field.εyy, x[1], x[2])
            εxy = interp2(field.xvi[1], field.xvi[2], field.εxy, x[1], x[2])
            εq = SymTensorValue(εxx, εxy, εyy)
            pressure = interp2(field.xci[1], field.xci[2], field.P, x[1], x[2])
            G = markers.rotate ? _jr_gradient(field, x[1], x[2]) : nothing
            ω = G === nothing ? 0.0 : 0.5 * (G[3] - G[2])
        else
            εq = strain_outer(x)
            pressure = Float64(pressure_outer(x))
            ω = gradient_outer === nothing ? 0.0 : FEM_VES._vorticity(gradient_outer(x), Val(2))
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
        _jr_velocity(field, x[1], x[2])
    else
        value = outer_velocity(x)
        (Float64(value[1]), Float64(value[2]))
    end
    advect_markers!(markers, velocity, outer.dt)
    project_phase_ratios!(markers)
    FEM_VES._refresh_marker_problem!(outer)
    fem.markers === markers && FEM_VES._refresh_marker_problem!(fem)
    project_markers_to_inner!(inner, markers)
    return nothing
end

function in_box(point, box = BOX)
    return box[1] < point[1] < box[2] && box[3] < point[2] < box[4]
end

function in_closed_box(point, box = BOX)
    x, y = point[1], point[2]
    return box[1] <= x <= box[2] && box[3] <= y <= box[4]
end

function box_normal(point, box = BOX)
    distances = (
        abs(point[1] - box[1]), abs(point[1] - box[2]),
        abs(point[2] - box[3]), abs(point[2] - box[4]),
    )
    side = argmin(distances)
    normals = (
        VectorValue(-1.0, 0.0), VectorValue(1.0, 0.0),
        VectorValue(0.0, -1.0), VectorValue(0.0, 1.0),
    )
    return normals[side]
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

function fem_invariant(xx, yy, xy)
    mean_trace = (xx + yy) / 2
    contraction = (xx - mean_trace)^2 + (yy - mean_trace)^2 + 2 * xy^2
    return sqrt(max(contraction / 2, 0.0))
end

function jr_invariant(xx, yy, xy)
    value = (xx^2 + yy^2 + (xx + yy)^2) / 2 + xy^2
    return sqrt(max(value, 0.0))
end

function snapshot_history(inner)
    stokes = inner.stokes
    return (
        τxx = Array(stokes.τ_o.xx),
        τyy = Array(stokes.τ_o.yy),
        τxx_v = Array(stokes.τ_o.xx_v),
        τyy_v = Array(stokes.τ_o.yy_v),
        τxy = Array(stokes.τ_o.xy),
        τxy_c = Array(stokes.τ_o.xy_c),
        EII_pl = Array(stokes.EII_pl),
        EVol_pl = Array(stokes.EVol_pl),
        P = Array(stokes.P),
    )
end

function restore_history!(inner, history)
    stokes = inner.stokes
    copyto!(stokes.τ_o.xx, history.τxx)
    copyto!(stokes.τ_o.yy, history.τyy)
    copyto!(stokes.τ_o.xx_v, history.τxx_v)
    copyto!(stokes.τ_o.yy_v, history.τyy_v)
    copyto!(stokes.τ_o.xy, history.τxy)
    copyto!(stokes.τ_o.xy_c, history.τxy_c)
    copyto!(stokes.EII_pl, history.EII_pl)
    copyto!(stokes.EVol_pl, history.EVol_pl)
    copyto!(stokes.P, history.P)
    return nothing
end

function sampler(field)
    return Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10))
end

function outer_velocity(velocity, point)
    try
        return velocity(point)
    catch
        normal = box_normal(point)
        return velocity(point + 1.0e-5 * normal)
    end
end

function fill_dirichlet!(inner, velocity)
    grid = inner.grid
    nx, ny = inner.ni
    vx = zeros(nx + 1, ny + 2)
    vy = zeros(nx + 2, ny + 1)
    previous = inner.warm
    xi_vx = (collect(grid.xi_vel[1][1]), collect(grid.xi_vel[1][2]))
    xi_vy = (collect(grid.xi_vel[2][1]), collect(grid.xi_vel[2][2]))
    for j in axes(vx, 2), i in axes(vx, 1)
        point = VectorValue(xi_vx[1][i], xi_vx[2][j])
        if in_box(point)
            vx[i, j] = previous === nothing ? point[1] : previous.Vx[i, j]
        else
            vx[i, j] = outer_velocity(velocity, point)[1]
        end
    end
    for j in axes(vy, 2), i in axes(vy, 1)
        point = VectorValue(xi_vy[1][i], xi_vy[2][j])
        if in_box(point)
            vy[i, j] = previous === nothing ? -point[2] : previous.Vy[i, j]
        else
            vy[i, j] = outer_velocity(velocity, point)[2]
        end
    end
    mask_x = zeros(size(vx))
    mask_y = zeros(size(vy))
    owns_wall(inner.igg, :right) && (mask_x[end, :] .= 1)
    owns_wall(inner.igg, :top) && (mask_y[:, end] .= 1)
    vx_bottom = zeros(length(xi_vx[1]))
    vx_top = zeros(length(xi_vx[1]))
    for i in eachindex(vx_bottom)
        vx_bottom[i] = outer_velocity(velocity, VectorValue(xi_vx[1][i], BOX[3]))[1]
        vx_top[i] = outer_velocity(velocity, VectorValue(xi_vx[1][i], BOX[4]))[1]
    end
    vy_left = zeros(length(xi_vy[2]))
    vy_right = zeros(length(xi_vy[2]))
    for j in eachindex(vy_left)
        vy_left[j] = outer_velocity(velocity, VectorValue(BOX[1], xi_vy[2][j]))[2]
        vy_right[j] = outer_velocity(velocity, VectorValue(BOX[2], xi_vy[2][j]))[2]
    end
    GHOSTS[] = TangentialGhosts(vx_bottom, vx_top, vy_left, vy_right, inner.igg)
    return vx, vy, mask_x, mask_y
end

function solve_inner!(inner, velocity)
    parentmodule(@__MODULE__).APPLY_2D[] = apply_box_ghosts!
    vx, vy, mask_x, mask_y = fill_dirichlet!(inner, velocity)
    flow = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
        dirichlet = (;
            Vx = JustRelax.DirichletBoundaryCondition(vx, JustRelax.Mask(mask_x)),
            Vy = JustRelax.DirichletBoundaryCondition(vy, JustRelax.Mask(mask_y)),
        ),
    )
    copyto!(inner.stokes.V.Vx, vx)
    copyto!(inner.stokes.V.Vy, vy)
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
    inner.warm = (Vx = Array(inner.stokes.V.Vx), Vy = Array(inner.stokes.V.Vy), P = Array(inner.stokes.P))
    inner.field = inner_fields(inner)
    return out
end

function inner_fields(inner)
    stokes = inner.stokes
    grid = inner.grid
    axes = inner.axes
    local_axes = (
        xci = collect.(grid.xci),
        xvi = collect.(grid.xvi),
        xi_vx = collect.(grid.xi_vel[1]),
        xi_vy = collect.(grid.xi_vel[2]),
    )
    return (
        Vx = stitch_array(stokes.V.Vx, local_axes.xi_vx, axes.xi_vx),
        Vy = stitch_array(stokes.V.Vy, local_axes.xi_vy, axes.xi_vy),
        P = stitch_array(stokes.P, local_axes.xci, axes.xci),
        τxx = stitch_array(stokes.τ.xx, local_axes.xci, axes.xci),
        τyy = stitch_array(stokes.τ.yy, local_axes.xci, axes.xci),
        τxx_v = stitch_array(stokes.τ.xx_v, local_axes.xvi, axes.xvi),
        τyy_v = stitch_array(stokes.τ.yy_v, local_axes.xvi, axes.xvi),
        τxy = stitch_array(stokes.τ.xy, local_axes.xvi, axes.xvi),
        εxx = stitch_array(stokes.ε.xx, local_axes.xci, axes.xci),
        εyy = stitch_array(stokes.ε.yy, local_axes.xci, axes.xci),
        εxy = stitch_array(stokes.ε.xy, local_axes.xvi, axes.xvi),
        xci = axes.xci,
        xvi = axes.xvi,
        xi_vx = axes.xi_vx,
        xi_vy = axes.xi_vy,
    )
end

"Linear extrapolation of a cell-centred field from the two cells nearest a face."
function extrap_center(field, values, point)
    normal = box_normal(point)
    xs, ys = field.xci
    x, y = point[1], point[2]
    if abs(normal[1]) > 0.5
        i1 = normal[1] < 0 ? 1 : length(xs)
        i2 = normal[1] < 0 ? 2 : length(xs) - 1
        j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
        y1, y2 = ys[j], ys[j + 1]
        ty = y2 == y1 ? 0.0 : clamp((y - y1) / (y2 - y1), 0.0, 1.0)
        v1 = (1 - ty) * values[i1, j] + ty * values[i1, j + 1]
        v2 = (1 - ty) * values[i2, j] + ty * values[i2, j + 1]
        return v1 + (v2 - v1) * (x - xs[i1]) / (xs[i2] - xs[i1])
    else
        j1 = normal[2] < 0 ? 1 : length(ys)
        j2 = normal[2] < 0 ? 2 : length(ys) - 1
        i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
        x1, x2 = xs[i], xs[i + 1]
        tx = x2 == x1 ? 0.0 : clamp((x - x1) / (x2 - x1), 0.0, 1.0)
        v1 = (1 - tx) * values[i, j1] + tx * values[i + 1, j1]
        v2 = (1 - tx) * values[i, j2] + tx * values[i + 1, j2]
        return v1 + (v2 - v1) * (y - ys[j1]) / (ys[j2] - ys[j1])
    end
end

"Vertex stress already sits on the cut; interpolate it along that face."
function face_vertex(field, values, point)
    normal = box_normal(point)
    xs, ys = field.xvi
    x, y = point[1], point[2]
    if abs(normal[1]) > 0.5
        i = normal[1] < 0 ? 1 : length(xs)
        j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
        y1, y2 = ys[j], ys[j + 1]
        ty = y2 == y1 ? 0.0 : clamp((y - y1) / (y2 - y1), 0.0, 1.0)
        return (1 - ty) * values[i, j] + ty * values[i, j + 1]
    else
        j = normal[2] < 0 ? 1 : length(ys)
        i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
        x1, x2 = xs[i], xs[i + 1]
        tx = x2 == x1 ? 0.0 : clamp((x - x1) / (x2 - x1), 0.0, 1.0)
        return (1 - tx) * values[i, j] + tx * values[i + 1, j]
    end
end

function inner_traction(field, point)
    normal = box_normal(point)
    τxx = extrap_center(field, field.τxx, point)
    τyy = extrap_center(field, field.τyy, point)
    pressure = extrap_center(field, field.P, point)
    τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, point[1], point[2])
    tx = (τxx - pressure) * normal[1] + τxy * normal[2]
    ty = τxy * normal[1] + (τyy - pressure) * normal[2]
    return -tx, -ty
end

function proposed_traction(field, coordinates)
    proposed = Float64[]
    for cell in coordinates, point in cell
        tx, ty = inner_traction(field, point)
        push!(proposed, tx, ty)
    end
    return proposed
end

function gather_history(inner, history)
    jr_nprocs() <= 1 && return history
    grid = inner.grid
    axes = inner.axes
    local_xci = collect.(grid.xci)
    local_xvi = collect.(grid.xvi)
    return (
        τxx = stitch_array(history.τxx, local_xci, axes.xci),
        τyy = stitch_array(history.τyy, local_xci, axes.xci),
        τxx_v = stitch_array(history.τxx_v, local_xvi, axes.xvi),
        τyy_v = stitch_array(history.τyy_v, local_xvi, axes.xvi),
        τxy = stitch_array(history.τxy, local_xvi, axes.xvi),
        τxy_c = stitch_array(history.τxy_c, local_xci, axes.xci),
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
            x, y = xs[q][1], xs[q][2]
            τxx = interp2(xci[1], xci[2], history.τxx, x, y)
            τyy = interp2(xci[1], xci[2], history.τyy, x, y)
            τxy = interp2(xvi[1], xvi[2], history.τxy, x, y)
            fem.τ[cell][q] = SymTensorValue(τxx, τxy, τyy)
        end
    end
    return fem
end

function inner_dirichlet(velocity, point)
    try
        return velocity(point)
    catch
        # The outer mesh is the frame. Interior points of the inner square are
        # unused by the Dirichlet space, which only reads the interface.
        return VectorValue(0.0, 0.0)
    end
end

function hybrid_traction(fem, history, inner, velocity, coordinates)
    copy_jr_history!(fem, gather_history(inner, history), inner)
    rebind_dirichlet!(fem, point -> inner_dirichlet(velocity, point))
    solve_stokes!(fem; commit = false, picard_stol = 5.0e-5, picard_maxit = 400)
    return _consistent_interface_traction(fem, coordinates)
end

function make_fem_inner(split; markers = nothing)
    materials = fem_materials()
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= 0.1^2 ? 2 : 1
    fem = StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = DT, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
    )
    markers === nothing || FEM_VES._attach_markers!(fem, markers)
    return fem
end

function flatten_traction(samples)
    values = Float64[]
    for cell in samples, value in cell
        push!(values, value[1], value[2])
    end
    return values
end

function scatter_traction!(samples, values)
    index = 1
    for cell in samples, q in eachindex(cell)
        cell[q] = VectorValue(values[index], values[index + 1])
        index += 2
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

function velocity_error(monolithic, outer, field)
    reference = sampler(monolithic.uh)
    outer_velocity_field = sampler(outer.uh)
    scale = 0.0
    mismatch = 0.0
    for i in 1:9, j in 1:9
        point = VectorValue(i / 10, j / 10)
        reference_value = reference(point)
        if in_box(point)
            vx = interp2(field.xi_vx[1], field.xi_vx[2], field.Vx, point[1], point[2])
            vy = interp2(field.xi_vy[1], field.xi_vy[2], field.Vy, point[1], point[2])
            coupled = VectorValue(vx, vy)
        else
            coupled = outer_velocity_field(point)
        end
        scale = max(scale, sqrt(reference_value ⋅ reference_value))
        difference = coupled - reference_value
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

function make_inner(n; ninner = n ÷ 2, markers = nothing)
    nglobal = (Int(ninner), Int(ninner))
    lengths = (BOX[2] - BOX[1], BOX[4] - BOX[3])
    origin = (BOX[1], BOX[3])
    igg, ni = init_inner_igg(nglobal)
    grid = Geometry(ni, lengths; origin = origin)
    axes = global_axes_2d(ninner, BOX)
    rheology = shear_rheology()
    phases = PhaseRatios(backend_JP, 2, ni)
    if markers === nothing
        fill_phases!(phases, grid.xci, grid.xvi, ni)
    else
        fill_phases_from_markers!(phases, markers, grid)
    end
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = DT)
    compute_viscosity!(stokes, phases, args, rheology, (-Inf, Inf))
    dyrel = DYREL(backend, stokes, rheology, phases, grid.di, DT; ϵ = 1.0e-6)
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
            "  inner P mean = ", mean(inner.field.P),
            "  inner P span = ", maximum(inner.field.P) - minimum(inner.field.P),
        )
        residual < 1.0e-4 && break
        updated = anderson(history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω))
        scatter_traction!(samples, updated)
    end
    outer.markers === nothing && update_stress!(outer, outer.uh)
    return iterations, velocity, residual
end

function fem_dev_invariant(A)
    trace = A[1, 1] + A[2, 2]
    mean_trace = trace / 2
    contraction = (A[1, 1] - mean_trace)^2 + (A[2, 2] - mean_trace)^2 + 2 * A[1, 2]^2
    return sqrt(contraction / 2)
end

function outer_rows(problem)
    strains = collect(ε(problem.uh)(problem.points))
    rows = NamedTuple[]
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        τII = mean(stress_invariant, problem.τ[cell])
        εII = mean(fem_dev_invariant, strains[cell])
        push!(rows, (x = cx, y = cy, tauII = τII, epsII = εII, tauII_jr = τII, epsII_jr = εII))
    end
    return rows
end

function inner_sample(field, x, y)
    τxx = interp2(field.xci[1], field.xci[2], field.τxx, x, y)
    τyy = interp2(field.xci[1], field.xci[2], field.τyy, x, y)
    τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, x, y)
    εxx = interp2(field.xci[1], field.xci[2], field.εxx, x, y)
    εyy = interp2(field.xci[1], field.xci[2], field.εyy, x, y)
    εxy = interp2(field.xvi[1], field.xvi[2], field.εxy, x, y)
    return (
        x = x,
        y = y,
        tauII = fem_invariant(τxx, τyy, τxy),
        epsII = fem_invariant(εxx, εyy, εxy),
        tauII_jr = jr_invariant(τxx, τyy, τxy),
        epsII_jr = jr_invariant(εxx, εyy, εxy),
    )
end

function inner_rows(field, n)
    rows = NamedTuple[]
    if n <= 0
        for j in eachindex(field.xci[2]), i in eachindex(field.xci[1])
            push!(rows, inner_sample(field, field.xci[1][i], field.xci[2][j]))
        end
        return rows
    end
    # Sample onto the FEM cell-centre grid so a finer JustRelax mesh still
    # fills every inner cell of the comparison field.
    for j in 1:n, i in 1:n
        x = (i - 0.5) / n
        y = (j - 0.5) / n
        in_box(VectorValue(x, y)) || continue
        push!(rows, inner_sample(field, x, y))
    end
    return rows
end

function fill_grid(rows, n, key)
    grid = fill(NaN, n, n)
    for row in rows
        i = round(Int, row.x * n + 0.5)
        j = round(Int, row.y * n + 0.5)
        (1 <= i <= n && 1 <= j <= n) || continue
        grid[i, j] = getproperty(row, key)
    end
    return grid
end

function write_inner_vtk(path, field)
    nx, ny = size(field.P)
    xs, ys = field.xci
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, "jr_inner")
        println(io, "ASCII")
        println(io, "DATASET STRUCTURED_GRID")
        println(io, "DIMENSIONS $nx $ny 1")
        println(io, "POINTS $(nx * ny) float")
        for j in 1:ny, i in 1:nx
            @printf(io, "%.8f %.8f 0\n", xs[i], ys[j])
        end
        println(io, "POINT_DATA $(nx * ny)")
        for (name, values) in (
                ("pressure", field.P),
                ("tau_xx", field.τxx),
                ("tau_yy", field.τyy),
            )
            println(io, "SCALARS $name float 1")
            println(io, "LOOKUP_TABLE default")
            for j in 1:ny, i in 1:nx
                @printf(io, "%.8f\n", values[i, j])
            end
        end
        println(io, "SCALARS tauII float 1")
        println(io, "LOOKUP_TABLE default")
        for j in 1:ny, i in 1:nx
            τxy = interp2(field.xvi[1], field.xvi[2], field.τxy, xs[i], ys[j])
            @printf(io, "%.8f\n", fem_invariant(field.τxx[i, j], field.τyy[i, j], τxy))
        end
        println(io, "SCALARS epsII float 1")
        println(io, "LOOKUP_TABLE default")
        for j in 1:ny, i in 1:nx
            εxy = interp2(field.xvi[1], field.xvi[2], field.εxy, xs[i], ys[j])
            @printf(io, "%.8f\n", fem_invariant(field.εxx[i, j], field.εyy[i, j], εxy))
        end
    end
    return path
end

function write_outer_vtk(problem, path)
    rows = outer_rows(problem)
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

function load_csv(path)
    rows = NamedTuple[]
    header = split(readline(path), ',')
    for line in eachline(path)
        startswith(line, header[1]) && continue
        parts = split(line, ',')
        push!(
            rows,
            (
                x = parse(Float64, parts[1]),
                y = parse(Float64, parts[2]),
                tauII = parse(Float64, parts[3]),
                epsII = parse(Float64, parts[4]),
            ),
        )
    end
    return rows
end

function load_vtk_grid(path, n)
    lines = readlines(path)
    start = findfirst(line -> startswith(line, "LOOKUP_TABLE"), lines)
    start === nothing && error("$path has no cell data")
    values = parse.(Float64, lines[(start + 1):(start + n * n)])
    grid = fill(NaN, n, n)
    k = 1
    for j in 1:n, i in 1:n
        grid[i, j] = values[k]
        k += 1
    end
    return grid
end

function field_stats(reference, other)
    mask = isfinite.(reference) .& isfinite.(other)
    a = reference[mask]
    b = other[mask]
    isempty(a) && error("no overlapping cells")
    da = a .- mean(a)
    db = b .- mean(b)
    denom = sqrt(sum(abs2, da) * sum(abs2, db))
    correlation = denom == 0 ? 1.0 : sum(da .* db) / denom
    gap = b .- a
    return (
        n = length(a),
        corr = correlation,
        rms = sqrt(mean(abs2, gap)),
        maxabs = maximum(abs, gap),
        n_gt1 = count(>(1.0), abs.(gap)),
    )
end

function compare_fields(n, coupled_tau, coupled_eps, log; out)
    fem_dir = joinpath(@__DIR__, "..", "..", "compare_shear_band", "n100")
    reports = String[]
    if n == 100
        fem = load_csv(joinpath(fem_dir, "fem_freeslip_fields.csv"))
        jr = load_csv(joinpath(fem_dir, "justrelax_fields.csv"))
        fem_tau = fill_grid(fem, n, :tauII)
        fem_eps = fill_grid(fem, n, :epsII)
        jr_tau = fill_grid(jr, n, :tauII)
        jr_eps = fill_grid(jr, n, :epsII)
        nested_tau = load_vtk_grid(joinpath(fem_dir, "vtk", "nested_coupled_tauII.vtk"), n)
        nested_eps = load_vtk_grid(joinpath(fem_dir, "vtk", "nested_coupled_epsII.vtk"), n)
        same_tau = load_vtk_grid(joinpath(out, "vtk", "jr_monolithic_tauII.vtk"), n)
        same_eps = load_vtk_grid(joinpath(out, "vtk", "jr_monolithic_epsII.vtk"), n)
        pairs = (
            ("same-run FEM monolithic", same_tau, same_eps, coupled_tau, coupled_eps),
            ("FEM monolithic", fem_tau, fem_eps, coupled_tau, coupled_eps),
            ("FEM-FEM nested", nested_tau, nested_eps, coupled_tau, coupled_eps),
            ("JustRelax n=100", jr_tau, jr_eps, coupled_tau, coupled_eps),
        )
        for (name, ref_tau, ref_eps, tau, eps) in pairs
            st = field_stats(ref_tau, tau)
            se = field_stats(ref_eps, eps)
            push!(
                reports,
                @sprintf(
                    "%s  tauII corr %.4f rms %.4f max %.4f  epsII corr %.4f rms %.4f max %.4f |Δ|>1 %d",
                    name, st.corr, st.rms, st.maxabs, se.corr, se.rms, se.maxabs, se.n_gt1,
                ),
            )
        end
        nested_vs_fem = field_stats(fem_eps, nested_eps)
        push!(
            reports,
            @sprintf(
                "accepted FEM-FEM nested vs FEM  epsII corr %.4f rms %.4f max %.4f |Δ|>1 %d",
                nested_vs_fem.corr, nested_vs_fem.rms, nested_vs_fem.maxabs, nested_vs_fem.n_gt1,
            ),
        )
        nested_mono_eps = load_vtk_grid(joinpath(fem_dir, "vtk", "nested_monolithic_epsII.vtk"), n)
        nested_mono_tau = load_vtk_grid(joinpath(fem_dir, "vtk", "nested_monolithic_tauII.vtk"), n)
        nested_same = field_stats(nested_mono_eps, nested_eps)
        nested_same_tau = field_stats(nested_mono_tau, nested_tau)
        push!(
            reports,
            @sprintf(
                "accepted FEM-FEM nested vs nested monolithic  tauII corr %.4f  epsII corr %.4f rms %.4f max %.4f |Δ|>1 %d",
                nested_same_tau.corr, nested_same.corr, nested_same.rms, nested_same.maxabs, nested_same.n_gt1,
            ),
        )
        nested_log = joinpath(fem_dir, "nested_shear.log")
        if isfile(nested_log)
            for line in eachline(nested_log)
                if startswith(line, "monolithic wall") || startswith(line, "coupled wall") ||
                        startswith(line, "coupled / monolithic")
                    push!(reports, "FEM-FEM nested  " * line)
                end
            end
        end
    end
    for line in reports
        println(line)
        println(log, line)
    end
    return reports
end

function main(;
        n = 100,
        steps = 10,
        maxiter = 60,
        ω = 0.5,
        ninner = n ÷ 2,
        output = nothing,
        verbose = true,
        log = nothing,
        markers = nothing,
    )
    n % 4 == 0 || error("n must be a multiple of 4 so the cut lies on grid lines, got $n")
    out = output === nothing ? joinpath(@__DIR__, "..", "..", "output", "shear_band_2d_justrelax") : output
    vtk = joinpath(out, "vtk")
    jr_root() && mkpath(vtk)
    logpath = joinpath(out, "jr_nested.log")
    split = rectangle_split(n; x = (BOX[1], BOX[2]), y = (BOX[3], BOX[4]))
    materials = fem_materials()
    udiri(x) = VectorValue(x[1], -x[2])
    tags, masks = tag_box_free_slip!(split.outer)
    marker_opts = FEM_VES.marker_kwargs(markers)
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= 0.1^2 ? 2 : 1
    outer_phase = marker_opts === nothing ? (_ -> 1) : phase_at
    outer = StokesProblem(
        split.outer, materials, outer_phase, udiri;
        dt = DT, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
    )
    monolithic = shear_band(; n = n, markers = marker_opts)
    shared = nothing
    if marker_opts !== nothing
        shared = MarkerSet(
            stretched_marker_vertices(; n, ninner, box = BOX),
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
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    inner = make_inner(n; ninner = ninner, markers = shared)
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
                if shared !== nothing
                    project_markers_to_inner!(inner, shared)
                end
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
            coupled = vcat(outer_rows(outer), inner_rows(inner.field, n))
            mono = NamedTuple[]
            strains = collect(ε(monolithic.uh)(monolithic.points))
            for cell in eachindex(monolithic.τ)
                points = monolithic.coords[cell]
                cx = mean(point -> point[1], points)
                cy = mean(point -> point[2], points)
                push!(
                    mono,
                    (
                        x = cx, y = cy,
                        tauII = mean(stress_invariant, monolithic.τ[cell]),
                        epsII = mean(fem_dev_invariant, strains[cell]),
                    ),
                )
            end
            coupled_tau = fill_grid(coupled, n, :tauII)
            coupled_eps = fill_grid(coupled, n, :epsII)
            all(isfinite, coupled_tau) || error("coupled tauII grid has holes")
            all(isfinite, coupled_eps) || error("coupled epsII grid has holes")
            lines = String[
                @sprintf("n %d  inner JR %d  steps %d", n, ninner, steps),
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
            ]
            for line in lines
                jr_root() && println(line)
                println(log, line)
            end
            if jr_root()
                write_outer_vtk(outer, joinpath(vtk, "jr_outer"))
                write_inner_vtk(joinpath(vtk, "jr_inner.vtk"), inner.field)
                write_outer_vtk(monolithic, joinpath(vtk, "jr_monolithic"))
                write_quads(joinpath(vtk, "jr_coupled_tauII.vtk"), coupled_tau, "tauII")
                write_quads(joinpath(vtk, "jr_coupled_epsII.vtk"), coupled_eps, "epsII")
                write_quads(joinpath(vtk, "jr_monolithic_tauII.vtk"), fill_grid(mono, n, :tauII), "tauII")
                write_quads(joinpath(vtk, "jr_monolithic_epsII.vtk"), fill_grid(mono, n, :epsII), "epsII")
                open(joinpath(out, "jr_fields.csv"), "w") do io
                    println(io, "x,y,tauII,epsII")
                    for row in coupled
                        @printf(io, "%.8f,%.8f,%.8f,%.8f\n", row.x, row.y, row.tauII, row.epsII)
                    end
                end
                println("wrote jr_nested VTK")
                println(log, "wrote jr_nested VTK")
                if shared !== nothing
                    write_marker_vtk(shared, joinpath(vtk, "markers"))
                    monolithic.markers !== nothing &&
                        write_marker_vtk(monolithic.markers, joinpath(vtk, "markers_monolithic"))
                end
                compare_fields(n, coupled_tau, coupled_eps, log; out)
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

const solve_justrelax_shear_band_2d = main

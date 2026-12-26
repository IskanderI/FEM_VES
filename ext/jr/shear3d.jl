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

const BOX = (0.25, 0.75, 0.25, 0.75, 0.25, 0.75)
const DT = 0.25
const BOUNDARY = Ref{Any}(nothing)

mutable struct InnerState
    ni
    grid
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
        on_face = i == 1 || i == lastindex(xs) ||
            j == 1 || j == lastindex(ys) ||
            k == 1 || k == lastindex(zs)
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
    BOUNDARY[] = (bcx, bcy, bcz)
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
    return (
        Vx = Array(stokes.V.Vx),
        Vy = Array(stokes.V.Vy),
        Vz = Array(stokes.V.Vz),
        P = Array(stokes.P),
        τxx = Array(stokes.τ.xx),
        τyy = Array(stokes.τ.yy),
        τzz = Array(stokes.τ.zz),
        τxy = Array(stokes.τ.xy),
        τxz = Array(stokes.τ.xz),
        τyz = Array(stokes.τ.yz),
        εxx = Array(stokes.ε.xx),
        εyy = Array(stokes.ε.yy),
        εzz = Array(stokes.ε.zz),
        εxy = Array(stokes.ε.xy),
        εxz = Array(stokes.ε.xz),
        εyz = Array(stokes.ε.yz),
        xci = collect.(grid.xci),
        xvi = collect.(grid.xvi),
        xi_vx = collect.(grid.xi_vel[1]),
        xi_vy = collect.(grid.xi_vel[2]),
        xi_vz = collect.(grid.xi_vel[3]),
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

function copy_jr_history!(fem, history, grid)
    xci = collect.(grid.xci)
    xvi = collect.(grid.xvi)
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

function hybrid_traction(fem, history, grid, velocity, coordinates)
    copy_jr_history!(fem, history, grid)
    rebind_dirichlet!(fem, point -> inner_dirichlet(velocity, point))
    solve_stokes!(fem; commit = false, picard_stol = 5.0e-5, picard_maxit = 400)
    return consistent_interface_traction(fem, coordinates)
end

function make_fem_inner(split)
    materials = fem_materials()
    phase_at(x) = in_sphere(x[1], x[2], x[3]) ? 2 : 1
    return StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0, 0.0);
        dt = DT, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
    )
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

function make_inner(n; ninner = n ÷ 2)
    ni = (ninner, ninner, ninner)
    lengths = (BOX[2] - BOX[1], BOX[4] - BOX[3], BOX[6] - BOX[5])
    origin = (BOX[1], BOX[3], BOX[5])
    igg = IGG(init_global_grid(ninner, ninner, ninner; init_MPI = !MPI.Initialized(), quiet = true)...)
    grid = Geometry(ni, lengths; origin = origin)
    rheology = shear_rheology()
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_phases!(phases, grid, ni)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = DT)
    compute_viscosity!(stokes, phases, args, rheology, (-Inf, Inf))
    dyrel = DYREL(backend, stokes, rheology, phases, grid.di, DT; ϵ = 1.0e-4)
    return InnerState(ni, grid, rheology, phases, stokes, ρg, args, dyrel, igg, nothing, nothing)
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
        proposed = hybrid_traction(fem, history, inner.grid, velocity_field, coordinates)
        velocity = velocity_error(monolithic, outer, inner.field)
        residual = norm(proposed .- applied) / max(norm(applied), eps())
        verbose && println(
            "  step ", step, " couple ", iter,
            "  |ΔV|/|V| = ", velocity, "  traction residual = ", residual,
        )
        residual < 1.0e-4 && break
        updated = anderson(history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω))
        scatter_traction!(samples, updated)
    end
    update_stress!(outer, outer.uh)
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
    )
    (n % 4 == 0 && n >= 8) ||
        error("n must be a multiple of 4 and at least 8 so the brick has four cells on a side, got $n")
    out = output === nothing ? joinpath(@__DIR__, "..", "..", "output", "shear_band_3d_justrelax") : output
    vtk = joinpath(out, "vtk")
    mkpath(vtk)
    logpath = joinpath(out, "jr_nested.log")
    split = brick_split(n; x = (BOX[1], BOX[2]), y = (BOX[3], BOX[4]), z = (BOX[5], BOX[6]))
    materials = fem_materials()
    udiri(x) = VectorValue(x[1], 0.0, -x[3])
    tags, masks = tag_box_free_slip!(split.outer)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, udiri;
        dt = DT, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
    )
    monolithic = shear_band(; n = n, dimension = 3)
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    inner = make_inner(n; ninner)
    fem = make_fem_inner(split)
    picard_stol = 5.0e-5
    picard_maxit = 400
    open(logpath, "w") do log
        try
            monolithic_s = 0.0
            coupled_s = 0.0
            step_iterations = Int[]
            step_error = Float64[]
            for step in 1:steps
                monolithic_s += @elapsed solve_stokes!(
                    monolithic; picard_stol = picard_stol, picard_maxit = picard_maxit,
                )
                coupled_s += @elapsed begin
                    iterations, velocity, residual = couple_step!(
                        monolithic, outer, inner, fem, coordinates, samples;
                        maxiter, ω, verbose, step,
                    )
                    push!(step_iterations, iterations)
                    push!(step_error, velocity)
                end
                line = @sprintf(
                    "shear couple step %d  t=%.2f  iterations=%d  |ΔV|/|V|=%.3e",
                    step, DT * step, step_iterations[end], step_error[end],
                )
                println(line)
                println(log, line)
                flush(stdout)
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
                println(line)
                println(log, line)
            end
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
        finally
            close_inner!(inner)
        end
    end
    return nothing
end

const solve_justrelax_shear_band_3d = main

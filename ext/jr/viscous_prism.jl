# JustRelax DYREL inside the 45° prism, FEM on the frame.
# The prism is the rotated rectangle extruded along strike. +z is up.
# Closed unit cube, viscosity 1, density 1 outside and 2 inside, gravity 1.
#
# Loaded by `FEM_VESJustRelaxExt.Prism3D` after `viscous_brick.jl`.
#
# Each JustRelax direction needs at least four cells. Defaults are
# nξ = 8, nη = 4, n_strike = 4, n_out = 3.

import FEM_VES: hex_velocity, hex_pressure, HexCache, prism_normal, on_prism_boundary

function prism_rheology(frame)
    gravity = DippingGravity(;
        g = 1.0, gx = frame.ex[2], gy = frame.ey[2], gz = 0.0,
    )
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = gravity,
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, 2.0))
end

function geographic_point(frame, ξp, ηp, strike)
    ξ = ξp - frame.a
    η = ηp - frame.b
    section = frame.center + ξ * frame.ex + η * frame.ey
    return VectorValue(section[1], strike, section[2])
end

function slab_components(frame, velocity)
    along = velocity[1] * frame.ex[1] + velocity[3] * frame.ex[2]
    across = velocity[1] * frame.ey[1] + velocity[3] * frame.ey[2]
    return along, across, velocity[2]
end

function geographic_velocity(frame, along, across, strike)
    return VectorValue(
        along * frame.ex[1] + across * frame.ey[1],
        strike,
        along * frame.ex[2] + across * frame.ey[2],
    )
end

"Boundary velocity in (ξ, η, strike). Strike ends are the cube walls."
function prism_boundary_velocity(cache, frame, x, y, z, lengths)
    x = clamp(x, 0.0, lengths[1])
    y = clamp(y, 0.0, lengths[2])
    z = clamp(z, 0.0, lengths[3])
    (z <= 1.0e-12 || z >= lengths[3] - 1.0e-12) && return (0.0, 0.0, 0.0)
    point = geographic_point(frame, x, y, z)
    if on_prism_boundary(frame, point)
        point = point + 1.0e-5 * prism_normal(frame, point)
    end
    return slab_components(frame, hex_velocity(cache, point))
end

function fill_prism_boundary!(bc, axes, cache, frame, lengths, component)
    xs, ys, zs = axes
    for k in eachindex(zs), j in eachindex(ys), i in eachindex(xs)
        on_face = i == 1 || i == lastindex(xs) ||
            j == 1 || j == lastindex(ys) ||
            k == 1 || k == lastindex(zs)
        on_face || continue
        bc[i, j, k] = prism_boundary_velocity(
            cache, frame, xs[i], ys[j], zs[k], lengths,
        )[component]
    end
    return bc
end

function local_position(frame, point)
    section = VectorValue(point[1], point[3])
    ξ = (section[1] - frame.center[1]) * frame.ex[1] +
        (section[2] - frame.center[2]) * frame.ex[2]
    η = (section[1] - frame.center[1]) * frame.ey[1] +
        (section[2] - frame.center[2]) * frame.ey[2]
    return ξ + frame.a, η + frame.b, point[2]
end

function prism_pressure_shift(field, cache, frame, pin)
    normal = prism_normal(frame, pin)
    outer_pressure = hex_pressure(cache, pin + 1.0e-5 * normal)
    x, y, z = local_position(frame, pin - 1.0e-5 * normal)
    inner_pressure = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x, y, z)
    return inner_pressure - outer_pressure
end

function geographic_stress(τξξ, τηη, τss, τξη, τηs, τξs, frame)
    rotation = [
        frame.ex[1] frame.ey[1] 0.0
        0.0 0.0 1.0
        frame.ex[2] frame.ey[2] 0.0
    ]
    slab = [
        τξξ τξη τξs
        τξη τηη τηs
        τξs τηs τss
    ]
    return rotation * slab * transpose(rotation)
end

function prism_traction(field, frame, point, shift)
    normal = prism_normal(frame, point)
    x, y, z = local_position(frame, point - 1.0e-5 * normal)
    τξξ = interp3(field.xci[1], field.xci[2], field.xci[3], field.τxx, x, y, z)
    τηη = interp3(field.xci[1], field.xci[2], field.xci[3], field.τyy, x, y, z)
    τss = interp3(field.xci[1], field.xci[2], field.xci[3], field.τzz, x, y, z)
    τξη = interp3(field.xvi[1], field.xvi[2], field.xci[3], field.τxy, x, y, z)
    τηs = interp3(field.xci[1], field.xvi[2], field.xvi[3], field.τyz, x, y, z)
    τξs = interp3(field.xvi[1], field.xci[2], field.xvi[3], field.τxz, x, y, z)
    pressure = interp3(field.xci[1], field.xci[2], field.xci[3], field.P, x, y, z) - shift
    stress = geographic_stress(τξξ, τηη, τss, τξη, τηs, τξs, frame)
    tx = (stress[1, 1] - pressure) * normal[1] + stress[1, 2] * normal[2] + stress[1, 3] * normal[3]
    ty = stress[2, 1] * normal[1] + (stress[2, 2] - pressure) * normal[2] + stress[2, 3] * normal[3]
    tz = stress[3, 1] * normal[1] + stress[3, 2] * normal[2] + (stress[3, 3] - pressure) * normal[3]
    return -tx, -ty, -tz
end

function prism_interior(field, frame, point)
    x, y, z = local_position(frame, point)
    along, across, strike = velocity_at(field, x, y, z)
    return geographic_velocity(frame, along, across, strike)
end

function prism_exchange(outer, coordinates, geometry, frame, rheology, phases, ni, lengths)
    parentmodule(@__MODULE__).APPLY_3D[] = apply_box!
    _, _, xi_vx, xi_vy, xi_vz = staggered_axes(ni, lengths)
    cache = HexCache(outer)
    bcx = zeros(length.(xi_vx))
    bcy = zeros(length.(xi_vy))
    bcz = zeros(length.(xi_vz))
    fill_prism_boundary!(bcx, xi_vx, cache, frame, lengths, 1)
    fill_prism_boundary!(bcy, xi_vy, cache, frame, lengths, 2)
    fill_prism_boundary!(bcz, xi_vz, cache, frame, lengths, 3)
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
    shift = prism_pressure_shift(field, cache, frame, geometry.pin)
    proposed = Float64[]
    for cell in coordinates
        for point in cell
            tx, ty, tz = prism_traction(field, frame, point, shift)
            push!(proposed, tx, ty, tz)
        end
    end
    return proposed, point -> prism_interior(field, frame, point)
end

function prism_main(;
        nξ = 8,
        nη = 4,
        n_strike = 4,
        n_out = 3,
        angle = 45.0,
        maxiter = 20,
        ω = 0.5,
        verbose = true,
        output = nothing,
        log = nothing,
    )
    (iseven(nξ) && iseven(nη) && nξ >= 4 && nη >= 4 && n_strike >= 4) ||
        error("nξ and nη must be even and every JustRelax direction needs at least four cells")
    WARM[] = nothing
    BOUNDARY[] = nothing
    rheology = nothing
    frame = prism_split(; nξ = nξ, nη = nη, n_out = n_out, n_strike = n_strike, angle = angle).frame
    rheology = prism_rheology(frame)
    ni = (nξ, nη, n_strike)
    lengths = (2 * frame.a, 2 * frame.b, 1.0)
    phases = PhaseRatios(backend_JP, 2, ni)
    fill_box_phases!(phases, ni)
    result = couple_prism_exchange(;
        nξ = nξ, nη = nη, n_out = n_out, n_strike = n_strike, angle = angle,
        maxiter = maxiter, ω = ω, verbose = verbose,
        exchange = (outer, coordinates, geometry) ->
            prism_exchange(outer, coordinates, geometry, frame, rheology, phases, ni, lengths),
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = hex_velocity(HexCache(result.monolithic), center)
    coupled = result.interior_velocity(center)
    @printf("iterations = %d\n", result.iterations)
    @printf("|ΔV|/|V| = %.3e\n", result.velocity_error)
    @printf(
        "center Vz monolithic = %.6e  JustRelax = %.6e\n", monolithic[3], coupled[3],
    )
    coupled[3] < 0 || error("JustRelax center Vz is not downward: $(coupled[3])")
    result.velocity_error < 0.50 ||
        error("velocity error is not a discretization gap: $(result.velocity_error)")
    return result
end

const couple_justrelax_prism_3d = prism_main

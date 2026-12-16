# Inertial momentum balance, checked the way JustRelax checks it.
# Couette: a viscous fluid starts at rest and the top plate moves at U.
# SH wave: a standing elastic shear wave, the seismic case (LaMEM t39).
using Gridap

function couette_analytic(y, t; U, H, ν, nterms = 80)
    value = y / H
    for n in 1:nterms
        value += (2 / π) * ((-1)^n / n) * sin(n * π * y / H) * exp(-(n * π)^2 * ν * t / H^2)
    end
    return U * value
end

function couette_error(; inertia, ny = 32, nsteps = 10)
    H = 1.0
    η = 1.0
    ρ = 1.0
    ν = η / ρ
    U = 1.0
    dt = 0.01
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = ρ),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = η),)),
    )
    # Periodic sides, so only the plates carry Dirichlet data. Prescribing the
    # transient profile on the sides would hide a missing inertia term.
    model = CartesianDiscreteModel((0.0, 1.0, 0.0, H), (4, ny); isperiodic = (true, false))
    plates(x) = VectorValue(x[2] > H / 2 ? U : 0.0, 0.0)
    problem = StokesProblem(
        model, (material,), _ -> 1, plates;
        dt = dt, inertia = inertia,
    )
    for _ in 1:nsteps
        solve_stokes!(problem)
    end
    t = nsteps * dt
    ys = [(i + 0.5) / ny for i in 0:(ny - 1)]
    worst = 0.0
    for y in ys
        got = sample_velocity(problem, (0.5, y))[1]
        worst = max(worst, abs(got - couette_analytic(y, t; U = U, H = H, ν = ν)))
    end
    mid_y = ys[argmin(abs.(ys .- 0.5))]
    mid = sample_velocity(problem, (0.5, mid_y))[1]
    return (error = worst / U, mid = mid, t = t)
end

# Homogeneous elastic standing SH wave. vx(y,t) = V0 sin(k y) cos(ω t).
const SH_ρ = 3000.0
const SH_μ = 3.0e10
const SH_H = 1000.0
const SH_V0 = 1.0e-4
const SH_Vs = sqrt(SH_μ / SH_ρ)
const SH_k = π / SH_H
const SH_ω = SH_Vs * SH_k
const SH_T = 2π / SH_ω
const SH_η = 1.0e20

shwave_vx(y, t) = SH_V0 * sin(SH_k * y) * cos(SH_ω * t)
shwave_ux(y, t) = (SH_V0 / SH_ω) * sin(SH_k * y) * sin(SH_ω * t)
shwave_τ(y, t) = (SH_μ * SH_k * SH_V0 / SH_ω) * cos(SH_k * y) * sin(SH_ω * t)

function _rms(values)
    return sqrt(sum(abs2, values) / length(values))
end

function shwave_error(; ny, nstep, inertia = true)
    dt = (SH_T / 8) / nstep
    width = 250.0
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = SH_ρ),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((
            LinearViscous(; η = SH_η),
            ConstantElasticity(; G = SH_μ),
        )),
    )
    model = CartesianDiscreteModel((0.0, width, 0.0, SH_H), (4, ny); isperiodic = (true, false))
    initial(x) = VectorValue(shwave_vx(x[2], 0.0), 0.0)
    # Top and bottom are at rest for the whole period. The wave lives in the interior.
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = dt, inertia = inertia,
    )
    inertia && set_initial_velocity!(problem, initial)
    ys = [(i + 0.5) * SH_H / ny for i in 0:(ny - 1)]
    displacement = zeros(length(ys))
    t = 0.0
    for _ in 1:nstep
        solve_stokes!(problem)
        t += dt
        for i in eachindex(ys)
            displacement[i] += sample_velocity(problem, (width / 2, ys[i]))[1] * dt
        end
    end
    velocity = [sample_velocity(problem, (width / 2, y))[1] for y in ys]
    velocity_exact = shwave_vx.(ys, t)
    displacement_exact = shwave_ux.(ys, t)
    shear = Float64[]
    shear_exact = Float64[]
    normal = 0.0
    for (cell, points) in zip(problem.τ, problem.coords)
        for (value, point) in zip(cell, points)
            push!(shear, value[1, 2])
            push!(shear_exact, shwave_τ(point[2], t))
            normal = max(normal, abs(value[1, 1]), abs(value[2, 2]))
        end
    end
    vertical = maximum(abs(sample_velocity(problem, (width / 2, y))[2]) for y in ys)
    pressure = maximum(abs, sample_pressure(problem, (width / 2, y)) for y in ys)
    return (
        vx = _rms(velocity .- velocity_exact) / SH_V0,
        ux = _rms(displacement .- displacement_exact) / (SH_V0 / SH_ω),
        tx = _rms(shear .- shear_exact) / (SH_μ * SH_k * SH_V0 / SH_ω),
        normal = normal,
        vertical = vertical,
        pressure = pressure,
    )
end

@testset "inertial Couette" begin
    lagged = couette_error(; inertia = true)
    frozen = couette_error(; inertia = false)
    println("Couette Fo=0.1  inertial error ", lagged.error, " mid ", lagged.mid, "  Stokes mid ", frozen.mid)
    @test lagged.t ≈ 0.1
    @test couette_analytic(0.5, lagged.t; U = 1.0, H = 1.0, ν = 1.0) < 0.5
    @test lagged.mid < 0.4
    @test lagged.error < 0.05
    @test frozen.mid > 0.45
end

@testset "inertial standing SH wave" begin
    coarse = shwave_error(; ny = 8, nstep = 8)
    fine = shwave_error(; ny = 32, nstep = 16)
    quasi_static = shwave_error(; ny = 8, nstep = 8, inertia = false)
    println("SH wave fine ", fine, " coarse ", coarse, " quasi-static ", quasi_static)
    @test fine.vertical < 1.0e-8 * SH_V0
    @test fine.pressure < 1.0e-4 * (SH_μ * SH_k * SH_V0 / SH_ω)
    @test fine.normal < 1.0e-4 * (SH_μ * SH_k * SH_V0 / SH_ω)
    @test fine.vx < 0.05
    @test fine.ux < 0.08
    @test fine.tx < 0.05
    @test coarse.tx > fine.tx
    @test quasi_static.vx > 0.2
end

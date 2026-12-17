using Test
using FEM_VES
using GeoParams

@testset "phase properties" begin
    viscous = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 3.0),
        Gravity = ConstantGravity(; g = 2.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 4.0),)),
    )
    phase = PhaseProperties(viscous)
    @test phase.ρ == 3.0
    @test phase.η == 4.0
    @test phase.g == 2.0
    @test isinf(phase.G)

    elastic = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(
            (
                LinearViscous(; η = 5.0),
                ConstantElasticity(; G = 7.0),
            )
        ),
    )
    @test PhaseProperties(elastic).G == 7.0
    @test effective_viscosity(5.0, 7.0, 0.5) ≈ 5.0 / (1 + 5.0 / (7.0 * 0.5))
    @test effective_viscosity(5.0, Inf, 0.5) == 5.0
end

@testset "Maxwell simple shear" begin
    dt = 0.01
    εdot = 1.0
    η = 1.0
    G = 1.0
    problem = maxwell_simple_shear(; n = 4, dt = dt, η = η, G = G, εdot = εdot)
    solve_stokes!(problem)
    η_ve = effective_viscosity(η, G, dt)
    @test mean_stress(problem, 1, 2) ≈ 2 * η_ve * εdot rtol = 1.0e-8
    @test abs(mean_stress(problem, 1, 1)) < 1.0e-8
    @test abs(mean_stress(problem, 2, 2)) < 1.0e-8

    steps = 100
    for _ in 2:steps
        solve_stokes!(problem)
    end
    exact = maxwell_shear_stress(steps * dt; εdot = εdot, η = η, G = G)
    @test mean_stress(problem, 1, 2) ≈ exact rtol = 1.0e-2
    @test_throws ArgumentError solve_stokes!(problem; backend = :petsc)
    @test_throws ArgumentError solve_stokes!(problem; backend = :unknown)
end

@testset "sinking inclusion" begin
    v16 = let problem = sinking_inclusion(; n = 16, G = Inf)
        solve_stokes!(problem)
        sample_velocity(problem, (0.5, 0.5))[2]
    end
    v32 = let problem = sinking_inclusion(; n = 32, G = Inf)
        solve_stokes!(problem)
        sample_velocity(problem, (0.5, 0.5))[2]
    end
    @test v16 < 0
    @test v32 < 0
    @test abs(v16 - v32) / abs(v32) < 0.05

    maxwell = sinking_inclusion(; n = 16, dt = 0.25, G = 1.0)
    vy = 0.0
    for _ in 1:20
        solve_stokes!(maxwell)
        vy = sample_velocity(maxwell, (0.5, 0.5))[2]
    end
    @test vy < 0
    @test abs(vy - v16) / abs(v16) < 0.05
end

@testset "rectangle coupling" begin
    coupling = solve_rectangle_coupling(; n = 16, maxiter = 15)
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.02
    @test abs(coupled - monolithic) / abs(monolithic) < 0.02
end

include("brick_coupling.jl")
include("prism_coupling.jl")
include("rotated_coupling.jl")
include("free_surface.jl")
include("surface_layers.jl")
include("inertia.jl")
include("plasticity.jl")
include("ratestate.jl")
include("graded_mesh.jl")

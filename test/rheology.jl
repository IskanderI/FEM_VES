@testset "live creep viscosity" begin
    dislocation = DislocationCreep(;
        n = 3.5, A = 1.0e-16, E = 530.0e3, V = 15.0e-6, Apparatus = Invariant,
    )
    diffusion = DiffusionCreep(;
        n = 1.0, A = 1.0e-20, E = 375.0e3, V = 6.0e-6, d = 1.0e-3, Apparatus = Invariant,
    )
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 3300.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((dislocation, diffusion, ConstantElasticity(; G = 30.0e9))),
    )
    @test live_creep(material)
    args_T = 1600.0
    η = creep_viscosity(material, 1.0e-15; T = args_T, P = 1.0e9)
    η_geo = float(compute_viscosity_εII(material, 1.0e-15, (; T = args_T, P = 1.0e9)))
    @test η ≈ η_geo
    η_fast = creep_viscosity(material, 1.0e-14; T = args_T, P = 1.0e9)
    @test η_fast < η
    η_hot = creep_viscosity(material, 1.0e-15; T = 1700.0, P = 1.0e9)
    @test η_hot < η

    linear = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 4.0),)),
    )
    @test !live_creep(linear)
    @test PhaseProperties(linear).η == 4.0
end

@testset "diffusion creep simple shear" begin
    η_target = 1.0
    # Choose A so that diffusion creep at T = 1 K, P = 0 is close to η_target.
    # The check is that the Stokes stress matches 2 η ε with the live viscosity.
    diffusion = DiffusionCreep(;
        n = 1.0, A = 1.0, E = 0.0, V = 0.0, d = 1.0, Apparatus = Invariant,
    )
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((diffusion,)),
    )
    dt = 1.0e6
    εdot = 1.0
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (4, 4))
    udiri(x) = VectorValue(2 * εdot * (x[2] - 0.5), 0.0)
    problem = StokesProblem(
        model, (material,), _ -> 1, udiri; dt = dt, T_ref = 1.0,
    )
    @test problem.creep
    solve_stokes!(problem)
    η = creep_viscosity(material, εdot; T = 1.0, P = 0.0)
    @test mean_stress(problem, 1, 2) ≈ 2 * η * εdot rtol = 1.0e-6
end

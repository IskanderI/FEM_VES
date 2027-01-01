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

@testset "dislocation creep simple shear" begin
    dislocation = DislocationCreep(;
        n = 3.0, A = 1.0, E = 0.0, V = 0.0, Apparatus = Invariant,
    )
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((dislocation,)),
    )
    dt = 1.0e6
    εdot = 1.0
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (4, 4))
    udiri(x) = VectorValue(2 * εdot * (x[2] - 0.5), 0.0)
    problem = StokesProblem(
        model, (material,), _ -> 1, udiri;
        dt = dt, T_ref = 1.0, viscosity_cutoff = (0.05, 10.0),
    )
    solve_stokes!(problem; picard_maxit = 40)
    η = creep_viscosity(material, εdot; T = 1.0, P = 0.0)
    @test mean_stress(problem, 1, 2) ≈ 2 * η * εdot rtol = 1.0e-4
end

@testset "creep with Drucker-Prager" begin
    dislocation = DislocationCreep(;
        n = 1.0, A = 1.0, E = 0.0, V = 0.0, Apparatus = Invariant,
    )
    weak = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((
            dislocation,
            DruckerPrager_regularised(; C = 0.2, ϕ = 0.0, η_vp = 1.0e-2, Ψ = 0.0),
        )),
    )
    strong = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((
            dislocation,
            DruckerPrager_regularised(; C = 50.0, ϕ = 0.0, η_vp = 1.0e-2, Ψ = 0.0),
        )),
    )
    dt = 1.0e6
    εdot = 1.0
    udiri(x) = VectorValue(2 * εdot * (x[2] - 0.5), 0.0)
    yielded = StokesProblem(
        cartesian_box((0.0, 1.0, 0.0, 1.0), (4, 4)), (weak,), _ -> 1, udiri; dt, T_ref = 1.0,
    )
    held = StokesProblem(
        cartesian_box((0.0, 1.0, 0.0, 1.0), (4, 4)), (strong,), _ -> 1, udiri; dt, T_ref = 1.0,
    )
    @test yielded.creep && yielded.plastic
    solve_stokes!(yielded)
    solve_stokes!(held)
    η = creep_viscosity(weak, εdot; T = 1.0, P = 0.0)
    @test abs(mean_stress(yielded, 1, 2)) < 0.5 * 2 * η * εdot
    @test mean_stress(held, 1, 2) ≈ 2 * η * εdot rtol = 1.0e-4
end

@testset "live subduction viscosity" begin
    material = subduction_live_material(5)
    @test live_creep(material)
    @test PhaseProperties(material; T_ref = 1573.0).plastic
    T = 1300.0
    P = 3300.0 * 9.81 * 80.0e3
    η_geo = creep_viscosity(material, 1.0e-15; T = T + 273.0, P)
    η_paper = subduction_viscosity(5, T, P; εdot = 1.0e-15)
    @test η_geo ≈ η_paper rtol = 0.05
    ρ_hot = material_density(material; T = 1673.0, P = 0.0)
    ρ_cold = material_density(material; T = 1473.0, P = 0.0)
    @test ρ_hot < ρ_cold
end

@testset "live subduction materials first Stokes step" begin
    materials = (subduction_live_material(5), subduction_live_material(6))
    model = cartesian_box((0.0, 1.0e6, -4.0e5, 0.0), (8, 8))
    tags, masks = tag_box_free_slip!(model)
    phase_at(x) = x[2] > -8.0e4 ? 1 : 2
    problem = StokesProblem(
        model, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 1000 * 365.25 * 24 * 3600,
        dirichlet_tags = tags,
        dirichlet_masks = masks,
        viscosity_cutoff = (1.0e18, 1.0e26),
        T_ref = 1573.0,
        temperature = (;
            initial = x -> 1573.0 + 0.4 * (-x[2]),
            dirichlet = x -> 1573.0 + 0.4 * (-x[2]),
            tags,
        ),
    )
    @test problem.creep && problem.plastic
    @test problem.thermal !== nothing
    solve_stokes!(problem; picard_maxit = 40, commit = false)
    @test isfinite(sample_velocity(problem, (5.0e5, -2.0e5))[2])
    @test isfinite(sample_pressure(problem, (5.0e5, -2.0e5)))
end


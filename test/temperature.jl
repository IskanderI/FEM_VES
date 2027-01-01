@testset "linear temperature profile" begin
    material = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 1.0, α = 0.0, β = 0.0, T0 = 0.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        Conductivity = ConstantConductivity(; k = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (8, 8))
    udiri(x) = VectorValue(0.0, 0.0)
    problem = StokesProblem(
        model, (material,), _ -> 1, udiri;
        dt = 0.1,
        temperature = (;
            initial = x -> x[2],
            dirichlet = x -> x[2],
            tags = "boundary",
        ),
    )
    solve_stokes!(problem)
    @test problem.thermal.Th(VectorValue(0.5, 0.25)) ≈ 0.25 atol = 1.0e-6
    @test problem.thermal.Th(VectorValue(0.5, 0.75)) ≈ 0.75 atol = 1.0e-6
end

@testset "hot rock is lighter" begin
    material = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 2.0, α = 0.1, β = 0.0, T0 = 0.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        Conductivity = ConstantConductivity(; k = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (6, 6))
    tags, masks = tag_box_free_slip!(model)
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 0.05, dirichlet_tags = tags, dirichlet_masks = masks,
        temperature = x -> x[2],
    )
    ρ_hot = compute_density(material, (; T = 1.0, P = 0.0))
    ρ_cold = compute_density(material, (; T = 0.0, P = 0.0))
    @test ρ_hot < ρ_cold
    @test problem.ρ_field !== nothing
    solve_stokes!(problem)
    @test problem.thermal.Th !== nothing
    @test sample_velocity(problem, (0.5, 0.5))[2] < 0
    @test sample_velocity(problem, (0.15, 0.5))[2] > sample_velocity(problem, (0.5, 0.5))[2]
end

@testset "short thermal convection" begin
    material = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 3300.0, α = 3.0e-5, β = 0.0, T0 = 1600.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology((
            DislocationCreep(;
                n = 3.5, A = 1.0e-16, E = 530.0e3, V = 15.0e-6, Apparatus = Invariant,
            ),
            DiffusionCreep(;
                n = 1.0, A = 1.0e-20, E = 375.0e3, V = 6.0e-6, d = 1.0e-3, Apparatus = Invariant,
            ),
        )),
        Conductivity = ConstantConductivity(; k = 3.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1050.0),
    )
    model = cartesian_box((0.0, 1.0e6, 0.0, 1.0e6), (8, 8))
    tags, masks = tag_box_free_slip!(model)
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0e10,
        dirichlet_tags = tags,
        dirichlet_masks = masks,
        viscosity_cutoff = (1.0e18, 1.0e26),
        temperature = (;
            initial = x -> 1600.0 - 500.0 * (x[2] / 1.0e6) + 20.0 * cos(2π * x[1] / 1.0e6),
            dirichlet = x -> 1600.0 - 500.0 * (x[2] / 1.0e6),
            tags = tags,
        ),
    )
    T0 = problem.thermal.Th(VectorValue(5.0e5, 5.0e5))
    solve_stokes!(problem)
    T1 = problem.thermal.Th(VectorValue(5.0e5, 5.0e5))
    @test abs(T1 - T0) < 50.0
    @test sample_velocity(problem, (5.0e5, 5.0e5))[2] < 0
end

@testset "PETSc temperature keeps a linear profile" begin
    material = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 1.0, α = 0.0, β = 0.0, T0 = 0.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        Conductivity = ConstantConductivity(; k = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (6, 6))
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 0.05,
        temperature = (;
            initial = x -> x[2],
            dirichlet = x -> x[2],
            tags = "boundary",
        ),
    )
    solve_temperature!(problem)
    @test problem.thermal.Th(VectorValue(0.5, 0.3)) ≈ 0.3 atol = 1.0e-6
end


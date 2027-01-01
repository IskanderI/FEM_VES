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
end

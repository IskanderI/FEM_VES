@testset "3D lid ALE" begin
    mesh = prism_surface_layers(; nξ = 4, nη = 2, n_out = 2, n_strike = 2, layers = 2)
    problem = prism_surface_inclusion(mesh)
    enable_ale!(problem; base_y = mesh.base_z)
    coords0 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    body = [i for (i, point) in enumerate(coords0) if point[3] <= mesh.base_z + 1.0e-8]
    lid = [i for (i, point) in enumerate(coords0) if point[3] > mesh.base_z + 1.0e-8]
    solve_stokes!(problem)
    coords1 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    @test all(coords1[i] == coords0[i] for i in body)
    @test any(coords1[i] != coords0[i] for i in lid)
    @test all(abs(coords1[i][1]) <= 1.0e-8 || abs(coords1[i][1] - 1) <= 1.0e-8 ||
        abs(coords1[i][2]) <= 1.0e-8 || abs(coords1[i][2] - 1) <= 1.0e-8 ||
        coords1[i][3] > mesh.base_z - 1.0e-8 for i in lid)
end

@testset "whole-mesh free surface" begin
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
    )
    inclusion = SetMaterialParams(;
        Phase = 2,
        Density = ConstantDensity(; ρ = 2.0),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (8, 8))
    tag_free_surface!(model)
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.35)^2 <= 0.12^2 ? 2 : 1
    problem = StokesProblem(
        model, (material, inclusion), phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 0.05, degree = 4, zero_pressure_mean = false,
    )
    enable_ale!(problem; whole_mesh = true)
    coords0 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    top0 = maximum(point[2] for point in coords0)
    solve_stokes!(problem)
    coords1 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    @test any(abs(coords1[i][2] - coords0[i][2]) > 1.0e-8 for i in eachindex(coords0) if coords0[i][2] > 0.9)
    @test all(abs(coords1[i][2] - coords0[i][2]) <= 1.0e-10 for i in eachindex(coords0) if coords0[i][2] <= 1.0e-8)
    @test all(abs(coords1[i][1]) <= 1.0e-8 for i in eachindex(coords0) if abs(coords0[i][1]) <= 1.0e-8)
    crest = maximum(point[2] for point in coords1 if abs(point[1] - 0.5) < 0.08)
    @test crest < top0
end

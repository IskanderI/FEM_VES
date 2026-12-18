using Test
using FEM_VES
using GeoParams
using Gridap.Geometry: get_node_coordinates

@testset "graded fault mesh" begin
    y = fault_graded_vertices(-150.0e3, 0.0, -75.0e3, 1000.0; ratio = 2.0)
    dy = diff(y)
    fault = findfirst(value -> value ≈ -75.0e3, y)
    @test y[1] ≈ -150.0e3
    @test y[end] ≈ 0.0
    @test dy[fault - 1] ≈ 1000.0
    @test dy[fault] ≈ 1000.0
    grown = [2.0, 4.0, 8.0, 16.0, 32.0] .* 1000.0
    @test dy[(fault - 1 - length(grown)):(fault - 2)] ≈ reverse(grown)
    @test dy[(fault + 1):(fault + length(grown))] ≈ grown
    @test dy[1] ≈ 12.0e3
    @test dy[end] ≈ 12.0e3
    @test all(dy .> 0)

    problem = herrendorfer_simple_shear(;
        n = 150, degree = 2, Wf = 1000.0, cell_ratio = 2.0, h_fault = 1000.0,
    )
    nodes = vec(collect(get_node_coordinates(problem.model)))
    ys = sort(unique(map(point -> point[2], nodes)))
    xs = sort(unique(map(point -> point[1], nodes)))
    @test ys ≈ y
    @test length(xs) - 1 == 150
    @test xs[2] - xs[1] ≈ 1000.0
    @test float(rate_state_element(problem.composites[2]).D.val) ≈ 1000.0

    small = herrendorfer_simple_shear(;
        n = 4, degree = 2, Wf = 1000.0, cell_ratio = 2.0, h_fault = 1000.0,
        inertia = true, dt = 500.0,
    )
    solve_stokes!(small)
    @test mean_stress(small, 1, 2) ≈ 0.4 rtol = 1.0e-3
end

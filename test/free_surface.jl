# Open top on the unit square. The rotated rectangle stays in the middle.
# A uniform body has the exact rest state p = ρ g (1 - y). The heavy rectangle
# then subsides the free surface, which a closed lid does not allow.
#
#   julia --project=. test/free_surface.jl

using Test
using FEM_VES
using GeoParams
using Gridap

function _uniform_box(model)
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
    )
    tag_free_surface!(model)
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
    solve_stokes!(problem)
    velocity = 0.0
    pressure = 0.0
    for (x, y) in ((0.5, 0.5), (0.25, 0.25), (0.5, 0.75), (0.8, 0.2))
        value = sample_velocity(problem, (x, y))
        velocity = max(velocity, sqrt(value ⋅ value))
        pressure = max(pressure, abs(sample_pressure(problem, (x, y)) - (1 - y)))
    end
    return velocity, pressure
end

@testset "free surface lithostatic" begin
    velocity, pressure = _uniform_box(cartesian_box((0.0, 1.0, 0.0, 1.0), (8, 8)))
    @test velocity < 1.0e-10
    @test pressure < 1.0e-10

    rotated = rotated_split(; nξ = 8, nη = 4, n_out = 3)
    velocity, pressure = _uniform_box(rotated.model)
    @test velocity < 1.0e-8
    @test pressure < 1.0e-8
end

@testset "free surface over rotated block" begin
    closed = rotated_inclusion()
    solve_stokes!(closed)
    opened = rotated_inclusion(; free_surface = true)
    solve_stokes!(opened)
    closed_center = sample_velocity(closed, (0.5, 0.5))[2]
    open_center = sample_velocity(opened, (0.5, 0.5))[2]
    closed_top = sample_velocity(closed, (0.5, 0.95))[2]
    open_top = sample_velocity(opened, (0.5, 0.95))[2]
    @test closed_center < 0
    @test open_center < closed_center
    @test open_top < -1.0e-3
    @test closed_top > -5.0e-4
end

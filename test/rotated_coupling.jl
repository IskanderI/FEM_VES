# Rotated rectangle, body-fitted on both sides of the cut, against one solve of
# that same mesh. Positive angles point northeast and negative angles point
# southeast.
#
#   julia --project=. test/rotated_coupling.jl

using Test
using FEM_VES

@testset "rotated mesh" begin
    s = sin(π / 4)
    northeast = rotated_split()
    @test northeast.frame.ex[1] ≈ s
    @test northeast.frame.ex[2] ≈ s
    southeast = rotated_split(; angle = -45)
    @test southeast.frame.ex[1] ≈ s
    @test southeast.frame.ex[2] ≈ -s
    for angle in (-135, -30, 30, 135, 225)
        rotated_split(; angle = angle)
    end
    @test_throws ArgumentError rotated_split(; angle = 0)
    @test_throws ArgumentError rotated_split(; angle = 90)
    @test_throws ArgumentError rotated_split(; half_length = 0.6)
end

function _coupling_matches(; angle)
    coupling = solve_rotated_coupling(; nξ = 8, nη = 4, n_out = 3, angle = angle, maxiter = 20)
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    @test monolithic < 0
    @test coupled < 0
    # The cut stress is one-sided, so this coarse mesh levels off near 5%.
    @test coupling.velocity_error < 0.08
    @test abs(coupled - monolithic) / abs(monolithic) < 0.02
    return coupling.velocity_error
end

@testset "rotated rectangle coupling" begin
    _coupling_matches(; angle = 45)
    _coupling_matches(; angle = -45)
end

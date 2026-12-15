# 45° rectangle, body-fitted on both sides of the cut, against one solve of
# that same mesh.
#
#   julia --project=. test/rotated_coupling.jl

using Test
using FEM_VES

@testset "rotated rectangle coupling" begin
    coupling = solve_rotated_coupling(; nξ = 8, nη = 4, n_out = 3, maxiter = 20)
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    @test monolithic < 0
    @test coupled < 0
    # The cut stress is one-sided, so this coarse mesh levels off near 5%.
    @test coupling.velocity_error < 0.08
    @test abs(coupled - monolithic) / abs(monolithic) < 0.02
end

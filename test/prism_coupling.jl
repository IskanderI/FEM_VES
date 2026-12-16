using Test
using Gridap
using FEM_VES
import FEM_VES: in_prism, HexCache, hex_velocity
using Printf

@testset "prism coupling" begin
    split = prism_split(; nξ = 4, nη = 2, n_out = 2, n_strike = 2)
    @test in_prism(split.frame, VectorValue(0.5, 0.5, 0.5))
    @test !in_prism(split.frame, VectorValue(0.1, 0.5, 0.1))
    coupling = solve_prism_coupling(;
        nξ = 8, nη = 4, n_out = 3, n_strike = 2, maxiter = 12, verbose = true,
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = hex_velocity(HexCache(coupling.monolithic), center)
    coupled = hex_velocity(HexCache(coupling.inner), center)
    @printf(
        "prism 8x4x2  iterations=%d  |ΔV|/|V|=%.3e  center Vz monolithic=%.6e  coupled=%.6e\n",
        coupling.iterations, coupling.velocity_error, monolithic[3], coupled[3],
    )
    @test monolithic[3] < 0
    @test coupled[3] < 0
    @test coupling.velocity_error < 0.10
    @test abs(coupled[3] - monolithic[3]) / abs(monolithic[3]) < 0.05
end

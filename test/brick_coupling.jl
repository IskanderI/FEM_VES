using Test
using FEM_VES
using Printf

@testset "brick coupling" begin
    coupling = solve_brick_coupling(; n = 4, maxiter = 15, verbose = true)
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5, 0.5))
    coupled = sample_velocity(coupling.inner, (0.5, 0.5, 0.5))
    @printf(
        "brick n=4  iterations=%d  |ΔV|/|V|=%.3e  center Vz monolithic=%.6e  coupled=%.6e\n",
        coupling.iterations, coupling.velocity_error, monolithic[3], coupled[3],
    )
    @test monolithic[3] < 0
    @test coupled[3] < 0
    @test coupling.velocity_error < 0.05
    @test abs(coupled[3] - monolithic[3]) / abs(monolithic[3]) < 0.05
end

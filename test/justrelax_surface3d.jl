# JustRelax inside the rotated prism with a surface_layers lid.
# Main `Pkg.test()` does not load JustRelax. Run this file with:
#
#   julia --project=environments/coupled test/justrelax_surface3d.jl

using Test
using FEM_VES
using JustRelax
using Gridap
import FEM_VES: HexCache, hex_velocity

@testset "JustRelax prism surface-layer coupling" begin
    coupling = couple_justrelax_surface(;
        dimension = 3, nξ = 8, nη = 4, n_out = 3, n_strike = 4, layers = 2,
        maxiter = 20, verbose = false,
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = hex_velocity(HexCache(coupling.monolithic), center)
    coupled = coupling.interior_velocity(center)
    lid = hex_velocity(HexCache(coupling.outer), VectorValue(0.5, 0.5, 1.05))
    lid_mono = hex_velocity(HexCache(coupling.monolithic), VectorValue(0.5, 0.5, 1.05))
    @test monolithic[3] < 0
    @test coupled[3] < 0
    @test coupling.velocity_error < 0.15
    @test abs(coupled[3] - monolithic[3]) / abs(monolithic[3]) < 0.12
    @test abs(lid[3] - lid_mono[3]) < 1.0e-3
end

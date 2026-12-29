# JustRelax inside the rotated inclusion with a surface_layers lid.
# Main `Pkg.test()` does not load JustRelax. Run this file with:
#
#   julia --project=environments/coupled test/justrelax_surface.jl

using Test
using FEM_VES
using JustRelax
using Gridap

@testset "JustRelax surface-layer coupling" begin
    coupling = couple_justrelax_surface(;
        nξ = 8, nη = 4, n_out = 3, layers = 4, maxiter = 20, verbose = false,
    )
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = coupling.interior_velocity(VectorValue(0.5, 0.5))[2]
    lid = sample_velocity(coupling.outer, (0.5, 1.05))[2]
    lid_mono = sample_velocity(coupling.monolithic, (0.5, 1.05))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.06
    @test abs(coupled - monolithic) / abs(monolithic) < 0.05
    @test abs(lid - lid_mono) < 5.0e-4
end

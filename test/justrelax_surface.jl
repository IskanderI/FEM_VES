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

@testset "cropped JustRelax surface-layer coupling" begin
    coupling = couple_justrelax_surface(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45,
        layers = 4, maxiter = 20, verbose = false,
    )
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = coupling.interior_velocity(VectorValue(0.5, 0.5))[2]
    lid = sample_velocity(coupling.outer, (0.5, 1.05))[2]
    lid_mono = sample_velocity(coupling.monolithic, (0.5, 1.05))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.12
    @test abs(coupled - monolithic) / abs(monolithic) < 0.08
    @test abs(lid - lid_mono) < 5.0e-4
    @test maximum(point[2] for point in Gridap.Geometry.get_node_coordinates(coupling.inner.model)) <=
        1 + 1.0e-8
end

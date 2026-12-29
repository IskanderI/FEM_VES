# 3D prism with a surface_layers lid. The inner block stops at the lid base.
#
#   julia --project=. test/prism_surface.jl

using Test
using Gridap
using FEM_VES
import FEM_VES: HexCache, hex_velocity

@testset "prism surface layers" begin
    mesh = prism_surface_layers(; nξ = 4, nη = 2, n_out = 2, n_strike = 2, layers = 2)
    coords = collect(Gridap.Geometry.get_node_coordinates(mesh.grid))
    @test maximum(point[3] for point in coords) > 1
    @test mesh.base_z == 1
    @test count(==(3), mesh.region) > 0
    @test count(==(1), mesh.region) > 0
    split = prism_surface_split(; nξ = 4, nη = 2, n_out = 2, n_strike = 2, layers = 2)
    outer_labels = Gridap.Geometry.get_face_labeling(split.outer)
    @test "free_surface" in outer_labels.tag_to_name
    @test "interface" in outer_labels.tag_to_name
    problem = prism_surface_inclusion(mesh)
    @test problem.phase_at((0.5, 0.5, 1.05)) == 1
    @test problem.phase_at((0.5, 0.5, 0.5)) == 2
end

@testset "cropped prism stops at the lid base" begin
    mesh = prism_surface_layers(;
        nξ = 4, nη = 4, n_out = 2, n_strike = 2, half_length = 0.45, half_width = 0.45,
        angle = 45, layers = 2,
    )
    @test maximum(point[2] for point in mesh.polygon) <= 1 + 1.0e-8
    @test length(mesh.polygon) > 4
    coords = collect(Gridap.Geometry.get_node_coordinates(mesh.grid))
    cells = Gridap.Geometry.get_cell_node_ids(mesh.grid)
    lid_inner = 0
    for cell in eachindex(mesh.region)
        ids = Int.(cells[cell])
        if mesh.region[cell] == 1
            @test all(coords[i][3] <= 1 + 1.0e-8 for i in ids)
        end
        mesh.region[cell] == 1 && mesh.surface_layer[cell] > 0 && (lid_inner += 1)
    end
    @test lid_inner == 0
    split = prism_surface_split(;
        nξ = 4, nη = 4, n_out = 2, n_strike = 2, half_length = 0.45, half_width = 0.45,
        angle = 45, layers = 2,
    )
    inner_coords = collect(Gridap.Geometry.get_node_coordinates(split.inner))
    @test all(point -> point[3] <= 1 + 1.0e-8, inner_coords)
    @test any(point -> abs(point[3] - 1) <= 1.0e-8, inner_coords)
    problem = prism_surface_inclusion(mesh)
    @test problem.phase_at((0.5, 0.5, 1.05)) == 1
    @test problem.phase_at((0.5, 0.5, 0.5)) == 2
end

@testset "prism surface-layer coupling" begin
    coupling = solve_prism_surface_coupling(;
        nξ = 4, nη = 2, n_out = 2, n_strike = 2, layers = 2, maxiter = 20, verbose = false,
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = hex_velocity(HexCache(coupling.monolithic), center)
    coupled = hex_velocity(HexCache(coupling.inner), center)
    lid = hex_velocity(HexCache(coupling.outer), VectorValue(0.5, 0.5, 1.05))
    lid_mono = hex_velocity(HexCache(coupling.monolithic), VectorValue(0.5, 0.5, 1.05))
    @test monolithic[3] < 0
    @test coupled[3] < 0
    @test coupling.velocity_error < 0.10
    @test abs(lid[3] - lid_mono[3]) < 5.0e-4
end

@testset "cropped prism surface-layer coupling" begin
    coupling = solve_prism_surface_coupling(;
        nξ = 4, nη = 4, n_out = 2, n_strike = 2, half_length = 0.45, half_width = 0.45,
        angle = 45, layers = 2, maxiter = 20, verbose = false,
    )
    center = VectorValue(0.5, 0.5, 0.5)
    monolithic = hex_velocity(HexCache(coupling.monolithic), center)
    coupled = hex_velocity(HexCache(coupling.inner), center)
    lid = hex_velocity(HexCache(coupling.outer), VectorValue(0.5, 0.5, 1.05))
    lid_mono = hex_velocity(HexCache(coupling.monolithic), VectorValue(0.5, 0.5, 1.05))
    @test monolithic[3] < 0
    @test coupled[3] < 0
    @test coupling.velocity_error < 0.15
    @test abs(lid[3] - lid_mono[3]) < 1.0e-3
    @test maximum(point[3] for point in Gridap.Geometry.get_node_coordinates(coupling.inner.model)) <=
        1 + 1.0e-8
end

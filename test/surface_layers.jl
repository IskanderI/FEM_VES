# Conforming lid on the rotated box. The rectangle and the frame stay the
# rotated_split mesh; ten layers are welded to y = 1 and thin toward a mound.
#
#   julia --project=. test/surface_layers.jl

using Test
using FEM_VES
import Gridap

function _mean_thickness(mesh, coords, cells, layer)
    total = 0.0
    count = 0
    for cell in eachindex(mesh.surface_layer)
        mesh.surface_layer[cell] == layer || continue
        id = cells[cell]
        y0 = coords[id[1]][2]
        y1 = coords[id[2]][2]
        y3 = coords[id[3]][2]
        y2 = coords[id[4]][2]
        total += 0.5 * (y2 + y3 - y0 - y1)
        count += 1
    end
    return total / count
end

@testset "surface layers" begin
    mesh = rotated_surface_layers()
    coords = collect(Gridap.Geometry.get_node_coordinates(mesh.grid))
    cells = Gridap.Geometry.get_cell_node_ids(mesh.grid)
    n_top = count(==(1), mesh.surface_layer)
    @test n_top > 0
    @test all(layer -> count(==(layer), mesh.surface_layer) == n_top, 1:10)
    @test count(==(3), mesh.region) == 10 * n_top
    @test count(==(1), mesh.region) > 0
    @test count(==(2), mesh.region) > 0
    @test _mean_thickness(mesh, coords, cells, 10) / _mean_thickness(mesh, coords, cells, 1) ≈ 4 atol =
        1.0e-8
    frame_nodes = Set{Int}()
    lid_nodes = Set{Int}()
    for cell in eachindex(mesh.region)
        ids = Int.(cells[cell])
        if mesh.region[cell] == 2
            union!(frame_nodes, ids)
        end
        if mesh.surface_layer[cell] == 10
            union!(lid_nodes, ids)
        end
    end
    @test !isempty(intersect(frame_nodes, lid_nodes))
    peak = argmax(point -> point[2], coords)
    @test abs(peak[1] - 0.5) < 0.05
    @test peak[2] > 1.13
    left = maximum(point[2] for point in coords if abs(point[1]) <= 1.0e-8)
    @test left ≈ 1.1 atol = 1.0e-8
end

function _on_mound(point; band = 0.1, amplitude = 0.04)
    height = 1 + band + amplitude * sin(π * point[1])^2
    return abs(point[2] - height) <= 1.0e-8
end

function _free_surface_edges(model)
    labels = Gridap.Geometry.get_face_labeling(model)
    tag = Gridap.Geometry.get_tag_from_name(labels, "free_surface")
    entities = labels.tag_to_entities[tag]
    topo = Gridap.Geometry.get_grid_topology(model)
    vertices = Gridap.Geometry.get_faces(topo, 1, 0)
    face_entity = labels.d_to_dface_to_entity[2]
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    edges = Tuple{Int, Int}[]
    for face in 1:Gridap.Geometry.num_faces(topo, 1)
        face_entity[face] in entities || continue
        verts = vertices[face]
        push!(edges, (Int(verts[1]), Int(verts[2])))
    end
    return edges, coords
end

@testset "free surface is the top layer" begin
    mesh = rotated_surface_layers(; nξ = 8, nη = 4, n_out = 3)
    problem = rotated_surface_inclusion(mesh)
    edges, coords = _free_surface_edges(problem.model)
    @test length(edges) == count(==(1), mesh.surface_layer)
    @test all(edges) do (left, right)
        return _on_mound(coords[left]) && _on_mound(coords[right])
    end
    solve_stokes!(problem)
    center = sample_velocity(problem, (0.5, 0.5))
    crest = sample_velocity(problem, (0.5, 1.05))
    wall = sample_velocity(problem, (0.0, 0.5))
    @test center[2] < 0
    @test crest[2] < -1.0e-4
    @test sqrt(wall[1]^2 + wall[2]^2) < 1.0e-10
end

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

@testset "ALE moves only the surface_layers lid" begin
    mesh = rotated_surface_layers(; nξ = 8, nη = 4, n_out = 3)
    @test mesh.base_y == 1.0
    problem = rotated_surface_inclusion(mesh)
    labels = Gridap.Geometry.get_face_labeling(problem.model)
    @test "surface_layers" in labels.tag_to_name
    enable_ale!(problem)
    coords0 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    body = [i for (i, point) in enumerate(coords0) if point[2] <= 1.0 + 1.0e-8]
    lid = [i for (i, point) in enumerate(coords0) if point[2] > 1.0 + 1.0e-8]
    crest0 = maximum(point[2] for point in coords0)
    mid = argmin(i -> abs(coords0[i][1] - 0.5) + abs(coords0[i][2] - 1.05), lid)
    solve_stokes!(problem; commit = false)
    coords_frozen = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    @test coords_frozen == coords0
    solve_stokes!(problem)
    coords1 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    @test all(coords1[i] == coords0[i] for i in body)
    @test any(coords1[i] != coords0[i] for i in lid)
    @test maximum(point[2] for point in coords1) < crest0
    left = maximum(point[2] for point in coords1 if abs(point[1]) <= 1.0e-8)
    right = maximum(point[2] for point in coords1 if abs(point[1] - 1) <= 1.0e-8)
    @test all(abs(coords1[i][1]) <= 1.0e-8 for i in eachindex(coords0) if abs(coords0[i][1]) <= 1.0e-8)
    @test all(abs(coords1[i][1] - 1) <= 1.0e-8 for i in eachindex(coords0) if abs(coords0[i][1] - 1) <= 1.0e-8)
    @test left <= 1.1 + 1.0e-8
    @test right <= 1.1 + 1.0e-8
    @test surface_height(problem, 0.5) < crest0
    @test coords1[mid] != coords0[mid]
    @test coords1[mid][2] > 1.0
    cells = Gridap.Geometry.get_cell_node_ids(problem.model)
    for ids in cells
        bl, br, tl, tr = coords1[Int(ids[1])], coords1[Int(ids[2])], coords1[Int(ids[3])], coords1[Int(ids[4])]
        area = (br[1] - bl[1]) * (tr[2] - bl[2]) - (br[2] - bl[2]) * (tr[1] - bl[1]) +
            (tr[1] - bl[1]) * (tl[2] - bl[2]) - (tr[2] - bl[2]) * (tl[1] - bl[1])
        @test area > 0
    end
    crest1 = maximum(point[2] for point in coords1)
    solve_stokes!(problem)
    coords2 = collect(Gridap.Geometry.get_node_coordinates(problem.model))
    @test all(coords2[i] == coords0[i] for i in body)
    @test maximum(point[2] for point in coords2) < crest1
    @test sample_velocity(problem, (0.5, 0.5))[2] < 0
end

function surface_height_or_mesh(problem, x)
    problem.ale_state === nothing && return FEM_VES.mesh_surface_height(problem.model, x)
    return surface_height(problem, x)
end

@testset "cropped inclusion stops at the lid base" begin
    mesh = rotated_surface_layers(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45, layers = 4,
    )
    @test maximum(point[2] for point in mesh.polygon) <= 1 + 1.0e-8
    @test length(mesh.polygon) > 4
    coords = collect(Gridap.Geometry.get_node_coordinates(mesh.grid))
    cells = Gridap.Geometry.get_cell_node_ids(mesh.grid)
    inner_nodes = Set{Int}()
    lid_inner = 0
    for cell in eachindex(mesh.region)
        ids = Int.(cells[cell])
        if mesh.region[cell] == 1
            union!(inner_nodes, ids)
            @test all(coords[i][2] <= 1 + 1.0e-8 for i in ids)
        end
        if mesh.region[cell] == 3
            center_y = sum(coords[i][2] for i in ids) / 4
            @test center_y > 1 - 1.0e-8
        end
        mesh.region[cell] == 1 && mesh.surface_layer[cell] > 0 && (lid_inner += 1)
    end
    @test lid_inner == 0
    @test all(coords[i][2] <= 1 + 1.0e-8 for i in inner_nodes)
    split = rotated_surface_split(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45, layers = 4,
    )
    inner_coords = collect(Gridap.Geometry.get_node_coordinates(split.inner))
    @test all(point -> point[2] <= 1 + 1.0e-8, inner_coords)
    @test any(point -> abs(point[2] - 1) <= 1.0e-8, inner_coords)
    labels = Gridap.Geometry.get_face_labeling(split.inner)
    @test "interface" in labels.tag_to_name
    outer_labels = Gridap.Geometry.get_face_labeling(split.outer)
    @test "free_surface" in outer_labels.tag_to_name
    @test "interface" in outer_labels.tag_to_name
    problem = rotated_surface_inclusion(mesh)
    @test problem.phase_at((0.5, 1.05)) == 1
    @test problem.phase_at((0.5, 0.5)) == 2
end

@testset "surface-layer coupling" begin
    coupling = solve_rotated_surface_coupling(;
        nξ = 8, nη = 4, n_out = 3, layers = 4, maxiter = 20, verbose = false,
    )
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    lid = sample_velocity(coupling.outer, (0.5, 1.05))[2]
    lid_mono = sample_velocity(coupling.monolithic, (0.5, 1.05))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.02
    @test abs(lid - lid_mono) < 5.0e-5
end

@testset "cropped surface-layer coupling" begin
    coupling = solve_rotated_surface_coupling(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45,
        layers = 4, maxiter = 20, verbose = false,
    )
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    lid = sample_velocity(coupling.outer, (0.5, 1.05))[2]
    lid_mono = sample_velocity(coupling.monolithic, (0.5, 1.05))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.05
    @test abs(lid - lid_mono) < 5.0e-4
    @test maximum(point[2] for point in Gridap.Geometry.get_node_coordinates(coupling.inner.model)) <=
        1 + 1.0e-8
end

@testset "wider lid box crops only the inclusion top" begin
    mesh = rotated_surface_layers(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.3783, half_width = 0.3783,
        angle = 45, layers = 4, xmin = -0.25, xmax = 1.25, ymin = -0.25,
    )
    @test mesh.box == (-0.25, 1.25, -0.25, 1.0)
    @test maximum(point[2] for point in mesh.polygon) <= 1 + 1.0e-8
    @test any(point -> abs(point[2] - 1) <= 1.0e-8, mesh.polygon)
    @test all(point -> point[1] > -0.25 + 1.0e-8, mesh.polygon)
    @test all(point -> point[1] < 1.25 - 1.0e-8, mesh.polygon)
    @test all(point -> point[2] > -0.25 + 1.0e-8, mesh.polygon)
    coords = collect(Gridap.Geometry.get_node_coordinates(mesh.grid))
    @test minimum(point[1] for point in coords) ≈ -0.25
    @test maximum(point[1] for point in coords) ≈ 1.25
    @test minimum(point[2] for point in coords) ≈ -0.25
end

@testset "spider lid marker grid stays Cartesian" begin
    split = rotated_surface_split(;
        nξ = 16, nη = 16, n_out = 8, half_length = 0.3783, half_width = 0.3783,
        angle = 45, layers = 10,
    )
    coords = collect(Gridap.Geometry.get_node_coordinates(split.model))
    xs_mesh = FEM_VES._unique_sorted(point[1] for point in coords)
    verts = surface_marker_vertices(split.model)
    @test length(xs_mesh) > 2 * length(verts[1])
    @test length(verts[1]) <= 2 * max(round(Int, sqrt(length(coords))), 8) + 1
    @test (length(verts[1]) - 1) * (length(verts[2]) - 1) < 20_000
end

@testset "ALE surface markers stick to the moving top" begin
    mesh = rotated_surface_layers(; nξ = 8, nη = 4, n_out = 3)
    problem = rotated_surface_inclusion(mesh)
    enable_markers!(problem; nxcell = 2, history = false)
    @test !FEM_VES.tensor_marker_mesh(problem.model)
    @test problem.markers.surface !== nothing
    @test all(x -> x[2] <= surface_height_or_mesh(problem, x[1]) + 1.0e-8, marker_points(problem.markers))
    enable_ale!(problem)
    @test any(x -> abs(x[2] - surface_height(problem, x[1])) <= 1.0e-6, marker_points(problem.markers))
    before = marker_points(problem.markers)
    solve_stokes!(problem; commit = false)
    @test marker_points(problem.markers) == before
    solve_stokes!(problem)
    points = marker_points(problem.markers)
    @test all(x -> x[2] <= surface_height(problem, x[1]) + 1.0e-8, points)
    @test any(x -> abs(x[2] - surface_height(problem, x[1])) <= 1.0e-6, points)
    @test marker_count(problem.markers) > 0
end

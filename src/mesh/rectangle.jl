"""
    rectangle_split(n; x, y)

Axis-aligned partition of the unit square into a rectangular block and the
frame around it. `x` and `y` are the block limits and must fall on grid lines
of an `n` by `n` Cartesian mesh. Both pieces are quadrilateral restrictions of
that mesh. Faces of the cut are tagged `"interface"`; the outer box wall keeps
the tag `"boundary"`.
"""
struct RectangleSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    box::NTuple{4, Float64}
    n::Int
end

function rectangle_split(n::Integer; x::NTuple{2, <:Real}, y::NTuple{2, <:Real})
    dx = 1.0 / n
    for limit in (x..., y...)
        isapprox(limit / dx, round(limit / dx); atol = 1.0e-10) ||
            throw(ArgumentError("rectangle limits must lie on the 1/$n grid, got $limit"))
    end
    box = (float(x[1]), float(x[2]), float(y[1]), float(y[2]))
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (Int(n), Int(n)))
    mask = _cell_inside(model, box)
    any(mask) || throw(ArgumentError("the rectangle contains no cells"))
    all(mask) && throw(ArgumentError("the rectangle covers the whole box"))
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    return RectangleSplit(model, inner, outer, box, Int(n))
end

# A portion still points at the parent grid, and point search then refuses it.
# Copying the cells into a standalone mesh makes the interface evaluable.
function _detach(portion)
    return DiscreteModel(
        UnstructuredGrid(get_grid(portion)),
        get_grid_topology(portion),
        get_face_labeling(portion),
    )
end

"Mark portion faces that are boundary here but were interior in the parent mesh."
function tag_interface!(model)
    D = num_cell_dims(model)
    topo = get_grid_topology(model)
    labels = get_face_labeling(model)
    interior_tag = get_tag_from_name(labels, "interior")
    interior_entities = labels.tag_to_entities[interior_tag]
    new_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    for d in 0:(D - 1)
        on_boundary = get_isboundary_face(topo, d)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in eachindex(on_boundary)
            on_boundary[face] || continue
            face_entity[face] in interior_entities || continue
            face_entity[face] = new_entity
        end
    end
    add_tag!(labels, "interface", Int32[new_entity])
    return model
end

"""
    tag_free_surface!(model; height = nothing)

Move the top boundary from `"boundary"` to `"free_surface"`. The top is the
maximum of the last coordinate, unless `height` is given. A corner shared with
a side wall stays on `"boundary"`, so the wall still owns that node. The new
tag is left out of the Dirichlet set, which makes the top a zero-traction surface.
"""
function tag_free_surface!(model; height = nothing)
    D = num_cell_dims(model)
    topo = get_grid_topology(model)
    labels = get_face_labeling(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    top = height === nothing ? maximum(point -> point[D], coords) : float(height)
    lows = ntuple(i -> minimum(point -> point[i], coords), D - 1)
    highs = ntuple(i -> maximum(point -> point[i], coords), D - 1)
    boundary_tag = get_tag_from_name(labels, "boundary")
    boundary_entities = labels.tag_to_entities[boundary_tag]
    new_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    tol = 1.0e-8
    tagged = 0
    for d in 0:(D - 1)
        face_vertices = Gridap.Geometry.get_faces(topo, d, 0)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in 1:Gridap.Geometry.num_faces(topo, d)
            face_entity[face] in boundary_entities || continue
            vertices = face_vertices[face]
            _on_top(coords, vertices, D, top, tol) || continue
            if d == 0 && _on_lateral_boundary(coords[first(vertices)], lows, highs, tol)
                continue
            end
            face_entity[face] = new_entity
            tagged += 1
        end
    end
    tagged > 0 ||
        throw(ArgumentError("no boundary face lies on the free surface at height $top"))
    add_tag!(labels, "free_surface", Int32[new_entity])
    return model
end

"Free surface on the open top only. Side walls and the bottom stay `boundary`."
function tag_open_top!(model)
    D = num_cell_dims(model)
    topo = get_grid_topology(model)
    labels = get_face_labeling(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    lows = ntuple(i -> minimum(point -> point[i], coords), D)
    highs = ntuple(i -> maximum(point -> point[i], coords), D - 1)
    boundary_tag = get_tag_from_name(labels, "boundary")
    boundary_entities = labels.tag_to_entities[boundary_tag]
    new_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    tol = 1.0e-8
    tagged = 0
    for d in 0:(D - 1)
        face_vertices = Gridap.Geometry.get_faces(topo, d, 0)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in 1:Gridap.Geometry.num_faces(topo, d)
            face_entity[face] in boundary_entities || continue
            vertices = face_vertices[face]
            _closed_wall_face(coords, vertices, lows, highs, tol) && continue
            face_entity[face] = new_entity
            tagged += 1
        end
    end
    tagged > 0 || throw(ArgumentError("the mesh has no open top to tag as a free surface"))
    add_tag!(labels, "free_surface", Int32[new_entity])
    return model
end

function _closed_wall_face(coords, vertices, lows, highs, tol)
    for vertex in vertices
        _on_closed_wall(coords[vertex], lows, highs, tol) || return false
    end
    return length(vertices) > 0
end

function _on_closed_wall(point, lows, highs, tol)
    for i in eachindex(highs)
        abs(point[i] - lows[i]) ≤ tol && return true
        abs(point[i] - highs[i]) ≤ tol && return true
    end
    return abs(point[end] - lows[end]) ≤ tol
end

function _on_top(coords, vertices, vertical, height, tol)
    for vertex in vertices
        abs(coords[vertex][vertical] - height) ≤ tol || return false
    end
    return length(vertices) > 0
end

function _on_lateral_boundary(point, lows, highs, tol)
    for i in eachindex(lows)
        abs(point[i] - lows[i]) ≤ tol && return true
        abs(point[i] - highs[i]) ≤ tol && return true
    end
    return false
end

function _cell_inside(model, box)
    x0, x1, y0, y1 = box
    centers = map(get_cell_coordinates(get_grid(model))) do vertices
        center = sum(vertices) / length(vertices)
        return (x0 < center[1] < x1) && (y0 < center[2] < y1)
    end
    return collect(centers)
end

function in_rectangle(x, box::NTuple{4, Float64})
    return box[1] < x[1] < box[2] && box[3] < x[2] < box[4]
end

"Outward normal of the rectangular block. Corners take the nearest side."
function rectangle_normal(x, box::NTuple{4, Float64})
    distances = (abs(x[1] - box[1]), abs(x[1] - box[2]), abs(x[2] - box[3]), abs(x[2] - box[4]))
    side = argmin(distances)
    normals = (
        VectorValue(-1.0, 0.0),
        VectorValue(1.0, 0.0),
        VectorValue(0.0, -1.0),
        VectorValue(0.0, 1.0),
    )
    return normals[side]
end

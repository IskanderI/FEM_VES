"""
    rotated_split(; nξ, nη, n_out, half_length, half_width, angle = 45)

Unit square with a rectangle rotated about the center. `angle` is degrees
counterclockwise from +x, so `45` points the long axis northeast and `-45`
points it southeast. The rectangle is one structured block of quadrilaterals.
The frame around it is eight quad blocks whose inner edges use that block's
boundary nodes, so the cut is the same set of edges on both sides. `nξ` and
`nη` are the element counts along the rectangle and must be even. `n_out` is
the element count from the cut out to the wall. A side parallel to the box is
rejected; that case is `rectangle_split`. If a corner of the rectangle leaves
the unit square, the inclusion is cropped to the polygon of intersection.
"""
struct SlabFrame
    center::VectorValue{2, Float64}
    ex::VectorValue{2, Float64}
    ey::VectorValue{2, Float64}
    a::Float64
    b::Float64
end

struct RotatedSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    frame::SlabFrame
end

function rotated_split(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
    )
    nodes, _, cells, n_inner, frame = _rotated_body(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
    )
    mask = [trues(n_inner); falses(length(cells) - n_inner)]
    model = _quad_model(nodes, cells)
    _check_cut(model, mask, frame)
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    return RotatedSplit(model, inner, outer, frame)
end

"""
Rotated box with a conforming lid on the original top.

The rectangle and the eight frame blocks are the `rotated_split` mesh. The
lid is welded to the body top at `base_y`, which defaults to 1 and may be any
flat height that matches that top. Layer 1 is the thinnest and its top
boundary is the free surface. The lid follows
`y = base_y + band + amplitude * sin(π x)^2`, flat against the side walls and
highest at the center.
"""
struct SurfaceLayerMesh{G}
    grid::G
    region::Vector{Int}
    surface_layer::Vector{Int}
    frame::SlabFrame
    base_y::Float64
    polygon::Vector{VectorValue{2, Float64}}
    box::NTuple{4, Float64}
end

"""
    rotated_surface_split(; kwargs...)

Nested split of `rotated_surface_layers`. The inner block is the inclusion
below the lid base. The outer block is the frame plus every `surface_layers`
cell. Faces of the cut, including a cropped top on the lid base, stay
`"interface"`.
"""
struct SurfaceLayerSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    mesh::SurfaceLayerMesh
end

function rotated_surface_layers(;
        nξ::Integer = 16,
        nη::Integer = 8,
        n_out::Integer = 6,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 10,
        band::Real = 0.1,
        growth::Real = 4,
        amplitude::Real = 0.04,
        base_y::Real = 1,
        xmin::Real = 0,
        xmax::Real = 1,
        ymin::Real = 0,
    )
    layers >= 2 || throw(ArgumentError("the surface lid needs at least two layers"))
    band > 0 || throw(ArgumentError("the surface lid thickness must be positive"))
    growth > 1 || throw(ArgumentError("the surface layers must thicken toward the box"))
    amplitude >= 0 || throw(ArgumentError("the topographic amplitude must be non-negative"))
    base_y = float(base_y)
    box = (float(xmin), float(xmax), float(ymin), base_y)
    box[1] < box[2] && box[3] < box[4] || throw(ArgumentError("the surface box must have positive size"))
    nodes, index, cells, n_inner, frame = _rotated_body(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
        crop = true,
        box = box,
    )
    n_body = length(cells)
    mask = [trues(n_inner); falses(n_body - n_inner)]
    polygon = _slab_fits(frame, box) ?
        VectorValue{2, Float64}[_rectangle_corners(frame)...] :
        clip_rectangle_to_box(frame, box)
    chain = _top_chain(
        _quad_model(nodes, cells), mask, frame;
        cropped = !_slab_fits(frame, box), box,
    )
    all(i -> abs(nodes[i][2] - base_y) <= 1.0e-8, chain) || throw(
        ArgumentError("surface_layers base_y=$base_y does not match the body top"),
    )
    ordinates = _graded_ordinates(Int(layers), Float64(growth))
    column = Matrix{Int}(undef, length(chain), Int(layers) + 1)
    for i in eachindex(chain)
        column[i, 1] = chain[i]
    end
    for level in 2:size(column, 2)
        fraction = ordinates[level]
        for i in eachindex(chain)
            x = nodes[chain[i]][1]
            ξ = (x - box[1]) / (box[2] - box[1])
            height = band + amplitude * sin(π * ξ)^2
            column[i, level] = _weld!(nodes, index, VectorValue(x, base_y + fraction * height))
        end
    end
    surface_layer = zeros(Int, n_body)
    for level in 1:Int(layers)
        layer_id = Int(layers) - level + 1
        for edge in 1:(length(chain) - 1)
            bottom_left = column[edge, level]
            bottom_right = column[edge + 1, level]
            top_right = column[edge + 1, level + 1]
            top_left = column[edge, level + 1]
            corners = (
                nodes[bottom_left],
                nodes[bottom_right],
                nodes[top_right],
                nodes[top_left],
            )
            _assert_convex(corners, "surface layer")
            push!(cells, Int32[bottom_left, bottom_right, top_left, top_right])
            push!(surface_layer, layer_id)
        end
    end
    region = Vector{Int}(undef, length(cells))
    region[1:n_inner] .= 1
    region[(n_inner + 1):n_body] .= 2
    region[(n_body + 1):end] .= 3
    grid = UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells)))
    return SurfaceLayerMesh(grid, region, surface_layer, frame, base_y, polygon, box)
end

function rotated_surface_split(; kwargs...)
    mesh = rotated_surface_layers(; kwargs...)
    model = _model_from_grid(mesh.grid)
    tag_surface_layers!(model, mesh)
    mask = mesh.region .== 1
    any(mask) || throw(ArgumentError("the surface-layer split has no inner cells"))
    all(mask) && throw(ArgumentError("the surface-layer split has no outer cells"))
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    tag_open_top!(outer)
    return SurfaceLayerSplit(model, inner, outer, mesh)
end

"""
    tag_surface_layers!(model, mesh::SurfaceLayerMesh)

Mark the lid cells as the `surface_layers` domain. Those cells may move with
the free surface. The body below `mesh.base_y` stays fixed.
"""
function tag_surface_layers!(model, mesh::SurfaceLayerMesh)
    length(mesh.region) == num_cells(model) || throw(
        ArgumentError("surface_layers tags must match the mesh cells"),
    )
    return tag_surface_layers!(model, mesh.region .== 3)
end

function tag_surface_layers!(model, lid::AbstractVector{Bool})
    labels = get_face_labeling(model)
    "surface_layers" in labels.tag_to_name && return model
    D = num_cell_dims(model)
    cell_entity = labels.d_to_dface_to_entity[D + 1]
    new_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    tagged = 0
    for cell in eachindex(lid)
        lid[cell] || continue
        cell_entity[cell] = new_entity
        tagged += 1
    end
    tagged > 0 || throw(ArgumentError("the mesh has no surface_layers cells to tag"))
    add_tag!(labels, "surface_layers", Int32[new_entity])
    return model
end

function _slab_frame(half_length, half_width, angle; require_fit::Bool = true)
    frame = _open_slab_frame(half_length, half_width, angle)
    if require_fit && !_slab_fits(frame)
        throw(ArgumentError("the rotated rectangle does not fit in the unit square"))
    end
    return frame
end

function _slab_point(frame, ξ, η)
    return frame.center + ξ * frame.ex + η * frame.ey
end

function slab_offset(frame, point)
    dx = point[1] - frame.center[1]
    dy = point[2] - frame.center[2]
    ξ = dx * frame.ex[1] + dy * frame.ex[2]
    η = dx * frame.ey[1] + dy * frame.ey[2]
    return ξ, η
end

function in_slab(frame, point)
    ξ, η = slab_offset(frame, point)
    return abs(ξ) < frame.a && abs(η) < frame.b
end

"Outward normal of the rotated rectangle. Corners take the nearest side."
function slab_normal(frame, point)
    ξ, η = slab_offset(frame, point)
    distances = (abs(ξ + frame.a), abs(ξ - frame.a), abs(η + frame.b), abs(η - frame.b))
    side = argmin(distances)
    normals = (-frame.ex, frame.ex, -frame.ey, frame.ey)
    return normals[side]
end

function on_slab_boundary(frame, point)
    ξ, η = slab_offset(frame, point)
    tol = 1.0e-8
    along_length = (abs(abs(η) - frame.b) ≤ tol) && (abs(ξ) ≤ frame.a + tol)
    along_width = (abs(abs(ξ) - frame.a) ≤ tol) && (abs(η) ≤ frame.b + tol)
    return along_length || along_width
end

function _rectangle_corners(frame)
    a, b = frame.a, frame.b
    return (
        _slab_point(frame, -a, -b),
        _slab_point(frame, a, -b),
        _slab_point(frame, a, b),
        _slab_point(frame, -a, b),
    )
end

function _emit_rectangle!(cells, nodes, index, frame, nξ, nη)
    _emit_block!(cells, nodes, index, _rectangle_corners(frame), nξ, nη, "rectangle")
    return nothing
end

# Each side faces one corner of the square. The region between that side and the
# corner is a pentagon, split at the side midpoint into two convex quads. Which
# corner that is follows the outward normal, so a southeast tilt uses the
# opposite walls from a northeast tilt. Shared edges use the same endpoints and
# the same uniform count, so welding recovers one interface.
function _emit_frame!(cells, nodes, index, frame, nξ, nη, n_out)
    corners = _rectangle_corners(frame)
    walls = _corner_walls(corners)
    counts = (nξ ÷ 2, nη ÷ 2, nξ ÷ 2, nη ÷ 2)
    quads = NTuple{4, VectorValue{2, Float64}}[]
    for side in 1:4
        head = side
        tail = mod1(side + 1, 4)
        start = corners[head]
        stop = corners[tail]
        middle = (start + stop) / 2
        edge = stop - start
        # The rectangle is stored counterclockwise, so the outward normal is the
        # edge rotated clockwise.
        normal = VectorValue(edge[2], -edge[1])
        abs(normal[1]) > 1.0e-8 && abs(normal[2]) > 1.0e-8 || throw(
            ArgumentError(
                "the rectangle has a side parallel to the box; axis-aligned blocks use rectangle_split",
            ),
        )
        box = VectorValue(normal[1] > 0 ? 1.0 : 0.0, normal[2] > 0 ? 1.0 : 0.0)
        first = (start, _wall_point(start, walls[head]), box, middle)
        second = (middle, box, _wall_point(stop, walls[tail]), stop)
        push!(quads, first, second)
        half = counts[side]
        _emit_block!(cells, nodes, index, first, n_out, half, "side $side outward")
        _emit_block!(cells, nodes, index, second, n_out, half, "side $side return")
    end
    _check_cover(quads, frame)
    return nothing
end

function _corner_walls(corners)
    south = _unique_extreme(corners, 2, false)
    north = _unique_extreme(corners, 2, true)
    east = _unique_extreme(corners, 1, true)
    west = _unique_extreme(corners, 1, false)
    length(unique((south, north, east, west))) == 4 || throw(
        ArgumentError(
            "the rectangle has a side parallel to the box; axis-aligned blocks use rectangle_split",
        ),
    )
    walls = Vector{Symbol}(undef, 4)
    walls[south] = :south
    walls[north] = :north
    walls[east] = :east
    walls[west] = :west
    return walls
end

function _unique_extreme(corners, coordinate, largest)
    values = ntuple(i -> corners[i][coordinate], 4)
    target = largest ? maximum(values) : minimum(values)
    hits = findall(value -> abs(value - target) <= 1.0e-8, values)
    length(hits) == 1 || throw(
        ArgumentError(
            "the rectangle has a side parallel to the box; axis-aligned blocks use rectangle_split",
        ),
    )
    return hits[1]
end

function _wall_point(corner, side)
    side == :south && return VectorValue(corner[1], 0.0)
    side == :east && return VectorValue(1.0, corner[2])
    side == :north && return VectorValue(corner[1], 1.0)
    return VectorValue(0.0, corner[2])
end

function _polygon_area(corners)
    area = 0.0
    for i in eachindex(corners)
        first = corners[i]
        second = corners[mod1(i + 1, 4)]
        area += first[1] * second[2] - second[1] * first[2]
    end
    return 0.5 * area
end

function _check_cover(quads, frame)
    total = 4 * frame.a * frame.b
    for corners in quads
        total += _polygon_area(corners)
    end
    abs(total - 1) < 1.0e-8 || throw(
        ArgumentError("the frame blocks leave a gap or an overlap around the rectangle"),
    )
    return nothing
end

function _emit_block!(cells, nodes, index, corners, nu, nv, name)
    _assert_convex(corners, name)
    p0, p1, p2, p3 = corners
    # Gridap's quad is (0,0), (1,0), (0,1), (1,1), which is p0, p1, p3, p2
    # for a counterclockwise boundary p0-p1-p2-p3.
    ids = _bilinear_ids(p0, p1, p3, p2, nu, nv, nodes, index)
    nu_cells, nv_cells = size(ids) .- 1
    for j in 1:nv_cells, i in 1:nu_cells
        push!(
            cells,
            Int32[
                ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1],
            ],
        )
    end
    return nothing
end

function _bilinear_ids(c00, c10, c01, c11, nu, nv, nodes, index)
    ids = Matrix{Int}(undef, nu + 1, nv + 1)
    for j in 0:nv
        v = j / nv
        for i in 0:nu
            u = i / nu
            point =
                (1 - u) * (1 - v) * c00 +
                u * (1 - v) * c10 +
                (1 - u) * v * c01 +
                u * v * c11
            ids[i + 1, j + 1] = _weld!(nodes, index, point)
        end
    end
    return ids
end

function _weld!(nodes, index, point)
    scale = 1.0e9
    key = (round(Int, point[1] * scale), round(Int, point[2] * scale))
    id = get(index, key, 0)
    if id == 0
        push!(nodes, point)
        id = length(nodes)
        index[key] = id
    end
    return id
end

function _assert_convex(corners, name)
    for i in 1:4
        first = corners[i]
        second = corners[mod1(i + 1, 4)]
        third = corners[mod1(i + 2, 4)]
        turn = (second[1] - first[1]) * (third[2] - second[2]) -
            (second[2] - first[2]) * (third[1] - second[1])
        turn > 1.0e-8 ||
            throw(ArgumentError("block $name is not a convex counterclockwise quad"))
    end
    return nothing
end

function _quad_model(nodes, cells)
    return _model_from_grid(
        UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells))),
    )
end

function _model_from_grid(grid)
    topology = UnstructuredGridTopology(grid)
    return UnstructuredDiscreteModel(grid, topology, FaceLabeling(topology))
end

function _rotated_body(;
        nξ::Integer,
        nη::Integer,
        n_out::Integer,
        half_length::Real,
        half_width::Real,
        angle::Real,
        crop::Bool = true,
        box = (0.0, 1.0, 0.0, 1.0),
    )
    iseven(nξ) && iseven(nη) ||
        throw(ArgumentError("nξ and nη must be even so each side has a midpoint node"))
    nξ > 0 && nη > 0 && n_out > 0 ||
        throw(ArgumentError("element counts must be positive"))
    frame = _slab_frame(half_length, half_width, angle; require_fit = !crop)
    if crop && !_slab_fits(frame, box)
        return _cropped_body(; nξ, nη, n_out, frame, box)
    end
    box == (0.0, 1.0, 0.0, 1.0) || throw(ArgumentError("an uncropped surface inclusion still uses the unit square"))
    nodes = Vector{VectorValue{2, Float64}}()
    index = Dict{NTuple{2, Int}, Int}()
    cells = Vector{Vector{Int32}}()
    _emit_rectangle!(cells, nodes, index, frame, Int(nξ), Int(nη))
    n_inner = length(cells)
    _emit_frame!(cells, nodes, index, frame, Int(nξ), Int(nη), Int(n_out))
    return nodes, index, cells, n_inner, frame
end

function _top_chain(model, mask, frame; cropped::Bool = false, box = (0.0, 1.0, 0.0, 1.0))
    cropped ? _check_cropped_cut(model, mask, frame, box) : _check_cut(model, mask, frame)
    topo = get_grid_topology(model)
    coords = Gridap.Geometry.get_node_coordinates(model)
    vertices_of = Gridap.Geometry.get_faces(topo, 1, 0)
    boundary = get_isboundary_face(topo, 1)
    nxt = Dict{Int, Int}()
    for edge in 1:Gridap.Geometry.num_faces(topo, 1)
        boundary[edge] || continue
        verts = vertices_of[edge]
        length(verts) == 2 || continue
        left = Int(verts[1])
        right = Int(verts[2])
        on_top =
            abs(coords[left][2] - box[4]) <= 1.0e-8 && abs(coords[right][2] - box[4]) <= 1.0e-8
        on_top || continue
        if coords[left][1] > coords[right][1]
            left, right = right, left
        end
        haskey(nxt, left) && throw(ArgumentError("the top boundary branches at a node"))
        nxt[left] = right
    end
    isempty(nxt) && throw(ArgumentError("the rotated box has no top edge to refine"))
    used = Set(values(nxt))
    starts = [node for node in keys(nxt) if node ∉ used]
    length(starts) == 1 || throw(ArgumentError("the top boundary is not a single curve"))
    chain = Int[starts[1]]
    while haskey(nxt, chain[end])
        push!(chain, nxt[chain[end]])
        length(chain) <= length(nxt) + 1 || throw(ArgumentError("the top boundary loops"))
    end
    length(chain) == length(nxt) + 1 ||
        throw(ArgumentError("the top boundary does not connect the two top corners"))
    abs(coords[chain[1]][1] - box[1]) <= 1.0e-8 && abs(coords[chain[end]][1] - box[2]) <= 1.0e-8 ||
        throw(ArgumentError("the top boundary does not run across the box"))
    return chain
end

function _graded_ordinates(layers, growth)
    steps = [growth^((layers - level) / (layers - 1)) for level in 1:layers]
    total = sum(steps)
    ordinates = Vector{Float64}(undef, layers + 1)
    ordinates[1] = 0.0
    running = 0.0
    for level in 1:layers
        running += steps[level] / total
        ordinates[level + 1] = running
    end
    ordinates[end] = 1.0
    return ordinates
end

function _check_cropped_cut(model, mask, frame, box = (0.0, 1.0, 0.0, 1.0))
    polygon = clip_rectangle_to_box(frame, box)
    centers = collect(
        map(get_cell_coordinates(get_grid(model))) do vertices
            return sum(vertices) / length(vertices)
        end
    )
    for cell in eachindex(mask)
        inside = in_convex_polygon(polygon, centers[cell]) && centers[cell][2] <= box[4] + 1.0e-8
        mask[cell] == inside ||
            throw(ArgumentError("cell $cell lies on the wrong side of the cropped inclusion"))
    end
    return nothing
end

function _check_cut(model, mask, frame)
    centers = collect(
        map(get_cell_coordinates(get_grid(model))) do vertices
            return sum(vertices) / length(vertices)
        end
    )
    for cell in eachindex(mask)
        mask[cell] == in_slab(frame, centers[cell]) ||
            throw(ArgumentError("cell $cell lies on the wrong side of the rotated rectangle"))
    end
    return nothing
end

"""
    rotated_split(; nξ, nη, n_out, half_length, half_width, angle = 45)

Unit square with a rectangle rotated 45° about the center. The rectangle is one
structured block of quadrilaterals. The frame around it is eight quad blocks
whose inner edges use that block's boundary nodes, so the cut is the same set
of edges on both sides. `nξ` and `nη` are the element counts along the
rectangle and must be even. `n_out` is the element count from the cut out to
the wall.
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
    iseven(nξ) && iseven(nη) ||
        throw(ArgumentError("nξ and nη must be even so each side has a midpoint node"))
    nξ > 0 && nη > 0 && n_out > 0 ||
        throw(ArgumentError("element counts must be positive"))
    abs(float(angle) - 45) < 1.0e-8 ||
        throw(ArgumentError("the frame blocks are built for a 45° rectangle, got $angle degrees"))
    frame = _slab_frame(half_length, half_width)
    nodes = Vector{VectorValue{2, Float64}}()
    index = Dict{NTuple{2, Int}, Int}()
    cells = Vector{Vector{Int32}}()
    _emit_rectangle!(cells, nodes, index, frame, Int(nξ), Int(nη))
    n_inner = length(cells)
    _emit_frame!(cells, nodes, index, frame, Int(nξ), Int(nη), Int(n_out))
    mask = [trues(n_inner); falses(length(cells) - n_inner)]
    model = _quad_model(nodes, cells)
    _check_cut(model, mask, frame)
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    return RotatedSplit(model, inner, outer, frame)
end

function _slab_frame(half_length, half_width)
    a = float(half_length)
    b = float(half_width)
    a > 0 && b > 0 || throw(ArgumentError("the rectangle half-sizes must be positive"))
    s = sin(π / 4)
    ex = VectorValue(s, s)
    ey = VectorValue(-s, s)
    frame = SlabFrame(VectorValue(0.5, 0.5), ex, ey, a, b)
    for (ξ, η) in ((-a, -b), (a, -b), (a, b), (-a, b))
        point = _slab_point(frame, ξ, η)
        (0 < point[1] < 1 && 0 < point[2] < 1) ||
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

function _emit_rectangle!(cells, nodes, index, frame, nξ, nη)
    a, b = frame.a, frame.b
    corners = (
        _slab_point(frame, -a, -b),
        _slab_point(frame, a, -b),
        _slab_point(frame, a, b),
        _slab_point(frame, -a, b),
    )
    _emit_block!(cells, nodes, index, corners, nξ, nη, "rectangle")
    return nothing
end

# Each side of the rectangle faces one corner of the square. The region between
# that side and the corner is a pentagon, split at the side midpoint into two
# convex quads. Shared edges use the same endpoints and the same uniform count,
# so welding recovers one interface.
function _emit_frame!(cells, nodes, index, frame, nξ, nη, n_out)
    a, b = frame.a, frame.b
    southwest = _slab_point(frame, -a, -b)
    southeast = _slab_point(frame, a, -b)
    northeast = _slab_point(frame, a, b)
    northwest = _slab_point(frame, -a, b)
    south = (southwest + southeast) / 2
    east = (southeast + northeast) / 2
    north = (northeast + northwest) / 2
    west = (northwest + southwest) / 2
    south_wall = VectorValue(southwest[1], 0.0)
    east_wall = VectorValue(1.0, southeast[2])
    north_wall = VectorValue(northeast[1], 1.0)
    west_wall = VectorValue(0.0, northwest[2])
    box_sw, box_se = VectorValue(0.0, 0.0), VectorValue(1.0, 0.0)
    box_ne, box_nw = VectorValue(1.0, 1.0), VectorValue(0.0, 1.0)
    half_ξ, half_η = nξ ÷ 2, nη ÷ 2
    blocks = (
        (southwest, south_wall, box_se, south, n_out, half_ξ, "south-east"),
        (south, box_se, east_wall, southeast, n_out, half_ξ, "east-south"),
        (southeast, east_wall, box_ne, east, n_out, half_η, "east-north"),
        (east, box_ne, north_wall, northeast, n_out, half_η, "north-east"),
        (northeast, north_wall, box_nw, north, n_out, half_ξ, "north-west"),
        (north, box_nw, west_wall, northwest, n_out, half_ξ, "west-north"),
        (northwest, west_wall, box_sw, west, n_out, half_η, "west-south"),
        (west, box_sw, south_wall, southwest, n_out, half_η, "south-west"),
    )
    for (p0, p1, p2, p3, nu, nv, name) in blocks
        _emit_block!(cells, nodes, index, (p0, p1, p2, p3), nu, nv, name)
    end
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
    grid = UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells)))
    topology = UnstructuredGridTopology(grid)
    return UnstructuredDiscreteModel(grid, topology, FaceLabeling(topology))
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

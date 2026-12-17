using Gridap.Arrays: Table
using Gridap.Geometry: OrientationStyle, UnstructuredDiscreteModel, UnstructuredGrid,
    get_cell_node_ids, get_cell_type, get_face_labeling, get_grid, get_grid_topology,
    get_node_coordinates, get_reffes
using Gridap.TensorValues: VectorValue

"""
    cartesian_box(limits, n)

Cartesian `DiscreteModel`. `limits` is `(xmin, xmax, ymin, ymax)` in 2D and the
same with `z` in 3D. `n` is the number of cells along each axis. The 3D method
is the hook for a later mesh; the present cases are 2D.
"""
function cartesian_box(
        limits::NTuple{4, <:Real}, n::NTuple{2, Integer};
        isperiodic::NTuple{2, Bool} = (false, false),
    )
    return CartesianDiscreteModel(Tuple(float.(limits)), Tuple(Int.(n)); isperiodic = isperiodic)
end

"""
    fault_graded_vertices(y0, y1, y_fault, h; ratio = 2)

Vertical cell vertices on `[y0, y1]`. Two cells of height `h` straddle
`y_fault`. Each cell farther from that band is `ratio` times the previous
one, so the cells beside a 1 km fault are `ratio` km. Doubling stops when the
next cell would pass `y0` or `y1`; that leftover is the outer cell.
"""
function fault_graded_vertices(y0, y1, y_fault, h; ratio = 2.0)
    y0 < y_fault < y1 || throw(ArgumentError("the fault must lie inside the vertical interval"))
    h > 0 || throw(ArgumentError("fault cell height must be positive"))
    ratio > 1 || throw(ArgumentError("cell ratio must be greater than 1"))
    y_lo = y_fault - h
    y_hi = y_fault + h
    y0 < y_lo && y_hi < y1 || throw(
        ArgumentError("two fault cells of height $h do not fit in [$y0, $y1]"),
    )
    below = _geometric_widths(y_lo - y0, h * ratio, ratio)
    above = _geometric_widths(y1 - y_hi, h * ratio, ratio)
    y = Float64[y0]
    for width in reverse(below)
        push!(y, y[end] + width)
    end
    y[end] = y_lo
    push!(y, y_fault)
    push!(y, y_hi)
    for width in above
        push!(y, y[end] + width)
    end
    y[end] = y1
    return y
end

"Heights `first, first*ratio, first*ratio^2, …`, then whatever is left of `span`."
function _geometric_widths(span, first, ratio)
    span > first || throw(ArgumentError("graded interval is shorter than the first cell"))
    widths = Float64[]
    left = float(span)
    height = float(first)
    while left > height
        push!(widths, height)
        left -= height
        height *= ratio
    end
    left > 0 && push!(widths, left)
    return widths
end

"Replace the uniform vertical spacing, keeping the periodic Cartesian connectivity."
function cartesian_box_y(
        limits::NTuple{4, <:Real}, n::NTuple{2, Integer}, y_vertices;
        isperiodic::NTuple{2, Bool} = (false, false),
    )
    uniform = cartesian_box(limits, n; isperiodic = isperiodic)
    grid = get_grid(uniform)
    nx, ny = Int.(n)
    length(y_vertices) == ny + 1 || throw(
        ArgumentError("expected $(ny + 1) vertical vertices, got $(length(y_vertices))"),
    )
    coords = vec(collect(get_node_coordinates(grid)))
    for j in 1:(ny + 1)
        y = y_vertices[j]
        for i in 1:(nx + 1)
            id = (j - 1) * (nx + 1) + i
            coords[id] = VectorValue(coords[id][1], y)
        end
    end
    graded = UnstructuredGrid(
        coords,
        Table(get_cell_node_ids(grid)),
        get_reffes(grid),
        collect(get_cell_type(grid)),
        OrientationStyle(grid),
    )
    return UnstructuredDiscreteModel(graded, get_grid_topology(uniform), get_face_labeling(uniform))
end

function cartesian_box(
        limits::NTuple{6, <:Real}, n::NTuple{3, Integer};
        isperiodic::NTuple{3, Bool} = (false, false, false),
    )
    return CartesianDiscreteModel(Tuple(float.(limits)), Tuple(Int.(n)); isperiodic = isperiodic)
end

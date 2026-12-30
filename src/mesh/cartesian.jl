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

"""
    fault_cell_vertices(y0, y1, y_fault, h; ratio = 2)

Vertical cell vertices on `[y0, y1]`. One cell of height `h` sits on
`[y_fault, y_fault + h]`. Each cell farther from that band is `ratio` times
the previous one, starting at `ratio * h`. Doubling stops when the next cell
would pass `y0` or `y1`; that leftover is the outer cell.
"""
function fault_cell_vertices(y0, y1, y_fault, h; ratio = 2.0)
    y0 < y_fault < y1 || throw(ArgumentError("the fault must lie inside the vertical interval"))
    h > 0 || throw(ArgumentError("fault cell height must be positive"))
    ratio > 1 || throw(ArgumentError("cell ratio must be greater than 1"))
    y_hi = y_fault + h
    y0 < y_fault && y_hi < y1 || throw(
        ArgumentError("one fault cell of height $h does not fit in [$y0, $y1]"),
    )
    below = _geometric_widths(y_fault - y0, h * ratio, ratio)
    above = _geometric_widths(y1 - y_hi, h * ratio, ratio)
    y = Float64[y0]
    for width in reverse(below)
        push!(y, y[end] + width)
    end
    y[end] = y_fault
    push!(y, y_hi)
    for width in above
        push!(y, y[end] + width)
    end
    y[end] = y1
    return y
end

"""
    fault_band_vertices(y0, y1, y_fault, h; nband = 11, h_max = 4000, ny_max = 100)

Vertical cell vertices on `[y0, y1]`. `nband` cells of height `h` sit around
the fault: `(nband - 1) ÷ 2` cells below `y_fault`, the fault cell on
`[y_fault, y_fault + h]`, and the rest of the band above that. Outside the
band the height grows geometrically up to `h_max` and then stays at most
`h_max`. The smallest ratio that keeps the cell count at or below `ny_max`
is used, so the growth stays as gradual as that limit allows.
"""
function fault_band_vertices(
        y0, y1, y_fault, h;
        nband::Integer = 11, h_max = 4000.0, ny_max::Integer = 100,
    )
    y0 < y_fault < y1 || throw(ArgumentError("the fault must lie inside the vertical interval"))
    h > 0 || throw(ArgumentError("fault cell height must be positive"))
    nband >= 1 || throw(ArgumentError("fault band needs at least one cell"))
    h_max >= h || throw(ArgumentError("maximum cell size must be at least the fault cell"))
    ny_max >= nband || throw(ArgumentError("ny_max must fit the fault band"))
    n_below = (Int(nband) - 1) ÷ 2
    n_above = Int(nband) - 1 - n_below
    band_lo = y_fault - n_below * h
    band_hi = y_fault + h + n_above * h
    y0 < band_lo && band_hi < y1 || throw(
        ArgumentError("a band of $nband cells of height $h does not fit in [$y0, $y1]"),
    )
    budget = Int(ny_max) - Int(nband)
    span_below = band_lo - y0
    span_above = y1 - band_hi
    below, above = _band_outer_widths(span_below, span_above, h, float(h_max), budget)
    y = Float64[y0]
    for width in reverse(below)
        push!(y, y[end] + width)
    end
    y[end] = band_lo
    i_fault = length(y) + n_below
    for _ in 1:nband
        push!(y, y[end] + h)
    end
    y[i_fault] = y_fault
    y[i_fault + 1] = y_fault + h
    y[end] = band_hi
    for width in above
        push!(y, y[end] + width)
    end
    y[end] = y1
    return y
end

function _band_outer_widths(span_below, span_above, h, h_max, budget)
    budget >= 0 || throw(ArgumentError("ny_max is smaller than the fault band"))
    for ratio in 1.02:0.005:2.5
        below = _grow_then_cap(span_below, min(h * ratio, h_max), ratio, h_max)
        above = _grow_then_cap(span_above, min(h * ratio, h_max), ratio, h_max)
        length(below) + length(above) <= budget || continue
        maximum(below; init = 0.0) <= h_max * (1 + 1.0e-12) || continue
        maximum(above; init = 0.0) <= h_max * (1 + 1.0e-12) || continue
        return below, above
    end
    throw(ArgumentError("no smooth grading fits in $budget outer cells with max size $h_max"))
end

"Geometric growth from `first` up to `h_max`, then equal cells of size at most `h_max`."
function _grow_then_cap(span, first, ratio, h_max)
    span <= 0 && return Float64[]
    widths = Float64[]
    left = float(span)
    height = float(first)
    while left > h_max + 1.0e-9 && height < h_max - 1.0e-12
        cell = min(height, left)
        if left - cell <= 1.0e-9
            push!(widths, left)
            return widths
        end
        push!(widths, cell)
        left -= cell
        height = min(height * ratio, h_max)
    end
    append!(widths, _equal_fill(left, h_max))
    return widths
end

function _equal_fill(span, h_max)
    span <= 1.0e-12 && return Float64[]
    n = max(1, ceil(Int, span / h_max - 1.0e-12))
    return fill(span / n, n)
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

"""
    tag_box_free_slip!(model)

Retag the boundary of an axis-aligned box for free slip. A face that lies on a
wall normal to axis `i` gets that velocity component as Dirichlet. An edge or a
corner that lies on two walls gets both normal components. The tangential
components stay free, and their zero shear traction is the natural boundary
condition. Returns the new tag names and the matching Gridap `dirichlet_masks`.
Call this once; the original `"boundary"` tag no longer owns those faces.
"""
function tag_box_free_slip!(model)
    D = num_cell_dims(model)
    topo = get_grid_topology(model)
    labels = get_face_labeling(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    lows = ntuple(i -> minimum(point -> point[i], coords), D)
    highs = ntuple(i -> maximum(point -> point[i], coords), D)
    span = maximum(highs[i] - lows[i] for i in 1:D)
    tol = 1.0e-8 * max(span, 1.0)
    boundary_tag = get_tag_from_name(labels, "boundary")
    boundary_entities = labels.tag_to_entities[boundary_tag]
    mask_entity = Dict{NTuple{D, Bool}, Int32}()
    next_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    tagged = 0
    for d in 0:(D - 1)
        face_vertices = Gridap.Geometry.get_faces(topo, d, 0)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in 1:Gridap.Geometry.num_faces(topo, d)
            face_entity[face] in boundary_entities || continue
            mask = _box_normal_mask(coords, face_vertices[face], lows, highs, tol)
            any(mask) || throw(
                ArgumentError("boundary face $face of dimension $d is not on an axis-aligned wall"),
            )
            if !haskey(mask_entity, mask)
                mask_entity[mask] = next_entity
                next_entity += Int32(1)
            end
            face_entity[face] = mask_entity[mask]
            tagged += 1
        end
    end
    tagged > 0 || throw(ArgumentError("the mesh has no boundary face to mark as free slip"))
    masks = sort!(collect(keys(mask_entity)); by = mask -> Tuple(Int.(mask)))
    tags = String[]
    for mask in masks
        name = "free_slip_" * join(Int.(mask))
        add_tag!(labels, name, Int32[mask_entity[mask]])
        push!(tags, name)
    end
    return tags, masks
end

"Normal-velocity mask of a box face: axis `i` is constrained when the face lies on either wall normal to `i`."
function _box_normal_mask(coords, vertices, lows, highs, tol)
    D = length(lows)
    return ntuple(D) do i
        on_low = all(vertex -> abs(coords[vertex][i] - lows[i]) <= tol, vertices)
        on_high = all(vertex -> abs(coords[vertex][i] - highs[i]) <= tol, vertices)
        return on_low || on_high
    end
end

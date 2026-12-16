"""
    brick_split(n; x, y, z)

Axis-aligned partition of the unit cube. `x`, `y`, and `z` are the brick limits
and must fall on the lines of an `n`³ Cartesian mesh. `+z` is up. Faces of the
cut are tagged `"interface"`; the cube wall keeps `"boundary"`.
"""
struct BrickSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    box::NTuple{6, Float64}
    n::Int
end

function brick_split(
        n::Integer = 8;
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.25, 0.75),
        z::NTuple{2, <:Real} = (0.25, 0.75),
    )
    dx = 1.0 / n
    for limit in (x..., y..., z...)
        isapprox(limit / dx, round(limit / dx); atol = 1.0e-10) ||
            throw(ArgumentError("brick limits must lie on the 1/$n grid, got $limit"))
    end
    box = (
        float(x[1]), float(x[2]), float(y[1]), float(y[2]), float(z[1]), float(z[2]),
    )
    box[1] < box[2] && box[3] < box[4] && box[5] < box[6] ||
        throw(ArgumentError("each brick interval must be non-empty"))
    model = cartesian_box((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), (Int(n), Int(n), Int(n)))
    mask = _brick_cell_inside(model, box)
    any(mask) || throw(ArgumentError("the brick contains no cells"))
    all(mask) && throw(ArgumentError("the brick covers the whole cube"))
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    return BrickSplit(model, inner, outer, box, Int(n))
end

function _brick_cell_inside(model, box)
    x0, x1, y0, y1, z0, z1 = box
    centers = map(get_cell_coordinates(get_grid(model))) do vertices
        center = sum(vertices) / length(vertices)
        return (x0 < center[1] < x1) && (y0 < center[2] < y1) && (z0 < center[3] < z1)
    end
    return collect(centers)
end

function in_brick(point, box::NTuple{6, Float64})
    return box[1] < point[1] < box[2] &&
        box[3] < point[2] < box[4] &&
        box[5] < point[3] < box[6]
end

"Outward normal of the brick. Corners take the nearest face."
function brick_normal(point, box::NTuple{6, Float64})
    distances = (
        abs(point[1] - box[1]), abs(point[1] - box[2]),
        abs(point[2] - box[3]), abs(point[2] - box[4]),
        abs(point[3] - box[5]), abs(point[3] - box[6]),
    )
    side = argmin(distances)
    normals = (
        VectorValue(-1.0, 0.0, 0.0),
        VectorValue(1.0, 0.0, 0.0),
        VectorValue(0.0, -1.0, 0.0),
        VectorValue(0.0, 1.0, 0.0),
        VectorValue(0.0, 0.0, -1.0),
        VectorValue(0.0, 0.0, 1.0),
    )
    return normals[side]
end

function on_brick_boundary(point, box::NTuple{6, Float64})
    tol = 1.0e-8
    x0, x1, y0, y1, z0, z1 = box
    inside_x = x0 - tol ≤ point[1] ≤ x1 + tol
    inside_y = y0 - tol ≤ point[2] ≤ y1 + tol
    inside_z = z0 - tol ≤ point[3] ≤ z1 + tol
    on_x = (abs(point[1] - x0) ≤ tol || abs(point[1] - x1) ≤ tol) && inside_y && inside_z
    on_y = (abs(point[2] - y0) ≤ tol || abs(point[2] - y1) ≤ tol) && inside_x && inside_z
    on_z = (abs(point[3] - z0) ≤ tol || abs(point[3] - z1) ≤ tol) && inside_x && inside_y
    return on_x || on_y || on_z
end

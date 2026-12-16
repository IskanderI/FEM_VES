"""
    prism_split(; nξ, nη, n_out, n_strike, angle)

The rotated rectangle extruded through the cube along strike. Coordinates are
`(x, strike, z)` with `+z` up and strike running from `y = 0` to `y = 1`.
The mantle of the prism is the coupling interface. The strike ends lie on the
cube walls and stay `"boundary"`.
"""
struct PrismSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    frame::SlabFrame
    n_strike::Int
end

function prism_split(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        n_strike::Integer = 4,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
    )
    n_strike > 0 || throw(ArgumentError("n_strike must be positive"))
    nodes2, _, cells2, n_inner, frame = _rotated_body(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
    )
    layers = Int(n_strike)
    nodes = Vector{VectorValue{3, Float64}}()
    stacked = Matrix{Int}(undef, length(nodes2), layers + 1)
    for layer in 0:layers
        strike = layer / layers
        for (id, point) in enumerate(nodes2)
            push!(nodes, VectorValue(point[1], strike, point[2]))
            stacked[id, layer + 1] = length(nodes)
        end
    end
    cells = Vector{Vector{Int32}}()
    for cell in cells2
        a, b, c, d = Int.(cell)
        for layer in 1:layers
            # Reference r follows the quad's v, s follows u, and t is strike.
            # Listing the quad as [a, c, b, d] keeps that map right-handed.
            low = (stacked[a, layer], stacked[c, layer], stacked[b, layer], stacked[d, layer])
            high = (
                stacked[a, layer + 1], stacked[c, layer + 1],
                stacked[b, layer + 1], stacked[d, layer + 1],
            )
            push!(cells, Int32[low..., high...])
        end
    end
    _check_hex_jacobians!(nodes, cells)
    mask = falses(length(cells))
    for cell in 1:n_inner
        mask[((cell - 1) * layers + 1):(cell * layers)] .= true
    end
    model = _model_from_grid(
        UnstructuredGrid(nodes, Table(cells), [HEX8], fill(Int8(1), length(cells))),
    )
    any(mask) || throw(ArgumentError("the prism contains no cells"))
    all(mask) && throw(ArgumentError("the prism covers the whole cube"))
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    return PrismSplit(model, inner, outer, frame, layers)
end

function _cross_section(point)
    return VectorValue(point[1], point[3])
end

function in_prism(frame, point)
    return 0.0 < point[2] < 1.0 && in_slab(frame, _cross_section(point))
end

"Outward normal of the prism mantle. The strike ends are cube walls, not the cut."
function prism_normal(frame, point)
    normal = slab_normal(frame, _cross_section(point))
    return VectorValue(normal[1], 0.0, normal[2])
end

function on_prism_boundary(frame, point)
    return -1.0e-8 ≤ point[2] ≤ 1.0 + 1.0e-8 && on_slab_boundary(frame, _cross_section(point))
end

function prism_pin(frame)
    pin = frame.center - frame.b * frame.ey
    return VectorValue(pin[1], 0.5, pin[2])
end

function _check_hex_jacobians!(nodes, cells)
    for (cell, ids) in enumerate(cells)
        det = _hex_center_det(ntuple(i -> nodes[ids[i]], 8))
        det > 1.0e-12 || throw(
            ArgumentError("hex $cell has a non-positive Jacobian ($det)"),
        )
    end
    return nothing
end

"Determinant of the trilinear map at the reference center."
function _hex_center_det(points)
    r = s = t = 0.5
    ∂r = (
        -(1 - s) * (1 - t), (1 - s) * (1 - t), -s * (1 - t), s * (1 - t),
        -(1 - s) * t, (1 - s) * t, -s * t, s * t,
    )
    ∂s = (
        -(1 - r) * (1 - t), -r * (1 - t), (1 - r) * (1 - t), r * (1 - t),
        -(1 - r) * t, -r * t, (1 - r) * t, r * t,
    )
    ∂t = (
        -(1 - r) * (1 - s), -r * (1 - s), -(1 - r) * s, -r * s,
        (1 - r) * (1 - s), r * (1 - s), (1 - r) * s, r * s,
    )
    column_r = sum(∂r[i] * points[i] for i in 1:8)
    column_s = sum(∂s[i] * points[i] for i in 1:8)
    column_t = sum(∂t[i] * points[i] for i in 1:8)
    return column_r[1] * (column_s[2] * column_t[3] - column_s[3] * column_t[2]) -
        column_r[2] * (column_s[1] * column_t[3] - column_s[3] * column_t[1]) +
        column_r[3] * (column_s[1] * column_t[2] - column_s[2] * column_t[1])
end

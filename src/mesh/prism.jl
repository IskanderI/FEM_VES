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

"""
Prism with a conforming lid on the original top.

The body is `prism_split`, cropped at the lid base when the rectangle would
leave the unit square. Coordinates are `(x, strike, z)` with `+z` up. The lid
sits above `base_z`.
"""
struct PrismSurfaceLayerMesh{G}
    grid::G
    region::Vector{Int}
    surface_layer::Vector{Int}
    frame::SlabFrame
    base_z::Float64
    polygon::Vector{VectorValue{2, Float64}}
    n_strike::Int
end

struct PrismSurfaceSplit
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    mesh::PrismSurfaceLayerMesh
end

function _extrude_quad_mesh(nodes2, cells2, n_strike)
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
            low = (stacked[a, layer], stacked[c, layer], stacked[b, layer], stacked[d, layer])
            high = (
                stacked[a, layer + 1], stacked[c, layer + 1],
                stacked[b, layer + 1], stacked[d, layer + 1],
            )
            push!(cells, Int32[low..., high...])
        end
    end
    _check_hex_jacobians!(nodes, cells)
    return nodes, cells
end

function prism_surface_layers(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        n_strike::Integer = 2,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 4,
        band::Real = 0.1,
        growth::Real = 4,
        amplitude::Real = 0.04,
        base_y::Real = 1,
    )
    n_strike > 0 || throw(ArgumentError("n_strike must be positive"))
    mesh = rotated_surface_layers(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
        layers = layers,
        band = band,
        growth = growth,
        amplitude = amplitude,
        base_y = base_y,
    )
    nodes2 = collect(get_node_coordinates(mesh.grid))
    cells2 = collect(get_cell_node_ids(mesh.grid))
    nodes, cells = _extrude_quad_mesh(nodes2, cells2, n_strike)
    region = Int[]
    surface_layer = Int[]
    for cell in eachindex(mesh.region)
        for _ in 1:Int(n_strike)
            push!(region, mesh.region[cell])
            push!(surface_layer, mesh.surface_layer[cell])
        end
    end
    grid = UnstructuredGrid(nodes, Table(cells), [HEX8], fill(Int8(1), length(cells)))
    return PrismSurfaceLayerMesh(
        grid, region, surface_layer, mesh.frame, mesh.base_y, mesh.polygon, Int(n_strike),
    )
end

"""
    prism_surface_split(; kwargs...)

Nested split of `prism_surface_layers`. The inner block is the prism below the
lid base. The outer block is the frame plus every `surface_layers` cell.
"""
function prism_surface_split(; kwargs...)
    mesh = prism_surface_layers(; kwargs...)
    model = _model_from_grid(mesh.grid)
    tag_surface_layers!(model, mesh.region .== 3)
    mask = mesh.region .== 1
    any(mask) || throw(ArgumentError("the surface-layer prism split has no inner cells"))
    all(mask) && throw(ArgumentError("the surface-layer prism split has no outer cells"))
    inner = _detach(tag_interface!(restrict(model, mask)))
    outer = _detach(tag_interface!(restrict(model, .!mask)))
    tag_open_top!(outer)
    return PrismSurfaceSplit(model, inner, outer, mesh)
end

"Walls that keep a Dirichlet velocity on the prism with a free-surface lid."
function on_prism_surface_wall(point; tol = 1.0e-8)
    x, y, z = Float64(point[1]), Float64(point[2]), Float64(point[3])
    return abs(x) <= tol || abs(x - 1) <= tol || abs(y) <= tol || abs(y - 1) <= tol || abs(z) <= tol
end

# Crop a rotated rectangle against the unit square. The clipped inclusion is a
# convex polygon. Inner cells fill that polygon; outer cells fill the complement.

function _slab_fits(frame)
    for (ξ, η) in ((-frame.a, -frame.b), (frame.a, -frame.b), (frame.a, frame.b), (-frame.a, frame.b))
        point = _slab_point(frame, ξ, η)
        (0 < point[1] < 1 && 0 < point[2] < 1) || return false
    end
    return true
end

function _open_slab_frame(half_length, half_width, angle)
    a = float(half_length)
    b = float(half_width)
    a > 0 && b > 0 || throw(ArgumentError("the rectangle half-sizes must be positive"))
    θ = deg2rad(float(angle))
    ex = VectorValue(cos(θ), sin(θ))
    ey = VectorValue(-sin(θ), cos(θ))
    return SlabFrame(VectorValue(0.5, 0.5), ex, ey, a, b)
end

function _in_closed_square(point; tol = 1.0e-12)
    return -tol <= point[1] <= 1 + tol && -tol <= point[2] <= 1 + tol
end

function _clip_edge(points, inside, intersect)
    isempty(points) && return points
    clipped = VectorValue{2, Float64}[]
    previous = points[end]
    previous_in = inside(previous)
    for current in points
        current_in = inside(current)
        if current_in
            previous_in || push!(clipped, intersect(previous, current))
            push!(clipped, current)
        elseif previous_in
            push!(clipped, intersect(previous, current))
        end
        previous = current
        previous_in = current_in
    end
    return clipped
end

function _intersect_vertical(a, b, x)
    t = (x - a[1]) / (b[1] - a[1])
    return VectorValue(x, a[2] + t * (b[2] - a[2]))
end

function _intersect_horizontal(a, b, y)
    t = (y - a[2]) / (b[2] - a[2])
    return VectorValue(a[1] + t * (b[1] - a[1]), y)
end

"""
    clip_rectangle_to_unit_square(frame)

Sutherland–Hodgman clip of the rotated rectangle against `[0, 1]²`.
"""
function clip_rectangle_to_unit_square(frame)
    points = VectorValue{2, Float64}[_slab_point(frame, ξ, η) for (ξ, η) in ((-frame.a, -frame.b), (frame.a, -frame.b), (frame.a, frame.b), (-frame.a, frame.b))]
    points = _clip_edge(points, p -> p[1] >= 0, (a, b) -> _intersect_vertical(a, b, 0.0))
    points = _clip_edge(points, p -> p[1] <= 1, (a, b) -> _intersect_vertical(a, b, 1.0))
    points = _clip_edge(points, p -> p[2] >= 0, (a, b) -> _intersect_horizontal(a, b, 0.0))
    points = _clip_edge(points, p -> p[2] <= 1, (a, b) -> _intersect_horizontal(a, b, 1.0))
    length(points) >= 3 || throw(ArgumentError("the cropped inclusion is empty"))
    cleaned = VectorValue{2, Float64}[points[1]]
    for point in points[2:end]
        hypot(point[1] - cleaned[end][1], point[2] - cleaned[end][2]) > 1.0e-12 && push!(cleaned, point)
    end
    if length(cleaned) > 1 && hypot(cleaned[1][1] - cleaned[end][1], cleaned[1][2] - cleaned[end][2]) <= 1.0e-12
        pop!(cleaned)
    end
    length(cleaned) >= 3 || throw(ArgumentError("the cropped inclusion is empty"))
    return cleaned
end

function _polygon_centroid(vertices)
    area = 0.0
    cx = 0.0
    cy = 0.0
    n = length(vertices)
    for i in 1:n
        a = vertices[i]
        b = vertices[mod1(i + 1, n)]
        cross = a[1] * b[2] - b[1] * a[2]
        area += cross
        cx += (a[1] + b[1]) * cross
        cy += (a[2] + b[2]) * cross
    end
    area *= 0.5
    abs(area) > 1.0e-16 || throw(ArgumentError("the cropped inclusion has no area"))
    return VectorValue(cx / (6 * area), cy / (6 * area))
end

function _on_square_wall(point; tol = 1.0e-10)
    return abs(point[1]) <= tol || abs(point[1] - 1) <= tol || abs(point[2]) <= tol || abs(point[2] - 1) <= tol
end

function _same_square_wall(a, b; tol = 1.0e-10)
    abs(a[1]) <= tol && abs(b[1]) <= tol && return true
    abs(a[1] - 1) <= tol && abs(b[1] - 1) <= tol && return true
    abs(a[2]) <= tol && abs(b[2]) <= tol && return true
    abs(a[2] - 1) <= tol && abs(b[2] - 1) <= tol && return true
    return false
end

function _square_perimeter(point)
    x = clamp(Float64(point[1]), 0.0, 1.0)
    y = clamp(Float64(point[2]), 0.0, 1.0)
    abs(y) <= 1.0e-10 && return x
    abs(x - 1) <= 1.0e-10 && return 1 + y
    abs(y - 1) <= 1.0e-10 && return 3 - x
    abs(x) <= 1.0e-10 && return 4 - y
    throw(ArgumentError("point $point is not on the unit-square wall"))
end

function _square_point(s)
    s = mod(s, 4.0)
    s < 1 && return VectorValue(s, 0.0)
    s < 2 && return VectorValue(1.0, s - 1)
    s < 3 && return VectorValue(3 - s, 1.0)
    return VectorValue(0.0, 4 - s)
end

function _ray_hit_square(origin, direction)
    ox, oy = Float64(origin[1]), Float64(origin[2])
    dx, dy = Float64(direction[1]), Float64(direction[2])
    best = Inf
    hit = origin
    for (wall, denom, numer) in (
            (0.0, dx, -ox),
            (1.0, dx, 1 - ox),
            (0.0, dy, -oy),
            (1.0, dy, 1 - oy),
        )
        abs(denom) <= 1.0e-16 && continue
        t = numer / denom
        t > 1.0e-12 || continue
        point = VectorValue(ox + t * dx, oy + t * dy)
        _in_closed_square(point; tol = 1.0e-8) || continue
        if t < best
            best = t
            hit = VectorValue(clamp(point[1], 0.0, 1.0), clamp(point[2], 0.0, 1.0))
        end
    end
    isfinite(best) || throw(ArgumentError("outward ray from $origin missed the unit square"))
    return hit
end

function _wall_chain(start, stop)
    s0 = _square_perimeter(start)
    s1 = _square_perimeter(stop)
    s1 < s0 && (s1 += 4)
    points = VectorValue{2, Float64}[start]
    for corner_s in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
        s0 + 1.0e-10 < corner_s < s1 - 1.0e-10 || continue
        push!(points, _square_point(corner_s))
    end
    hypot(stop[1] - points[end][1], stop[2] - points[end][2]) > 1.0e-12 && push!(points, stop)
    return points
end

function _emit_spider_polygon!(cells, nodes, index, vertices, n_edge, n_rad)
    _emit_convex_polygon!(cells, nodes, index, vertices, n_edge, n_rad, "inner")
    return nothing
end

function _same_point(a, b; tol = 1.0e-10)
    return hypot(Float64(a[1] - b[1]), Float64(a[2] - b[2])) <= tol
end

function _ring_area(vertices)
    area = 0.0
    n = length(vertices)
    for i in 1:n
        a = vertices[i]
        b = vertices[mod1(i + 1, n)]
        area += a[1] * b[2] - b[1] * a[2]
    end
    return 0.5 * area
end

function _clean_ring(vertices)
    cleaned = VectorValue{2, Float64}[]
    for point in vertices
        if isempty(cleaned) || !_same_point(point, cleaned[end])
            push!(cleaned, point)
        end
    end
    if length(cleaned) > 1 && _same_point(cleaned[1], cleaned[end])
        pop!(cleaned)
    end
    return cleaned
end

function _emit_convex_polygon!(cells, nodes, index, vertices, n_edge, n_rad, name)
    ring = _clean_ring(vertices)
    length(ring) >= 3 || return nothing
    _ring_area(ring) < 0 && reverse!(ring)
    centre = _polygon_centroid(ring)
    n = length(ring)
    mids = [(ring[i] + ring[mod1(i + 1, n)]) / 2 for i in 1:n]
    # A sector quad maps its two cut half-edges onto different bilinear
    # directions. Equal counts keep those nodes on the same points that the
    # neighbouring block uses, so the cut welds.
    n_edge == n_rad || throw(
        ArgumentError("a cropped spider needs the same count on every sector side"),
    )
    n_side = Int(n_edge)
    for i in 1:n
        prev_mid = mids[mod1(i - 1, n)]
        vertex = ring[i]
        next_mid = mids[i]
        _emit_block!(
            cells, nodes, index, (centre, prev_mid, vertex, next_mid),
            n_side, n_side, "$name sector $i",
        )
    end
    return nothing
end

function _emit_outer_chain!(cells, nodes, index, a, b, chain, n_edge, n_out, name)
    ring = VectorValue{2, Float64}[a, b]
    for k in (length(chain) - 1):-1:2
        push!(ring, chain[k])
    end
    _same_point(chain[1], a) || push!(ring, chain[1])
    _same_point(chain[end], b) || push!(ring, chain[end])
    _emit_convex_polygon!(cells, nodes, index, ring, n_edge, n_out, name)
    return nothing
end

function _emit_outer_polygon!(cells, nodes, index, vertices, n_edge, n_out)
    n = length(vertices)
    hits = VectorValue{2, Float64}[]
    centre = _polygon_centroid(vertices)
    for vertex in vertices
        if _on_square_wall(vertex)
            push!(hits, VectorValue(clamp(Float64(vertex[1]), 0.0, 1.0), clamp(Float64(vertex[2]), 0.0, 1.0)))
        else
            push!(hits, _ray_hit_square(vertex, vertex - centre))
        end
    end
    for i in 1:n
        a = vertices[i]
        b = vertices[mod1(i + 1, n)]
        wall_a = _on_square_wall(a)
        wall_b = _on_square_wall(b)
        _same_square_wall(a, b) && continue
        if !wall_a && !wall_b
            chain = _wall_chain(hits[i], hits[mod1(i + 1, n)])
            _emit_outer_chain!(cells, nodes, index, a, b, chain, n_edge, n_out, "outer edge $i")
        elseif wall_a && wall_b
            # The edge cuts a square corner. The outer piece is that corner.
            chain = _wall_chain(a, b)
            _emit_outer_chain!(cells, nodes, index, a, b, chain, n_edge, n_out, "outer edge $i")
        elseif wall_b
            chain = _wall_chain(hits[i], b)
            _emit_outer_chain!(cells, nodes, index, a, b, chain, n_edge, n_out, "outer edge $i")
        else
            chain = _wall_chain(a, hits[mod1(i + 1, n)])
            _emit_outer_chain!(cells, nodes, index, a, b, chain, n_edge, n_out, "outer edge $i")
        end
    end
    return nothing
end

function _cropped_body(; nξ, nη, n_out, frame)
    vertices = clip_rectangle_to_unit_square(frame)
    # One count on every spider side, including the shared cut, so inner and
    # outer nodes weld. `n_out` still sets a floor on that count.
    n_half = max(Int(nξ) ÷ 2, Int(nη) ÷ 2, Int(n_out), 2)
    nodes = Vector{VectorValue{2, Float64}}()
    index = Dict{NTuple{2, Int}, Int}()
    cells = Vector{Vector{Int32}}()
    _emit_spider_polygon!(cells, nodes, index, vertices, n_half, n_half)
    n_inner = length(cells)
    _emit_outer_polygon!(cells, nodes, index, vertices, n_half, n_half)
    n_inner < length(cells) || throw(ArgumentError("the cropped inclusion leaves no outer frame"))
    return nodes, index, cells, n_inner, frame
end

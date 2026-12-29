"Point values on a linear quad mesh. Gridap's inverse map starts at a reference corner and drops some spider cells."
struct QuadFieldCache{T}
    corners::Vector{NTuple{4, NTuple{2, Float64}}}
    boxes::Vector{NTuple{4, Float64}}
    buckets::Matrix{Vector{Int}}
    origin::NTuple{2, Float64}
    spacing::NTuple{2, Float64}
    dofs::Vector{T}
    ncomp::Int
end

function QuadFieldCache(field)
    trian = get_triangulation(field)
    coordinates = collect(get_cell_coordinates(trian))
    corners = NTuple{4, NTuple{2, Float64}}[]
    for vertices in coordinates
        length(vertices) == 4 || throw(ArgumentError("quad sampling needs quadrilateral cells"))
        push!(corners, ntuple(i -> (Float64(vertices[i][1]), Float64(vertices[i][2])), 4))
    end
    boxes = NTuple{4, Float64}[]
    for cell in corners
        xs = (cell[1][1], cell[2][1], cell[3][1], cell[4][1])
        ys = (cell[1][2], cell[2][2], cell[3][2], cell[4][2])
        push!(boxes, (minimum(xs), maximum(xs), minimum(ys), maximum(ys)))
    end
    dofs_raw = collect(get_cell_dof_values(field))
    ncomp = length(first(dofs_raw))
    ncomp == 18 || ncomp == 4 || throw(
        ArgumentError("quad sampling supports Q2 velocity or Q1 pressure, got $ncomp dofs"),
    )
    dofs = [ntuple(i -> Float64(dofs_raw[cell][i]), ncomp) for cell in eachindex(dofs_raw)]
    xmin = minimum(box[1] for box in boxes)
    xmax = maximum(box[2] for box in boxes)
    ymin = minimum(box[3] for box in boxes)
    ymax = maximum(box[4] for box in boxes)
    ncell = length(corners)
    nb = max(8, ceil(Int, sqrt(ncell)))
    dx = max((xmax - xmin) / nb, eps())
    dy = max((ymax - ymin) / nb, eps())
    buckets = [Int[] for _ in 1:nb, _ in 1:nb]
    for (cell, box) in enumerate(boxes)
        i0 = clamp(floor(Int, (box[1] - xmin) / dx) + 1, 1, nb)
        i1 = clamp(floor(Int, (box[2] - xmin) / dx) + 1, 1, nb)
        j0 = clamp(floor(Int, (box[3] - ymin) / dy) + 1, 1, nb)
        j1 = clamp(floor(Int, (box[4] - ymin) / dy) + 1, 1, nb)
        for j in j0:j1, i in i0:i1
            push!(buckets[i, j], cell)
        end
    end
    return QuadFieldCache(corners, boxes, buckets, (xmin, ymin), (dx, dy), dofs, ncomp)
end

function _quad_cacheable(field)
    try
        trian = get_triangulation(field)
        coordinates = get_cell_coordinates(trian)
        isempty(coordinates) && return false
        length(first(first(coordinates))) == 2 || return false
        length(first(coordinates)) == 4 || return false
        dofs = get_cell_dof_values(field)
        ncomp = length(first(dofs))
        return ncomp == 18 || ncomp == 4
    catch
        return false
    end
end

function quad_sample(cache::QuadFieldCache, point)
    target = point isa VectorValue ? (Float64(point[1]), Float64(point[2])) :
        (Float64(point[1]), Float64(point[2]))
    cell, ref = _locate_quad(cache, target)
    if cache.ncomp == 18
        vx, vy = _q2_quad_value(cache.dofs[cell], ref)
        return VectorValue(vx, vy)
    end
    return _q1_quad_value(cache.dofs[cell], ref)
end

function _quad_phi1d(t, node)
    node == 0 && return (1 - t) * (1 - 2t)
    node == 1 && return 4t * (1 - t)
    return t * (2t - 1)
end

function _q1_quad_value(dofs, ref)
    u, v = ref
    weights = ((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v)
    return sum(weights[i] * dofs[i] for i in 1:4)
end

function _q2_quad_value(dofs, ref)
    u, v = ref
    φu = (_quad_phi1d(u, 0), _quad_phi1d(u, 1), _quad_phi1d(u, 2))
    φv = (_quad_phi1d(v, 0), _quad_phi1d(v, 1), _quad_phi1d(v, 2))
    weights = (
        φu[1] * φv[1], φu[3] * φv[1], φu[1] * φv[3], φu[3] * φv[3],
        φu[2] * φv[1], φu[2] * φv[3], φu[1] * φv[2], φu[3] * φv[2],
        φu[2] * φv[2],
    )
    vx = sum(weights[i] * dofs[i] for i in 1:9)
    vy = sum(weights[i] * dofs[i + 9] for i in 1:9)
    return vx, vy
end

function _quad_position(corners, ref)
    u, v = ref
    weights = ((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v)
    return (
        sum(weights[i] * corners[i][1] for i in 1:4),
        sum(weights[i] * corners[i][2] for i in 1:4),
    )
end

function _quad_jacobian(corners, ref)
    u, v = ref
    ∂u = (-(1 - v), (1 - v), -v, v)
    ∂v = (-(1 - u), -u, (1 - u), u)
    return (
        (sum(∂u[i] * corners[i][1] for i in 1:4), sum(∂u[i] * corners[i][2] for i in 1:4)),
        (sum(∂v[i] * corners[i][1] for i in 1:4), sum(∂v[i] * corners[i][2] for i in 1:4)),
    )
end

function _invert_quad(corners, target)
    ref = (0.5, 0.5)
    residual = Inf
    for _ in 1:25
        position = _quad_position(corners, ref)
        delta = (target[1] - position[1], target[2] - position[2])
        residual = hypot(delta[1], delta[2])
        residual < 1.0e-12 && return ref, residual
        (dxdu, dxdv) = _quad_jacobian(corners, ref)
        det = dxdu[1] * dxdv[2] - dxdu[2] * dxdv[1]
        abs(det) > 1.0e-18 || break
        du = (dxdv[2] * delta[1] - dxdv[1] * delta[2]) / det
        dv = (-dxdu[2] * delta[1] + dxdu[1] * delta[2]) / det
        ref = (ref[1] + du, ref[2] + dv)
        maximum(abs, ref) > 5 && break
    end
    return ref, residual
end

function _quad_bucket(cache::QuadFieldCache, target)
    nbx, nby = size(cache.buckets)
    i = clamp(floor(Int, (target[1] - cache.origin[1]) / cache.spacing[1]) + 1, 1, nbx)
    j = clamp(floor(Int, (target[2] - cache.origin[2]) / cache.spacing[2]) + 1, 1, nby)
    return i, j
end

function _locate_quad(cache::QuadFieldCache, target)
    best = 0
    best_ref = (0.5, 0.5)
    best_residual = Inf
    nbx, nby = size(cache.buckets)
    i0, j0 = _quad_bucket(cache, target)
    seen = Set{Int}()
    for ring in 0:max(nbx, nby)
        found = false
        for j in max(1, j0 - ring):min(nby, j0 + ring), i in max(1, i0 - ring):min(nbx, i0 + ring)
            ring > 0 && (i0 - ring < i < i0 + ring) && (j0 - ring < j < j0 + ring) && continue
            for cell in cache.buckets[i, j]
                cell in seen && continue
                push!(seen, cell)
                box = cache.boxes[cell]
                pad = 1.0e-8
                if target[1] < box[1] - pad || target[1] > box[2] + pad ||
                        target[2] < box[3] - pad || target[2] > box[4] + pad
                    residual = hypot(
                        target[1] - clamp(target[1], box[1], box[2]),
                        target[2] - clamp(target[2], box[3], box[4]),
                    )
                    if residual < best_residual
                        best = cell
                        best_residual = residual
                    end
                    continue
                end
                ref, residual = _invert_quad(cache.corners[cell], target)
                inside = all(x -> -1.0e-6 ≤ x ≤ 1.0 + 1.0e-6, ref)
                if inside && residual < 1.0e-8
                    return cell, ntuple(k -> clamp(ref[k], 0.0, 1.0), 2)
                end
                if residual < best_residual
                    best = cell
                    best_ref = ref
                    best_residual = residual
                    found = true
                end
            end
        end
        best > 0 && best_residual < 1.0e-8 && ring >= 1 && break
        found || ring > 2 && best > 0 && break
    end
    best == 0 && error("no quad contains $target")
    return best, ntuple(k -> clamp(best_ref[k], 0.0, 1.0), 2)
end

"Point values on a linear hex mesh. Gridap's search drops some distorted cells."
struct HexCache
    corners::Vector{NTuple{8, NTuple{3, Float64}}}
    velocity::Vector{NTuple{81, Float64}}
    pressure::Vector{NTuple{8, Float64}}
end

function HexCache(problem::StokesProblem)
    problem.uh === nothing && error("solve_stokes! has not been called")
    coordinates = collect(get_cell_coordinates(get_grid(problem.model)))
    corners = map(coordinates) do vertices
        ntuple(i -> (vertices[i][1], vertices[i][2], vertices[i][3]), 8)
    end
    velocity_dofs = collect(get_cell_dof_values(problem.uh))
    pressure_dofs = collect(get_cell_dof_values(problem.ph))
    velocity = [ntuple(i -> velocity_dofs[cell][i], 81) for cell in eachindex(velocity_dofs)]
    pressure = [ntuple(i -> pressure_dofs[cell][i], 8) for cell in eachindex(pressure_dofs)]
    return HexCache(corners, velocity, pressure)
end

function hex_velocity(cache::HexCache, point)
    cell, ref = _locate_hex(cache.corners, point)
    vx, vy, vz = _q2_value(cache.velocity[cell], ref)
    return VectorValue(vx, vy, vz)
end

function hex_pressure(cache::HexCache, point)
    cell, ref = _locate_hex(cache.corners, point)
    return _trilinear_value(cache.pressure[cell], ref)
end

function hex_gradient(cache::HexCache, point)
    cell, ref = _locate_hex(cache.corners, point)
    inverse = _invert3(_hex_jacobian(cache.corners[cell], ref))
    reference = _q2_reference_gradient(cache.velocity[cell], ref)
    # `_invert3` returns rows of J^{-1}. ∇_x u = J^{-T} ∇_r u, so
    # ∂j of component i is sum_a (J^{-1})[a, j] * ∂a of that component.
    physical = ntuple(3) do j
        ntuple(3) do i
            return sum(inverse[a][j] * reference[i][a] for a in 1:3)
        end
    end
    return TensorValue(
        physical[1][1], physical[1][2], physical[1][3],
        physical[2][1], physical[2][2], physical[2][3],
        physical[3][1], physical[3][2], physical[3][3],
    )
end

const _Q2_RST = (
    (0, 0, 0), (2, 0, 0), (0, 2, 0), (2, 2, 0),
    (0, 0, 2), (2, 0, 2), (0, 2, 2), (2, 2, 2),
    (1, 0, 0), (1, 2, 0), (1, 0, 2), (1, 2, 2),
    (0, 1, 0), (2, 1, 0), (0, 1, 2), (2, 1, 2),
    (0, 0, 1), (2, 0, 1), (0, 2, 1), (2, 2, 1),
    (1, 1, 0), (1, 1, 2), (1, 0, 1), (1, 2, 1),
    (0, 1, 1), (2, 1, 1), (1, 1, 1),
)

function _phi1d(t, node)
    node == 0 && return (1 - t) * (1 - 2t)
    node == 1 && return 4t * (1 - t)
    return t * (2t - 1)
end

function _dphi1d(t, node)
    node == 0 && return 4t - 3
    node == 1 && return 4 - 8t
    return 4t - 1
end

function _q2_value(dofs, ref)
    r, s, t = ref
    vx = vy = vz = 0.0
    for node in 1:27
        ir, is, it = _Q2_RST[node]
        weight = _phi1d(r, ir) * _phi1d(s, is) * _phi1d(t, it)
        vx += weight * dofs[node]
        vy += weight * dofs[node + 27]
        vz += weight * dofs[node + 54]
    end
    return vx, vy, vz
end

"Reference gradient of each velocity component, as (∂r, ∂s, ∂t)."
function _q2_reference_gradient(dofs, ref)
    r, s, t = ref
    accumulated = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    for node in 1:27
        ir, is, it = _Q2_RST[node]
        φr, φs, φt = _phi1d(r, ir), _phi1d(s, is), _phi1d(t, it)
        dr, ds, dt = _dphi1d(r, ir), _dphi1d(s, is), _dphi1d(t, it)
        weights = (dr * φs * φt, φr * ds * φt, φr * φs * dt)
        for component in 1:3
            value = dofs[node + 27 * (component - 1)]
            previous = accumulated[component]
            accumulated[component] = (
                previous[1] + weights[1] * value,
                previous[2] + weights[2] * value,
                previous[3] + weights[3] * value,
            )
        end
    end
    return (accumulated[1], accumulated[2], accumulated[3])
end

function _trilinear_value(dofs, ref)
    weights = _trilinear_weights(ref...)
    return sum(weights[i] * dofs[i] for i in 1:8)
end

function _trilinear_weights(r, s, t)
    return (
        (1 - r) * (1 - s) * (1 - t), r * (1 - s) * (1 - t),
        (1 - r) * s * (1 - t), r * s * (1 - t),
        (1 - r) * (1 - s) * t, r * (1 - s) * t,
        (1 - r) * s * t, r * s * t,
    )
end

function _trilinear_derivatives(r, s, t)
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
    return ∂r, ∂s, ∂t
end

function _hex_jacobian(corners, ref)
    ∂r, ∂s, ∂t = _trilinear_derivatives(ref...)
    column = function (weights)
        return ntuple(
            component -> sum(weights[i] * corners[i][component] for i in 1:8), 3,
        )
    end
    return (column(∂r), column(∂s), column(∂t))
end

function _hex_position(corners, ref)
    weights = _trilinear_weights(ref...)
    return ntuple(
        component -> sum(weights[i] * corners[i][component] for i in 1:8), 3,
    )
end

function _invert3(columns)
    a, b, c = columns
    det = a[1] * (b[2] * c[3] - b[3] * c[2]) -
        a[2] * (b[1] * c[3] - b[3] * c[1]) +
        a[3] * (b[1] * c[2] - b[2] * c[1])
    abs(det) > 1.0e-18 || error("the hex Jacobian is singular")
    # Each tuple is a row of J^{-1}: (b×c, c×a, a×b) / det.
    return (
        (
            (b[2] * c[3] - b[3] * c[2]) / det,
            (b[3] * c[1] - b[1] * c[3]) / det,
            (b[1] * c[2] - b[2] * c[1]) / det,
        ),
        (
            (c[2] * a[3] - c[3] * a[2]) / det,
            (c[3] * a[1] - c[1] * a[3]) / det,
            (c[1] * a[2] - c[2] * a[1]) / det,
        ),
        (
            (a[2] * b[3] - a[3] * b[2]) / det,
            (a[3] * b[1] - a[1] * b[3]) / det,
            (a[1] * b[2] - a[2] * b[1]) / det,
        ),
    )
end

function _solve3(columns, rhs)
    inverse = _invert3(columns)
    return ntuple(
        i -> inverse[i][1] * rhs[1] + inverse[i][2] * rhs[2] + inverse[i][3] * rhs[3], 3,
    )
end

function _invert_hex(corners, target)
    ref = (0.5, 0.5, 0.5)
    residual = Inf
    for _ in 1:25
        position = _hex_position(corners, ref)
        delta = ntuple(i -> target[i] - position[i], 3)
        residual = sqrt(sum(x -> x^2, delta))
        residual < 1.0e-12 && return ref, residual
        step = _solve3(_hex_jacobian(corners, ref), delta)
        ref = ntuple(i -> ref[i] + step[i], 3)
        maximum(abs, ref) > 5 && break
    end
    return ref, residual
end

function _locate_hex(cells, point)
    target = (point[1], point[2], point[3])
    best = 0
    best_ref = (0.5, 0.5, 0.5)
    best_residual = Inf
    for (cell, corners) in enumerate(cells)
        ref, residual = _invert_hex(corners, target)
        inside = all(x -> -1.0e-6 ≤ x ≤ 1.0 + 1.0e-6, ref)
        if inside && residual < 1.0e-8
            return cell, ntuple(i -> clamp(ref[i], 0.0, 1.0), 3)
        end
        if residual < best_residual
            best = cell
            best_ref = ref
            best_residual = residual
        end
    end
    best == 0 && error("no hex contains $point")
    return best, ntuple(i -> clamp(best_ref[i], 0.0, 1.0), 3)
end

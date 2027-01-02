# pTatin-style local L2 projection of marker values onto the Q1 corners of
# each cell, then Q1 interpolation to Gauss points.

function _q1_weights(ξ::NTuple{2, Float64})
    ξ1, ξ2 = ξ
    return (
        (1 - ξ1) * (1 - ξ2),
        ξ1 * (1 - ξ2),
        (1 - ξ1) * ξ2,
        ξ1 * ξ2,
    )
end

function _q1_weights(ξ::NTuple{3, Float64})
    ξ1, ξ2, ξ3 = ξ
    return (
        (1 - ξ1) * (1 - ξ2) * (1 - ξ3),
        ξ1 * (1 - ξ2) * (1 - ξ3),
        (1 - ξ1) * ξ2 * (1 - ξ3),
        ξ1 * ξ2 * (1 - ξ3),
        (1 - ξ1) * (1 - ξ2) * ξ3,
        ξ1 * (1 - ξ2) * ξ3,
        (1 - ξ1) * ξ2 * ξ3,
        ξ1 * ξ2 * ξ3,
    )
end

function _q1_corners(::Val{2})
    return ((0, 0), (1, 0), (0, 1), (1, 1))
end

function _q1_corners(::Val{3})
    return (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    )
end

function _local_coordinate(x, lo, hi)
    return ntuple(d -> (x[d] - lo[d]) / max(hi[d] - lo[d], eps()), length(x))
end

function _node_index(I, corner)
    return ntuple(d -> (I[d] - 1) + corner[d], length(corner))
end

"""
    project_phase_ratios!(markers)

Project marker phases onto Q1 nodes. Empty nodes take phase 1.
"""
function project_phase_ratios!(markers::MarkerSet{D}) where {D}
    shared = markers_are_shared(markers)
    ratios_node = shared ? zeros(size(markers.ratios_node)) : markers.ratios_node
    weight_node = shared ? zeros(size(markers.weight_node)) : markers.weight_node
    fill!(ratios_node, 0.0)
    fill!(weight_node, 0.0)
    corners = _q1_corners(Val(D))
    foreach_owned_marker(markers) do ip, I, x
        lo, hi = _cell_bounds(markers, I)
        ξ = _local_coordinate(x, lo, hi)
        weights = _q1_weights(ξ)
        phase = marker_phase(markers, ip, I)
        for (k, corner) in enumerate(corners)
            node = _node_index(I isa CartesianIndex ? Tuple(I) : I, corner)
            w = weights[k]
            ratios_node[phase, node...] += w
            weight_node[node...] += w
        end
    end
    mpi_sum!(ratios_node)
    mpi_sum!(weight_node)
    nodes = CartesianIndices(weight_node)
    for node in nodes
        w = weight_node[node]
        if w > 0
            for phase in 1:markers.nphases
                ratios_node[phase, node] /= w
            end
        else
            ratios_node[1, node] = 1.0
        end
    end
    if shared
        if node_leader()
            copyto!(markers.ratios_node, ratios_node)
            copyto!(markers.weight_node, weight_node)
        end
        node_barrier!()
    end
    return markers
end

function _cell_of_point(markers::MarkerSet{D}, x) where {D}
    I = ntuple(D) do d
        verts = markers.vertices[d]
        i = searchsortedlast(verts, x[d])
        return clamp(i, 1, length(verts) - 1)
    end
    return I
end

"""
    phase_ratios_at(markers, x) -> Vector{Float64}

Q1 interpolation of the nodal phase ratios at a physical point.
"""
function phase_ratios_at(markers::MarkerSet{D}, x) where {D}
    cell = _cell_of_point(markers, x)
    lo = ntuple(d -> markers.vertices[d][cell[d]], D)
    hi = ntuple(d -> markers.vertices[d][cell[d] + 1], D)
    ξ = _local_coordinate(x, lo, hi)
    weights = _q1_weights(ξ)
    corners = _q1_corners(Val(D))
    ratios = zeros(markers.nphases)
    for (k, corner) in enumerate(corners)
        node = ntuple(d -> cell[d] + corner[d], D)
        for phase in 1:markers.nphases
            ratios[phase] += weights[k] * markers.ratios_node[phase, node...]
        end
    end
    total = sum(ratios)
    total > 0 && (ratios ./= total)
    return ratios
end

function majority_phase(ratios)
    return argmax(ratios)
end

function _harmonic_mix(ratios, values)
    acc = 0.0
    used = 0.0
    for i in eachindex(ratios)
        ratios[i] <= 0 && continue
        values[i] <= 0 && return 0.0
        isinf(values[i]) && continue
        acc += ratios[i] / values[i]
        used += ratios[i]
    end
    (acc > 0 && used > 0) || return Inf
    return used / acc
end

function _arithmetic_mix(ratios, values)
    acc = 0.0
    for i in eachindex(ratios)
        acc += ratios[i] * values[i]
    end
    return acc
end

"""
    mixed_phase(phases, ratios)

Mix density arithmetically and viscosity and shear modulus harmonically.
Plastic yield parameters come from the majority phase.
"""
function mixed_phase(phases::Vector{PhaseProperties}, ratios)
    id = majority_phase(ratios)
    major = phases[id]
    ρ = _arithmetic_mix(ratios, [phase.ρ for phase in phases])
    η = _harmonic_mix(ratios, [phase.η for phase in phases])
    G = _harmonic_mix(ratios, [phase.G for phase in phases])
    g = major.g
    return PhaseProperties(
        ρ, η, G, g, major.plastic, major.C, major.sinϕ, major.cosϕ,
        major.sinΨ, major.η_vp, major.Kb,
    )
end

function project_marker_scalar!(nodal, weight, markers::MarkerSet{D}, getter) where {D}
    fill!(nodal, 0.0)
    fill!(weight, 0.0)
    corners = _q1_corners(Val(D))
    foreach_owned_marker(markers) do ip, I, x
        lo, hi = _cell_bounds(markers, I)
        ξ = _local_coordinate(x, lo, hi)
        weights = _q1_weights(ξ)
        value = getter(ip, I)
        isfinite(value) || return
        for (k, corner) in enumerate(corners)
            node = _node_index(I isa CartesianIndex ? Tuple(I) : I, corner)
            w = weights[k]
            nodal[node...] += w * value
            weight[node...] += w
        end
    end
    mpi_sum!(nodal)
    mpi_sum!(weight)
    for node in CartesianIndices(weight)
        weight[node] > 0 && (nodal[node] /= weight[node])
    end
    return nodal
end

function scalar_at(nodal, markers::MarkerSet{D}, x) where {D}
    cell = _cell_of_point(markers, x)
    lo = ntuple(d -> markers.vertices[d][cell[d]], D)
    hi = ntuple(d -> markers.vertices[d][cell[d] + 1], D)
    ξ = _local_coordinate(x, lo, hi)
    weights = _q1_weights(ξ)
    corners = _q1_corners(Val(D))
    value = 0.0
    for (k, corner) in enumerate(corners)
        node = ntuple(d -> cell[d] + corner[d], D)
        value += weights[k] * nodal[node...]
    end
    return value
end

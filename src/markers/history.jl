function _marker_stress(markers::MarkerSet{2}, ip, I)
    τ = markers.τ
    return (Float64(_pget(τ.xx, ip, I)), Float64(_pget(τ.yy, ip, I)), Float64(_pget(τ.xy, ip, I)))
end

function _marker_stress(markers::MarkerSet{3}, ip, I)
    τ = markers.τ
    return (
        Float64(_pget(τ.xx, ip, I)), Float64(_pget(τ.yy, ip, I)), Float64(_pget(τ.zz, ip, I)),
        Float64(_pget(τ.yz, ip, I)), Float64(_pget(τ.xz, ip, I)), Float64(_pget(τ.xy, ip, I)),
    )
end

function _set_marker_stress!(markers::MarkerSet{2}, ip, I, τ)
    _pset!(markers.τ.xx, τ[1], ip, I)
    _pset!(markers.τ.yy, τ[2], ip, I)
    _pset!(markers.τ.xy, τ[3], ip, I)
    return nothing
end

function _set_marker_stress!(markers::MarkerSet{3}, ip, I, τ)
    _pset!(markers.τ.xx, τ[1], ip, I)
    _pset!(markers.τ.yy, τ[2], ip, I)
    _pset!(markers.τ.zz, τ[3], ip, I)
    _pset!(markers.τ.yz, τ[4], ip, I)
    _pset!(markers.τ.xz, τ[5], ip, I)
    _pset!(markers.τ.xy, τ[6], ip, I)
    return nothing
end

function _voigt_tensor(τ::NTuple{3, Float64})
    return SymTensorValue{2, Float64, 3}(τ[1], τ[3], τ[2])
end

function _voigt_tensor(τ::NTuple{6, Float64})
    return SymTensorValue{3, Float64, 6}(τ[1], τ[6], τ[4], τ[2], τ[5], τ[3])
end

function _tensor_voigt(τ::SymTensorValue{2})
    return (Float64(τ[1, 1]), Float64(τ[2, 2]), Float64(τ[1, 2]))
end

function _tensor_voigt(τ::SymTensorValue{3})
    return (
        Float64(τ[1, 1]), Float64(τ[2, 2]), Float64(τ[3, 3]),
        Float64(τ[2, 3]), Float64(τ[1, 3]), Float64(τ[1, 2]),
    )
end

function _vorticity(G, ::Val{2})
    return 0.5 * (Float64(G[2, 1]) - Float64(G[1, 2]))
end

function _vorticity(G, ::Val{3})
    return (
        Float64(G[3, 2] - G[2, 3]),
        Float64(G[1, 3] - G[3, 1]),
        Float64(G[2, 1] - G[1, 2]),
    )
end

function _rotate_marker_stress(τ::NTuple{3, Float64}, ω, dt)
    return GeoParams.rotate_elastic_stress2D(ω, τ, dt)
end

function _rotate_marker_stress(τ::NTuple{6, Float64}, ω, dt)
    rotated = GeoParams.rotate_elastic_stress3D(ω, τ, dt)
    return ntuple(i -> Float64(rotated[i]), 6)
end

"""
    update_marker_history!(problem)

Advance marker stress with the Maxwell / Drucker–Prager step at the marker,
using the solved velocity and pressure. Optional Jaumann rotation follows.
"""
function update_marker_history!(problem::StokesProblem)
    markers = problem.markers
    markers === nothing && return nothing
    markers.history || return nothing
    problem.uh === nothing && return nothing
    D = num_cell_dims(problem.model)
    strain = _fe_field(ε(problem.uh))
    pressure = problem.ph === nothing ? (_ -> 0.0) : _fe_field(problem.ph)
    gradient = markers.rotate ? _fe_field(∇(problem.uh)) : nothing
    dt = problem.dt
    foreach_marker(markers) do ip, I, x
        phase_id = marker_phase(markers, ip, I)
        phase = problem.phases[phase_id]
        εq = strain(x)
        τ_old = _voigt_tensor(_marker_stress(markers, ip, I))
        η = phase.η
        if problem.creep
            T = problem.thermal === nothing ? problem.T_ref : Float64(problem.thermal.Th(x))
            η = creep_viscosity(
                problem.materials[phase_id], strain_invariant(εq);
                T, P = Float64(pressure(x)),
            )
        end
        trial = maxwell_stress(εq, τ_old, η, phase.G, dt)
        if problem.plastic
            correction = drucker_prager_return(trial, Float64(pressure(x)), phase, dt)
            trial = correction.α * trial
            _pset!(markers.εpl, Float64(_pget(markers.εpl, ip, I)) + correction.λ * dt, ip, I)
        end
        τ_new = _tensor_voigt(trial)
        if markers.rotate && gradient !== nothing
            τ_new = _rotate_marker_stress(τ_new, _vorticity(gradient(x), Val(D)), dt)
        end
        _set_marker_stress!(markers, ip, I, τ_new)
    end
    return nothing
end

"""
    project_marker_history!(problem)

Project marker stress onto Q1 nodes and interpolate to Gauss points.
"""
function project_marker_history!(problem::StokesProblem)
    markers = problem.markers
    markers === nothing && return nothing
    markers.history || return nothing
    D = num_cell_dims(problem.model)
    nnode = _node_shape(markers.vertices)
    nodal = ntuple(_ -> zeros(nnode), D == 2 ? 3 : 6)
    weight = zeros(nnode)
    components = D == 2 ? (1, 2, 3) : (1, 2, 3, 4, 5, 6)
    for (c, _) in enumerate(components)
        project_marker_scalar!(nodal[c], weight, markers, (ip, I) -> _marker_stress(markers, ip, I)[c])
    end
    for cell in eachindex(problem.τ)
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            x = ntuple(d -> Float64(xs[q][d]), D)
            values = ntuple(c -> scalar_at(nodal[c], markers, x), length(components))
            problem.τ[cell][q] = _voigt_tensor(values)
        end
    end
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    return nothing
end

"""
    marker_history_nodes(markers)

Q1 nodal projection of marker stress and plastic strain. Empty nodes stay zero.
"""
function marker_history_nodes(markers::MarkerSet{D}) where {D}
    markers.history || throw(ArgumentError("marker history is not allocated"))
    nnode = _node_shape(markers.vertices)
    ncomp = D == 2 ? 3 : 6
    nodal = ntuple(_ -> zeros(nnode), ncomp)
    weight = zeros(nnode)
    for c in 1:ncomp
        project_marker_scalar!(nodal[c], weight, markers, (ip, I) -> _marker_stress(markers, ip, I)[c])
    end
    plastic = zeros(nnode)
    project_marker_scalar!(plastic, weight, markers, (ip, I) -> Float64(_pget(markers.εpl, ip, I)))
    return (; stress = nodal, plastic)
end

function marker_stress_at(nodes, markers::MarkerSet, x)
    return ntuple(c -> scalar_at(nodes.stress[c], markers, x), length(nodes.stress))
end

function marker_plastic_at(nodes, markers::MarkerSet, x)
    return scalar_at(nodes.plastic, markers, x)
end

function commit_markers!(problem::StokesProblem)
    markers = problem.markers
    markers === nothing && return nothing
    update_marker_history!(problem)
    velocity = _fe_velocity(problem.uh)
    advect_markers!(markers, velocity, problem.dt)
    problem.ale && stick_surface_markers!(problem)
    project_phase_ratios!(markers)
    refresh_marker_quadrature!(problem)
    project_marker_history!(problem)
    refresh_history!(problem)
    problem.plastic && refresh_plastic!(problem)
    return nothing
end

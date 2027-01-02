# Nested FEM–FEM uses one JustPIC set on the parent unit box. Outer and inner
# Stokes problems share that set. Markers move only after the interface has
# settled, with the composite Q2 velocity.

function marker_kwargs(markers)
    markers === nothing && return nothing
    markers === false && return nothing
    markers === true && return (; enabled = true)
    if markers isa NamedTuple || markers isa AbstractDict
        kwargs = markers isa AbstractDict ? (; (Symbol(k) => v for (k, v) in markers)...) : markers
        get(kwargs, :enabled, true) || return nothing
        return (; (k => v for (k, v) in pairs(kwargs) if k !== :enabled)...)
    end
    throw(ArgumentError("markers must be true, a MarkerSet, or a keyword NamedTuple"))
end

function share_markers!(
        vertices,
        phase_at,
        nphases::Integer,
        problems;
        nxcell = 4,
        max_xcell = 0,
        min_xcell = 0,
        history::Bool = true,
        rotate::Bool = true,
    )
    markers = MarkerSet(
        vertices, phase_at, nphases; nxcell, max_xcell, min_xcell, history, rotate,
        shared = false,
    )
    for problem in problems
        _attach_markers!(problem, markers)
    end
    return markers
end

function _owns_inner(geometry, x)
    point = VectorValue(x...)
    return geometry.inside(point) || geometry.on_boundary(point)
end

function composite_velocity(outer::StokesProblem, inner::StokesProblem, geometry)
    outer_velocity = _fe_velocity(outer.uh)
    inner_velocity = _fe_velocity(inner.uh)
    return function (x)
        return _owns_inner(geometry, x) ? inner_velocity(x) : outer_velocity(x)
    end
end

function _composite_field(outer_field, inner_field, geometry)
    outer_sample = _fe_field(outer_field)
    inner_sample = _fe_field(inner_field)
    return function (x)
        return _owns_inner(geometry, x) ? inner_sample(x) : outer_sample(x)
    end
end

function update_nested_marker_history!(outer::StokesProblem, inner::StokesProblem, geometry)
    markers = outer.markers
    markers === nothing && return nothing
    markers.history || return nothing
    outer.uh === nothing && return nothing
    inner.uh === nothing && return nothing
    D = num_cell_dims(outer.model)
    strain = _composite_field(ε(outer.uh), ε(inner.uh), geometry)
    pressure = if outer.ph === nothing || inner.ph === nothing
        _ -> 0.0
    else
        _composite_field(outer.ph, inner.ph, geometry)
    end
    gradient = markers.rotate ? _composite_field(∇(outer.uh), ∇(inner.uh), geometry) : nothing
    dt = outer.dt
    foreach_marker(markers) do ip, I, x
        phase_id = marker_phase(markers, ip, I)
        phase = outer.phases[phase_id]
        εq = strain(x)
        τ_old = _voigt_tensor(_marker_stress(markers, ip, I))
        trial = maxwell_stress(εq, τ_old, phase.η, phase.G, dt)
        if outer.plastic || inner.plastic
            host = _owns_inner(geometry, x) ? inner : outer
            correction = drucker_prager_return(trial, Float64(pressure(x)), phase, dt)
            trial = correction.α * trial
            host.plastic && _pset!(
                markers.εpl, Float64(_pget(markers.εpl, ip, I)) + correction.λ * dt, ip, I,
            )
        end
        τ_new = _tensor_voigt(trial)
        if markers.rotate && gradient !== nothing
            τ_new = _rotate_marker_stress(τ_new, _vorticity(gradient(x), Val(D)), dt)
        end
        _set_marker_stress!(markers, ip, I, τ_new)
    end
    return nothing
end

function _refresh_marker_problem!(problem::StokesProblem)
    problem.markers === nothing && return nothing
    refresh_marker_quadrature!(problem)
    project_marker_history!(problem)
    refresh_history!(problem)
    problem.plastic && refresh_plastic!(problem)
    return nothing
end

"""
    commit_nested_markers!(outer, inner, geometry; problems...)

Advance the shared marker set once after a nested step has settled. Extra
`problems` such as the monolithic reference are reprojected onto the moved
markers and are not advected again.
"""
function commit_nested_markers!(
        outer::StokesProblem, inner::StokesProblem, geometry; problems = (),
    )
    markers = outer.markers
    markers === nothing && return nothing
    inner.markers === markers || throw(ArgumentError("nested markers must be one shared set"))
    update_nested_marker_history!(outer, inner, geometry)
    advect_markers!(markers, composite_velocity(outer, inner, geometry), outer.dt)
    project_phase_ratios!(markers)
    _refresh_marker_problem!(outer)
    _refresh_marker_problem!(inner)
    for problem in problems
        problem.markers === markers || continue
        _refresh_marker_problem!(problem)
    end
    return nothing
end

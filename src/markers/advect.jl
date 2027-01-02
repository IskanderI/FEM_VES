# Particle advection uses the FEM_VES / analytic velocity at the marker, not
# JustPIC staggered interpolation. JustPIC still rebuckets the moved markers.

function _clamp_to_domain(markers::MarkerSet{D}, x) where {D}
    span = maximum(last(markers.vertices[d]) - first(markers.vertices[d]) for d in 1:D)
    pad = 1.0e-12 * max(span, 1.0)
    clamped = ntuple(d -> clamp(x[d], first(markers.vertices[d]) + pad, last(markers.vertices[d]) - pad), D)
    markers.surface === nothing && return clamped
    height = markers.surface(clamped)
    y = min(clamped[end], height - pad)
    y = max(y, first(markers.vertices[end]) + pad)
    return ntuple(d -> d == D ? y : clamped[d], D)
end

function _as_tuple(v::NTuple{D, <:Real}) where {D}
    return ntuple(d -> Float64(v[d]), D)
end

function _as_tuple(v::VectorValue{D}) where {D}
    return ntuple(d -> Float64(v[d]), D)
end

function _velocity_at(velocity, x)
    value = velocity(x)
    return _as_tuple(value)
end

function _rk2_step(velocity, x, dt)
    v0 = _velocity_at(velocity, x)
    xmid = ntuple(d -> x[d] + 0.5 * dt * v0[d], length(x))
    v1 = _velocity_at(velocity, xmid)
    return ntuple(d -> x[d] + dt * v1[d], length(x))
end

function _rk2_step(markers::MarkerSet, velocity, x, dt)
    v0 = _velocity_at(velocity, x)
    xmid = _clamp_to_domain(markers, ntuple(d -> x[d] + 0.5 * dt * v0[d], length(x)))
    v1 = _velocity_at(velocity, xmid)
    return ntuple(d -> x[d] + dt * v1[d], length(x))
end

function _rk4_step(markers::MarkerSet, velocity, x, dt)
    k1 = _velocity_at(velocity, x)
    x2 = _clamp_to_domain(markers, ntuple(d -> x[d] + 0.5 * dt * k1[d], length(x)))
    k2 = _velocity_at(velocity, x2)
    x3 = _clamp_to_domain(markers, ntuple(d -> x[d] + 0.5 * dt * k2[d], length(x)))
    k3 = _velocity_at(velocity, x3)
    x4 = _clamp_to_domain(markers, ntuple(d -> x[d] + dt * k3[d], length(x)))
    k4 = _velocity_at(velocity, x4)
    return ntuple(d -> x[d] + dt / 6 * (k1[d] + 2 * k2[d] + 2 * k3[d] + k4[d]), length(x))
end

function _advect_step(markers::MarkerSet, velocity, x, dt, method::Symbol)
    method === :rk2 && return _rk2_step(markers, velocity, x, dt)
    method === :rk4 && return _rk4_step(markers, velocity, x, dt)
    throw(ArgumentError("marker advection method must be :rk2 or :rk4"))
end

function _particle_args(markers::MarkerSet)
    args = Any[markers.phases]
    if markers.history
        markers.τ === nothing && return Tuple(args)
        if markers isa MarkerSet{2}
            append!(args, (markers.τ.xx, markers.τ.yy, markers.τ.xy, markers.εpl))
        else
            append!(
                args,
                (
                    markers.τ.xx, markers.τ.yy, markers.τ.zz,
                    markers.τ.yz, markers.τ.xz, markers.τ.xy, markers.εpl,
                ),
            )
        end
    end
    return Tuple(args)
end

"""
    advect_markers!(markers, velocity, dt; inject = true)

Advect every live marker with `velocity(x)`, clamp to the domain, then
rebucket with JustPIC `move_particles!`. `velocity` may return a tuple or a
Gridap `VectorValue`. `method` is `:rk4` by default; `:rk2` remains available.
Injection is repeated while a cell stays below
`min_xcell`: JustPIC copies donors from the 3ⁿ neighbourhood, and one step
can open a hole wider than one cell. Cells above a free surface stay empty.
"""
function advect_markers!(markers::MarkerSet{D}, velocity, dt; inject::Bool = true, method::Symbol = :rk4) where {D}
    dt = float(dt)
    particles = markers.particles
    coords = particles.coords
    index = particles.index
    nslot = _nslots(particles)
    for I in owned_marker_cells(markers)
        cell = Tuple(I)
        for ip in 1:nslot
            _pget(index, ip, cell) || continue
            x = ntuple(d -> Float64(_pget(coords[d], ip, cell)), D)
            any(isnan, x) && continue
            x = _clamp_to_domain(markers, x)
            xnew = _clamp_to_domain(markers, _advect_step(markers, velocity, x, dt, method))
            for d in 1:D
                _pset!(coords[d], xnew[d], ip, cell)
            end
        end
    end
    sync_markers!(markers)
    args = _particle_args(markers)
    _rebucket_markers!(markers, args)
    markers.surface === nothing || cull_markers_above_surface!(markers)
    inject && _restore_marker_occupancy!(markers, args)
    return markers
end

function _rebucket_markers!(markers::MarkerSet, args)
    if markers_are_shared(markers)
        node_barrier!()
        node_leader() && JustPIC.move_particles!(markers.particles, args)
        node_barrier!()
        return markers
    end
    JustPIC.move_particles!(markers.particles, args)
    return markers
end

function _inject_and_cull!(markers::MarkerSet, args)
    if markers_are_shared(markers)
        node_barrier!()
        if node_leader()
            JustPIC.inject_particles!(markers.particles, args)
        end
        node_barrier!()
    else
        JustPIC.inject_particles!(markers.particles, args)
    end
    markers.surface === nothing || cull_markers_above_surface!(markers)
    return markers
end

function _restore_marker_occupancy!(markers::MarkerSet, args)
    particles = markers.particles
    _inject_and_cull!(markers, args)
    target = Int(particles.min_xcell)
    previous = marker_count(markers)
    ncell = prod(length(axis) - 1 for axis in markers.vertices)
    for _ in 1:ncell
        _surface_occupancy_ok(markers, target) && return markers
        _inject_and_cull!(markers, args)
        total = marker_count(markers)
        total == previous && return markers
        previous = total
    end
    return markers
end

function _surface_occupancy_ok(markers::MarkerSet, target)
    particles = markers.particles
    nslot = _nslots(particles)
    for I in _physical_cells(particles)
        cell_above_surface(markers, I) && continue
        cell = Tuple(I)
        count = 0
        for ip in 1:nslot
            count += Bool(_pget(particles.index, ip, cell))
        end
        count >= target && continue
        return false
    end
    return true
end

function _field_clamp(field)
    trian = get_triangulation(field)
    coords = get_node_coordinates(trian)
    D = length(first(coords))
    lo = ntuple(d -> minimum(point[d] for point in coords), D)
    hi = ntuple(d -> maximum(point[d] for point in coords), D)
    span = maximum(hi[d] - lo[d] for d in 1:D)
    pad = 1.0e-12 * max(span, 1.0)
    return x -> ntuple(d -> clamp(Float64(x[d]), lo[d] + pad, hi[d] - pad), D)
end

function _fe_interpolable(field)
    nvert = length(get_node_coordinates(get_triangulation(field)))
    nearest = min(max(nvert, 1), 32)
    return Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = nearest, tol = 1.0e-8))
end

function _sample_interpolable(interpolable, clampx, x)
    xt = clampx(x)
    point = VectorValue(xt...)
    try
        return interpolable(point)
    catch
        D = length(xt)
        for scale in (1.0e-8, 1.0e-6, 1.0e-4, 1.0e-3)
            nudged = ntuple(D) do d
                d == D ? xt[d] - scale : xt[d] + (xt[d] < 0.5 ? scale : -scale)
            end
            try
                return interpolable(VectorValue(clampx(nudged)...))
            catch
            end
        end
        rethrow()
    end
end

function _fe_velocity(uh)
    clampx = _field_clamp(uh)
    if _quad_cacheable(uh)
        cache = QuadFieldCache(uh)
        return x -> quad_sample(cache, clampx(x))
    end
    interpolable = _fe_interpolable(uh)
    return x -> _sample_interpolable(interpolable, clampx, x)
end

function _fe_field(field)
    clampx = _field_clamp(field)
    if _quad_cacheable(field)
        cache = QuadFieldCache(field)
        return x -> quad_sample(cache, clampx(x))
    end
    interpolable = _fe_interpolable(field)
    return x -> _sample_interpolable(interpolable, clampx, x)
end

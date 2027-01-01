# ALE free surface on the `surface_layers` lid. The lid base stays fixed.
# Free-surface nodes move with the fluid, lid wall nodes stay on the side
# walls and may slide vertically, and interior lid nodes are interpolated
# between the fixed base and the new surface. The body below the lid stays
# put.

using Gridap.Geometry: UnstructuredGrid, UnstructuredGridTopology,
    UnstructuredDiscreteModel, get_grid, get_grid_topology,
    get_face_labeling, get_node_coordinates, get_cell_node_ids, get_reffes,
    get_cell_type, OrientationStyle, get_faces, num_faces

struct SurfaceALE
    columns::Vector{Vector{Int}}
    ξ::Vector{Vector{Float64}}
    wall::Vector{Bool}
    base_y::Float64
    xmin::Float64
    xmax::Float64
end

function _lid_cell_ids(model)
    labels = get_face_labeling(model)
    "surface_layers" in labels.tag_to_name || return Int[]
    tag = get_tag_from_name(labels, "surface_layers")
    entities = labels.tag_to_entities[tag]
    D = num_cell_dims(model)
    cell_entity = labels.d_to_dface_to_entity[D + 1]
    return [cell for cell in 1:num_cells(model) if cell_entity[cell] in entities]
end

function _lid_node_ids(model)
    cells = _lid_cell_ids(model)
    isempty(cells) && return Int[]
    ids = Set{Int}()
    cell_nodes = get_cell_node_ids(get_grid(model))
    for cell in cells
        union!(ids, Int.(cell_nodes[cell]))
    end
    return sort!(collect(ids))
end

function _lid_base_y(model, coords, base_y)
    base_y === nothing || return float(base_y)
    lid = _lid_node_ids(model)
    if !isempty(lid)
        return minimum(Float64(coords[i][2]) for i in lid)
    end
    top = maximum(point[2] for point in coords)
    body = [point[2] for point in coords if point[2] < top - 1.0e-8]
    isempty(body) && throw(ArgumentError("ALE needs a surface_layers lid above the body"))
    # The lid base is the highest flat level that spans the width with interior nodes.
    levels = sort(unique(round.(body; digits = 10)); rev = true)
    xmin = minimum(point[1] for point in coords)
    xmax = maximum(point[1] for point in coords)
    for y in levels
        xs = [point[1] for point in coords if abs(point[2] - y) <= 1.0e-8]
        length(xs) >= 3 || continue
        if minimum(xs) <= xmin + 1.0e-8 && maximum(xs) >= xmax - 1.0e-8
            return Float64(y)
        end
    end
    throw(ArgumentError("could not find a flat surface_layers base"))
end

function _surface_node_ids(model)
    labels = get_face_labeling(model)
    "free_surface" in labels.tag_to_name ||
        throw(ArgumentError("ALE needs a free_surface tag on the top of surface_layers"))
    tag = get_tag_from_name(labels, "free_surface")
    entities = labels.tag_to_entities[tag]
    topo = get_grid_topology(model)
    ids = Set{Int}()
    for d in 0:1
        faces = get_faces(topo, d, 0)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in 1:num_faces(topo, d)
            face_entity[face] in entities || continue
            union!(ids, Int.(faces[face]))
        end
    end
    isempty(ids) && throw(ArgumentError("the free_surface tag has no nodes"))
    return ids
end

function _surface_columns(model, base_y)
    coords = collect(get_node_coordinates(get_grid(model)))
    xmin = minimum(point[1] for point in coords)
    xmax = maximum(point[1] for point in coords)
    surface = _surface_node_ids(model)
    lid = _lid_node_ids(model)
    lid_set = isempty(lid) ? nothing : Set(lid)
    columns = Vector{Int}[]
    ξ = Vector{Float64}[]
    wall = Bool[]
    used = Set{Int}()
    for sid in sort(collect(surface); by = i -> coords[i][1])
        sid in used && continue
        lid_set === nothing || sid in lid_set || continue
        x = Float64(coords[sid][1])
        ids = [
            i for (i, point) in enumerate(coords)
            if abs(point[1] - x) <= 1.0e-8 && point[2] >= base_y - 1.0e-8 &&
                (lid_set === nothing || i in lid_set)
        ]
        sort!(ids; by = i -> coords[i][2])
        length(ids) >= 2 || throw(ArgumentError("surface_layers column at x=$x is incomplete"))
        abs(coords[ids[1]][2] - base_y) <= 1.0e-8 ||
            throw(ArgumentError("surface_layers column at x=$x does not start on the lid base"))
        ids[end] == sid || coords[ids[end]][2] >= coords[sid][2] - 1.0e-8 ||
            throw(ArgumentError("surface_layers column at x=$x does not end on the free surface"))
        y0 = Float64(coords[ids[1]][2])
        y1 = Float64(coords[ids[end]][2])
        span = max(y1 - y0, eps())
        push!(columns, ids)
        push!(ξ, [(Float64(coords[i][2]) - y0) / span for i in ids])
        push!(wall, abs(x - xmin) <= 1.0e-8 || abs(x - xmax) <= 1.0e-8)
        union!(used, ids)
    end
    isempty(columns) && throw(ArgumentError("surface_layers has no free-surface columns"))
    return SurfaceALE(columns, ξ, wall, Float64(base_y), Float64(xmin), Float64(xmax))
end

"""
    enable_ale!(problem; base_y = nothing)

Turn on ALE motion of the `surface_layers` lid. The lid base stays fixed at
`base_y`. If `base_y` is omitted, the flat lid base is read from the mesh.
"""
function enable_ale!(problem::StokesProblem; base_y = nothing)
    D = num_cell_dims(problem.model)
    D == 2 || throw(ArgumentError("ALE free-surface motion is currently 2D"))
    problem.rsf && throw(ArgumentError("rate-and-state currently stays on the Eulerian path"))
    labels = get_face_labeling(problem.model)
    if !("free_surface" in labels.tag_to_name)
        tag_open_top!(problem.model)
    end
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    ybase = _lid_base_y(problem.model, coords, base_y)
    if isempty(_lid_cell_ids(problem.model))
        lid = [all(coords[i][2] >= ybase - 1.0e-8 for i in cell) for cell in get_cell_node_ids(get_grid(problem.model))]
        tag_surface_layers!(problem.model, lid)
    end
    problem.ale_state = _surface_columns(problem.model, ybase)
    problem.ale = true
    problem.markers !== nothing && stick_surface_markers!(problem)
    return problem
end

function _surface_velocity(sample, surface, xmin, xmax)
    try
        return sample(surface)
    catch
    end
    x = Float64(surface[1])
    y = Float64(surface[2])
    dx = x <= xmin + 1.0e-8 ? 1.0e-8 : x >= xmax - 1.0e-8 ? -1.0e-8 : 0.0
    for δ in (1.0e-8, 1.0e-6, 1.0e-5, 1.0e-4, 5.0e-4)
        trial = VectorValue(clamp(x + dx, xmin, xmax), y - δ)
        try
            return sample(trial)
        catch
        end
    end
    return sample(surface)
end

function _rebuild_ale_spaces!(problem::StokesProblem)
    trial, test = taylor_hood_spaces(
        problem.model, problem.udiri;
        dirichlet_tags = problem.dirichlet_tags,
        dirichlet_masks = problem.dirichlet_masks,
        zero_pressure_mean = problem.zero_pressure_mean,
    )
    problem.trial = trial
    problem.test = test
    problem.Ω = Triangulation(problem.model)
    problem.dΩ = Measure(problem.Ω, problem.degree)
    problem.points = get_cell_points(problem.dΩ)
    problem.coords = collect(get_physical_coordinate(problem.Ω)(problem.points))
    drop_stokes_cache!(problem)
    return problem
end

"""
    surface_height(problem, x)

Piecewise-linear height of the current free surface at horizontal coordinate `x`.
"""
function surface_height(problem::StokesProblem, x::Real)
    state = problem.ale_state
    state === nothing && throw(ArgumentError("ALE is not enabled on this problem"))
    xs, hs = _surface_polyline(problem)
    return _height_on_polyline(xs, hs, x)
end

function surface_height_sampler(problem::StokesProblem)
    xs, hs = _surface_polyline(problem)
    return x -> _height_on_polyline(xs, hs, x)
end

function _surface_polyline(problem::StokesProblem)
    state = problem.ale_state
    state === nothing && throw(ArgumentError("ALE is not enabled on this problem"))
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    xs = Float64[coords[column[end]][1] for column in state.columns]
    hs = Float64[coords[column[end]][2] for column in state.columns]
    order = sortperm(xs)
    return xs[order], hs[order]
end

function _height_on_polyline(xs, hs, x)
    x = clamp(Float64(x), xs[1], xs[end])
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    t = xs[i + 1] == xs[i] ? 0.0 : (x - xs[i]) / (xs[i + 1] - xs[i])
    return (1 - t) * hs[i] + t * hs[i + 1]
end

function _remap_eulerian_history!(problem::StokesProblem, old_coords, old_τ)
    samples = NTuple{2, Float64}[]
    values = eltype(eltype(old_τ))[]
    for cell in eachindex(old_coords), q in eachindex(old_coords[cell])
        point = old_coords[cell][q]
        push!(samples, (Float64(point[1]), Float64(point[2])))
        push!(values, old_τ[cell][q])
    end
    for cell in eachindex(problem.coords), q in eachindex(problem.coords[cell])
        x = problem.coords[cell][q]
        best = 1
        best_d = Inf
        for i in eachindex(samples)
            d = (Float64(x[1]) - samples[i][1])^2 + (Float64(x[2]) - samples[i][2])^2
            if d < best_d
                best_d = d
                best = i
            end
        end
        problem.τ[cell][q] = values[best]
        problem.τ_rhs[cell][q] = values[best]
    end
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    return problem
end

function stick_surface_markers!(problem::StokesProblem; previous_height = nothing)
    markers = problem.markers
    markers === nothing && return nothing
    height_at = if problem.ale_state !== nothing
        surface_height_sampler(problem)
    else
        sampler = mesh_surface_sampler(problem.model)
        x -> sampler(x)
    end
    markers.surface = x -> height_at(x[1])
    _snap_surface_markers!(markers, height_at, previous_height)
    JustPIC.move_particles!(markers.particles, _particle_args(markers))
    cull_markers_above_surface!(markers)
    _restore_marker_occupancy!(markers, _particle_args(markers))
    _place_surface_markers!(markers, height_at)
    _snap_surface_markers!(markers, height_at, nothing)
    JustPIC.move_particles!(markers.particles, _particle_args(markers))
    cull_markers_above_surface!(markers)
    return markers
end

function _on_surface_band(y, height)
    return y >= height - 1.0e-6
end

function _snap_surface_markers!(markers, height_at, previous_height)
    foreach_marker(markers) do ip, I, x
        height = height_at(x[1])
        on_surface = _on_surface_band(x[2], height)
        if previous_height !== nothing
            on_surface |= _on_surface_band(x[2], previous_height(x[1]))
        end
        on_surface || return
        _pset!(markers.particles.coords[1], x[1], ip, I)
        _pset!(markers.particles.coords[2], height, ip, I)
    end
    return markers
end

"Keep one marker on the free surface in each marker-grid column."
function _place_surface_markers!(markers::MarkerSet{2}, height_at)
    xs = markers.vertices[1]
    ys = markers.vertices[2]
    cell_h = maximum(ys[i + 1] - ys[i] for i in 1:(length(ys) - 1))
    best = Dict{Int, Tuple{Int, Any, Float64, Float64}}()
    foreach_marker(markers) do ip, I, x
        height_at(x[1]) + 1.0e-10 >= x[2] || return
        column = clamp(searchsortedlast(xs, x[1]), 1, length(xs) - 1)
        if !haskey(best, column) || x[2] > best[column][4]
            best[column] = (ip, I, x[1], x[2])
        end
    end
    for (_, (ip, I, x, y)) in best
        height = height_at(x)
        height - y <= cell_h + 1.0e-8 || continue
        _pset!(markers.particles.coords[2], height, ip, I)
    end
    return markers
end

_place_surface_markers!(markers::MarkerSet, height_at) = markers

"""
    move_ale!(problem)

Move the `surface_layers` lid after a committed solve. The lid base and the
body below it stay fixed.
"""
function move_ale!(problem::StokesProblem)
    problem.ale || return nothing
    problem.uh === nothing && return nothing
    state = problem.ale_state
    state === nothing && throw(ArgumentError("ALE is enabled but surface_layers columns are missing"))
    grid = get_grid(problem.model)
    coords = collect(get_node_coordinates(grid))
    cache = QuadFieldCache(problem.uh)
    sample = point -> quad_sample(cache, point)
    new_coords = copy(coords)
    for (c, ids) in enumerate(state.columns)
        base = coords[ids[1]]
        surface = coords[ids[end]]
        value = _surface_velocity(sample, surface, state.xmin, state.xmax)
        xnew = state.wall[c] ? Float64(surface[1]) : Float64(surface[1]) + problem.dt * Float64(value[1])
        ynew = Float64(surface[2]) + problem.dt * Float64(value[2])
        ynew = max(ynew, state.base_y + 1.0e-6)
        if state.wall[c]
            xnew = Float64(surface[1]) <= 0.5 * (state.xmin + state.xmax) ? state.xmin : state.xmax
        else
            xnew = clamp(xnew, state.xmin + 1.0e-8, state.xmax - 1.0e-8)
        end
        top = VectorValue(xnew, ynew)
        for (k, id) in enumerate(ids)
            ξ = state.ξ[c][k]
            new_coords[id] = (1 - ξ) * base + ξ * top
        end
        new_coords[ids[1]] = base
    end
    previous_xs, previous_hs = _surface_polyline(problem)
    previous_height = x -> _height_on_polyline(previous_xs, previous_hs, x)
    old_coords = problem.coords
    old_τ = [copy(cell) for cell in problem.τ]
    new_grid = UnstructuredGrid(
        new_coords, get_cell_node_ids(grid), get_reffes(grid),
        get_cell_type(grid), OrientationStyle(grid),
    )
    # Keep the existing topology and labels. Rebuilding the topology from the
    # moved grid can reorder faces, and the old labels then tag the wrong edges.
    topology = get_grid_topology(problem.model)
    topology isa UnstructuredGridTopology || (topology = UnstructuredGridTopology(new_grid))
    problem.model = UnstructuredDiscreteModel(
        new_grid, topology, get_face_labeling(problem.model),
    )
    _rebuild_ale_spaces!(problem)
    rebind_temperature!(problem)
    if problem.markers === nothing
        _remap_eulerian_history!(problem, old_coords, old_τ)
    else
        stick_surface_markers!(problem; previous_height)
        project_phase_ratios!(problem.markers)
        refresh_marker_quadrature!(problem)
        problem.markers.history && project_marker_history!(problem)
    end
    _refresh_ale_quadrature!(problem)
    return problem
end

function _refresh_ale_quadrature!(problem::StokesProblem)
    held_u, held_p = problem.uh, problem.ph
    problem.uh = nothing
    problem.ph = nothing
    refresh_history!(problem)
    problem.plastic && refresh_plastic!(problem)
    problem.creep && refresh_creep!(problem)
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    if (problem.plastic || problem.creep) && problem.η_q !== nothing
        problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    end
    problem.uh = held_u
    problem.ph = held_p
    return problem
end

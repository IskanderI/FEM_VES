# ALE free surface on the `surface_layers` lid. The lid base stays fixed.
# Free-surface nodes move with the fluid, lid wall nodes stay on the side
# walls and may slide vertically, and interior lid nodes are interpolated
# between the fixed base and the new surface. The body below the lid stays
# put.

using Gridap.Arrays: Table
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
    lows::NTuple
    highs::NTuple
    vertical::Int
end

struct WholeMeshALE
    surface::Vector{Int}
    wall::Vector{Bool}
    bottom::Vector{Bool}
    neighbors::Vector{Vector{Int}}
    lows::NTuple
    highs::NTuple
    vertical::Int
    bottom_level::Float64
    min_height::Float64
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

function _vertical_axis(coords)
    return length(coords[1])
end

function _lid_base_y(model, coords, base_y)
    D = _vertical_axis(coords)
    base_y === nothing || return float(base_y)
    lid = _lid_node_ids(model)
    if !isempty(lid)
        return minimum(Float64(coords[i][D]) for i in lid)
    end
    top = maximum(point[D] for point in coords)
    body = [point[D] for point in coords if point[D] < top - 1.0e-8]
    isempty(body) && throw(ArgumentError("ALE needs a surface_layers lid above the body"))
    # The lid base is the highest flat level that spans the width with interior nodes.
    levels = sort(unique(round.(body; digits = 10)); rev = true)
    xmin = minimum(point[1] for point in coords)
    xmax = maximum(point[1] for point in coords)
    for y in levels
        xs = [point[1] for point in coords if abs(point[D] - y) <= 1.0e-8]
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
    D = num_cell_dims(model)
    for d in 0:(D - 1)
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

function _horizontal_key(point, D)
    return ntuple(d -> round(Float64(point[d]); digits = 10), D - 1)
end

function _on_lateral_wall(point, lows, highs)
    for d in 1:(length(point) - 1)
        abs(Float64(point[d]) - lows[d]) <= 1.0e-8 && return true
        abs(Float64(point[d]) - highs[d]) <= 1.0e-8 && return true
    end
    return false
end

function _surface_columns(model, base_y)
    coords = collect(get_node_coordinates(get_grid(model)))
    D = _vertical_axis(coords)
    lows = ntuple(d -> minimum(Float64(point[d]) for point in coords), D - 1)
    highs = ntuple(d -> maximum(Float64(point[d]) for point in coords), D - 1)
    xmin = lows[1]
    xmax = highs[1]
    surface = _surface_node_ids(model)
    lid = _lid_node_ids(model)
    lid_set = isempty(lid) ? nothing : Set(lid)
    columns = Vector{Int}[]
    ξ = Vector{Float64}[]
    wall = Bool[]
    used = Set{Int}()
    ordered = sort(collect(surface); by = i -> _horizontal_key(coords[i], D))
    for sid in ordered
        sid in used && continue
        lid_set === nothing || sid in lid_set || continue
        key = _horizontal_key(coords[sid], D)
        ids = [
            i for (i, point) in enumerate(coords)
            if _horizontal_key(point, D) == key && point[D] >= base_y - 1.0e-8 &&
                (lid_set === nothing || i in lid_set)
        ]
        sort!(ids; by = i -> coords[i][D])
        length(ids) >= 2 || throw(ArgumentError("surface_layers column at $key is incomplete"))
        abs(coords[ids[1]][D] - base_y) <= 1.0e-8 ||
            throw(ArgumentError("surface_layers column at $key does not start on the lid base"))
        ids[end] == sid || coords[ids[end]][D] >= coords[sid][D] - 1.0e-8 ||
            throw(ArgumentError("surface_layers column at $key does not end on the free surface"))
        y0 = Float64(coords[ids[1]][D])
        y1 = Float64(coords[ids[end]][D])
        span = max(y1 - y0, eps())
        push!(columns, ids)
        push!(ξ, [(Float64(coords[i][D]) - y0) / span for i in ids])
        push!(wall, _on_lateral_wall(coords[sid], lows, highs))
        union!(used, ids)
    end
    isempty(columns) && throw(ArgumentError("surface_layers has no free-surface columns"))
    return SurfaceALE(
        columns, ξ, wall, Float64(base_y), Float64(xmin), Float64(xmax), lows, highs, D,
    )
end

"""
    enable_ale!(problem; base_y = nothing, whole_mesh = false)

Turn on ALE free-surface motion. The default moves the `surface_layers` lid
and leaves the body below the lid base fixed. `whole_mesh = true` moves every
free-surface node and Laplace-smooths the interior. `base_y` is the vertical
lid base; in 3D that coordinate is `z`.
"""
function enable_ale!(problem::StokesProblem; base_y = nothing, whole_mesh::Bool = false)
    D = num_cell_dims(problem.model)
    D in (2, 3) || throw(ArgumentError("ALE free-surface motion needs a 2D or 3D mesh"))
    problem.rsf && throw(ArgumentError("rate-and-state currently stays on the Eulerian path"))
    _ensure_unstructured_ale_model!(problem)
    labels = get_face_labeling(problem.model)
    if !("free_surface" in labels.tag_to_name)
        tag_open_top!(problem.model)
    end
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    if whole_mesh
        problem.ale_state = _whole_mesh_ale(problem.model, coords)
    else
        ybase = _lid_base_y(problem.model, coords, base_y)
        if isempty(_lid_cell_ids(problem.model))
            lid = [
                all(coords[i][D] >= ybase - 1.0e-8 for i in cell)
                for cell in get_cell_node_ids(get_grid(problem.model))
            ]
            tag_surface_layers!(problem.model, lid)
        end
        problem.ale_state = _surface_columns(problem.model, ybase)
    end
    problem.ale = true
    problem.markers !== nothing && stick_surface_markers!(problem)
    return problem
end

function _ensure_unstructured_ale_model!(problem::StokesProblem)
    grid = get_grid(problem.model)
    grid isa UnstructuredGrid && return problem
    labels = get_face_labeling(problem.model)
    had_surface = "free_surface" in labels.tag_to_name
    lid = "surface_layers" in labels.tag_to_name ? _lid_cell_ids(problem.model) : Int[]
    coords = vec(collect(get_node_coordinates(grid)))
    cells = vec([Int32.(collect(cell)) for cell in get_cell_node_ids(grid)])
    new_grid = UnstructuredGrid(
        coords, Table(cells), collect(get_reffes(grid)),
        collect(Int8.(get_cell_type(grid))), OrientationStyle(grid),
    )
    problem.model = _model_from_grid(new_grid)
    had_surface && tag_open_top!(problem.model)
    isempty(lid) || tag_surface_layers!(problem.model, [cell in lid for cell in 1:num_cells(problem.model)])
    _rebuild_ale_spaces!(problem)
    return problem
end

function _node_neighbors(model)
    coords = get_node_coordinates(get_grid(model))
    neighbors = [Int[] for _ in 1:length(coords)]
    for cell in get_cell_node_ids(get_grid(model))
        ids = Int.(collect(cell))
        for a in ids, b in ids
            a == b && continue
            b in neighbors[a] || push!(neighbors[a], b)
        end
    end
    return neighbors
end

function _whole_mesh_ale(model, coords)
    D = _vertical_axis(coords)
    lows = ntuple(d -> minimum(Float64(point[d]) for point in coords), D)
    highs = ntuple(d -> maximum(Float64(point[d]) for point in coords), D - 1)
    surface = sort!(collect(_surface_node_ids(model)))
    n = length(coords)
    wall = [_on_lateral_wall(coords[i], lows[1:(D - 1)], highs) for i in 1:n]
    bottom = [abs(Float64(coords[i][D]) - lows[D]) <= 1.0e-8 for i in 1:n]
    heights = Float64[]
    for cell in get_cell_node_ids(get_grid(model))
        zs = [Float64(coords[Int(i)][D]) for i in cell]
        push!(heights, maximum(zs) - minimum(zs))
    end
    min_height = 0.2 * minimum(heights)
    return WholeMeshALE(
        surface, wall, bottom, _node_neighbors(model),
        lows[1:(D - 1)], highs, D, lows[D], min_height,
    )
end

function _surface_velocity(sample, surface, lows, highs)
    try
        return sample(surface)
    catch
    end
    D = length(surface)
    nudged = ntuple(D) do d
        if d == D
            return Float64(surface[d])
        end
        x = Float64(surface[d])
        x <= lows[d] + 1.0e-8 ? lows[d] + 1.0e-8 :
            x >= highs[d] - 1.0e-8 ? highs[d] - 1.0e-8 : x
    end
    for δ in (1.0e-8, 1.0e-6, 1.0e-5, 1.0e-4, 5.0e-4)
        trial = VectorValue(ntuple(d -> d == D ? nudged[d] - δ : nudged[d], D)...)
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
    _rebind_quadrature_fields!(problem)
    drop_stokes_cache!(problem)
    return problem
end

function _rebind_quadrature_fields!(problem::StokesProblem)
    ncell = length(problem.coords)
    if length(problem.τ) != ncell || any(length(problem.τ[cell]) != length(problem.coords[cell]) for cell in 1:ncell)
        problem.τ, problem.τ_rhs, problem.τ_rhs_field = _allocate_history(problem.Ω, problem.coords)
        problem.T_q = _allocate_temperature(problem.coords, problem.T_ref)
        if problem.η_q !== nothing
            problem.η_q, problem.η_field = _allocate_viscosity(problem.Ω, problem.coords)
        end
        if problem.markers !== nothing
            nphases = length(problem.phases)
            problem.ratio_q, problem.phase_q, problem.ρ_q = _allocate_marker_quadrature(problem.coords, nphases)
        elseif problem.ρ_q !== nothing
            problem.ρ_q = [zeros(length(cell)) for cell in problem.coords]
        end
    end
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    problem.η_q !== nothing &&
        (problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain()))
    problem.ρ_q !== nothing &&
        (problem.ρ_field = CellField(map(QPointField, problem.ρ_q), problem.Ω, PhysicalDomain()))
    shared_enabled() && share_problem_quadrature!(problem)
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

function surface_height(problem::StokesProblem, x::Real, y::Real)
    return _surface_height_at(problem, (Float64(x), Float64(y)))
end

function surface_height_sampler(problem::StokesProblem)
    D = num_cell_dims(problem.model)
    if D == 2
        xs, hs = _surface_polyline(problem)
        return x -> _height_on_polyline(xs, hs, x)
    end
    return xy -> _surface_height_at(problem, xy)
end

function _surface_height_at(problem, xy)
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    ids = problem.ale_state isa SurfaceALE ?
        [column[end] for column in problem.ale_state.columns] :
        problem.ale_state.surface
    best = ids[1]
    best_d = Inf
    x = xy isa Real ? Float64(xy) : Float64(xy[1])
    y = xy isa Real ? 0.0 : Float64(xy[2])
    for id in ids
        d = (Float64(coords[id][1]) - x)^2 + (Float64(coords[id][2]) - y)^2
        if d < best_d
            best_d = d
            best = id
        end
    end
    return Float64(coords[best][end])
end

function _surface_polyline(problem::StokesProblem)
    state = problem.ale_state
    state === nothing && throw(ArgumentError("ALE is not enabled on this problem"))
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    D = length(coords[1])
    if state isa SurfaceALE
        xs = Float64[coords[column[end]][1] for column in state.columns]
        hs = Float64[coords[column[end]][D] for column in state.columns]
    else
        xs = Float64[coords[id][1] for id in state.surface]
        hs = Float64[coords[id][D] for id in state.surface]
    end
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
    D = num_cell_dims(problem.model)
    samples = Vector{NTuple{D, Float64}}()
    values = eltype(eltype(old_τ))[]
    for cell in eachindex(old_coords), q in eachindex(old_coords[cell])
        point = old_coords[cell][q]
        push!(samples, ntuple(d -> Float64(point[d]), D))
        push!(values, old_τ[cell][q])
    end
    for cell in eachindex(problem.coords), q in eachindex(problem.coords[cell])
        x = problem.coords[cell][q]
        best = 1
        best_d = Inf
        for i in eachindex(samples)
            d = 0.0
            for k in 1:D
                d += (Float64(x[k]) - samples[i][k])^2
            end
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
    D = num_cell_dims(problem.model)
    height_at = if problem.ale_state !== nothing
        surface_height_sampler(problem)
    else
        sampler = mesh_surface_sampler(problem.model)
        D == 2 ? (x -> sampler(x)) : (xy -> sampler(xy[1]))
    end
    markers.surface = D == 2 ? (x -> height_at(x[1])) : (x -> height_at((x[1], x[2])))
    _snap_surface_markers!(markers, height_at, previous_height)
    _rebucket_markers!(markers, _particle_args(markers))
    cull_markers_above_surface!(markers)
    _restore_marker_occupancy!(markers, _particle_args(markers))
    _place_surface_markers!(markers, height_at)
    _snap_surface_markers!(markers, height_at, nothing)
    _rebucket_markers!(markers, _particle_args(markers))
    cull_markers_above_surface!(markers)
    return markers
end

function _on_surface_band(y, height)
    return y >= height - 1.0e-6
end

function _marker_surface_height(height_at, x)
    return length(x) == 2 ? height_at(x[1]) : height_at((x[1], x[2]))
end

function _snap_surface_markers!(markers::MarkerSet{D}, height_at, previous_height) where {D}
    if markers_are_shared(markers) && !node_leader()
        node_barrier!()
        return markers
    end
    foreach_marker(markers) do ip, I, x
        height = _marker_surface_height(height_at, x)
        on_surface = _on_surface_band(x[D], height)
        if previous_height !== nothing
            on_surface |= _on_surface_band(x[D], _marker_surface_height(previous_height, x))
        end
        on_surface || return
        _pset!(markers.particles.coords[D], height, ip, I)
    end
    markers_are_shared(markers) && node_barrier!()
    return markers
end

"Keep one marker on the free surface in each marker-grid column."
function _place_surface_markers!(markers::MarkerSet{2}, height_at)
    if markers_are_shared(markers) && !node_leader()
        node_barrier!()
        return markers
    end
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
    markers_are_shared(markers) && node_barrier!()
    return markers
end

function _place_surface_markers!(markers::MarkerSet{3}, height_at)
    if markers_are_shared(markers) && !node_leader()
        node_barrier!()
        return markers
    end
    xs = markers.vertices[1]
    ys = markers.vertices[2]
    zs = markers.vertices[3]
    cell_h = maximum(zs[i + 1] - zs[i] for i in 1:(length(zs) - 1))
    best = Dict{Tuple{Int, Int}, Tuple{Int, Any, Float64, Float64, Float64}}()
    foreach_marker(markers) do ip, I, x
        _marker_surface_height(height_at, x) + 1.0e-10 >= x[3] || return
        column = (
            clamp(searchsortedlast(xs, x[1]), 1, length(xs) - 1),
            clamp(searchsortedlast(ys, x[2]), 1, length(ys) - 1),
        )
        if !haskey(best, column) || x[3] > best[column][5]
            best[column] = (ip, I, x[1], x[2], x[3])
        end
    end
    for (_, (ip, I, x, y, z)) in best
        height = _marker_surface_height(height_at, (x, y, z))
        height - z <= cell_h + 1.0e-8 || continue
        _pset!(markers.particles.coords[3], height, ip, I)
    end
    markers_are_shared(markers) && node_barrier!()
    return markers
end

"""
    move_ale!(problem)

Move the free surface after a committed solve. The default lid keeps the lid
base and the body below it fixed. Whole-mesh ALE moves every surface node and
smooths the interior.
"""
function move_ale!(problem::StokesProblem)
    problem.ale || return nothing
    problem.uh === nothing && return nothing
    state = problem.ale_state
    state === nothing && throw(ArgumentError("ALE is enabled but the free-surface state is missing"))
    grid = get_grid(problem.model)
    coords = vec(collect(get_node_coordinates(grid)))
    cache = _quad_cacheable(problem.uh) ? QuadFieldCache(problem.uh) : nothing
    sample = cache === nothing ? _fe_velocity(problem.uh) : (point -> quad_sample(cache, point))
    new_coords = state isa WholeMeshALE ?
        _move_whole_mesh!(state, coords, sample, problem.dt) :
        _move_surface_lid!(state, coords, sample, problem.dt)
    previous_height = _previous_surface_sampler(problem)
    old_coords = problem.coords
    old_τ = [copy(cell) for cell in problem.τ]
    cell_ids = get_cell_node_ids(grid)
    cell_ids isa Table || (cell_ids = Table([Int32.(collect(cell)) for cell in cell_ids]))
    cell_type = get_cell_type(grid)
    cell_type isa Vector || (cell_type = collect(Int8.(cell_type)))
    new_grid = UnstructuredGrid(
        new_coords, cell_ids, collect(get_reffes(grid)),
        cell_type, OrientationStyle(grid),
    )
    # Keep the existing topology and labels. Rebuilding the topology from the
    # moved grid can reorder faces, and the old labels then tag the wrong edges.
    topology = get_grid_topology(problem.model)
    topology isa UnstructuredGridTopology || (topology = UnstructuredGridTopology(new_grid))
    problem.model = UnstructuredDiscreteModel(
        new_grid, topology, get_face_labeling(problem.model),
    )
    if state isa WholeMeshALE && _mesh_needs_remesh(problem.model, state)
        _remesh_cartesian_surface!(problem, state)
    end
    shared_enabled() && republish_shared_mesh!(problem)
    _rebuild_ale_spaces!(problem)
    share_problem_quadrature!(problem)
    rebind_temperature!(problem)
    held_u, held_p = problem.uh, problem.ph
    problem.uh = nothing
    problem.ph = nothing
    if problem.markers === nothing
        _remap_eulerian_history!(problem, old_coords, old_τ)
    else
        stick_surface_markers!(problem; previous_height)
        project_phase_ratios!(problem.markers)
        refresh_marker_quadrature!(problem)
        problem.markers.history && project_marker_history!(problem)
    end
    problem.uh = held_u
    problem.ph = held_p
    _refresh_ale_quadrature!(problem)
    return problem
end

function _previous_surface_sampler(problem)
    D = num_cell_dims(problem.model)
    if D == 2
        previous_xs, previous_hs = _surface_polyline(problem)
        return x -> _height_on_polyline(previous_xs, previous_hs, x)
    end
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    ids = problem.ale_state isa SurfaceALE ?
        [column[end] for column in problem.ale_state.columns] :
        problem.ale_state.surface
    snapshot = [(Float64(coords[id][1]), Float64(coords[id][2]), Float64(coords[id][3])) for id in ids]
    return xy -> begin
        x = Float64(xy[1]); y = Float64(xy[2])
        best = snapshot[1]
        best_d = Inf
        for point in snapshot
            d = (point[1] - x)^2 + (point[2] - y)^2
            if d < best_d
                best_d = d
                best = point
            end
        end
        return best[3]
    end
end

function _move_surface_lid!(state::SurfaceALE, coords, sample, dt)
    new_coords = copy(coords)
    D = state.vertical
    for (c, ids) in enumerate(state.columns)
        base = coords[ids[1]]
        surface = coords[ids[end]]
        value = _surface_velocity(sample, surface, state.lows, state.highs)
        top_coords = ntuple(D) do d
            if d < D
                state.wall[c] ? Float64(surface[d]) :
                    clamp(
                        Float64(surface[d]) + dt * Float64(value[d]),
                        state.lows[d] + 1.0e-8, state.highs[d] - 1.0e-8,
                    )
            else
                max(Float64(surface[d]) + dt * Float64(value[d]), state.base_y + 1.0e-6)
            end
        end
        if state.wall[c]
            top_coords = ntuple(D) do d
                if d == D
                    return top_coords[d]
                end
                x = Float64(surface[d])
                return x <= 0.5 * (state.lows[d] + state.highs[d]) ? state.lows[d] : state.highs[d]
            end
        end
        top = VectorValue(top_coords...)
        for (k, id) in enumerate(ids)
            ξ = state.ξ[c][k]
            new_coords[id] = (1 - ξ) * base + ξ * top
        end
        new_coords[ids[1]] = base
    end
    return new_coords
end

function _move_whole_mesh!(state::WholeMeshALE, coords, sample, dt)
    new_coords = copy(coords)
    D = state.vertical
    surface_set = Set(state.surface)
    for id in state.surface
        surface = coords[id]
        value = _surface_velocity(sample, surface, state.lows, state.highs)
        moved = ntuple(D) do d
            if d < D
                state.wall[id] ? Float64(surface[d]) :
                    clamp(
                        Float64(surface[d]) + dt * Float64(value[d]),
                        state.lows[d] + 1.0e-8, state.highs[d] - 1.0e-8,
                    )
            else
                max(Float64(surface[d]) + dt * Float64(value[d]), state.bottom_level + 1.0e-6)
            end
        end
        if state.wall[id]
            moved = ntuple(D) do d
                d == D && return moved[d]
                x = Float64(surface[d])
                return x <= 0.5 * (state.lows[d] + state.highs[d]) ? state.lows[d] : state.highs[d]
            end
        end
        new_coords[id] = VectorValue(moved...)
    end
    for id in eachindex(new_coords)
        state.bottom[id] && (new_coords[id] = coords[id])
        if state.wall[id] && !(id in surface_set) && !state.bottom[id]
            held = ntuple(D) do d
                d == D ? Float64(coords[id][d]) : Float64(new_coords[id][d])
            end
            # Keep side walls vertical: restore the original horizontal coordinates.
            held = ntuple(D) do d
                if d == D
                    return Float64(coords[id][D])
                end
                x = Float64(coords[id][d])
                return x <= 0.5 * (state.lows[d] + state.highs[d]) ? state.lows[d] : state.highs[d]
            end
            new_coords[id] = VectorValue(held...)
        end
    end
    _laplace_smooth!(new_coords, coords, state)
    return new_coords
end

function _laplace_smooth!(new_coords, old_coords, state::WholeMeshALE; iterations = 40)
    D = state.vertical
    surface_set = Set(state.surface)
    interior = [
        id for id in eachindex(new_coords)
        if !(id in surface_set) && !state.bottom[id] && !state.wall[id]
    ]
    for _ in 1:iterations
        updated = copy(new_coords)
        for id in interior
            nbrs = state.neighbors[id]
            isempty(nbrs) && continue
            acc = zeros(D)
            for nb in nbrs
                for d in 1:D
                    acc[d] += Float64(new_coords[nb][d])
                end
            end
            updated[id] = VectorValue(ntuple(d -> acc[d] / length(nbrs), D)...)
        end
        new_coords .= updated
        for id in state.surface
            new_coords[id] = updated[id]
        end
        for id in eachindex(new_coords)
            state.bottom[id] && (new_coords[id] = old_coords[id])
        end
    end
    return new_coords
end

function _mesh_needs_remesh(model, state::WholeMeshALE)
    coords = collect(get_node_coordinates(get_grid(model)))
    D = state.vertical
    D == 2 || return false
    for cell in get_cell_node_ids(get_grid(model))
        ids = Int.(collect(cell))
        length(ids) == 4 || continue
        pts = [coords[id] for id in ids]
        cx = sum(Float64(p[1]) for p in pts) / 4
        cy = sum(Float64(p[2]) for p in pts) / 4
        order = sortperm(pts; by = p -> atan(Float64(p[2]) - cy, Float64(p[1]) - cx))
        area = 0.0
        for k in 1:4
            a = pts[order[k]]
            b = pts[order[k == 4 ? 1 : k + 1]]
            area += Float64(a[1]) * Float64(b[2]) - Float64(b[1]) * Float64(a[2])
        end
        area <= 0 && return true
        height = maximum(Float64(p[2]) for p in pts) - minimum(Float64(p[2]) for p in pts)
        height < state.min_height && return true
    end
    return false
end

function _remesh_cartesian_surface!(problem::StokesProblem, state::WholeMeshALE)
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    xs = sort!(unique(round.(Float64[point[1] for point in coords]; digits = 10)))
    length(xs) >= 2 || return problem
    ys_old = sort!(unique(round.(Float64[point[2] for point in coords]; digits = 10)))
    ny = length(ys_old) - 1
    ny >= 1 || return problem
    ymin = state.bottom_level
    nodes = Vector{VectorValue{2, Float64}}()
    index = Dict{Tuple{Int, Int}, Int}()
    for j in 0:ny
        ξ = j / ny
        for (i, x) in enumerate(xs)
            height = surface_height(problem, x)
            y = (1 - ξ) * ymin + ξ * height
            push!(nodes, VectorValue(x, y))
            index[(i, j)] = length(nodes)
        end
    end
    cells = Vector{Vector{Int32}}()
    nx = length(xs) - 1
    for j in 0:(ny - 1), i in 1:nx
        push!(
            cells,
            Int32[
                index[(i, j)], index[(i + 1, j)],
                index[(i, j + 1)], index[(i + 1, j + 1)],
            ],
        )
    end
    grid = UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells)))
    problem.model = _model_from_grid(grid)
    tag_open_top!(problem.model)
    problem.ale_state = _whole_mesh_ale(problem.model, collect(get_node_coordinates(grid)))
    return problem
end

function _refresh_ale_quadrature!(problem::StokesProblem)
    held_u, held_p = problem.uh, problem.ph
    problem.uh = nothing
    problem.ph = nothing
    refresh_history!(problem)
    refresh_rheology!(problem)
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    if (problem.plastic || problem.creep) && problem.η_q !== nothing
        problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    end
    problem.uh = held_u
    problem.ph = held_p
    return problem
end

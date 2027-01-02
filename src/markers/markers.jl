"""
    MarkerSet

JustPIC particles on one Cartesian vertex grid. The grid may be stretched:
each cell still holds the same target marker count. Phase labels, and later
stress and plastic strain, live on the particles. `phase_at(x)` assigns the
initial phase. Eulerian `StokesProblem`s leave `markers` empty.
"""
mutable struct MarkerSet{D}
    particles::Any
    phases::Any
    τ::Any
    εpl::Any
    vertices::NTuple{D, Vector{Float64}}
    nphases::Int
    history::Bool
    rotate::Bool
    ratios_node::Array{Float64}
    weight_node::Array{Float64}
    surface
end

const _MARKER_BACKEND = JustPIC.CPU

"""
    marker_vertices(model) -> NTuple

Unique sorted vertex coordinates of a tensor-product mesh. Nested frames with
a hole are not a JustPIC grid; pass the parent unit-box vertices instead.
"""
function marker_vertices(model)
    D = num_cell_dims(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    return ntuple(d -> sort!(unique(Float64(point[d]) for point in coords)), D)
end

function _unique_sorted(values; tol = 1.0e-10)
    ordered = sort!(Float64.(collect(values)))
    isempty(ordered) && return ordered
    kept = Float64[ordered[1]]
    for value in ordered[2:end]
        value - kept[end] > tol && push!(kept, value)
    end
    return kept
end

"True when the mesh nodes are a tensor product of the unique axis coordinates."
function tensor_marker_mesh(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    verts = marker_vertices(model)
    return length(coords) == prod(length, verts)
end

"""
    surface_marker_vertices(model; ny = nothing, nx = nothing)

Cartesian JustPIC vertices for a mesh whose top is not a grid line. A
column-aligned abscissa list is kept when it matches the mesh resolution.
A spider mesh has nearly one unique `x` per node, so those abscissae would
make a quadratic marker grid; in that case `x` is uniform across the model
width. `y` is uniform from the bottom to the current top, so every cell
still holds the same marker count.
"""
function surface_marker_vertices(model; ny = nothing, nx = nothing)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    xs_mesh = _unique_sorted(point[1] for point in coords)
    length(xs_mesh) >= 2 || throw(ArgumentError("surface marker grid needs at least two x vertices"))
    ymin = minimum(Float64(point[2]) for point in coords)
    ymax = maximum(Float64(point[2]) for point in coords)
    n_ref = max(round(Int, sqrt(length(coords))), 8)
    xs = if nx !== nothing
        Int(nx) >= 1 || throw(ArgumentError("surface marker grid needs at least one x cell"))
        collect(range(xs_mesh[1], xs_mesh[end]; length = Int(nx) + 1))
    elseif length(xs_mesh) <= 2 * n_ref
        xs_mesh
    else
        collect(range(xs_mesh[1], xs_mesh[end]; length = n_ref + 1))
    end
    ncell = ny === nothing ? max(length(xs) - 1, 8) : Int(ny)
    ncell >= 1 || throw(ArgumentError("surface marker grid needs at least one y cell"))
    ys = collect(range(ymin, ymax; length = ncell + 1))
    return (xs, ys)
end

function mesh_surface_polyline(model)
    labels = Gridap.Geometry.get_face_labeling(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    if "free_surface" in labels.tag_to_name
        tag = Gridap.Geometry.get_tag_from_name(labels, "free_surface")
        entities = labels.tag_to_entities[tag]
        topo = Gridap.Geometry.get_grid_topology(model)
        ids = Set{Int}()
        D = num_cell_dims(model)
        for d in 0:(D - 1)
            faces = Gridap.Geometry.get_faces(topo, d, 0)
            face_entity = labels.d_to_dface_to_entity[d + 1]
            for face in 1:Gridap.Geometry.num_faces(topo, d)
                face_entity[face] in entities || continue
                union!(ids, Int.(faces[face]))
            end
        end
        if !isempty(ids)
            xs = Float64[coords[i][1] for i in ids]
            hs = Float64[coords[i][end] for i in ids]
            order = sortperm(xs)
            return xs[order], hs[order]
        end
    end
    top = maximum(Float64(point[end]) for point in coords)
    xmin = minimum(Float64(point[1]) for point in coords)
    xmax = maximum(Float64(point[1]) for point in coords)
    return [xmin, xmax], [top, top]
end

function mesh_surface_height(model, x::Real)
    xs, hs = mesh_surface_polyline(model)
    return _polyline_height(xs, hs, x)
end

function mesh_surface_sampler(model)
    xs, hs = mesh_surface_polyline(model)
    return x -> _polyline_height(xs, hs, x isa Real ? Float64(x) : Float64(x[1]))
end

function _polyline_height(xs, hs, x)
    x = clamp(Float64(x), xs[1], xs[end])
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    t = xs[i + 1] == xs[i] ? 0.0 : (x - xs[i]) / (xs[i + 1] - xs[i])
    return (1 - t) * hs[i] + t * hs[i + 1]
end

"""
    stretched_marker_vertices(; n, ninner, box, domain)

One Cartesian marker grid for a nested box. Outer segments keep the FEM
spacing `1/n`. The inner segment uses `ninner` cells, so a finer JustRelax
block refines the marker grid through that band. Every cell still holds the
same marker count.
"""
function stretched_marker_vertices(;
        n::Integer,
        ninner::Integer,
        box = (0.25, 0.75, 0.25, 0.75),
        domain = (0.0, 1.0, 0.0, 1.0),
    )
    n > 0 || throw(ArgumentError("n must be positive"))
    ninner > 0 || throw(ArgumentError("ninner must be positive"))
    length(box) == length(domain) || throw(ArgumentError("box and domain need the same length"))
    D = length(box) ÷ 2
    D in (2, 3) || throw(ArgumentError("box needs two or three min/max pairs"))
    function axis(d0, d1, b0, b1)
        d0 < b0 < b1 < d1 || throw(ArgumentError("the inner box must lie inside the domain"))
        nleft = max(round(Int, n * (b0 - d0) / (d1 - d0)), 1)
        nright = max(round(Int, n * (d1 - b1) / (d1 - d0)), 1)
        left = collect(range(d0, b0; length = nleft + 1))
        mid = collect(range(b0, b1; length = ninner + 1))
        right = collect(range(b1, d1; length = nright + 1))
        return vcat(left[1:(end - 1)], mid[1:(end - 1)], right)
    end
    return ntuple(d -> axis(domain[2d - 1], domain[2d], box[2d - 1], box[2d]), D)
end

function _expand_centres(vertices::AbstractVector)
    centres = [(vertices[i] + vertices[i + 1]) / 2 for i in 1:(length(vertices) - 1)]
    left = centres[1] - (vertices[2] - vertices[1])
    right = centres[end] + (vertices[end] - vertices[end - 1])
    return vcat(left, centres, right)
end

function _staggered_velocity_grids(vertices::NTuple{2, <:AbstractVector})
    xv, yv = vertices
    xc = _expand_centres(xv)
    yc = _expand_centres(yv)
    return (xv, yc), (xc, yv)
end

function _staggered_velocity_grids(vertices::NTuple{3, <:AbstractVector})
    xv, yv, zv = vertices
    xc = _expand_centres(xv)
    yc = _expand_centres(yv)
    zc = _expand_centres(zv)
    return (xv, yc, zc), (xc, yv, zc), (xc, yc, zv)
end

function _node_shape(vertices)
    return ntuple(d -> length(vertices[d]), length(vertices))
end

"""
    MarkerSet(vertices, phase_at, nphases; nxcell, max_xcell, min_xcell, history, rotate)

Seed a regular JustPIC layout with `nxcell` markers in every cell, including
on a stretched grid. `nxcell` may be an integer or a per-axis tuple.
"""
function MarkerSet(
        vertices::NTuple{D, <:AbstractVector},
        phase_at,
        nphases::Integer;
        nxcell = ntuple(_ -> 2, D),
        max_xcell::Integer = 0,
        min_xcell::Integer = 0,
        history::Bool = true,
        rotate::Bool = true,
        surface = nothing,
        shared::Bool = shared_enabled(),
    ) where {D}
    verts = ntuple(d -> Float64.(collect(vertices[d])), D)
    for d in 1:D
        length(verts[d]) >= 2 || throw(ArgumentError("marker grid axis $d needs at least two vertices"))
        issorted(verts[d]) || throw(ArgumentError("marker vertices must be strictly increasing"))
    end
    ncell = prod(length(verts[d]) - 1 for d in 1:D)
    ncell > 0 || throw(ArgumentError("marker grid has no cells"))
    ncell <= 2_000_000 || throw(ArgumentError(
        "marker grid has $ncell cells; pass a coarser Cartesian vertex set",
    ))
    layout = nxcell isa Integer ? ntuple(_ -> Int(nxcell), D) : Tuple(Int.(nxcell))
    length(layout) == D || throw(ArgumentError("nxcell needs one count per axis"))
    per_cell = prod(layout)
    # Closed orbits and shear can pile markers into one cell. Two slots per
    # initial marker is not enough: JustPIC then drops the overflow.
    max_xcell = max(Int(max_xcell), 4 * per_cell, per_cell)
    min_xcell = min_xcell > 0 ? Int(min_xcell) : max(per_cell ÷ 2, 1)
    grid_vel = _staggered_velocity_grids(verts)
    particles = JustPIC.init_particles(
        _MARKER_BACKEND, layout, max_xcell, min_xcell, grid_vel...,
    )
    phases, = JustPIC.init_cell_arrays(particles, Val(1))
    τ = history ? _allocate_marker_stress(particles, Val(D)) : nothing
    εpl = history ? JustPIC.init_cell_arrays(particles, Val(1))[1] : nothing
    node_dims = (Int(nphases), _node_shape(verts)...)
    markers = MarkerSet{D}(
        particles, phases, τ, εpl, verts, Int(nphases), history, rotate,
        zeros(node_dims), zeros(_node_shape(verts)),
        surface,
    )
    assign_marker_phases!(markers, phase_at)
    history && _zero_marker_history!(markers)
    surface === nothing || cull_markers_above_surface!(markers)
    shared && share_markers!(markers)
    return markers
end

function marker_above_surface(markers::MarkerSet, x)
    markers.surface === nothing && return false
    return Float64(x[end]) > markers.surface(x) + 1.0e-10
end

function cell_above_surface(markers::MarkerSet{D}, I) where {D}
    markers.surface === nothing && return false
    lo, hi = _cell_bounds(markers, I)
    centre = ntuple(d -> 0.5 * (lo[d] + hi[d]), D)
    return marker_above_surface(markers, centre)
end

"""
    cull_markers_above_surface!(markers)

Deactivate markers that sit above the free surface. Air cells stay empty.
"""
function cull_markers_above_surface!(markers::MarkerSet)
    markers.surface === nothing && return markers
    if markers_are_shared(markers) && !node_leader()
        node_barrier!()
        return markers
    end
    particles = markers.particles
    coords, index = particles.coords, particles.index
    nslot = _nslots(particles)
    D = length(markers.vertices)
    for I in _physical_cells(particles)
        cell = Tuple(I)
        for ip in 1:nslot
            _pget(index, ip, cell) || continue
            x = ntuple(d -> Float64(_pget(coords[d], ip, cell)), D)
            marker_above_surface(markers, x) || continue
            _pset!(index, 0.0, ip, cell)
        end
    end
    markers_are_shared(markers) && node_barrier!()
    return markers
end

function _allocate_marker_stress(particles, ::Val{2})
    xx, yy, xy = JustPIC.init_cell_arrays(particles, Val(3))
    return (xx = xx, yy = yy, xy = xy)
end

function _allocate_marker_stress(particles, ::Val{3})
    xx, yy, zz, yz, xz, xy = JustPIC.init_cell_arrays(particles, Val(6))
    return (xx = xx, yy = yy, zz = zz, yz = yz, xz = xz, xy = xy)
end

function _zero_marker_history!(markers::MarkerSet)
    foreach_marker(markers) do ip, I, _
        _set_marker_stress!(markers, ip, I, zero_marker_stress(markers))
        _pset!(markers.εpl, 0.0, ip, I)
    end
    return nothing
end

zero_marker_stress(markers::MarkerSet{2}) = (0.0, 0.0, 0.0)
zero_marker_stress(markers::MarkerSet{3}) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

function _physical_cells(particles)
    ni = size(particles.index)
    return CartesianIndices(ntuple(d -> 2:(ni[d] - 1), length(ni)))
end

@inline _cell_tuple(I) = I isa Tuple ? I : Tuple(I)

# JustPIC CPU CellArrays are cell-major: one SVector of slots per cell.
# Particle `ip` in cell `I` is `CAI.getcellindex(A, ip, I...)`.
@inline function _pget(A, ip::Integer, I)
    idx = _cell_tuple(I)
    return JustPIC.CAI.getcellindex(A, Int(ip), idx...)
end

@inline function _pset!(A, value, ip::Integer, I)
    idx = _cell_tuple(I)
    JustPIC.CAI.setcellindex!(A, eltype(A.data)(value), Int(ip), idx...)
    return nothing
end

@inline _nslots(particles) = Int(particles.max_xcell)

"Phase label of live marker `ip` in cell `I`."
function marker_phase(markers::MarkerSet, ip::Integer, I)
    return Int(round(_pget(markers.phases, ip, I)))
end

function _cell_bounds(markers::MarkerSet{D}, I) where {D}
    idx = I isa CartesianIndex ? Tuple(I) : I
    lo = ntuple(d -> markers.vertices[d][idx[d] - 1], D)
    hi = ntuple(d -> markers.vertices[d][idx[d]], D)
    return lo, hi
end

"""
    foreach_marker(f, markers)

Call `f(ip, I, x)` for every live marker in a physical cell. `x` is a
coordinate tuple. Ghost cells stay empty.
"""
function foreach_marker(f, markers::MarkerSet{D}) where {D}
    particles = markers.particles
    coords, index = particles.coords, particles.index
    nslot = _nslots(particles)
    for I in _physical_cells(particles)
        cell = Tuple(I)
        for ip in 1:nslot
            _pget(index, ip, cell) || continue
            x = ntuple(d -> Float64(_pget(coords[d], ip, cell)), D)
            any(isnan, x) && continue
            f(ip, cell, x)
        end
    end
    return nothing
end

"Physical marker cells owned by this rank. Serial runs own every cell."
function owned_marker_cells(markers::MarkerSet)
    cells = collect(_physical_cells(markers.particles))
    return cells[owned_cells(length(cells))]
end

"""
    foreach_owned_marker(f, markers)

Call `f(ip, I, x)` for live markers in cells owned by this rank.
"""
function foreach_owned_marker(f, markers::MarkerSet{D}) where {D}
    particles = markers.particles
    coords, index = particles.coords, particles.index
    nslot = _nslots(particles)
    for I in owned_marker_cells(markers)
        cell = Tuple(I)
        for ip in 1:nslot
            _pget(index, ip, cell) || continue
            x = ntuple(d -> Float64(_pget(coords[d], ip, cell)), D)
            any(isnan, x) && continue
            f(ip, cell, x)
        end
    end
    return nothing
end

function marker_count(markers::MarkerSet)
    n = 0
    foreach_marker(markers) do _, _, _
        n += 1
    end
    return n
end

function marker_cell_counts(markers::MarkerSet)
    particles = markers.particles
    counts = Int[]
    nslot = _nslots(particles)
    for I in _physical_cells(particles)
        cell = Tuple(I)
        push!(counts, count(ip -> Bool(_pget(particles.index, ip, cell)), 1:nslot))
    end
    return counts
end

"Assign each marker the phase of `phase_at` at its current coordinates."
function assign_marker_phases!(markers::MarkerSet, phase_at)
    if markers_are_shared(markers) && !node_leader()
        node_barrier!()
        return markers
    end
    foreach_marker(markers) do ip, I, x
        id = Int(phase_at(x))
        1 <= id <= markers.nphases || throw(
            ArgumentError("phase_at returned $id, expected 1:$(markers.nphases)"),
        )
        _pset!(markers.phases, Float64(id), ip, I)
    end
    markers_are_shared(markers) && node_barrier!()
    return markers
end

function marker_centroid(markers::MarkerSet{D}, phase::Integer = 0) where {D}
    total = zeros(D)
    n = 0
    foreach_marker(markers) do ip, I, x
        phase > 0 && marker_phase(markers, ip, I) != phase && return
        total .+= collect(x)
        n += 1
    end
    n == 0 && throw(ArgumentError("no markers for centroid"))
    return ntuple(d -> total[d] / n, D)
end

function marker_points(markers::MarkerSet{D}) where {D}
    points = NTuple{D, Float64}[]
    foreach_marker(markers) do _, _, x
        push!(points, x)
    end
    return points
end

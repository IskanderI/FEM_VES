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
    ) where {D}
    verts = ntuple(d -> Float64.(collect(vertices[d])), D)
    for d in 1:D
        length(verts[d]) >= 2 || throw(ArgumentError("marker grid axis $d needs at least two vertices"))
        issorted(verts[d]) || throw(ArgumentError("marker vertices must be strictly increasing"))
    end
    ncell = prod(length(verts[d]) - 1 for d in 1:D)
    ncell > 0 || throw(ArgumentError("marker grid has no cells"))
    layout = nxcell isa Integer ? ntuple(_ -> Int(nxcell), D) : Tuple(Int.(nxcell))
    length(layout) == D || throw(ArgumentError("nxcell needs one count per axis"))
    per_cell = prod(layout)
    max_xcell = max(Int(max_xcell), 2 * per_cell, per_cell)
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
    )
    assign_marker_phases!(markers, phase_at)
    history && _zero_marker_history!(markers)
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
    foreach_marker(markers) do ip, I, x
        id = Int(phase_at(x))
        1 <= id <= markers.nphases || throw(
            ArgumentError("phase_at returned $id, expected 1:$(markers.nphases)"),
        )
        _pset!(markers.phases, Float64(id), ip, I)
    end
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

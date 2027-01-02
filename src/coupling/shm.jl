# One-node shared memory. Rank 0 allocates MPI shared windows; the other
# ranks attach. Serial runs skip every window.

using MPI
using Gridap.Arrays: Table
using Gridap.Geometry: FaceLabeling, OrientationStyle, UnstructuredDiscreteModel,
    UnstructuredGrid, UnstructuredGridTopology, get_cell_node_ids, get_cell_type,
    get_face_labeling, get_grid, get_node_coordinates, get_reffes
using Gridap.TensorValues: VectorValue, SymTensorValue

const _NODE_COMM = Ref{Any}(nothing)
const _SHARED_WINDOWS = Ref(0)
const _LIVE_BUFFERS = Any[]
const _PROBLEM_BUFFERS = IdDict{Any, Vector{Any}}()
const _SHARED_MARKERS = IdDict{Any, Bool}()
const _SOLUTION_BUFFERS = IdDict{Any, Any}()
const _TEMPERATURE_BUFFERS = IdDict{Any, Any}()
const _MESH_BUFFERS = IdDict{Any, Any}()
const _LAST_MESH = Ref{Any}(nothing)

"True when MPI ranks on this node share mesh, quadrature, and marker arrays."
function shared_enabled()
    MPI.Initialized() || return false
    return mpi_nprocs() > 1
end

shared_window_count() = _SHARED_WINDOWS[]

function node_comm()
    shared_enabled() || return MPI.COMM_SELF
    if _NODE_COMM[] === nothing
        comm = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, mpi_rank())
        MPI.Comm_size(comm) == mpi_nprocs() || error(
            "shared-memory FEM_VES needs every rank on one node",
        )
        _NODE_COMM[] = comm
    end
    return _NODE_COMM[]
end

node_rank() = shared_enabled() ? Int(MPI.Comm_rank(node_comm())) : 0
node_leader() = node_rank() == 0

function node_barrier!()
    shared_enabled() || return nothing
    MPI.Barrier(node_comm())
    return nothing
end

mutable struct SharedBuffer{T, N}
    win::Any
    data::Array{T, N}
end

function allocate_shared(::Type{T}, dims) where {T}
    shared_enabled() || error("shared windows are allocated only on a multi-rank node")
    dims = dims isa Integer ? (Int(dims),) : Tuple(Int.(dims))
    comm = node_comm()
    rank = MPI.Comm_rank(comm)
    if rank == 0
        win, array = MPI.Win_allocate_shared(Array{T}, dims, comm)
    else
        win, _ = MPI.Win_allocate_shared(Array{T}, 0, comm)
        array = MPI.Win_shared_query(Array{T}, dims, win, 0)
    end
    _SHARED_WINDOWS[] += 1
    buffer = SharedBuffer{T, length(dims)}(win, array)
    push!(_LIVE_BUFFERS, buffer)
    return buffer
end

function _keep_buffer!(problem, buffer)
    push!(get!(Vector{Any}, _PROBLEM_BUFFERS, problem), buffer)
    return buffer
end

function drop_shared!(problem)
    buffers = pop!(_PROBLEM_BUFFERS, problem, nothing)
    buffers === nothing || foreach(_free_buffer!, buffers)
    mesh = pop!(_MESH_BUFFERS, problem, nothing)
    mesh === nothing || foreach(_free_buffer!, mesh.buffers)
    solution = pop!(_SOLUTION_BUFFERS, problem, nothing)
    solution === nothing || _free_buffer!(solution)
    temperature = pop!(_TEMPERATURE_BUFFERS, problem, nothing)
    temperature === nothing || _free_buffer!(temperature)
    return nothing
end

function _free_buffer!(buffer::SharedBuffer)
    buffer.win === nothing && return nothing
    MPI.free(buffer.win)
    buffer.win = nothing
    _SHARED_WINDOWS[] = max(_SHARED_WINDOWS[] - 1, 0)
    return nothing
end

_free_buffer!(::Any) = nothing

# --------------------------------------------------------------------------
# PETSc vectors. Each rank writes its owned slice into one shared buffer.

function solution_buffer!(problem, n::Integer)
    n = Int(n)
    if !shared_enabled()
        buffer = get(_SOLUTION_BUFFERS, problem, nothing)
        if buffer === nothing || length(buffer) != n
            buffer = zeros(n)
            _SOLUTION_BUFFERS[problem] = buffer
        end
        return buffer
    end
    buffer = get(_SOLUTION_BUFFERS, problem, nothing)
    if buffer === nothing || length(buffer.data) != n
        buffer === nothing || _free_buffer!(buffer)
        buffer = allocate_shared(Float64, n)
        _SOLUTION_BUFFERS[problem] = buffer
        _keep_buffer!(problem, buffer)
    end
    return buffer.data
end

function temperature_buffer!(problem, n::Integer)
    n = Int(n)
    if !shared_enabled()
        buffer = get(_TEMPERATURE_BUFFERS, problem, nothing)
        if buffer === nothing || length(buffer) != n
            buffer = zeros(n)
            _TEMPERATURE_BUFFERS[problem] = buffer
        end
        return buffer
    end
    buffer = get(_TEMPERATURE_BUFFERS, problem, nothing)
    if buffer === nothing || length(buffer.data) != n
        buffer === nothing || _free_buffer!(buffer)
        buffer = allocate_shared(Float64, n)
        _TEMPERATURE_BUFFERS[problem] = buffer
        _keep_buffer!(problem, buffer)
    end
    return buffer.data
end

function gather_petsc_vec!(dest::AbstractVector{Float64}, x)
    length(dest) == length(x) || throw(DimensionMismatch(
        "shared solution buffer has length $(length(dest)), PETSc vector has $(length(x))",
    ))
    if mpi_nprocs() <= 1
        copyto!(dest, collect(x))
        return dest
    end
    owned = PETSc.ownership_range(x)
    PETSc.with_local_array!(x; read = true, write = false, memtype = :host) do local_values
        dest[owned] .= local_values
    end
    node_barrier!()
    return dest
end

# --------------------------------------------------------------------------
# Shared mesh. Rank 0 publishes coordinates, connectivity, and labels.

mutable struct SharedMesh
    dim::Int
    nnodes::Int
    ncells::Int
    coords::SharedBuffer
    conn::SharedBuffer
    offsets::SharedBuffer
    cell_types::SharedBuffer
    label_entities::SharedBuffer
    label_offsets::SharedBuffer
    tag_entities::SharedBuffer
    tag_offsets::SharedBuffer
    tag_names::Vector{String}
    reffes::Any
    orientation::Any
    buffers::Vector{Any}
end

function share_discrete_model!(model)
    shared_enabled() || return model
    ensure_mpi!()
    model = Gridap.Geometry.UnstructuredDiscreteModel(model)
    packed = _pack_model(model)
    mesh = _publish_mesh!(packed)
    _LAST_MESH[] = mesh
    rebuilt = node_leader() ? model : _model_from_shared(mesh)
    node_barrier!()
    return rebuilt
end

function attach_shared_mesh!(problem, model)
    shared_enabled() || return model
    _LAST_MESH[] === nothing && share_discrete_model!(model)
    _MESH_BUFFERS[problem] = _LAST_MESH[]
    return model
end

function publish_mesh_coordinates!(problem)
    shared_enabled() || return nothing
    mesh = get(_MESH_BUFFERS, problem, nothing)
    mesh === nothing && return nothing
    coords = collect(get_node_coordinates(get_grid(problem.model)))
    length(coords) == mesh.nnodes || return republish_shared_mesh!(problem)
    if node_leader()
        D = mesh.dim
        for (i, point) in enumerate(coords)
            for d in 1:D
                mesh.coords.data[d, i] = Float64(point[d])
            end
        end
    end
    node_barrier!()
    if !node_leader()
        _write_shared_coordinates!(problem.model, mesh)
    end
    node_barrier!()
    return nothing
end

function republish_shared_mesh!(problem)
    shared_enabled() || return nothing
    old = pop!(_MESH_BUFFERS, problem, nothing)
    old === nothing || foreach(_free_buffer!, old.buffers)
    problem.model = share_discrete_model!(problem.model)
    attach_shared_mesh!(problem, problem.model)
    return nothing
end

function _pack_model(model)
    grid = get_grid(model)
    coords = collect(get_node_coordinates(grid))
    D = length(coords[1])
    nnodes = length(coords)
    cell_ids = get_cell_node_ids(grid)
    ncells = length(cell_ids)
    offsets = Vector{Int32}(undef, ncells + 1)
    offsets[1] = 1
    conn = Int32[]
    for (cell, ids) in enumerate(cell_ids)
        append!(conn, Int32.(collect(ids)))
        offsets[cell + 1] = Int32(length(conn) + 1)
    end
    labels = get_face_labeling(model)
    label_offsets = Int32[1]
    label_entities = Int32[]
    for entities in labels.d_to_dface_to_entity
        append!(label_entities, entities)
        push!(label_offsets, Int32(length(label_entities) + 1))
    end
    tag_offsets = Int32[1]
    tag_entities = Int32[]
    for entities in labels.tag_to_entities
        append!(tag_entities, entities)
        push!(tag_offsets, Int32(length(tag_entities) + 1))
    end
    coord_data = Matrix{Float64}(undef, D, nnodes)
    for (i, point) in enumerate(coords)
        for d in 1:D
            coord_data[d, i] = Float64(point[d])
        end
    end
    return (;
        D, nnodes, ncells, coord_data, conn, offsets,
        cell_types = Int8.(collect(get_cell_type(grid))),
        label_entities, label_offsets, tag_entities, tag_offsets,
        tag_names = copy(labels.tag_to_name),
        reffes = collect(get_reffes(grid)),
        orientation = OrientationStyle(grid),
    )
end

function _publish_mesh!(packed)
    coords = allocate_shared(Float64, size(packed.coord_data))
    conn = allocate_shared(Int32, max(length(packed.conn), 1))
    offsets = allocate_shared(Int32, length(packed.offsets))
    cell_types = allocate_shared(Int8, packed.ncells)
    label_entities = allocate_shared(Int32, max(length(packed.label_entities), 1))
    label_offsets = allocate_shared(Int32, length(packed.label_offsets))
    tag_entities = allocate_shared(Int32, max(length(packed.tag_entities), 1))
    tag_offsets = allocate_shared(Int32, length(packed.tag_offsets))
    if node_leader()
        coords.data .= packed.coord_data
        isempty(packed.conn) || (conn.data[1:length(packed.conn)] .= packed.conn)
        offsets.data .= packed.offsets
        cell_types.data .= packed.cell_types
        isempty(packed.label_entities) ||
            (label_entities.data[1:length(packed.label_entities)] .= packed.label_entities)
        label_offsets.data .= packed.label_offsets
        isempty(packed.tag_entities) ||
            (tag_entities.data[1:length(packed.tag_entities)] .= packed.tag_entities)
        tag_offsets.data .= packed.tag_offsets
    end
    names = packed.tag_names
    node_barrier!()
    names = MPI.bcast(names, 0, node_comm())
    reffes = packed.reffes
    orientation = packed.orientation
    buffers = Any[
        coords, conn, offsets, cell_types, label_entities, label_offsets,
        tag_entities, tag_offsets,
    ]
    return SharedMesh(
        packed.D, packed.nnodes, packed.ncells, coords, conn, offsets, cell_types,
        label_entities, label_offsets, tag_entities, tag_offsets, names, reffes,
        orientation, buffers,
    )
end

function _model_from_shared(mesh::SharedMesh)
    D = mesh.dim
    nodes = Vector{VectorValue{D, Float64}}(undef, mesh.nnodes)
    for i in 1:mesh.nnodes
        nodes[i] = VectorValue(ntuple(d -> mesh.coords.data[d, i], D)...)
    end
    cells = Vector{Vector{Int32}}(undef, mesh.ncells)
    for cell in 1:mesh.ncells
        start = Int(mesh.offsets.data[cell])
        stop = Int(mesh.offsets.data[cell + 1]) - 1
        cells[cell] = collect(mesh.conn.data[start:stop])
    end
    grid = UnstructuredGrid(
        nodes, Table(cells), mesh.reffes, collect(mesh.cell_types.data), mesh.orientation,
    )
    topology = UnstructuredGridTopology(grid)
    nlabel = length(mesh.label_offsets.data) - 1
    d_to_dface_to_entity = Vector{Vector{Int32}}(undef, nlabel)
    for d in 1:nlabel
        start = Int(mesh.label_offsets.data[d])
        stop = Int(mesh.label_offsets.data[d + 1]) - 1
        d_to_dface_to_entity[d] = start > stop ? Int32[] : collect(mesh.label_entities.data[start:stop])
    end
    ntags = length(mesh.tag_offsets.data) - 1
    tag_to_entities = Vector{Vector{Int32}}(undef, ntags)
    for tag in 1:ntags
        start = Int(mesh.tag_offsets.data[tag])
        stop = Int(mesh.tag_offsets.data[tag + 1]) - 1
        tag_to_entities[tag] = start > stop ? Int32[] : collect(mesh.tag_entities.data[start:stop])
    end
    labels = FaceLabeling(d_to_dface_to_entity, tag_to_entities, copy(mesh.tag_names))
    return UnstructuredDiscreteModel(grid, topology, labels)
end

function _write_shared_coordinates!(model, mesh::SharedMesh)
    grid = get_grid(model)
    coords = get_node_coordinates(grid)
    D = mesh.dim
    for i in 1:mesh.nnodes
        point = VectorValue(ntuple(d -> mesh.coords.data[d, i], D)...)
        coords[i] = point
    end
    return nothing
end

# --------------------------------------------------------------------------
# Shared quadrature. Cell loops keep writing `cells[cell][q]`.

cells_are_shared(cells) = !isempty(cells) && (
    cells[1] isa SubArray || cells[1] isa TensorCell
)

function share_float_cells!(problem, cells::Vector{<:AbstractVector{Float64}})
    shared_enabled() || return cells
    ncell = length(cells)
    nq = length(cells[1])
    buffer = allocate_shared(Float64, (nq, ncell))
    _keep_buffer!(problem, buffer)
    if node_leader()
        for cell in 1:ncell, q in 1:nq
            buffer.data[q, cell] = Float64(cells[cell][q])
        end
    end
    node_barrier!()
    return [view(buffer.data, :, cell) for cell in 1:ncell]
end

function share_int_cells!(problem, cells::Vector{<:AbstractVector{<:Integer}})
    shared_enabled() || return cells
    ncell = length(cells)
    nq = length(cells[1])
    buffer = allocate_shared(Int32, (nq, ncell))
    _keep_buffer!(problem, buffer)
    if node_leader()
        for cell in 1:ncell, q in 1:nq
            buffer.data[q, cell] = Int32(cells[cell][q])
        end
    end
    node_barrier!()
    return [view(buffer.data, :, cell) for cell in 1:ncell]
end

struct TensorCell{D, L} <: AbstractVector{SymTensorValue{D, Float64, L}}
    data::Array{Float64, 3}
    cell::Int
end

Base.size(cell::TensorCell) = (size(cell.data, 2),)
Base.IndexStyle(::Type{<:TensorCell}) = IndexLinear()

function Base.getindex(cell::TensorCell{2, 3}, q::Integer)
    return SymTensorValue{2, Float64, 3}(
        cell.data[1, q, cell.cell], cell.data[2, q, cell.cell], cell.data[3, q, cell.cell],
    )
end

function Base.getindex(cell::TensorCell{3, 6}, q::Integer)
    return SymTensorValue{3, Float64, 6}(
        cell.data[1, q, cell.cell], cell.data[2, q, cell.cell], cell.data[3, q, cell.cell],
        cell.data[4, q, cell.cell], cell.data[5, q, cell.cell], cell.data[6, q, cell.cell],
    )
end

function Base.setindex!(cell::TensorCell{2, 3}, τ::SymTensorValue{2}, q::Integer)
    cell.data[1, q, cell.cell] = Float64(τ[1, 1])
    cell.data[2, q, cell.cell] = Float64(τ[1, 2])
    cell.data[3, q, cell.cell] = Float64(τ[2, 2])
    return τ
end

function Base.setindex!(cell::TensorCell{3, 6}, τ::SymTensorValue{3}, q::Integer)
    cell.data[1, q, cell.cell] = Float64(τ[1, 1])
    cell.data[2, q, cell.cell] = Float64(τ[1, 2])
    cell.data[3, q, cell.cell] = Float64(τ[1, 3])
    cell.data[4, q, cell.cell] = Float64(τ[2, 2])
    cell.data[5, q, cell.cell] = Float64(τ[2, 3])
    cell.data[6, q, cell.cell] = Float64(τ[3, 3])
    return τ
end

Base.copy(cell::TensorCell) = [cell[q] for q in eachindex(cell)]

function share_tensor_cells!(problem, cells::Vector{<:AbstractVector{<:SymTensorValue{D}}}) where {D}
    shared_enabled() || return cells
    ncell = length(cells)
    nq = length(cells[1])
    L = D * (D + 1) ÷ 2
    buffer = allocate_shared(Float64, (L, nq, ncell))
    _keep_buffer!(problem, buffer)
    if node_leader()
        wrapped = [TensorCell{D, L}(buffer.data, cell) for cell in 1:ncell]
        for cell in 1:ncell, q in 1:nq
            wrapped[cell][q] = cells[cell][q]
        end
    end
    node_barrier!()
    return [TensorCell{D, L}(buffer.data, cell) for cell in 1:ncell]
end

function share_ratio_cells!(problem, ratio_q)
    shared_enabled() || return ratio_q
    ncell = length(ratio_q)
    nq = length(ratio_q[1])
    nphases = length(ratio_q[1][1])
    buffer = allocate_shared(Float64, (nphases, nq, ncell))
    _keep_buffer!(problem, buffer)
    if node_leader()
        for cell in 1:ncell, q in 1:nq, phase in 1:nphases
            buffer.data[phase, q, cell] = ratio_q[cell][q][phase]
        end
    end
    node_barrier!()
    return [RatioCell(buffer.data, cell) for cell in 1:ncell]
end

struct RatioCell <: AbstractVector{SubArray{Float64, 1}}
    data::Array{Float64, 3}
    cell::Int
end

Base.size(cell::RatioCell) = (size(cell.data, 2),)
Base.IndexStyle(::Type{RatioCell}) = IndexLinear()
Base.getindex(cell::RatioCell, q::Integer) = view(cell.data, :, q, cell.cell)
function Base.setindex!(cell::RatioCell, ratios, q::Integer)
    dest = view(cell.data, :, q, cell.cell)
    dest .= ratios
    return ratios
end

function share_problem_quadrature!(problem)
    shared_enabled() || return problem
    cells_are_shared(problem.τ) || (problem.τ = share_tensor_cells!(problem, problem.τ))
    cells_are_shared(problem.τ_rhs) || (problem.τ_rhs = share_tensor_cells!(problem, problem.τ_rhs))
    cells_are_shared(problem.T_q) || (problem.T_q = share_float_cells!(problem, problem.T_q))
    problem.η_q === nothing || cells_are_shared(problem.η_q) ||
        (problem.η_q = share_float_cells!(problem, problem.η_q))
    problem.ρ_q === nothing || cells_are_shared(problem.ρ_q) ||
        (problem.ρ_q = share_float_cells!(problem, problem.ρ_q))
    problem.Ω_q === nothing || cells_are_shared(problem.Ω_q) ||
        (problem.Ω_q = share_float_cells!(problem, problem.Ω_q))
    problem.b_q === nothing || cells_are_shared(problem.b_q) ||
        (problem.b_q = share_float_cells!(problem, problem.b_q))
    problem.Vp_q === nothing || cells_are_shared(problem.Vp_q) ||
        (problem.Vp_q = share_float_cells!(problem, problem.Vp_q))
    problem.phase_q === nothing || cells_are_shared(problem.phase_q) ||
        (problem.phase_q = share_int_cells!(problem, problem.phase_q))
    problem.ratio_q === nothing || (!isempty(problem.ratio_q) && problem.ratio_q[1] isa RatioCell) ||
        (problem.ratio_q = share_ratio_cells!(problem, problem.ratio_q))
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    problem.η_q === nothing ||
        (problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain()))
    problem.ρ_q === nothing ||
        (problem.ρ_field = CellField(map(QPointField, problem.ρ_q), problem.Ω, PhysicalDomain()))
    node_barrier!()
    return problem
end

function share_float_field!(problem, cells)
    cells === nothing && return nothing
    cells_are_shared(cells) && return cells
    return share_float_cells!(problem, cells)
end

# --------------------------------------------------------------------------
# Shared JustPIC arrays.

markers_are_shared(markers) = get(_SHARED_MARKERS, markers, false)

function share_markers!(markers::MarkerSet)
    shared_enabled() || return markers
    markers_are_shared(markers) && return markers
    markers.particles = _share_particles(markers.particles)
    markers.phases = _share_cellarray(markers.phases)
    if markers.history
        markers.τ = _share_marker_stress(markers.τ)
        markers.εpl = _share_cellarray(markers.εpl)
    end
    markers.ratios_node = _share_array!(markers.ratios_node)
    markers.weight_node = _share_array!(markers.weight_node)
    _SHARED_MARKERS[markers] = true
    node_barrier!()
    return markers
end

function _share_particles(particles)
    coords = ntuple(d -> _share_cellarray(particles.coords[d]), length(particles.coords))
    index = _share_cellarray(particles.index)
    return JustPIC.Particles(
        coords, index, particles.nxcell, particles.max_xcell, particles.min_xcell,
        particles.np, particles.di, particles._di, particles.xci, particles.xvi,
        particles.xi_vel,
    )
end

function _share_marker_stress(τ::NamedTuple)
    return NamedTuple{keys(τ)}(ntuple(i -> _share_cellarray(τ[i]), length(τ)))
end

function _share_cellarray(A)
    buffer = allocate_shared(eltype(A.data), size(A.data))
    node_leader() && copyto!(buffer.data, A.data)
    node_barrier!()
    return typeof(A)(buffer.data, A.dims)
end

function _share_array!(values::Array{T}) where {T}
    buffer = allocate_shared(T, size(values))
    node_leader() && copyto!(buffer.data, values)
    node_barrier!()
    return buffer.data
end

function sync_shared_markers!(markers)
    markers_are_shared(markers) || return false
    node_barrier!()
    return true
end

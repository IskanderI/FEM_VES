# MPI helpers for FEM_VES / JustRelax exchange. Serial runs keep nprocs = 1
# and skip every collective. PETSc already uses MPI.COMM_WORLD.

using MPI

mpi_initialized() = MPI.Initialized()

function ensure_mpi!()
    MPI.Initialized() || MPI.Init()
    return nothing
end

mpi_rank() = MPI.Initialized() ? Int(MPI.Comm_rank(MPI.COMM_WORLD)) : 0
mpi_nprocs() = MPI.Initialized() ? Int(MPI.Comm_size(MPI.COMM_WORLD)) : 1
mpi_root() = mpi_rank() == 0

function mpi_bcast!(values::Vector{Float64}; root::Integer = 0)
    mpi_nprocs() <= 1 && return values
    MPI.Bcast!(values, Int(root), MPI.COMM_WORLD)
    return values
end

function mpi_bcast(value::Float64; root::Integer = 0)
    buf = Float64[value]
    mpi_bcast!(buf; root)
    return buf[1]
end

function mpi_bcast(value::Integer; root::Integer = 0)
    return Int(mpi_bcast(Float64(value); root))
end

"""
    mpi_sum(value)

Sum a scalar across ranks. Serial runs return `value` unchanged.
"""
function mpi_sum(value::Real)
    mpi_nprocs() <= 1 && return Float64(value)
    return MPI.Allreduce(Float64(value), MPI.SUM, MPI.COMM_WORLD)
end

mpi_min(value::Real) = mpi_nprocs() <= 1 ? Float64(value) :
    MPI.Allreduce(Float64(value), MPI.MIN, MPI.COMM_WORLD)
mpi_max(value::Real) = mpi_nprocs() <= 1 ? Float64(value) :
    MPI.Allreduce(Float64(value), MPI.MAX, MPI.COMM_WORLD)

"In-place sum of an array across ranks. Serial runs leave `values` unchanged."
function mpi_sum!(values::AbstractArray{Float64})
    mpi_nprocs() <= 1 && return values
    MPI.Allreduce!(values, MPI.SUM, MPI.COMM_WORLD)
    return values
end

"Rank that owns `cell` in a contiguous split of `n` cells."
function cell_owner(cell::Integer, n::Integer)
    nprocs = mpi_nprocs()
    nprocs <= 1 && return 0
    n = Int(n)
    cell = Int(cell)
    base, extra = divrem(n, nprocs)
    if cell <= extra * (base + 1)
        return div(cell - 1, base + 1)
    end
    return extra + div(cell - extra * (base + 1) - 1, max(base, 1))
end

"Cells owned by this rank. Serial runs own every cell."
function owned_cells(n::Integer)
    n = Int(n)
    nprocs = mpi_nprocs()
    nprocs <= 1 && return 1:n
    rank = mpi_rank()
    base, extra = divrem(n, nprocs)
    nloc = base + (rank < extra)
    start0 = rank * base + min(rank, extra)
    return (start0 + 1):(start0 + nloc)
end

"""
    ghost_cells(model)

Cells that share a node with an owned cell and belong to another rank.
Serial runs have no ghosts. The mesh itself stays replicated until the
distributed-space step.
"""
function ghost_cells(model)
    n = num_cells(model)
    owned = owned_cells(n)
    mpi_nprocs() <= 1 && return Int[]
    owned_set = Set(owned)
    cell_nodes = get_cell_node_ids(get_grid(model))
    node_cells = Dict{Int, Vector{Int}}()
    for cell in 1:n
        for node in cell_nodes[cell]
            push!(get!(Vector{Int}, node_cells, Int(node)), cell)
        end
    end
    ghosts = Int[]
    seen = Set{Int}()
    for cell in owned
        for node in cell_nodes[cell]
            for other in node_cells[Int(node)]
                other in owned_set && continue
                other in seen && continue
                push!(seen, other)
                push!(ghosts, other)
            end
        end
    end
    return sort!(ghosts)
end

"""
    sync_owned_cells!(cells)

Copy each rank's owned cell arrays onto every rank. Serial runs leave `cells`
unchanged. Every cell vector must have the same length.
"""
function sync_owned_cells!(cells::Vector{<:AbstractVector{T}}) where {T}
    nprocs = mpi_nprocs()
    nprocs <= 1 && return cells
    if cells_are_shared(cells)
        node_barrier!()
        return cells
    end
    n = length(cells)
    n == 0 && return cells
    nq = length(cells[1])
    width = _mpi_width(T)
    owned = owned_cells(n)
    local_values = Vector{Float64}(undef, length(owned) * nq * width)
    _pack_cells!(local_values, cells, owned)
    counts = MPI.Allgather(Int32(length(owned)), MPI.COMM_WORLD)
    gathered = MPI.Allgatherv(local_values, Int32.(counts .* (nq * width)), MPI.COMM_WORLD)
    offset = 0
    for rank in 0:(nprocs - 1)
        nloc = Int(counts[rank + 1])
        for k in 1:nloc
            cell = offset + k
            _unpack_cell!(cells[cell], gathered, (offset + k - 1) * nq * width)
        end
        offset += nloc
    end
    return cells
end

_mpi_width(::Type{Float64}) = 1
_mpi_width(::Type{<:SymTensorValue{2}}) = 3
_mpi_width(::Type{<:SymTensorValue{3}}) = 6

function _pack_cells!(buffer, cells, owned)
    i = 1
    for cell in owned
        for value in cells[cell]
            i = _pack_value!(buffer, i, value)
        end
    end
    return buffer
end

function _pack_value!(buffer, i, value::Float64)
    buffer[i] = value
    return i + 1
end

function _pack_value!(buffer, i, value::SymTensorValue{2})
    buffer[i] = value[1, 1]
    buffer[i + 1] = value[1, 2]
    buffer[i + 2] = value[2, 2]
    return i + 3
end

function _pack_value!(buffer, i, value::SymTensorValue{3})
    buffer[i] = value[1, 1]
    buffer[i + 1] = value[1, 2]
    buffer[i + 2] = value[1, 3]
    buffer[i + 3] = value[2, 2]
    buffer[i + 4] = value[2, 3]
    buffer[i + 5] = value[3, 3]
    return i + 6
end

function _unpack_cell!(cell, buffer, start0)
    i = start0 + 1
    for q in eachindex(cell)
        cell[q], i = _unpack_value(cell[q], buffer, i)
    end
    return cell
end

function _unpack_value(::Float64, buffer, i)
    return buffer[i], i + 1
end

function _unpack_value(::SymTensorValue{2}, buffer, i)
    return SymTensorValue(buffer[i], buffer[i + 1], buffer[i + 2]), i + 3
end

function _unpack_value(::SymTensorValue{3}, buffer, i)
    return SymTensorValue(
        buffer[i], buffer[i + 1], buffer[i + 2],
        buffer[i + 3], buffer[i + 4], buffer[i + 5],
    ), i + 6
end

"""
    mpi_gather_vectors(local_values)

Gather equal-length vectors onto every rank, concatenated in rank order.
"""
function mpi_gather_vectors(local_values::Vector{Float64})
    nprocs = mpi_nprocs()
    nprocs <= 1 && return copy(local_values)
    n = length(local_values)
    counts = MPI.Allgather(n, MPI.COMM_WORLD)
    gathered = MPI.Allgatherv(local_values, counts, MPI.COMM_WORLD)
    return gathered
end

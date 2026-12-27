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

# PETSc applies the same block factorization as the Julia solver. The outer
# iteration stays in Julia; PETSc inverts the two SPD blocks. A multigrid
# cycle would replace the velocity-block solve and leave the mass matrix as is.

using MPI
using PETSc
using LinearAlgebra
using SparseArrays

# Read by the first PETSc.initialize. `-log_view` is ignored once PETSc is already up.
const _PETSC_LOG_VIEW = Ref(false)
const _PETSC_LOG_FILE = Ref{Union{Nothing, String}}(nothing)

function _petsc_request_log!(view::Bool, file)
    _PETSC_LOG_VIEW[] = view || _PETSC_LOG_VIEW[]
    file === nothing || (_PETSC_LOG_FILE[] = String(file))
    return nothing
end

function _petsc_lib()
    MPI.Initialized() || MPI.Init()
    lib = PETSc.getlib(; PetscScalar = Float64, PetscInt = Int64)
    if !PETSc.initialized(lib)
        options = _PETSC_LOG_FILE[] === nothing ? String[] : [":$(_PETSC_LOG_FILE[])"]
        PETSc.initialize(lib; log_view = _PETSC_LOG_VIEW[], options)
    end
    return lib
end

"PETSc factorization of one SPD block. `\\` applies it without refactoring."
mutable struct PetscFactor
    petsclib
    ksp
    A
end

function _petsc_factor(matrix::SparseMatrixCSC)
    petsclib = _petsc_lib()
    A = PETSc.MatCreateSeqAIJ(petsclib, MPI.COMM_SELF, matrix)
    # CHOLMOD rejects an AIJ matrix that is not flagged symmetric.
    PETSc.LibPETSc.MatSetOption(petsclib, A, PETSc.LibPETSc.MAT_SYMMETRIC, PETSc.LibPETSc.PETSC_TRUE)
    PETSc.LibPETSc.MatSetOption(petsclib, A, PETSc.LibPETSc.MAT_SPD, PETSc.LibPETSc.PETSC_TRUE)
    ksp = PETSc.KSP(A;
        ksp_type = "preonly",
        pc_type = "cholesky",
        pc_factor_mat_solver_type = "cholmod",
    )
    fact = PetscFactor(petsclib, ksp, A)
    finalizer(_drop_factor!, fact)
    return fact
end

function Base.:\(F::PetscFactor, x::AbstractVector)
    F.ksp === nothing && error("PETSc factorization has already been destroyed")
    y = F.ksp \ collect(Float64, x)
    reason = Int(PETSc.LibPETSc.KSPGetConvergedReason(F.petsclib, F.ksp))
    reason < 0 && error("PETSc block factorization failed (KSP reason $reason)")
    return y
end

function _drop_factor!(F::PetscFactor)
    F.ksp === nothing || PETSc.destroy(F.ksp)
    F.A === nothing || PETSc.destroy(F.A)
    F.ksp = nothing
    F.A = nothing
    return nothing
end

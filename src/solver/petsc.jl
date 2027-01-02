# Gridap integrates owned cells and boundary facets. PETSc sums those entries
# into one Stokes matrix and the viscosity-weighted pressure mass Mp, then a
# Schur KSP solves the saddle. Continuity rows and Mp are scaled by the largest
# viscosity so mantle-scale pivots stay factorable. A nonlinear step uses
# SNESSetPicard on that KSP.

using MPI
using PETSc

# Read by the first PETSc.initialize. `-log_view` is ignored once PETSc is already up.
const _PETSC_LOG_VIEW = Ref(false)
const _PETSC_LOG_FILE = Ref{Union{Nothing, String}}(nothing)
const _ACTIVE_TIMER = Ref{Any}(nothing)
# Plastic Picard stops when the velocity change falls below this value.
# The shear-band coupling tightens it: a 1e-4 stop leaves the localised
# strain unsettled, and the next step then follows the wrong band.
const _PICARD_STOL = Ref(1.0e-4)
const _PICARD_MAXIT = Ref(200)
# Direct factorisation stays the one-node default. `:gamg` is the first
# scalable velocity block, as a stand-in until geometric multigrid.
const _VELOCITY_PC = Ref(:direct)
const _CACHES = IdDict{Any, Any}()
const _STRATEGY = Gridap.FESpaces.DefaultAssemblyStrategy()
const _IN_BLOCK_SETUP = Ref(false)

function _petsc_request_log!(view::Bool, file)
    _PETSC_LOG_VIEW[] = view || _PETSC_LOG_VIEW[]
    file === nothing || (_PETSC_LOG_FILE[] = String(file))
    return nothing
end

function _petsc_lib()
    lib = PETSc.LibPETSc.getlib()
    if !PETSc.isinitialized(lib)
        options = _PETSC_LOG_FILE[] === nothing ? String[] : [":$(_PETSC_LOG_FILE[])"]
        PETSc.initialize(lib; log_view = _PETSC_LOG_VIEW[], options)
    end
    return lib
end

function _timed(f, field::Symbol)
    timer = _ACTIVE_TIMER[]
    timer === nothing && return f()
    result = nothing
    seconds = @elapsed result = f()
    _add_time!(timer, field, seconds)
    return result
end

# --------------------------------------------------------------------------
# COO sinks. Gridap walks element matrices and calls add_entry!.

mutable struct CooMat
    I::Vector{Int64}
    J::Vector{Int64}
    V::Vector{Float64}
    cursor::Int
    filling::Bool
end
CooMat() = CooMat(Int64[], Int64[], Float64[], 0, false)

mutable struct CooVec
    I::Vector{Int64}
    V::Vector{Float64}
    cursor::Int
    filling::Bool
end
CooVec() = CooVec(Int64[], Float64[], 0, false)

function _arm_pattern!(sink::CooMat)
    sink.filling = false
    sink.cursor = 0
    empty!(sink.I)
    empty!(sink.J)
    empty!(sink.V)
    return sink
end

function _arm_pattern!(sink::CooVec)
    sink.filling = false
    sink.cursor = 0
    empty!(sink.I)
    empty!(sink.V)
    return sink
end

function _arm_values!(sink::Union{CooMat, CooVec})
    sink.filling = true
    sink.cursor = 0
    return sink
end

@inline function _push!(sink::CooMat, v, i, j)
    if sink.filling
        sink.cursor += 1
        @inbounds sink.V[sink.cursor] = Float64(v)
    else
        push!(sink.I, Int64(i) - 1)
        push!(sink.J, Int64(j) - 1)
        push!(sink.V, Float64(v))
    end
    return sink
end

@inline function _push!(sink::CooVec, v, i)
    if sink.filling
        sink.cursor += 1
        @inbounds sink.V[sink.cursor] = Float64(v)
    else
        push!(sink.I, Int64(i) - 1)
        push!(sink.V, Float64(v))
    end
    return sink
end

@inline Gridap.Algebra.add_entry!(::typeof(+), sink::CooMat, v::Number, i, j) = _push!(sink, v, i, j)
@inline Gridap.Algebra.add_entry!(::typeof(+), sink::CooMat, ::Nothing, i, j) = _push!(sink, 0.0, i, j)
@inline Gridap.Algebra.add_entry!(::typeof(+), sink::CooVec, v::Number, i) = _push!(sink, v, i)
@inline Gridap.Algebra.add_entry!(::typeof(+), sink::CooVec, ::Nothing, i) = _push!(sink, 0.0, i)

# A rank that owns nothing still passes one dropped entry, so the COO call is never empty.
function _pad!(sink::CooMat)
    if sink.filling
        if sink.cursor + 1 == length(sink.V) && sink.I[end] < 0
            sink.cursor += 1
            sink.V[sink.cursor] = 0.0
        end
        sink.cursor == length(sink.V) || error(
            "Stokes matrix pattern changed ($(sink.cursor) entries, pattern $(length(sink.V)))",
        )
        return sink
    end
    if isempty(sink.I)
        push!(sink.I, Int64(-1))
        push!(sink.J, Int64(-1))
        push!(sink.V, 0.0)
    end
    return sink
end

function _pad!(sink::CooVec)
    if sink.filling
        if sink.cursor + 1 == length(sink.V) && sink.I[end] < 0
            sink.cursor += 1
            sink.V[sink.cursor] = 0.0
        end
        sink.cursor == length(sink.V) || error(
            "Stokes vector pattern changed ($(sink.cursor) entries, pattern $(length(sink.V)))",
        )
        return sink
    end
    if isempty(sink.I)
        push!(sink.I, Int64(-1))
        push!(sink.V, 0.0)
    end
    return sink
end

# --------------------------------------------------------------------------
# Owned cells and facets. The same split is a list of entity ids, not a column.

function _split(n::Integer)
    n = Int(n)
    rank = MPI.Comm_rank(MPI.COMM_WORLD)
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    base, extra = divrem(n, nprocs)
    nloc = base + (rank < extra)
    return rank * base + min(rank, extra), nloc
end

function _owned(n::Integer)
    start0, nloc = _split(n)
    return (start0 + 1):(start0 + nloc)
end

function _field_indices(nu::Integer, np::Integer)
    start0, nloc = _split(nu + np)
    velocity = Int64[]
    pressure = Int64[]
    for i in start0:(start0 + nloc - 1)
        i < nu ? push!(velocity, i) : push!(pressure, i)
    end
    return velocity, pressure
end

_child(ids::Gridap.Arrays.ArrayBlock, i) = ids.array[i]
_child(ids, ::Any) = ids

function _emit_mat!(sink::CooMat, vals::Gridap.Arrays.ArrayBlock{A, 2}, rows, cols) where {A}
    touched = vals.touched
    for j in axes(touched, 2), i in axes(touched, 1)
        touched[i, j] || continue
        _emit_mat!(sink, vals.array[i, j], _child(rows, i), _child(cols, j))
    end
    return sink
end

function _emit_mat!(sink::CooMat, vals::AbstractMatrix, rows, cols)
    Gridap.Algebra.add_entries!(+, sink, vals, rows, cols)
    return sink
end

function _emit_vec!(sink::CooVec, vals::Gridap.Arrays.ArrayBlock{A, 1}, rows) where {A}
    for i in eachindex(vals.touched)
        vals.touched[i] || continue
        _emit_vec!(sink, vals.array[i], _child(rows, i))
    end
    return sink
end

function _emit_vec!(sink::CooVec, vals::AbstractVector, rows)
    Gridap.Algebra.add_entries!(+, sink, vals, rows)
    return sink
end

function _emit_cell!(mat, vec, vals, rows, cols)
    if vals isa Tuple
        _emit_mat!(mat, vals[1], rows, cols)
        vec === nothing || _emit_vec!(vec, vals[2], rows)
    else
        _emit_mat!(mat, vals, rows, cols)
    end
    return nothing
end

function _visit(body, cellvals, cellrows, cellcols)
    n = length(cellvals)
    n == 0 && return nothing
    rows = Gridap.FESpaces.map_cell_rows(_STRATEGY, cellrows)
    vc = array_cache(cellvals)
    rc = array_cache(rows)
    if cellcols === nothing
        for cell in _owned(n)
            body(getindex!(vc, cellvals, cell), getindex!(rc, rows, cell), nothing)
        end
        return nothing
    end
    cols = Gridap.FESpaces.map_cell_cols(_STRATEGY, cellcols)
    cc = array_cache(cols)
    for cell in _owned(n)
        body(getindex!(vc, cellvals, cell), getindex!(rc, rows, cell), getindex!(cc, cols, cell))
    end
    return nothing
end

function _scatter_matvec!(mat, vec, data)
    cells, rows, cols = data
    for domain in eachindex(cells)
        _visit(cells[domain], rows[domain], cols[domain]) do vals, r, c
            _emit_cell!(mat, vec, vals, r, c)
        end
    end
    return nothing
end

function _scatter_mats!(mat, data)
    cells, rows, cols = data
    for domain in eachindex(cells)
        _visit(cells[domain], rows[domain], cols[domain]) do vals, r, c
            _emit_mat!(mat, vals, r, c)
        end
    end
    return nothing
end

function _scatter_vecs!(vec, data)
    cells, rows = data
    for domain in eachindex(cells)
        _visit(cells[domain], rows[domain], nothing) do vals, r, _
            _emit_vec!(vec, vals, r)
        end
    end
    return nothing
end

function _scatter_stokes!(mat, vec, data)
    matvec, matonly, veconly = data
    _scatter_matvec!(mat, vec, matvec)
    _scatter_mats!(mat, matonly)
    _scatter_vecs!(vec, veconly)
    return nothing
end

function _stokes_cells(problem)
    trial, test = problem.trial, problem.test
    u = get_trial_fe_basis(trial)
    v = get_fe_basis(test)
    a, l = stokes_forms(problem)
    return collect_cell_matrix_and_vector(trial, test, a(u, v), l(v), zero(trial))
end

function _mass_cells(problem)
    invη = _inverse_viscosity(problem)
    trial = problem.trial[2]
    test = problem.test[2]
    u = get_trial_fe_basis(trial)
    v = get_fe_basis(test)
    return collect_cell_matrix(trial, test, ∫(invη * u * v) * problem.dΩ)
end

_domain_lengths(data) = ntuple(i -> length(data[1][i]), length(data[1]))

function _pattern_key(problem, stokes, mass)
    matvec, matonly, veconly = stokes
    return (
        objectid(problem.trial),
        problem.neumann_tag,
        problem.dirichlet_tags,
        problem.dirichlet_masks,
        _domain_lengths(matvec),
        _domain_lengths(matonly),
        _domain_lengths(veconly),
        _domain_lengths(mass),
        _VELOCITY_PC[],
    )
end

# --------------------------------------------------------------------------
# Distributed matrix, Schur KSP, and the SNES used when the step is nonlinear.

mutable struct StokesCache
    key::Any
    A::Any
    b::Any
    Mp::Any
    x::Any
    r::Any
    ksp::Any
    snes::Any
    owns_ksp::Bool
    ready::Bool
    numeric::Bool
    armed::Bool
    solver::String
    velocity_idx::Vector{Int64}
    pressure_idx::Vector{Int64}
    cooA::CooMat
    cooB::CooVec
    cooM::CooMat
end

function _direct_solver()
    return MPI.Comm_size(MPI.COMM_WORLD) == 1 ? "cholmod" : "mumps"
end

function _schur_options(solver, rtol)
    gamg = _VELOCITY_PC[] === :gamg
    return (;
        ksp_type = "fgmres",
        ksp_rtol = rtol,
        ksp_max_it = 500,
        pc_type = "fieldsplit",
        pc_fieldsplit_type = "schur",
        pc_fieldsplit_schur_fact_type = "upper",
        fieldsplit_velocity_ksp_type = gamg ? "cg" : "preonly",
        fieldsplit_velocity_pc_type = gamg ? "gamg" : "cholesky",
        fieldsplit_velocity_pc_factor_mat_solver_type = solver,
        fieldsplit_pressure_ksp_type = "preonly",
        fieldsplit_pressure_pc_type = "cholesky",
        fieldsplit_pressure_pc_factor_mat_solver_type = solver,
        # Mp = ∫ q p / η. Mantle viscosities make those pivots small enough
        # that the factorisation needs a lower absolute zero-pivot threshold.
        fieldsplit_velocity_pc_factor_zeropivot = 1.0e-50,
        fieldsplit_pressure_pc_factor_zeropivot = 1.0e-50,
    )
end

function _mark_spd!(A)
    name = PETSc.LibPETSc.MatGetType(_petsc_lib(), A)
    occursin("aij", name) || return A
    PETSc.set_option!(A, PETSc.LibPETSc.MAT_SYMMETRIC, true)
    PETSc.set_option!(A, PETSc.LibPETSc.MAT_SYMMETRY_ETERNAL, true)
    PETSc.set_option!(A, PETSc.LibPETSc.MAT_SPD, true)
    PETSc.set_option!(A, PETSc.LibPETSc.MAT_SPD_ETERNAL, true)
    return A
end

function _index_set(idxs::Vector{Int64})
    lib = _petsc_lib()
    comm = MPI.COMM_WORLD
    isempty(idxs) && return PETSc.LibPETSc.ISCreateStride(lib, comm, 0, 0, 1)
    return PETSc.LibPETSc.ISCreateGeneral(
        lib, comm, length(idxs), idxs, PETSc.LibPETSc.PETSC_COPY_VALUES,
    )
end

function _direct_block!(ksp, solver)
    lib = _petsc_lib()
    A, P = PETSc.LibPETSc.KSPGetOperators(lib, ksp)
    sub = PETSc.pc(ksp)
    # Flag the concrete block before it is factored. The pressure operator is the
    # Schur complement; its preconditioner is Mp, which is factored on the way out.
    _mark_spd!(A)
    A.ptr == P.ptr || _mark_spd!(P)
    PETSc.set_type!(ksp, :preonly)
    PETSc.set_type!(sub, :cholesky)
    PETSc.LibPETSc.PCFactorSetMatSolverType(lib, sub, solver)
    PETSc.LibPETSc.PCFactorSetZeroPivot(lib, sub, 1.0e-50)
    atype = PETSc.LibPETSc.MatGetType(lib, A)
    occursin("aij", atype) && PETSc.LibPETSc.KSPSetUp(lib, ksp)
    return nothing
end

function _gamg_block!(ksp)
    lib = _petsc_lib()
    A, P = PETSc.LibPETSc.KSPGetOperators(lib, ksp)
    sub = PETSc.pc(ksp)
    _mark_spd!(A)
    A.ptr == P.ptr || _mark_spd!(P)
    PETSc.set_type!(ksp, :cg)
    PETSc.set_type!(sub, :gamg)
    atype = PETSc.LibPETSc.MatGetType(lib, A)
    occursin("aij", atype) && PETSc.LibPETSc.KSPSetUp(lib, ksp)
    return nothing
end

function _factor_blocks!(pc, solver)
    _IN_BLOCK_SETUP[] && return nothing
    _IN_BLOCK_SETUP[] = true
    try
        lib = _petsc_lib()
        _, subs = PETSc.LibPETSc.PCFieldSplitGetSubKSP(lib, pc)
        gamg = _VELOCITY_PC[] === :gamg
        for (i, ksp) in enumerate(subs)
            if gamg && i == 1
                _gamg_block!(ksp)
            else
                _direct_block!(ksp, solver)
            end
        end
        opts = PETSc.global_options(lib)
        opts["fieldsplit_velocity_pc_type"] = gamg ? "gamg" : "cholesky"
        opts["fieldsplit_pressure_pc_type"] = "cholesky"
        opts["fieldsplit_velocity_pc_factor_mat_solver_type"] = solver
        opts["fieldsplit_pressure_pc_factor_mat_solver_type"] = solver
    finally
        _IN_BLOCK_SETUP[] = false
    end
    return nothing
end

# Options are applied before this runs. The velocity block does not exist yet, and
# CHOLMOD rejects it until it is flagged, so that block is not factored on the way in.
function _attach!(ksp, cache)
    cache.ready && return nothing
    lib = _petsc_lib()
    opts = PETSc.global_options(lib)
    opts["fieldsplit_velocity_pc_type"] = "none"
    opts["fieldsplit_pressure_pc_type"] = "none"
    p = PETSc.pc(ksp)
    PETSc.type_name(p) === :fieldsplit || PETSc.set_type!(p, :fieldsplit)
    PETSc.LibPETSc.PCFieldSplitSetType(lib, p, PETSc.LibPETSc.PC_COMPOSITE_SCHUR)
    PETSc.LibPETSc.PCFieldSplitSetSchurFactType(
        lib, p, PETSc.LibPETSc.PC_FIELDSPLIT_SCHUR_FACT_UPPER,
    )
    is_u = _index_set(cache.velocity_idx)
    is_p = _index_set(cache.pressure_idx)
    try
        PETSc.set_fieldsplit_is!(p, "velocity", is_u)
        PETSc.set_fieldsplit_is!(p, "pressure", is_p)
        PETSc.LibPETSc.PCFieldSplitSetSchurPre(
            lib, p, PETSc.LibPETSc.PC_FIELDSPLIT_SCHUR_PRE_USER, cache.Mp,
        )
        solver = cache.solver
        PETSc.set_post_setup!(p) do pc
            _factor_blocks!(pc, solver)
        end
    finally
        PETSc.destroy!(is_u)
        PETSc.destroy!(is_p)
    end
    cache.ready = true
    return nothing
end

function _arm!(ksp, cache)
    cache.armed && return ksp
    PETSc.set_pre_solve!(ksp) do ksp, _, _
        _attach!(ksp, cache)
    end
    cache.armed = true
    return ksp
end

function _aij(lib, comm, local_rows, global_rows)
    null = Ptr{Int64}(C_NULL)
    m = Int64(local_rows)
    n = Int64(global_rows)
    return PETSc.LibPETSc.MatCreateAIJ(lib, comm, m, m, n, n, Int64(0), null, Int64(0), null)
end

function _vec(lib, comm, n, nloc)
    return PETSc.PetscVec(lib, comm, Int(n); local_size = Int(nloc))
end

# Max-norm change of the velocity, the same test the hand-written Picard loop used.
# The full-vector 2-norm mixes pressure into the step, so Newton keeps iterating
# after the velocity has already settled.
function _velocity_change(current, previous)
    previous === nothing && return Inf
    scale = max(maximum(abs, current), eps())
    return maximum(abs, current .- previous) / scale
end

function _wire_snes!(cache, problem)
    nu = num_free_dofs(problem.trial[1])
    previous = Ref{Union{Nothing, Vector{Float64}}}(nothing)
    fnorm0 = Ref(0.0)
    PETSc.set_convergence_test!(cache.snes) do snes, it, _, _, fnorm
        lib = PETSc.LibPETSc
        if it == 0
            previous[] = nothing
            fnorm0[] = fnorm
            return lib.SNES_CONVERGED_ITERATING
        end
        isfinite(fnorm) || return lib.SNES_DIVERGED_FUNCTION_NANORINF
        if fnorm <= 1.0e-50 || fnorm <= 1.0e-8 * fnorm0[]
            return lib.SNES_CONVERGED_FNORM_RELATIVE
        end
        solution = solution_buffer!(problem, nu + num_free_dofs(problem.trial[2]))
        gather_petsc_vec!(solution, cache.x)
        velocity = collect(solution[1:nu])
        change = _velocity_change(velocity, previous[])
        previous[] = velocity
        change < _PICARD_STOL[] && return lib.SNES_CONVERGED_SNORM_RELATIVE
        # Free-slip plasticity localises more than no-slip and needs more
        # lagged-viscosity iterations once the band yields. The velocity-change
        # test still stops as soon as the step has settled.
        it >= _PICARD_MAXIT[] && return lib.SNES_DIVERGED_MAX_IT
        return lib.SNES_CONVERGED_ITERATING
    end
    # PETSc 3.25 has no SNES type named picard. SNESSetPicard is the Picard
    # iteration: the right-hand side writes b(x), then PETSc forms A(x) x - b(x).
    # The operator is filled here, before that product, so the Jacobian callback is empty.
    PETSc.set_type!(cache.snes, :newtonls)
    cache.snes.f! = function (f, _, x)
        _refresh_operator!(problem, cache, x)
        PETSc.LibPETSc.VecCopy(_petsc_lib(), cache.b, f)
        return nothing
    end
    cache.snes.updateJ! = (_, _, _) -> nothing
    lib = _petsc_lib()
    PETSc.LibPETSc.SNESSetPicard(
        lib, cache.snes, cache.r,
        _picard_rhs_ptr(), cache.A, cache.A, _picard_operator_ptr(),
        PETSc.state_pointer(cache.snes),
    )
    return cache
end

function _picard_rhs(snes_ptr::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, f_ptr::Ptr{Cvoid}, ctx::Ptr{Cvoid})
    return PETSc.run_callback("Picard right-hand side") do
        _picard_call(snes_ptr, x_ptr, f_ptr, C_NULL, ctx, true)
        return nothing
    end
end

function _picard_operator(snes_ptr::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, A_ptr::Ptr{Cvoid}, _P::Ptr{Cvoid}, ctx::Ptr{Cvoid})
    return PETSc.run_callback("Picard operator") do
        _picard_call(snes_ptr, x_ptr, C_NULL, A_ptr, ctx, false)
        return nothing
    end
end

function _picard_call(snes_ptr, x_ptr, out_ptr, A_ptr, ctx, rhs::Bool)
    state = unsafe_pointer_to_objref(ctx)::PETSc.SNESState
    lib = _petsc_lib()
    PetscLib = typeof(lib)
    x = PETSc.PetscVec{PetscLib}(x_ptr, lib.age; own = false)
    snes = PETSc.SNES{PetscLib}(snes_ptr, lib.age; own = false)
    if rhs
        f = PETSc.PetscVec{PetscLib}(out_ptr, lib.age; own = false)
        state.f!(f, snes, x)
    else
        A = PETSc.PetscMat{PetscLib}(A_ptr, lib.age; own = false)
        state.updateJ!(A, snes, x)
    end
    return nothing
end

_picard_rhs_ptr() = @cfunction(
    _picard_rhs, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
)
_picard_operator_ptr() = @cfunction(
    _picard_operator, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
)

function _build_cache(problem, key, rtol)
    lib = _petsc_lib()
    comm = MPI.COMM_WORLD
    nu = num_free_dofs(problem.trial[1])
    np = num_free_dofs(problem.trial[2])
    N = nu + np
    _, nloc = _split(N)
    velocity_idx, pressure_idx = _field_indices(nu, np)
    solver = _direct_solver()
    A = _aij(lib, comm, nloc, N)
    Mp = _aij(lib, comm, length(pressure_idx), np)
    b = _vec(lib, comm, N, nloc)
    x = _vec(lib, comm, N, nloc)
    nonlinear = problem.plastic || problem.rsf || problem.creep
    snes = r = nothing
    if nonlinear
        snes = PETSc.SNES(lib, comm;
            options_at = :first_solve,
            _schur_options(solver, rtol)...,
            snes_linesearch_type = "basic",
            snes_max_it = 200,
            snes_rtol = 1.0e-8,
            snes_stol = 1.0e-4,
            snes_atol = 1.0e-50,
        )
        r = _vec(lib, comm, N, nloc)
        ksp = PETSc.ksp(snes)
        owns_ksp = false
    else
        ksp = PETSc.KSP(A; options_at = :first_solve, _schur_options(solver, rtol)...)
        owns_ksp = true
    end
    cache = StokesCache(
        key, A, b, Mp, x, r, ksp, snes, owns_ksp,
        false, false, false, solver,
        velocity_idx, pressure_idx, CooMat(), CooVec(), CooMat(),
    )
    nonlinear && _wire_snes!(cache, problem)
    _arm!(ksp, cache)
    return cache
end

function _destroy_cache!(cache)
    cache.snes === nothing || PETSc.destroy!(cache.snes)
    cache.owns_ksp && cache.ksp !== nothing && PETSc.destroy!(cache.ksp)
    for field in (:A, :b, :Mp, :x, :r)
        obj = getfield(cache, field)
        obj === nothing || PETSc.destroy!(obj)
        setfield!(cache, field, nothing)
    end
    cache.ksp = nothing
    cache.snes = nothing
    return nothing
end

function drop_stokes_cache!(problem)
    cache = pop!(_CACHES, problem, nothing)
    cache === nothing || _destroy_cache!(cache)
    return nothing
end

function _cache!(problem, stokes, mass, rtol)
    key = _pattern_key(problem, stokes, mass)
    cached = get(_CACHES, problem, nothing)
    if cached !== nothing && cached.key == key
        return cached
    end
    drop_stokes_cache!(problem)
    cache = _build_cache(problem, key, rtol)
    _CACHES[problem] = cache
    return cache
end

function _preallocate!(cache)
    lib = _petsc_lib()
    PETSc.set_preallocation_coo!(cache.A, cache.cooA.I, cache.cooA.J)
    PETSc.set_preallocation_coo!(cache.Mp, cache.cooM.I, cache.cooM.J)
    PETSc.LibPETSc.VecSetPreallocationCOO(
        lib, cache.b, PETSc.LibPETSc.PetscCount(length(cache.cooB.I)), copy(cache.cooB.I),
    )
    return nothing
end

function _commit!(cache, refill::Bool)
    lib = _petsc_lib()
    if refill
        PETSc.LibPETSc.MatZeroEntries(lib, cache.A)
        PETSc.LibPETSc.MatZeroEntries(lib, cache.Mp)
        PETSc.LibPETSc.VecZeroEntries(lib, cache.b)
    end
    mode = PETSc.LibPETSc.ADD_VALUES
    PETSc.set_values_coo!(cache.A, cache.cooA.V; mode)
    PETSc.set_values_coo!(cache.Mp, cache.cooM.V; mode)
    PETSc.LibPETSc.VecSetValuesCOO(lib, cache.b, cache.cooB.V, mode)
    _mark_spd!(cache.Mp)
    return cache
end

"Round a node so the same cut point is recognised on both sides of a split."
function _nodal_key(point)
    return ntuple(d -> round(Float64(point[d]), digits = 10), length(point))
end

"""
Add stored interface reactions to the assembled Stokes right-hand side.

The force is keyed by node and velocity component. Free-slip walls can leave
only one free component at a wall node, so the component is the occurrence
count of that node in the free velocity dofs, not the parity of the dof index.
"""
function _add_nodal_force!(problem, cache)
    force = problem.nodal_force
    force === nothing && return nothing
    nu = num_free_dofs(problem.trial[1])
    np = num_free_dofs(problem.trial[2])
    coords = Gridap.FESpaces.get_free_dof_coordinates(problem.trial[1])
    owned = _owned(nu + np)
    seen = Dict()
    lib = _petsc_lib()
    PetscInt = lib.PetscInt
    PetscScalar = lib.PetscScalar
    indices = PetscInt[]
    values = PetscScalar[]
    for i in 1:nu
        node = _nodal_key(coords[i])
        component = get(seen, node, 0) + 1
        seen[node] = component
        i in owned || continue
        key = (node, component)
        haskey(force, key) || continue
        push!(indices, PetscInt(i - 1))
        push!(values, PetscScalar(force[key]))
    end
    isempty(indices) && return nothing
    PETSc.LibPETSc.VecSetValues(
        lib, cache.b, PetscInt(length(indices)), indices, values, PETSc.LibPETSc.ADD_VALUES,
    )
    PETSc.assemble!(cache.b)
    return nothing
end

function _numeric!(cache, problem, stokes, mass)
    refill = cache.numeric
    if refill
        _arm_values!(cache.cooA)
        _arm_values!(cache.cooB)
        _arm_values!(cache.cooM)
    else
        _arm_pattern!(cache.cooA)
        _arm_pattern!(cache.cooB)
        _arm_pattern!(cache.cooM)
    end
    _scatter_stokes!(cache.cooA, cache.cooB, stokes)
    _scatter_mats!(cache.cooM, mass)
    _pad!(cache.cooA)
    _pad!(cache.cooB)
    _pad!(cache.cooM)
    refill || _preallocate!(cache)
    cache.numeric = true
    η_ref = _stokes_viscosity_scale(problem)
    _scale_stokes_coo!(cache, problem, η_ref)
    _commit!(cache, refill)
    _add_nodal_force!(problem, cache)
    return cache
end

"Largest effective viscosity, used to keep mantle-scale Stokes pivots near one."
function _stokes_viscosity_scale(problem)
    η_max = 0.0
    dt = problem.dt
    if problem.η_q !== nothing
        for cell in problem.η_q, η in cell
            η_max = max(η_max, Float64(η))
        end
    else
        for phase in problem.phases
            η_max = max(η_max, effective_viscosity(phase.η, phase.G, dt))
        end
    end
    return max(mpi_max(η_max), 1.0)
end

function _scale_stokes_coo!(cache, problem, η_ref)
    η_ref == 1 && return nothing
    nu = num_free_dofs(problem.trial[1])
    # Scale continuity rows by η_ref. The Schur complement and Mp then both
    # sit near the mesh volume, while velocity and pressure stay physical.
    for k in eachindex(cache.cooA.I)
        row = cache.cooA.I[k]
        row >= nu && (cache.cooA.V[k] *= η_ref)
    end
    for k in eachindex(cache.cooB.I)
        row = cache.cooB.I[k]
        row >= nu && (cache.cooB.V[k] *= η_ref)
    end
    cache.cooM.V .*= η_ref
    return nothing
end

function _prepare!(problem, rtol)
    stokes = _stokes_cells(problem)
    mass = _mass_cells(problem)
    cache = _cache!(problem, stokes, mass, float(rtol))
    _numeric!(cache, problem, stokes, mass)
    return cache
end

function _guess!(x, problem)
    nu = num_free_dofs(problem.trial[1])
    np = num_free_dofs(problem.trial[2])
    free = zeros(nu + np)
    if problem.uh !== nothing && problem.ph !== nothing
        u = get_free_dof_values(problem.uh)
        p = get_free_dof_values(problem.ph)
        copyto!(view(free, 1:length(u)), u)
        copyto!(view(free, nu + 1:nu + length(p)), p)
    end
    copyto!(x, free)
    return x
end

function _bind!(problem, x)
    n = num_free_dofs(problem.trial[1]) + num_free_dofs(problem.trial[2])
    buffer = solution_buffer!(problem, n)
    gather_petsc_vec!(buffer, x)
    uh, ph = FEFunction(problem.trial, buffer)
    problem.uh = uh
    problem.ph = ph
    return problem
end

function _refresh_operator!(problem, cache, x)
    _timed(:refresh) do
        _bind!(problem, x)
        if problem.rsf
            refresh_rate_state!(problem)
        elseif problem.plastic
            refresh_plastic!(problem)
        elseif problem.creep
            refresh_creep!(problem)
        end
    end
    _timed(:assembly) do
        _numeric!(cache, problem, _stokes_cells(problem), _mass_cells(problem))
    end
    return nothing
end

function _solve_linear!(problem; rtol)
    cache = _timed(:assembly) do
        _prepare!(problem, rtol)
    end
    _guess!(cache.x, problem)
    PETSc.set_tolerances!(cache.ksp; rtol = float(rtol))
    _timed(:linear_solve) do
        PETSc.solve!(cache.x, cache.ksp, cache.b)
    end
    _bind!(problem, cache.x)
    return problem.uh, problem.ph
end

function _solve_nonlinear!(problem; rtol)
    cache = _timed(:assembly) do
        _prepare!(problem, rtol)
    end
    PETSc.set_tolerances!(cache.ksp; rtol = float(rtol))
    PETSc.set_tolerances!(
        cache.snes; rtol = 1.0e-8, stol = _PICARD_STOL[], atol = 1.0e-50, max_it = _PICARD_MAXIT[],
    )
    _guess!(cache.x, problem)
    _timed(:linear_solve) do
        PETSc.solve!(cache.x, cache.snes)
    end
    _bind!(problem, cache.x)
    return Int(PETSc.iteration_number(cache.snes))
end

"Accumulated seconds inside `solve_stokes!`. Absent timers leave the solve unchanged."
mutable struct StokesTimer
    assembly::Float64
    linear_solve::Float64
    refresh::Float64
    stress::Float64
    gc::Float64
    picard::Int
    linear_solves::Int
end

StokesTimer() = StokesTimer(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)

function _add_time!(timer::StokesTimer, field::Symbol, seconds::Real)
    setproperty!(timer, field, getproperty(timer, field) + seconds)
    return nothing
end
_add_time!(::Nothing, ::Symbol, ::Real) = nothing
_add_time!(::Any, ::Symbol, ::Real) = nothing

"""
    solve_stokes!(problem; rtol = 1e-12, timer = nothing)

Assemble the Maxwell–Stokes step from the current quadrature stress and solve
the saddle with one PETSc `KSP`. Its preconditioner is a Schur fieldsplit. The
pressure block of that preconditioner is the viscosity-weighted mass matrix
`∫ p q / η dΩ`. The velocity block is factored directly by default.
`velocity_pc = :gamg` replaces that factorisation with CG and GAMG.
Inertia stays in the velocity block. Plasticity, rate-and-state, and live
creep use PETSc's Picard iteration (`SNESSetPicard`) around the same `KSP`.
The viscosity is lagged, not differentiated.

The velocity and pressure are stored on `problem`. With `commit = true` the
quadrature stress is advanced by one Maxwell step. `commit = false` leaves that
history unchanged, so a coupling iteration can resolve the same step. Pass a
`StokesTimer` to accumulate assembly and solve times. `petsc_log_view` turns on
PETSc `-log_view` at the first PETSc initialization. `rtol` is the relative
residual of the linear solve. `picard_stol` is the relative velocity change
that stops a plastic, rate-and-state, or creep iteration, and `picard_maxit`
is its iteration cap. `velocity_pc` is `:direct` or `:gamg`.
"""
function solve_stokes!(
        problem::StokesProblem;
        timer::Union{Nothing, StokesTimer} = nothing,
        petsc_log_view::Bool = false,
        petsc_log_file = nothing,
        rtol::Real = 1.0e-12,
        commit::Bool = true,
        picard_stol::Real = 1.0e-4,
        picard_maxit::Integer = 200,
        velocity_pc::Symbol = :direct,
    )
    velocity_pc in (:direct, :gamg) ||
        throw(ArgumentError("velocity_pc must be :direct or :gamg"))
    previous_pc = _VELOCITY_PC[]
    _VELOCITY_PC[] = velocity_pc
    (petsc_log_view || petsc_log_file !== nothing) && _petsc_request_log!(petsc_log_view, petsc_log_file)
    _ACTIVE_TIMER[] = timer
    previous_stol = _PICARD_STOL[]
    previous_maxit = _PICARD_MAXIT[]
    _PICARD_STOL[] = float(picard_stol)
    _PICARD_MAXIT[] = Int(picard_maxit)
    try
        problem.markers !== nothing && refresh_marker_quadrature!(problem)
        problem.thermal !== nothing && refresh_density!(problem)
        if problem.rsf
            _nonlinear!(problem, rtol, commit ? (_ -> _store_rate_state!(problem, problem.uh)) : nothing)
        elseif problem.plastic
            _nonlinear!(problem, rtol, commit ? (_ -> _commit_step!(problem)) : nothing)
        elseif problem.creep
            _nonlinear!(problem, rtol, commit ? (_ -> _commit_step!(problem)) : nothing)
        else
            _add_time!(timer, :refresh, @elapsed refresh_history!(problem))
            _solve_linear!(problem; rtol)
            timer isa StokesTimer && (timer.linear_solves += 1)
            commit && _add_time!(timer, :stress, @elapsed _commit_step!(problem))
        end
        commit && problem.thermal !== nothing && solve_temperature!(problem)
    finally
        _ACTIVE_TIMER[] = nothing
        _PICARD_STOL[] = previous_stol
        _PICARD_MAXIT[] = previous_maxit
        _VELOCITY_PC[] = previous_pc
    end
    problem.inertia && (problem.u_previous = problem.uh)
    return problem.uh, problem.ph
end

function _commit_step!(problem::StokesProblem)
    if problem.markers !== nothing && problem.markers.history
        commit_markers!(problem)
        problem.ale && move_ale!(problem)
        return nothing
    end
    update_stress!(problem, problem.uh)
    problem.markers !== nothing && commit_markers!(problem)
    problem.ale && move_ale!(problem)
    return nothing
end

function _nonlinear!(problem, rtol, after!)
    iterations = _solve_nonlinear!(problem; rtol)
    timer = _ACTIVE_TIMER[]
    if timer isa StokesTimer
        timer.picard += iterations
        timer.linear_solves += max(iterations, 1)
    end
    after! === nothing && return nothing
    _add_time!(timer, :stress, @elapsed after!(nothing))
    return nothing
end

# η in the mass matrix is the same effective viscosity that multiplies ε(u):ε(v).
# Inertia stays in K and is inverted exactly; it does not belong in this weight.
const _η_floor = 1.0e-30

function _inverse_viscosity(problem)
    if problem.plastic || problem.rsf || problem.creep || problem.markers !== nothing
        cells = [inv.(max.(ηc, _η_floor)) for ηc in problem.η_q]
        return CellField(map(QPointField, cells), problem.Ω, PhysicalDomain())
    end
    dt = problem.dt
    return CellField(problem.Ω) do x
        phase = _phase(problem, x)
        return inv(max(effective_viscosity(phase.η, phase.G, dt), _η_floor))
    end
end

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
`∫ p q / η dΩ`. The velocity block and that mass matrix are factored directly.
Inertia stays in the velocity block. Plasticity and rate-and-state use
PETSc's Picard iteration (`SNESSetPicard`) around the same `KSP`. The
viscosity is lagged, not differentiated.

The velocity and pressure are stored on `problem`, and the quadrature stress
is advanced by one Maxwell step. Pass a `StokesTimer` to accumulate assembly
and solve times. `petsc_log_view` turns on PETSc `-log_view` at the first
PETSc initialization. `rtol` is the relative residual of the linear solve.
"""
function solve_stokes!(
        problem::StokesProblem;
        timer::Union{Nothing, StokesTimer} = nothing,
        petsc_log_view::Bool = false,
        petsc_log_file = nothing,
        rtol::Real = 1.0e-12,
    )
    (petsc_log_view || petsc_log_file !== nothing) && _petsc_request_log!(petsc_log_view, petsc_log_file)
    _ACTIVE_TIMER[] = timer
    try
        if problem.rsf
            _nonlinear!(problem, rtol) do
                _store_rate_state!(problem, problem.uh)
            end
        elseif problem.plastic
            _nonlinear!(problem, rtol) do
                update_stress!(problem, problem.uh)
            end
        else
            _add_time!(timer, :refresh, @elapsed refresh_history!(problem))
            _solve_linear!(problem; rtol)
            timer isa StokesTimer && (timer.linear_solves += 1)
            _add_time!(timer, :stress, @elapsed update_stress!(problem, problem.uh))
        end
    finally
        _ACTIVE_TIMER[] = nothing
    end
    problem.inertia && (problem.u_previous = problem.uh)
    return problem.uh, problem.ph
end

function _nonlinear!(after!, problem, rtol)
    iterations = _solve_nonlinear!(problem; rtol)
    timer = _ACTIVE_TIMER[]
    if timer isa StokesTimer
        timer.picard += iterations
        timer.linear_solves += max(iterations, 1)
    end
    _add_time!(timer, :stress, @elapsed after!())
    return nothing
end

# η in the mass matrix is the same effective viscosity that multiplies ε(u):ε(v).
# Inertia stays in K and is inverted exactly; it does not belong in this weight.
const _η_floor = 1.0e-30

function _inverse_viscosity(problem)
    if problem.plastic || problem.rsf
        cells = [inv.(max.(ηc, _η_floor)) for ηc in problem.η_q]
        return CellField(map(QPointField, cells), problem.Ω, PhysicalDomain())
    end
    dt = problem.dt
    return CellField(problem.Ω) do x
        phase = _phase(problem, x)
        return inv(max(effective_viscosity(phase.η, phase.G, dt), _η_floor))
    end
end

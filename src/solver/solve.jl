"""
    solve_stokes!(problem; backend = :julia)

Assemble the Maxwell–Stokes step from the current quadrature stress and solve
it. `:julia` is a sparse LU. `:petsc` is reserved for handing the same matrix
to PETSc and currently reports that the backend is not built.

The velocity and pressure are stored on `problem`, and the quadrature stress
is advanced by one Maxwell step. A plastic phase repeats that linear solve
until the return-mapped viscosity is consistent with the new strain rate.
"""
function solve_stokes!(problem::StokesProblem; backend::Symbol = :julia)
    backend === :julia || backend === :petsc || throw(
        ArgumentError("unknown Stokes backend :$backend; use :julia or :petsc"),
    )
    if problem.plastic
        _solve_plastic!(problem, backend)
    else
        refresh_history!(problem)
        _commit_solve!(problem, backend)
        update_stress!(problem, problem.uh)
    end
    # The next inertial step reads this velocity as v_old.
    problem.inertia && (problem.u_previous = problem.uh)
    return problem.uh, problem.ph
end

function _commit_solve!(problem, backend)
    if backend === :petsc
        throw(
            ArgumentError(
                "backend = :petsc is the same assembled operator as :julia and is not built yet",
            )
        )
    end
    operator = AffineFEOperator(stokes_forms(problem)..., problem.trial, problem.test)
    uh, ph = solve(operator)
    problem.uh = uh
    problem.ph = ph
    return uh, ph
end

# The return map depends on the unknown strain rate and pressure, so the
# plastic step repeats the linear Stokes solve until the velocity settles.
function _solve_plastic!(problem, backend; tolerance = 1.0e-4, maxiter::Integer = 40)
    previous = nothing
    change = Inf
    for _ in 1:maxiter
        refresh_plastic!(problem)
        uh, _ = _commit_solve!(problem, backend)
        values = get_free_dof_values(uh)
        change = _velocity_change(values, previous)
        if change < tolerance
            update_stress!(problem, problem.uh)
            return problem.uh
        end
        previous = copy(values)
    end
    @warn "plastic Picard did not reach the velocity tolerance" change tolerance maxiter
    update_stress!(problem, problem.uh)
    return problem.uh
end

function _velocity_change(current, previous)
    previous === nothing && return Inf
    scale = max(maximum(abs, current), eps())
    return maximum(abs, current .- previous) / scale
end

"""
    solve_stokes!(problem; backend = :julia)

Assemble the Maxwell–Stokes step from the current quadrature stress and solve
it. `:julia` is a sparse LU. `:petsc` is reserved for handing the same matrix
to PETSc and currently reports that the backend is not built.

The velocity and pressure are stored on `problem`, and the quadrature stress
is advanced by one Maxwell step.
"""
function solve_stokes!(problem::StokesProblem; backend::Symbol = :julia)
    backend === :julia || backend === :petsc || throw(
        ArgumentError("unknown Stokes backend :$backend; use :julia or :petsc"),
    )
    refresh_history!(problem)
    operator = AffineFEOperator(stokes_forms(problem)..., problem.trial, problem.test)
    if backend === :petsc
        throw(
            ArgumentError(
                "backend = :petsc is the same assembled operator as :julia and is not built yet",
            )
        )
    end
    uh, ph = solve(operator)
    problem.uh = uh
    problem.ph = ph
    update_stress!(problem, uh)
    # The next inertial step reads this velocity as v_old.
    problem.inertia && (problem.u_previous = uh)
    return uh, ph
end

using LinearAlgebra
using SparseArrays

"""
    solve_stokes!(problem; backend = :julia)

Assemble the Maxwell–Stokes step from the current quadrature stress and solve
it. `:julia` is a sparse LU. `:schur` factors the symmetric velocity block and
iterates on the pressure; that is the practical solver for a 500×500 Taylor–Hood
system. `:petsc` is reserved for handing the same matrix to PETSc and currently
reports that the backend is not built.

The velocity and pressure are stored on `problem`, and the quadrature stress
is advanced by one Maxwell step. A plastic phase repeats that linear solve
until the return-mapped viscosity is consistent with the new strain rate.
"""
function solve_stokes!(problem::StokesProblem; backend::Symbol = :julia)
    backend === :julia || backend === :petsc || backend === :schur || throw(
        ArgumentError("unknown Stokes backend :$backend; use :julia, :schur or :petsc"),
    )
    if problem.rsf
        _solve_rate_state!(problem, backend)
    elseif problem.plastic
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
    uh, ph = backend === :schur ? _solve_schur(operator) : solve(operator)
    problem.uh = uh
    problem.ph = ph
    return uh, ph
end

# The assembled system is [K G; -G' 0], with K the SPD viscous block. A sparse
# LU of the whole saddle point fills far beyond the velocity factor.
function _solve_schur(operator; rtol = 1.0e-8, maxiter::Integer = 300)
    trial = get_trial(operator)
    A = get_matrix(operator)
    b = get_vector(operator)
    nu = num_free_dofs(trial[1])
    nu + num_free_dofs(trial[2]) == size(A, 1) || error(
        "Schur solver expected velocity dofs followed by pressure dofs",
    )
    K = Symmetric(A[1:nu, 1:nu], :L)
    G = A[1:nu, nu + 1:end]
    f = Vector(b[1:nu])
    g = Vector(b[nu + 1:end])
    scale = _schur_jacobi(K, G)
    A = nothing
    b = nothing
    factors = cholesky(K)
    rhs = g .+ transpose(G) * (factors \ f)
    pressure = zeros(length(rhs))
    residual = _cg_schur!(pressure, factors, G, rhs, scale; rtol, maxiter)
    residual <= rtol || @warn "Schur pressure iteration did not reach the tolerance" residual rtol maxiter
    velocity = factors \ (f .- G * pressure)
    return FEFunction(trial, vcat(velocity, pressure))
end

"Diagonal of G' diag(K)^{-1} G, inverted. One sparse pass, no extra factorization."
function _schur_jacobi(K, G)
    invdiag = inv.(diag(K))
    scale = zeros(size(G, 2))
    rows, cols, vals = findnz(G)
    for k in eachindex(vals)
        scale[cols[k]] += vals[k]^2 * invdiag[rows[k]]
    end
    for i in eachindex(scale)
        scale[i] = scale[i] > 0 ? inv(scale[i]) : 0.0
    end
    return scale
end

function _cg_schur!(pressure, factors, G, rhs, scale; rtol, maxiter)
    residual = copy(rhs)
    direction = scale .* residual
    product = similar(rhs)
    denominator = max(norm(rhs), eps())
    ρ = dot(residual, direction)
    for _ in 1:maxiter
        norm(residual) <= rtol * denominator && return norm(residual) / denominator
        curvature = dot(direction, _schur_mul!(product, factors, G, direction))
        curvature > 0 || break
        α = ρ / curvature
        pressure .+= α .* direction
        residual .-= α .* product
        ρnew = dot(residual, scale .* residual)
        direction .= scale .* residual .+ (ρnew / ρ) .* direction
        ρ = ρnew
    end
    return norm(residual) / denominator
end

function _schur_mul!(product, factors, G, pressure)
    product .= transpose(G) * (factors \ (G * pressure))
    return product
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

# Ω is frozen inside the iteration. The aging law runs once the velocity has settled.
# The sparse factorization is collected before the next one is built: two live
# factors of a 500×500 Taylor–Hood system do not fit in 32 GB.
function _solve_rate_state!(problem, backend; tolerance = 1.0e-4, maxiter::Integer = 40)
    previous = nothing
    change = Inf
    for _ in 1:maxiter
        GC.gc()
        refresh_rate_state!(problem)
        uh, _ = _commit_solve!(problem, backend)
        values = get_free_dof_values(uh)
        change = _velocity_change(values, previous)
        if change < tolerance
            _store_rate_state!(problem, problem.uh)
            return problem.uh
        end
        previous = copy(values)
    end
    @warn "rate-and-state Picard did not reach the velocity tolerance" change tolerance maxiter
    _store_rate_state!(problem, problem.uh)
    return problem.uh
end

function _velocity_change(current, previous)
    previous === nothing && return Inf
    scale = max(maximum(abs, current), eps())
    return maximum(abs, current .- previous) / scale
end

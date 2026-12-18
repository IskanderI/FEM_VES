using LinearAlgebra
using SparseArrays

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

"""
    solve_stokes!(problem; backend = :julia)

Assemble the Maxwell–Stokes step from the current quadrature stress and solve
the saddle point system. The velocity block is inverted exactly and the
pressure iteration is preconditioned by the viscosity-weighted mass matrix
`∫ p q / η dΩ`, the Schur approximation used by pTatin and LaMEM. The mass
matrix carries the viscosity contrast, so the iteration never forms the
monolithic saddle. `:petsc` inverts the same two blocks with PETSc. Replacing
the velocity-block solve with a multigrid cycle leaves this preconditioner
unchanged.

The velocity and pressure are stored on `problem`, and the quadrature stress
is advanced by one Maxwell step. A plastic phase repeats that linear solve
until the return-mapped viscosity is consistent with the new strain rate.
Pass a `StokesTimer` to accumulate assembly, factorization, and update times.
`petsc_log_view` turns on PETSc `-log_view` at the first PETSc initialization.
`rtol` is the relative residual of the pressure iteration.
"""
function solve_stokes!(
        problem::StokesProblem;
        backend::Symbol = :julia,
        timer::Union{Nothing, StokesTimer} = nothing,
        petsc_log_view::Bool = false,
        petsc_log_file = nothing,
        rtol::Real = 1.0e-12,
    )
    backend === :julia || backend === :petsc || throw(
        ArgumentError("unknown Stokes backend :$backend; use :julia or :petsc"),
    )
    (petsc_log_view || petsc_log_file !== nothing) && _petsc_request_log!(petsc_log_view, petsc_log_file)
    if problem.rsf
        _solve_rate_state!(problem, backend, timer; rtol = rtol)
    elseif problem.plastic
        _solve_plastic!(problem, backend, timer; rtol = rtol)
    else
        _add_time!(timer, :refresh, @elapsed refresh_history!(problem))
        _commit_solve!(problem, backend, timer; rtol = rtol)
        _add_time!(timer, :stress, @elapsed update_stress!(problem, problem.uh))
    end
    # The next inertial step reads this velocity as v_old.
    problem.inertia && (problem.u_previous = problem.uh)
    return problem.uh, problem.ph
end

function _commit_solve!(problem, backend, timer = nothing; rtol = 1.0e-8)
    operator = mass = nothing
    _add_time!(timer, :assembly, @elapsed begin
        operator = AffineFEOperator(stokes_forms(problem)..., problem.trial, problem.test)
        mass = viscosity_pressure_mass(problem)
    end)
    uh = ph = nothing
    _add_time!(timer, :linear_solve, @elapsed begin
        uh, ph = _solve_block(operator, mass; backend = backend, rtol = rtol)
    end)
    timer isa StokesTimer && (timer.linear_solves += 1)
    problem.uh = uh
    problem.ph = ph
    return uh, ph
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

"Pressure mass matrix weighted by the current effective viscosity, `∫ p q / η dΩ`."
function viscosity_pressure_mass(problem)
    invη = _inverse_viscosity(problem)
    mass(p, q) = ∫(invη * p * q) * problem.dΩ
    return assemble_matrix(mass, problem.trial[2], problem.test[2])
end

# Direct factorization of an SPD block. The velocity apply is the piece a
# multigrid cycle would replace; the pressure mass matrix stays a direct solve.
function _factorize_spd(matrix, backend::Symbol)
    backend === :petsc && return _petsc_factor(matrix)
    return cholesky(Symmetric(matrix, :L))
end

_drop_factor!(_) = nothing

function _solve_block(operator, mass; backend::Symbol = :julia, rtol = 1.0e-8, maxiter::Integer = 300)
    trial = get_trial(operator)
    A = get_matrix(operator)
    b = get_vector(operator)
    nu = num_free_dofs(trial[1])
    np = num_free_dofs(trial[2])
    nu + np == size(A, 1) || error(
        "Stokes solver expected velocity dofs followed by pressure dofs",
    )
    size(mass, 1) == np && size(mass, 2) == np || error(
        "viscosity-weighted pressure mass is $(size(mass, 1)) × $(size(mass, 2)); the pressure block has $np dofs",
    )
    K = A[1:nu, 1:nu]
    G = A[1:nu, nu + 1:end]
    f = Vector(b[1:nu])
    g = Vector(b[nu + 1:end])
    A = nothing
    b = nothing
    kfactor = mfactor = nothing
    velocity = pressure = nothing
    try
        kfactor = _factorize_spd(K, backend)
        mfactor = _factorize_spd(mass, backend)
        K = nothing
        rhs = g .+ transpose(G) * (kfactor \ f)
        pressure = zeros(length(rhs))
        residual = _cg_schur!(pressure, kfactor, G, rhs, mfactor; rtol = rtol, maxiter = maxiter)
        residual <= rtol || @warn "Stokes pressure iteration did not reach the tolerance" residual rtol maxiter backend
        velocity = kfactor \ (f .- G * pressure)
    finally
        kfactor === nothing || _drop_factor!(kfactor)
        mfactor === nothing || _drop_factor!(mfactor)
    end
    return FEFunction(trial, vcat(velocity, pressure))
end

function _cg_schur!(pressure, kfactor, G, rhs, mfactor; rtol, maxiter)
    residual = copy(rhs)
    preconditioned = mfactor \ residual
    direction = copy(preconditioned)
    product = similar(rhs)
    denominator = max(norm(rhs), eps())
    ρ = dot(residual, preconditioned)
    for _ in 1:maxiter
        norm(residual) <= rtol * denominator && return norm(residual) / denominator
        curvature = dot(direction, _schur_mul!(product, kfactor, G, direction))
        curvature > 0 || break
        α = ρ / curvature
        pressure .+= α .* direction
        residual .-= α .* product
        preconditioned = mfactor \ residual
        ρnew = dot(residual, preconditioned)
        direction .= preconditioned .+ (ρnew / ρ) .* direction
        ρ = ρnew
    end
    return norm(residual) / denominator
end

function _schur_mul!(product, kfactor, G, pressure)
    product .= transpose(G) * (kfactor \ (G * pressure))
    return product
end

# The return map depends on the unknown strain rate and pressure, so the
# plastic step repeats the linear Stokes solve until the velocity settles.
function _solve_plastic!(problem, backend, timer = nothing; tolerance = 1.0e-4, maxiter::Integer = 40, rtol = 1.0e-8)
    previous = nothing
    change = Inf
    for _ in 1:maxiter
        timer isa StokesTimer && (timer.picard += 1)
        _add_time!(timer, :refresh, @elapsed refresh_plastic!(problem))
        uh, _ = _commit_solve!(problem, backend, timer; rtol = rtol)
        values = get_free_dof_values(uh)
        change = _velocity_change(values, previous)
        if change < tolerance
            _add_time!(timer, :stress, @elapsed update_stress!(problem, problem.uh))
            return problem.uh
        end
        previous = copy(values)
    end
    @warn "plastic Picard did not reach the velocity tolerance" change tolerance maxiter
    _add_time!(timer, :stress, @elapsed update_stress!(problem, problem.uh))
    return problem.uh
end

# Ω is frozen inside the iteration. The aging law runs once the velocity has settled.
# The sparse factorization is collected before the next one is built: two live
# factors of a 500×500 Taylor–Hood system do not fit in 32 GB.
function _solve_rate_state!(problem, backend, timer = nothing; tolerance = 1.0e-4, maxiter::Integer = 40, rtol = 1.0e-8)
    previous = nothing
    change = Inf
    for _ in 1:maxiter
        timer isa StokesTimer && (timer.picard += 1)
        _add_time!(timer, :gc, @elapsed GC.gc())
        _add_time!(timer, :refresh, @elapsed refresh_rate_state!(problem))
        uh, _ = _commit_solve!(problem, backend, timer; rtol = rtol)
        values = get_free_dof_values(uh)
        change = _velocity_change(values, previous)
        if change < tolerance
            _add_time!(timer, :stress, @elapsed _store_rate_state!(problem, problem.uh))
            return problem.uh
        end
        previous = copy(values)
    end
    @warn "rate-and-state Picard did not reach the velocity tolerance" change tolerance maxiter
    _add_time!(timer, :stress, @elapsed _store_rate_state!(problem, problem.uh))
    return problem.uh
end

function _velocity_change(current, previous)
    previous === nothing && return Inf
    scale = max(maximum(abs, current), eps())
    return maximum(abs, current .- previous) / scale
end

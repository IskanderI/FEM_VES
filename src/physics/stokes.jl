"Neumann traction on `neumann_tag`. `f` is replaced between coupled solves."
mutable struct BoundaryTraction
    f::Any
end

"""
One incompressible Maxwell step on a fixed mesh.

`phase_at(x)` returns the 1-based index into `materials`. `udiri(x)` is the
Dirichlet velocity on `dirichlet_tags`. `dt` is the Maxwell time step. With
`inertia = true` the momentum balance also carries the backward-Euler term
`ρ (v - v_old) / dt`, using the velocity from the previous step. `v_old` starts
at rest; `set_initial_velocity!` replaces it before the first step.
"""
mutable struct StokesProblem{D, F}
    model::DiscreteModel
    trial::MultiFieldFESpace
    test::MultiFieldFESpace
    Ω::Triangulation
    dΩ::Measure
    phases::Vector{PhaseProperties}
    phase_at::F
    dt::Float64
    points
    coords::Vector
    τ::Vector
    τ_rhs::Vector
    τ_rhs_field::CellField
    uh
    ph
    dirichlet_tags
    zero_pressure_mean::Bool
    neumann_tag
    traction::BoundaryTraction
    degree::Int
    inertia::Bool
    u_previous
    plastic::Bool
    η_q
    η_field
end

function StokesProblem(
        model,
        materials,
        phase_at,
        udiri;
        dt,
        degree::Integer = 4,
        dirichlet_tags = "boundary",
        zero_pressure_mean::Bool = true,
        neumann_tag = nothing,
        inertia::Bool = false,
    )
    D = num_cell_dims(model)
    trial, test = taylor_hood_spaces(
        model, udiri; dirichlet_tags = dirichlet_tags, zero_pressure_mean = zero_pressure_mean,
    )
    Ω = Triangulation(model)
    dΩ = Measure(Ω, degree)
    points = get_cell_points(dΩ)
    coords = collect(get_physical_coordinate(Ω)(points))
    phases = PhaseProperties[PhaseProperties(material) for material in materials]
    plastic = any(phase -> phase.plastic, phases)
    τ, τ_rhs, τ_rhs_field = _allocate_history(Ω, coords)
    η_q, η_field = plastic ? _allocate_viscosity(Ω, coords) : (nothing, nothing)
    return StokesProblem{D, typeof(phase_at)}(
        model, trial, test, Ω, dΩ,
        phases,
        phase_at, float(dt), points, coords, τ, τ_rhs, τ_rhs_field,
        nothing, nothing,
        dirichlet_tags, zero_pressure_mean, neumann_tag,
        BoundaryTraction(_ -> VectorValue(ntuple(_ -> 0.0, D)...)),
        Int(degree), inertia, nothing, plastic, η_q, η_field,
    )
end

"Store the velocity that the next inertial step uses as `v_old`."
function set_initial_velocity!(problem::StokesProblem, velocity)
    problem.u_previous = interpolate_everywhere(velocity, problem.trial.spaces[1])
    return problem
end

function _previous_velocity(problem)
    problem.u_previous === nothing || return problem.u_previous
    D = num_cell_dims(problem.model)
    return CellField(problem.Ω) do x
        return VectorValue(ntuple(_ -> 0.0, D)...)
    end
end

function _applied_traction(problem, Γ)
    value = problem.traction.f
    # A function is evaluated at whatever points the form asks for. Stored
    # quadrature samples stay tied to this boundary's own cell order.
    if value isa Function
        return CellField(Γ) do x
            return value(x)
        end
    end
    return CellField(map(QPointField, value), Γ, PhysicalDomain())
end

"Replace the Dirichlet velocity and rebuild the trial space around it."
function rebind_dirichlet!(problem::StokesProblem, udiri)
    trial, test = taylor_hood_spaces(
        problem.model, udiri;
        dirichlet_tags = problem.dirichlet_tags,
        zero_pressure_mean = problem.zero_pressure_mean,
    )
    problem.trial = trial
    problem.test = test
    return problem
end

function _allocate_history(Ω, coords)
    return _allocate_history(Val(num_cell_dims(Ω)), Ω, coords)
end

function _allocate_history(::Val{D}, Ω, coords) where {D}
    T = SymTensorValue{D, Float64, D * (D + 1) ÷ 2}
    τ = Vector{Vector{T}}(undef, length(coords))
    τ_rhs = Vector{Vector{T}}(undef, length(coords))
    for i in eachindex(coords)
        nq = length(coords[i])
        τ[i] = zeros(T, nq)
        τ_rhs[i] = zeros(T, nq)
    end
    τ_rhs_field = CellField(map(QPointField, τ_rhs), Ω, PhysicalDomain())
    return τ, τ_rhs, τ_rhs_field
end

function _allocate_viscosity(Ω, coords)
    η_q = Vector{Vector{Float64}}(undef, length(coords))
    for i in eachindex(coords)
        η_q[i] = ones(length(coords[i]))
    end
    return η_q, CellField(map(QPointField, η_q), Ω, PhysicalDomain())
end

function _phase(problem::StokesProblem, x)
    id = problem.phase_at(x)
    return problem.phases[id]
end

function stokes_forms(problem::StokesProblem)
    dΩ = problem.dΩ
    Ω = problem.Ω
    dt = problem.dt
    D = num_cell_dims(problem.model)
    # A plastic step replaces this with the return-mapped viscosity α η_ve.
    η_of = if problem.plastic
        problem.η_field
    else
        CellField(Ω) do x
            phase = _phase(problem, x)
            return effective_viscosity(phase.η, phase.G, dt)
        end
    end
    force = CellField(Ω) do x
        return body_force(_phase(problem, x), Val(D))
    end
    τ_rhs = problem.τ_rhs_field
    # Physical inertia ρ(v − v_old)/dt, as in the JustRelax / LaMEM momentum residual.
    # The Maxwell stress update itself is unchanged. A zero factor leaves the Stokes form.
    inv_dt = problem.inertia && isfinite(dt) && dt > 0 ? inv(dt) : 0.0
    ρ_dt = u_old = nothing
    if !iszero(inv_dt)
        ρ_dt = CellField(Ω) do x
            return _phase(problem, x).ρ * inv_dt
        end
        u_old = _previous_velocity(problem)
    end
    viscous((u, p), (v, q)) = ∫(2 * η_of * (ε(u) ⊙ ε(v)) - (∇ ⋅ v) * p + q * (∇ ⋅ u)) * dΩ
    # The stored stress is a known eigenstress. Moving it to the right-hand side
    # leaves a viscous Stokes problem in the unknown velocity.
    history((v, q)) = ∫(force ⋅ v - (τ_rhs ⊙ ε(v))) * dΩ
    a((u, p), (v, q)) = begin
        base = viscous((u, p), (v, q))
        iszero(inv_dt) && return base
        return base + ∫(ρ_dt * (u ⋅ v)) * dΩ
    end
    volume((v, q)) = begin
        base = history((v, q))
        iszero(inv_dt) && return base
        return base + ∫(ρ_dt * (u_old ⋅ v)) * dΩ
    end
    problem.neumann_tag === nothing && return a, volume
    # `traction` is σ·n with n the outward normal of this domain.
    Γ = Boundary(problem.model, tags = problem.neumann_tag)
    dΓ = Measure(Γ, problem.degree)
    applied = _applied_traction(problem, Γ)
    l((v, q)) = volume((v, q)) + ∫(applied ⋅ v) * dΓ
    return a, l
end

"Write `(η_ve / (G dt)) τ` into the quadrature array consumed by the linear form."
function refresh_history!(problem::StokesProblem)
    dt = problem.dt
    for cell in eachindex(problem.τ)
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _phase(problem, xs[q])
            problem.τ_rhs[cell][q] = history_factor(phase.η, phase.G, dt) * problem.τ[cell][q]
        end
    end
    return nothing
end

"Replace the stored stress with the Maxwell update of the solved strain rate."
function update_stress!(problem::StokesProblem, uh)
    problem.plastic && return _store_plastic_stress!(problem, uh)
    strains = collect(ε(uh)(problem.points))
    dt = problem.dt
    for cell in eachindex(problem.τ)
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _phase(problem, xs[q])
            problem.τ[cell][q] = maxwell_stress(
                strains[cell][q], problem.τ[cell][q], phase.η, phase.G, dt,
            )
        end
    end
    return nothing
end

"Scale the Maxwell viscosity and the history stress by the current return map."
function refresh_plastic!(problem::StokesProblem)
    dt = problem.dt
    strains = problem.uh === nothing ? nothing : collect(ε(problem.uh)(problem.points))
    pressures = problem.ph === nothing ? nothing : collect(problem.ph(problem.points))
    for cell in eachindex(problem.τ)
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _phase(problem, xs[q])
            εq = strains === nothing ? zero(problem.τ[cell][q]) : strains[cell][q]
            pressure = pressures === nothing ? 0.0 : pressures[cell][q]
            trial = maxwell_stress(εq, problem.τ[cell][q], phase.η, phase.G, dt)
            correction = drucker_prager_return(trial, pressure, phase, dt)
            η_ve = effective_viscosity(phase.η, phase.G, dt)
            problem.η_q[cell][q] = correction.α * η_ve
            factor = isinf(phase.G) ? 0.0 : correction.α * η_ve / (phase.G * dt)
            problem.τ_rhs[cell][q] = factor * problem.τ[cell][q]
        end
    end
    return nothing
end

"Store the return-mapped stress α times the Maxwell trial stress."
function _store_plastic_stress!(problem::StokesProblem, uh)
    strains = collect(ε(uh)(problem.points))
    pressures = collect(problem.ph(problem.points))
    dt = problem.dt
    for cell in eachindex(problem.τ)
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _phase(problem, xs[q])
            trial = maxwell_stress(
                strains[cell][q], problem.τ[cell][q], phase.η, phase.G, dt,
            )
            correction = drucker_prager_return(trial, pressures[cell][q], phase, dt)
            problem.τ[cell][q] = correction.α * trial
        end
    end
    return nothing
end

"""
    mean_stress(problem, i, j)

Unweighted mean of the `ij` stress component over every quadrature point.
Uniform simple shear makes the weights irrelevant.
"""
function mean_stress(problem::StokesProblem, i, j)
    total = 0.0
    count = 0
    for cell in problem.τ
        for value in cell
            total += value[i, j]
            count += 1
        end
    end
    return total / count
end

"Velocity at a physical point. Available after `solve_stokes!`."
function sample_velocity(problem::StokesProblem, x)
    problem.uh === nothing && error("solve_stokes! has not been called")
    return problem.uh(x)
end

function sample_velocity(problem::StokesProblem{D}, x::NTuple{D, <:Real}) where {D}
    return sample_velocity(problem, VectorValue(float.(x)...))
end

"Pressure at a physical point. Available after `solve_stokes!`."
function sample_pressure(problem::StokesProblem, x)
    problem.ph === nothing && error("solve_stokes! has not been called")
    return problem.ph(x)
end

function sample_pressure(problem::StokesProblem{D}, x::NTuple{D, <:Real}) where {D}
    return sample_pressure(problem, VectorValue(float.(x)...))
end

"Neumann traction on `neumann_tag`. `f` is replaced between coupled solves."
mutable struct BoundaryTraction
    f::Any
end

"""
One incompressible Maxwell step on a fixed mesh.

`phase_at(x)` returns the 1-based index into `materials`. `udiri(x)` is the
Dirichlet velocity on `dirichlet_tags`. `dt` is the Maxwell time step.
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
    )
    D = num_cell_dims(model)
    trial, test = taylor_hood_spaces(
        model, udiri; dirichlet_tags = dirichlet_tags, zero_pressure_mean = zero_pressure_mean,
    )
    Ω = Triangulation(model)
    dΩ = Measure(Ω, degree)
    points = get_cell_points(dΩ)
    coords = collect(get_physical_coordinate(Ω)(points))
    τ, τ_rhs, τ_rhs_field = _allocate_history(Ω, coords)
    return StokesProblem{D, typeof(phase_at)}(
        model, trial, test, Ω, dΩ,
        PhaseProperties[PhaseProperties(material) for material in materials],
        phase_at, float(dt), points, coords, τ, τ_rhs, τ_rhs_field,
        nothing, nothing,
        dirichlet_tags, zero_pressure_mean, neumann_tag,
        BoundaryTraction(_ -> VectorValue(ntuple(_ -> 0.0, D)...)),
        Int(degree),
    )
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

function _phase(problem::StokesProblem, x)
    id = problem.phase_at(x)
    return problem.phases[id]
end

function stokes_forms(problem::StokesProblem)
    dΩ = problem.dΩ
    Ω = problem.Ω
    dt = problem.dt
    D = num_cell_dims(problem.model)
    η_of = CellField(Ω) do x
        phase = _phase(problem, x)
        return effective_viscosity(phase.η, phase.G, dt)
    end
    force = CellField(Ω) do x
        return body_force(_phase(problem, x), Val(D))
    end
    τ_rhs = problem.τ_rhs_field
    a((u, p), (v, q)) = ∫(2 * η_of * (ε(u) ⊙ ε(v)) - (∇ ⋅ v) * p + q * (∇ ⋅ u)) * dΩ
    # The stored stress is a known eigenstress. Moving it to the right-hand side
    # leaves a viscous Stokes problem in the unknown velocity.
    volume((v, q)) = ∫(force ⋅ v - (τ_rhs ⊙ ε(v))) * dΩ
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

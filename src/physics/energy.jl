# Temperature on Q1. Implicit Euler advection-diffusion with streamline
# stabilisation, as in pTatin3D. Density and creep viscosity read this field.

mutable struct ThermalState
    trial
    test
    Th
    T_old
    dirichlet
    tags
end

function _temperature_spaces(model, Tdiri; tags = "boundary")
    reffe = ReferenceFE(lagrangian, Float64, 1)
    V = TestFESpace(model, reffe; conformity = :H1, dirichlet_tags = tags)
    U = TrialFESpace(V, Tdiri)
    return U, V
end

function _as_temperature_function(value, T_ref)
    value === nothing && return (_ -> float(T_ref))
    value isa Function && return value
    value isa Real && return (_ -> float(value))
    throw(ArgumentError("temperature initial and Dirichlet data must be a number or a function"))
end

"""
    enable_temperature!(problem; temperature)

Turn on the energy equation. `temperature` is a function `T(x)`, a number, or a
NamedTuple `(; initial, dirichlet = initial, tags = "boundary")`.
"""
function enable_temperature!(problem::StokesProblem; temperature)
    initial, dirichlet, tags = _temperature_data(temperature, problem.T_ref)
    trial, test = _temperature_spaces(problem.model, dirichlet; tags)
    Th = interpolate_everywhere(initial, trial)
    problem.thermal = ThermalState(trial, test, Th, copy(get_free_dof_values(Th)), dirichlet, tags)
    _sample_temperature!(problem)
    refresh_density!(problem)
    problem.creep && refresh_creep!(problem)
    return problem
end

function _temperature_data(temperature, T_ref)
    if temperature isa NamedTuple || temperature isa AbstractDict
        initial = _as_temperature_function(_temperature_get(temperature, :initial, nothing), T_ref)
        dirichlet = _temperature_haskey(temperature, :dirichlet) ?
            _as_temperature_function(_temperature_get(temperature, :dirichlet, nothing), T_ref) :
            initial
        tags = _temperature_get(temperature, :tags, "boundary")
        return initial, dirichlet, tags
    end
    initial = _as_temperature_function(temperature, T_ref)
    return initial, initial, "boundary"
end

function _temperature_haskey(temperature, key::Symbol)
    temperature isa AbstractDict && return haskey(temperature, key) || haskey(temperature, String(key))
    return haskey(temperature, key)
end

function _temperature_get(temperature, key::Symbol, default)
    if temperature isa AbstractDict
        haskey(temperature, key) && return temperature[key]
        haskey(temperature, String(key)) && return temperature[String(key)]
        return default
    end
    return get(temperature, key, default)
end

function rebind_temperature!(problem::StokesProblem)
    thermal = problem.thermal
    thermal === nothing && return nothing
    old = thermal.Th
    trial, test = _temperature_spaces(problem.model, thermal.dirichlet; tags = thermal.tags)
    thermal.trial = trial
    thermal.test = test
    thermal.Th = interpolate_everywhere(old, trial)
    thermal.T_old = copy(get_free_dof_values(thermal.Th))
    _sample_temperature!(problem)
    return problem
end

function _sample_temperature!(problem::StokesProblem)
    thermal = problem.thermal
    thermal === nothing && return nothing
    values = collect(thermal.Th(problem.points))
    for cell in owned_cells(length(problem.T_q))
        for q in eachindex(problem.T_q[cell])
            problem.T_q[cell][q] = Float64(values[cell][q])
        end
    end
    sync_owned_cells!(problem.T_q)
    return nothing
end

function _cell_size(xs)
    D = length(xs[1])
    h2 = 0.0
    for d in 1:D
        lo = Inf
        hi = -Inf
        for x in xs
            lo = min(lo, Float64(x[d]))
            hi = max(hi, Float64(x[d]))
        end
        h2 += (hi - lo)^2
    end
    return sqrt(h2)
end

function _thermal_fields(problem)
    ρ = Vector{Vector{Float64}}(undef, length(problem.coords))
    Cp = Vector{Vector{Float64}}(undef, length(problem.coords))
    k = Vector{Vector{Float64}}(undef, length(problem.coords))
    H = Vector{Vector{Float64}}(undef, length(problem.coords))
    h = Vector{Float64}(undef, length(problem.coords))
    pressures = problem.ph === nothing ? nothing : collect(problem.ph(problem.points))
    for cell in eachindex(problem.coords)
        nq = length(problem.coords[cell])
        ρ[cell] = zeros(nq)
        Cp[cell] = zeros(nq)
        k[cell] = zeros(nq)
        H[cell] = zeros(nq)
        h[cell] = _cell_size(problem.coords[cell])
        for q in 1:nq
            id = _quad_phase_id(problem, cell, q)
            material = problem.materials[id]
            T = problem.T_q[cell][q]
            dynamic = pressures === nothing ? 0.0 : pressures[cell][q]
            P = _creep_pressure(problem, dynamic)
            ρ[cell][q] = material_density(material; T, P)
            Cp[cell][q] = material_heat_capacity(material; T, P)
            k[cell][q] = material_conductivity(material; T, P)
            H[cell][q] = material_radioactive_heat(material; T)
        end
    end
    return ρ, Cp, k, H, h
end

"""
    solve_temperature!(problem)

Advance temperature by one implicit Euler step with the current velocity.
"""
function solve_temperature!(problem::StokesProblem)
    thermal = problem.thermal
    thermal === nothing && return nothing
    dt = problem.dt
    dt > 0 || return thermal.Th
    ρ_q, Cp_q, k_q, H_q, h_cell = _thermal_fields(problem)
    ρ = CellField(map(QPointField, ρ_q), problem.Ω, PhysicalDomain())
    Cp = CellField(map(QPointField, Cp_q), problem.Ω, PhysicalDomain())
    k = CellField(map(QPointField, k_q), problem.Ω, PhysicalDomain())
    H = CellField(map(QPointField, H_q), problem.Ω, PhysicalDomain())
    h_q = [fill(h_cell[cell], length(problem.coords[cell])) for cell in eachindex(problem.coords)]
    h = CellField(map(QPointField, h_q), problem.Ω, PhysicalDomain())
    u = problem.uh === nothing ? (_ -> VectorValue(ntuple(_ -> 0.0, num_cell_dims(problem.model))...)) : problem.uh
    T_old = thermal.Th
    dΩ = problem.dΩ
    speed = Operation(v -> sqrt(v ⋅ v))(u)
    τ = Operation((hh, vv) -> hh / (2 * vv + 1.0e-30))(h, speed)
    a(T, s) = ∫(
        (ρ * Cp / dt) * T * s +
        ρ * Cp * (u ⋅ ∇(T)) * s +
        k * (∇(T) ⋅ ∇(s)) +
        τ * (u ⋅ ∇(s)) * ((ρ * Cp / dt) * T + ρ * Cp * (u ⋅ ∇(T))),
    ) * dΩ
    l(s) = ∫(
        (ρ * Cp / dt) * T_old * s +
        H * s +
        τ * (u ⋅ ∇(s)) * ((ρ * Cp / dt) * T_old + H),
    ) * dΩ
    op = AffineFEOperator(a, l, thermal.trial, thermal.test)
    thermal.Th = solve(op)
    thermal.T_old = copy(get_free_dof_values(thermal.Th))
    _sample_temperature!(problem)
    refresh_density!(problem)
    problem.creep && refresh_creep!(problem)
    return thermal.Th
end

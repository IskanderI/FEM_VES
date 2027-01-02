"Neumann traction on `neumann_tag`. `f` is replaced between coupled solves."
mutable struct BoundaryTraction
    f::Any
end

"""
One incompressible Maxwell step on a fixed mesh.

`phase_at(x)` returns the 1-based index into `materials`. `udiri(x)` is the
Dirichlet velocity on `dirichlet_tags`. `dirichlet_masks` selects the
constrained components of each tag; `nothing` constrains every component.
`dt` is the Maxwell time step. With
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
    dirichlet_masks
    zero_pressure_mean::Bool
    neumann_tag
    traction::BoundaryTraction
    degree::Int
    inertia::Bool
    u_previous
    plastic::Bool
    η_q
    η_field
    rsf::Bool
    composites
    Ω_q
    b_q
    Vp_q
    P_confining::Float64
    η_min::Float64
    η_max::Float64
    dt_rsf::Float64
    Vp_max::Float64
    markers
    ratio_q
    phase_q
    ρ_q
    ρ_field
    udiri
    ale::Bool
    ale_state
    nodal_force
    materials
    creep::Bool
    T_ref::Float64
    T_q
    thermal
end

function StokesProblem(
        model,
        materials,
        phase_at,
        udiri;
        dt,
        degree::Integer = 4,
        dirichlet_tags = "boundary",
        dirichlet_masks = nothing,
        zero_pressure_mean::Bool = true,
        neumann_tag = nothing,
        inertia::Bool = false,
        state_init = nothing,
        b_profiles = nothing,
        P_confining::Real = 0.0,
        viscosity_cutoff::NTuple{2, Real} = (-Inf, Inf),
        markers = nothing,
        temperature = nothing,
        T_ref::Real = 1600.0,
        shared::Bool = true,
    )
    ensure_mpi!()
    if shared && shared_enabled()
        model = share_discrete_model!(model)
    end
    D = num_cell_dims(model)
    trial, test = taylor_hood_spaces(
        model, udiri;
        dirichlet_tags = dirichlet_tags,
        dirichlet_masks = dirichlet_masks,
        zero_pressure_mean = zero_pressure_mean,
    )
    Ω = Triangulation(model)
    dΩ = Measure(Ω, degree)
    points = get_cell_points(dΩ)
    coords = collect(get_physical_coordinate(Ω)(points))
    materials = collect(materials)
    phases = PhaseProperties[PhaseProperties(material; T_ref) for material in materials]
    composites = [rate_state_composite(material) for material in materials]
    plastic = any(phase -> phase.plastic, phases)
    rsf = any(!isnothing, composites)
    creep = any(live_creep, materials)
    rsf && plastic && error("a phase cannot combine Drucker–Prager plasticity with rate-and-state friction")
    creep && rsf && error("live creep and rate-and-state friction are not combined yet")
    τ, τ_rhs, τ_rhs_field = _allocate_history(Ω, coords)
    η_q, η_field = (plastic || rsf || creep) ? _allocate_viscosity(Ω, coords) : (nothing, nothing)
    T_q = _allocate_temperature(coords, float(T_ref))
    Ω_q, b_q, Vp_q = rsf ?
        _rate_state_fields(coords, phase_at, composites, state_init, b_profiles) :
        (nothing, nothing, nothing)
    problem = StokesProblem{D, typeof(phase_at)}(
        model, trial, test, Ω, dΩ,
        phases,
        phase_at, float(dt), points, coords, τ, τ_rhs, τ_rhs_field,
        nothing, nothing,
        dirichlet_tags, dirichlet_masks, zero_pressure_mean, neumann_tag,
        BoundaryTraction(_ -> VectorValue(ntuple(_ -> 0.0, D)...)),
        Int(degree), inertia, nothing, plastic, η_q, η_field,
        rsf, composites, Ω_q, b_q, Vp_q, float(P_confining),
        float(viscosity_cutoff[1]), float(viscosity_cutoff[2]), Inf, 0.0,
        nothing, nothing, nothing, nothing, nothing,
        udiri, false, nothing, nothing,
        materials, creep, float(T_ref), T_q, nothing,
    )
    markers === nothing || markers === false || _attach_markers!(problem, markers)
    temperature === nothing || enable_temperature!(problem; temperature)
    problem.creep && refresh_rheology!(problem)
    if shared && shared_enabled()
        attach_shared_mesh!(problem, problem.model)
        share_problem_quadrature!(problem)
        problem.markers === nothing || share_markers!(problem.markers)
        finalizer(drop_shared!, problem)
    end
    return problem
end

function _share_viscosity!(problem)
    shared_enabled() || return nothing
    problem.η_q === nothing && return nothing
    cells_are_shared(problem.η_q) && return nothing
    problem.η_q = share_float_cells!(problem, problem.η_q)
    problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    return nothing
end

"Lazy strain samples. Indexing one cell evaluates that cell only."
function _strain_samples(uh, points)
    uh === nothing && return nothing
    return ε(uh)(points)
end

"Lazy pressure samples. Indexing one cell evaluates that cell only."
function _pressure_samples(ph, points)
    ph === nothing && return nothing
    return ph(points)
end

function _quad_strain(samples, cell, q, fallback)
    samples === nothing && return fallback
    return samples[cell][q]
end

function _quad_pressure(samples, cell, q)
    samples === nothing && return 0.0
    return Float64(samples[cell][q])
end

"""
    refresh_rheology!(problem)

Refresh viscosity and history after a temperature, marker, or mesh change.
Plasticity owns the refresh when it is on, including live creep.
"""
function refresh_rheology!(problem::StokesProblem)
    problem.rsf && return refresh_rate_state!(problem)
    problem.plastic && return refresh_plastic!(problem)
    problem.creep && return refresh_creep!(problem)
    return nothing
end

function _allocate_temperature(coords, T_ref)
    T_q = Vector{Vector{Float64}}(undef, length(coords))
    for cell in eachindex(coords)
        T_q[cell] = fill(T_ref, length(coords[cell]))
    end
    return T_q
end

function _attach_markers!(problem, markers)
    markers === true && return enable_markers!(problem)
    if markers isa MarkerSet
        problem.markers = markers
        nphases = length(problem.phases)
        problem.ratio_q, problem.phase_q, problem.ρ_q = _allocate_marker_quadrature(problem.coords, nphases)
        if problem.η_q === nothing
            problem.η_q, problem.η_field = _allocate_viscosity(problem.Ω, problem.coords)
        end
        refresh_marker_quadrature!(problem)
        markers.history && project_marker_history!(problem)
        cells_are_shared(problem.τ) && share_markers!(markers)
        return problem
    end
    if markers isa NamedTuple || markers isa AbstractDict
        kwargs = markers isa AbstractDict ? (; (Symbol(k) => v for (k, v) in markers)...) : markers
        enabled = get(kwargs, :enabled, true)
        enabled || return problem
        filtered = (; (k => v for (k, v) in pairs(kwargs) if k !== :enabled)...)
        return enable_markers!(problem; filtered...)
    end
    throw(ArgumentError("markers must be true, a MarkerSet, or a keyword NamedTuple"))
end

function _rate_state_fields(coords, phase_at, composites, state_init, b_profiles)
    nphases = length(composites)
    state = state_init === nothing ? ntuple(_ -> 0.0, nphases) : state_init
    profiles = b_profiles === nothing ? ntuple(_ -> nothing, nphases) : b_profiles
    length(state) == nphases || throw(
        ArgumentError("state_init needs one value per phase"),
    )
    length(profiles) == nphases || throw(
        ArgumentError("b_profiles needs one entry per phase"),
    )
    Ω_q = Vector{Vector{Float64}}(undef, length(coords))
    b_q = Vector{Vector{Float64}}(undef, length(coords))
    Vp_q = Vector{Vector{Float64}}(undef, length(coords))
    for cell in eachindex(coords)
        xs = coords[cell]
        Ω_q[cell] = zeros(length(xs))
        b_q[cell] = zeros(length(xs))
        Vp_q[cell] = zeros(length(xs))
        # One state per cell: the fault row then has one value per column,
        # as the JustRelax vertex line does.
        x_cell = _cell_center(xs)
        id = phase_at(x_cell)
        Ω_cell = state[id]
        composite = composites[id]
        b_cell = 0.0
        if composite !== nothing
            law = rate_state_element(composite)
            profile = profiles[id]
            b_cell = profile === nothing ?
                float(law.b.val) :
                rate_state_profile(x_cell[1], profile[1], profile[2])
        end
        for q in eachindex(xs)
            Ω_q[cell][q] = Ω_cell
            b_q[cell][q] = b_cell
        end
    end
    return Ω_q, b_q, Vp_q
end

function _cell_center(xs)
    n = length(xs)
    D = length(xs[1])
    return ntuple(d -> sum(x -> Float64(x[d]), xs) / n, D)
end

function _cell_mean(values)
    acc = values[1]
    for i in 2:length(values)
        acc += values[i]
    end
    return acc / length(values)
end

function _fill_cell!(values, value)
    for q in eachindex(values)
        values[q] = value
    end
    return values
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
        dirichlet_masks = problem.dirichlet_masks,
        zero_pressure_mean = problem.zero_pressure_mean,
    )
    problem.trial = trial
    problem.test = test
    problem.udiri = udiri
    drop_stokes_cache!(problem)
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
    η_of = if problem.plastic || problem.rsf || problem.creep || problem.markers !== nothing
        problem.η_field
    else
        CellField(Ω) do x
            phase = _phase(problem, x)
            return effective_viscosity(phase.η, phase.G, dt)
        end
    end
    force = if problem.ρ_field !== nothing
        g = problem.phases[1].g
        Operation(ρ -> body_force_density(ρ, g, Val(D)))(problem.ρ_field)
    else
        CellField(Ω) do x
            return body_force(_phase(problem, x), Val(D))
        end
    end
    τ_rhs = problem.τ_rhs_field
    # Physical inertia ρ(v − v_old)/dt, as in the JustRelax / LaMEM momentum residual.
    # The Maxwell stress update itself is unchanged. A zero factor leaves the Stokes form.
    inv_dt = problem.inertia && isfinite(dt) && dt > 0 ? inv(dt) : 0.0
    ρ_dt = u_old = nothing
    if !iszero(inv_dt)
        ρ_dt = if problem.ρ_field !== nothing
            Operation(ρ -> ρ * inv_dt)(problem.ρ_field)
        else
            CellField(Ω) do x
                return _phase(problem, x).ρ * inv_dt
            end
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
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            problem.τ_rhs[cell][q] = history_factor(phase.η, phase.G, dt) * problem.τ[cell][q]
        end
    end
    sync_owned_cells!(problem.τ_rhs)
    return nothing
end

"Replace the stored stress with the Maxwell update of the solved strain rate."
function update_stress!(problem::StokesProblem, uh)
    problem.plastic && return _store_plastic_stress!(problem, uh)
    problem.creep && return _store_creep_stress!(problem, uh)
    strains = _strain_samples(uh, problem.points)
    dt = problem.dt
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            problem.τ[cell][q] = maxwell_stress(
                strains[cell][q], problem.τ[cell][q], phase.η, phase.G, dt,
            )
        end
    end
    sync_owned_cells!(problem.τ)
    return nothing
end

"Scale the Maxwell viscosity and the history stress by the current return map."
function refresh_plastic!(problem::StokesProblem)
    dt = problem.dt
    strains = _strain_samples(problem.uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            εq = _quad_strain(strains, cell, q, zero(problem.τ[cell][q]))
            pressure = _quad_pressure(pressures, cell, q)
            η = _quad_dashpot(problem, cell, q, εq, pressure)
            trial = maxwell_stress(εq, problem.τ[cell][q], η, phase.G, dt)
            correction = drucker_prager_return(trial, pressure, phase, dt; η)
            η_ve = effective_viscosity(η, phase.G, dt)
            problem.η_q[cell][q] = correction.α * η_ve
            factor = isinf(phase.G) ? 0.0 : correction.α * η_ve / (phase.G * dt)
            problem.τ_rhs[cell][q] = factor * problem.τ[cell][q]
        end
    end
    sync_owned_cells!(problem.η_q)
    sync_owned_cells!(problem.τ_rhs)
    problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    problem.creep && refresh_density!(problem)
    return nothing
end

"Dashpot viscosity at a Gauss point: live creep when the phase has it, else `phase.η`."
function _quad_dashpot(problem::StokesProblem, cell, q, εq, dynamic)
    phase = _quad_phase(problem, cell, q)
    problem.creep || return phase.η
    T = problem.T_q[cell][q]
    P = _creep_pressure(problem, dynamic)
    εII = strain_invariant(εq)
    η = if problem.markers === nothing
        id = problem.phase_at(problem.coords[cell][q])
        _material_dashpot(problem, id, εII, T, P)
    else
        _mixed_dashpot(problem, problem.ratio_q[cell][q], εII, T, P)
    end
    return clamp(η, problem.η_min, problem.η_max)
end

function _material_dashpot(problem, id, εII, T, P)
    material = problem.materials[id]
    live_creep(material) && return creep_viscosity(material, εII; T, P)
    return problem.phases[id].η
end

function _mixed_dashpot(problem, ratios, εII, T, P)
    values = [_material_dashpot(problem, i, εII, T, P) for i in eachindex(ratios)]
    return _harmonic_mix(ratios, values)
end

"Confining pressure plus the dynamic pressure, floored the way JustRelax floors it."
function _friction_pressure(problem, dynamic)
    return max(abs(problem.P_confining + dynamic), 1.0e3)
end

"Creep viscosity and the Maxwell history stress at the frozen rate-and-state."
function refresh_rate_state!(problem::StokesProblem)
    dt = problem.dt
    strains = _strain_samples(problem.uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        if problem.markers === nothing
            phase = _quad_phase(problem, cell, 1)
            id = problem.phase_at(_cell_center(xs))
            εq = strains === nothing ? zero(problem.τ[cell][1]) : _cell_mean(strains[cell])
            τ_old = _cell_mean(problem.τ[cell])
            dynamic = pressures === nothing ? 0.0 : _cell_mean(pressures[cell])
            η_creep = _creep_viscosity(problem, id, phase, εq, τ_old, dynamic, cell)
            η_ve = effective_viscosity(η_creep, phase.G, dt)
            factor = history_factor(η_creep, phase.G, dt)
            _fill_cell!(problem.η_q[cell], η_ve)
            for q in eachindex(problem.τ[cell])
                problem.τ_rhs[cell][q] = factor * problem.τ[cell][q]
            end
            continue
        end
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            id = problem.phase_q[cell][q]
            εq = _quad_strain(strains, cell, q, zero(problem.τ[cell][q]))
            dynamic = _quad_pressure(pressures, cell, q)
            η_creep = _creep_viscosity(problem, id, phase, εq, problem.τ[cell][q], dynamic, cell)
            problem.η_q[cell][q] = effective_viscosity(η_creep, phase.G, dt)
            problem.τ_rhs[cell][q] = history_factor(η_creep, phase.G, dt) * problem.τ[cell][q]
        end
    end
    sync_owned_cells!(problem.η_q)
    sync_owned_cells!(problem.τ_rhs)
    return nothing
end

function _creep_viscosity(problem, id, phase, εq, τ_old, dynamic, cell, q = 1)
    composite = problem.composites[id]
    composite === nothing && return phase.η
    rate = rate_state_invariant(trial_rate(εq, τ_old, phase.G, problem.dt))
    η = rate_state_creep_viscosity(
        composite, rate;
        P = _friction_pressure(problem, dynamic),
        Ω = problem.Ω_q[cell][q],
        b = problem.b_q[cell][q],
        dt = problem.dt,
    )
    return clamp(η, problem.η_min, problem.η_max)
end

"Store the series stress and advance Ω from the frictional slip rate."
function _store_rate_state!(problem::StokesProblem, uh)
    strains = _strain_samples(uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    dt = problem.dt
    dt_rsf = Inf
    Vp_max = 0.0
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        if problem.markers === nothing
            phase = _quad_phase(problem, cell, 1)
            id = problem.phase_at(_cell_center(xs))
            ε_cell = _cell_mean(strains[cell])
            τ_old = _cell_mean(problem.τ[cell])
            dynamic = _cell_mean(pressures[cell])
            η_creep = _creep_viscosity(problem, id, phase, ε_cell, τ_old, dynamic, cell)
            η_ve = effective_viscosity(η_creep, phase.G, dt)
            _fill_cell!(problem.η_q[cell], η_ve)
            for q in eachindex(problem.τ[cell])
                trial = trial_rate(strains[cell][q], problem.τ[cell][q], phase.G, dt)
                problem.τ[cell][q] = 2 * η_ve * trial
            end
            composite = problem.composites[id]
            composite === nothing && continue
            step = _advance_state!(
                problem, composite, phase, _cell_mean(problem.τ[cell]), dynamic, cell,
            )
            dt_rsf = min(dt_rsf, step.dt)
            Vp_max = max(Vp_max, step.Vp)
            continue
        end
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            id = problem.phase_q[cell][q]
            τ_old = problem.τ[cell][q]
            trial = trial_rate(strains[cell][q], τ_old, phase.G, dt)
            η_creep = _creep_viscosity(
                problem, id, phase, strains[cell][q], τ_old, pressures[cell][q], cell, q,
            )
            η_ve = effective_viscosity(η_creep, phase.G, dt)
            τ_new = 2 * η_ve * trial
            problem.τ[cell][q] = τ_new
            problem.η_q[cell][q] = η_ve
            composite = problem.composites[id]
            composite === nothing && continue
            step = _advance_state!(
                problem, composite, phase, τ_new, pressures[cell][q], cell, q,
            )
            dt_rsf = min(dt_rsf, step.dt)
            Vp_max = max(Vp_max, step.Vp)
        end
    end
    sync_owned_cells!(problem.τ)
    sync_owned_cells!(problem.η_q)
    sync_owned_cells!(problem.Ω_q)
    sync_owned_cells!(problem.Vp_q)
    problem.dt_rsf = mpi_min(dt_rsf)
    problem.Vp_max = mpi_max(Vp_max)
    return nothing
end

function _advance_state!(problem, composite, phase, τ_new, dynamic, cell, q = 1)
    law = rate_state_element(composite)
    pressure = _friction_pressure(problem, dynamic)
    b = problem.b_q[cell][q]
    Ω_old = problem.Ω_q[cell][q]
    τII = rate_state_invariant(τ_new)
    ε_friction = float(GeoParams.compute_εII(law, τII; P = pressure, Ω_old = Ω_old, b = b))
    ε_friction = (isfinite(ε_friction) && ε_friction > 0) ? ε_friction : 0.0
    Wf = float(law.D.val)
    Vp = 2 * Wf * ε_friction
    Vp = isfinite(Vp) ? min(Vp, 100.0) : 100.0
    Ω_new = float(GeoParams.update_Ω(
        law; ε = ε_friction, Vp = Vp, Ω_old = Ω_old, dt = problem.dt, b = b,
    ))
    if problem.markers === nothing
        isfinite(Ω_new) && _fill_cell!(problem.Ω_q[cell], Ω_new)
        _fill_cell!(problem.Vp_q[cell], Vp)
        Ω_now = problem.Ω_q[cell][1]
    else
        isfinite(Ω_new) && (problem.Ω_q[cell][q] = Ω_new)
        problem.Vp_q[cell][q] = Vp
        Ω_now = problem.Ω_q[cell][q]
    end
    step = rate_state_dt(;
        Wf = Wf,
        L = float(law.L.val),
        V0 = float(law.V₀.val),
        a = float(law.a.val),
        b = b,
        G = phase.G,
        ν = float(poisson_ratio_of(composite)),
        P = pressure,
        Vp = Vp,
        Ω = Ω_now,
    )
    return (dt = step, Vp = Vp)
end

"Store the return-mapped stress α times the Maxwell trial stress."
function _store_plastic_stress!(problem::StokesProblem, uh)
    strains = _strain_samples(uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    dt = problem.dt
    for cell in owned_cells(length(problem.τ))
        xs = problem.coords[cell]
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            εq = strains[cell][q]
            pressure = Float64(pressures[cell][q])
            η = _quad_dashpot(problem, cell, q, εq, pressure)
            trial = maxwell_stress(εq, problem.τ[cell][q], η, phase.G, dt)
            correction = drucker_prager_return(trial, pressure, phase, dt; η)
            problem.τ[cell][q] = correction.α * trial
        end
    end
    sync_owned_cells!(problem.τ)
    return nothing
end

"Creep viscosity and Maxwell history at the current temperature and strain rate."
function refresh_creep!(problem::StokesProblem)
    problem.creep || return nothing
    problem.plastic && return refresh_plastic!(problem)
    dt = problem.dt
    strains = _strain_samples(problem.uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    if problem.η_q === nothing
        problem.η_q, problem.η_field = _allocate_viscosity(problem.Ω, problem.coords)
        _share_viscosity!(problem)
    end
    for cell in owned_cells(length(problem.τ))
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            εq = _quad_strain(strains, cell, q, zero(problem.τ[cell][q]))
            dynamic = _quad_pressure(pressures, cell, q)
            η_creep = _quad_dashpot(problem, cell, q, εq, dynamic)
            η_ve = effective_viscosity(η_creep, phase.G, dt)
            problem.η_q[cell][q] = η_ve
            problem.τ_rhs[cell][q] = history_factor(η_creep, phase.G, dt) * problem.τ[cell][q]
        end
    end
    sync_owned_cells!(problem.η_q)
    sync_owned_cells!(problem.τ_rhs)
    problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    problem.τ_rhs_field = CellField(map(QPointField, problem.τ_rhs), problem.Ω, PhysicalDomain())
    refresh_density!(problem)
    return nothing
end

function _store_creep_stress!(problem::StokesProblem, uh)
    strains = _strain_samples(uh, problem.points)
    pressures = _pressure_samples(problem.ph, problem.points)
    dt = problem.dt
    for cell in owned_cells(length(problem.τ))
        for q in eachindex(problem.τ[cell])
            phase = _quad_phase(problem, cell, q)
            εq = strains[cell][q]
            η_creep = _quad_dashpot(problem, cell, q, εq, Float64(pressures[cell][q]))
            η_ve = effective_viscosity(η_creep, phase.G, dt)
            trial = trial_rate(εq, problem.τ[cell][q], phase.G, dt)
            problem.τ[cell][q] = 2 * η_ve * trial
            problem.η_q[cell][q] = η_ve
        end
    end
    sync_owned_cells!(problem.τ)
    sync_owned_cells!(problem.η_q)
    return nothing
end

function _quad_phase_id(problem::StokesProblem, cell, q)
    problem.markers === nothing && return problem.phase_at(problem.coords[cell][q])
    return problem.phase_q[cell][q]
end

function _creep_pressure(problem, dynamic)
    return max(problem.P_confining + float(dynamic), 0.0)
end

"Density at the current temperature. Markers keep their own projected density."
function refresh_density!(problem::StokesProblem)
    problem.thermal === nothing && problem.markers === nothing && return nothing
    problem.markers !== nothing && return nothing
    pressures = _pressure_samples(problem.ph, problem.points)
    if problem.ρ_q === nothing
        problem.ρ_q = [zeros(length(cell)) for cell in problem.coords]
        shared_enabled() && (problem.ρ_q = share_float_cells!(problem, problem.ρ_q))
    end
    for cell in owned_cells(length(problem.coords))
        for q in eachindex(problem.coords[cell])
            id = problem.phase_at(problem.coords[cell][q])
            dynamic = _quad_pressure(pressures, cell, q)
            problem.ρ_q[cell][q] = material_density(
                problem.materials[id];
                T = problem.T_q[cell][q],
                P = _creep_pressure(problem, dynamic),
            )
        end
    end
    sync_owned_cells!(problem.ρ_q)
    problem.ρ_field = CellField(map(QPointField, problem.ρ_q), problem.Ω, PhysicalDomain())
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

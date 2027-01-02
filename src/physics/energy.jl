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

mutable struct ThermalCache
    key
    A
    b
    x
    ksp
    cooA::CooMat
    cooB::CooVec
    numeric::Bool
end

const _TCACHES = IdDict{Any, Any}()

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
    problem.markers === nothing ? refresh_density!(problem) : refresh_marker_quadrature!(problem)
    refresh_rheology!(problem)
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
    drop_temperature_cache!(problem)
    _sample_temperature!(problem)
    return problem
end

function _sample_temperature!(problem::StokesProblem)
    thermal = problem.thermal
    thermal === nothing && return nothing
    values = thermal.Th(problem.points)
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
    pressures = _pressure_samples(problem.ph, problem.points)
    for cell in eachindex(problem.coords)
        nq = length(problem.coords[cell])
        ρ[cell] = zeros(nq)
        Cp[cell] = zeros(nq)
        k[cell] = zeros(nq)
        H[cell] = zeros(nq)
        h[cell] = _cell_size(problem.coords[cell])
    end
    for cell in owned_cells(length(problem.coords))
        nq = length(problem.coords[cell])
        for q in 1:nq
            T = problem.T_q[cell][q]
            P = _creep_pressure(problem, _quad_pressure(pressures, cell, q))
            if problem.markers === nothing
                material = problem.materials[_quad_phase_id(problem, cell, q)]
                ρ[cell][q] = material_density(material; T, P)
                Cp[cell][q] = material_heat_capacity(material; T, P)
                k[cell][q] = material_conductivity(material; T, P)
                H[cell][q] = material_radioactive_heat(material; T)
            else
                ratios = problem.ratio_q[cell][q]
                ρ[cell][q] = _mixed_thermal(problem, ratios, material_density; T, P)
                Cp[cell][q] = _mixed_thermal(problem, ratios, material_heat_capacity; T, P)
                k[cell][q] = _mixed_thermal_harmonic(problem, ratios, material_conductivity; T, P)
                H[cell][q] = _mixed_thermal(problem, ratios, material_radioactive_heat; T)
            end
        end
    end
    sync_owned_cells!(ρ)
    sync_owned_cells!(Cp)
    sync_owned_cells!(k)
    sync_owned_cells!(H)
    return ρ, Cp, k, H, h
end

function _mixed_thermal(problem, ratios, getter; kwargs...)
    acc = 0.0
    for i in eachindex(ratios)
        ratios[i] <= 0 && continue
        acc += ratios[i] * getter(problem.materials[i]; kwargs...)
    end
    return acc
end

function _mixed_thermal_harmonic(problem, ratios, getter; kwargs...)
    values = [getter(problem.materials[i]; kwargs...) for i in eachindex(ratios)]
    return _harmonic_mix(ratios, values)
end

"""
    solve_temperature!(problem)

Advance temperature by one implicit Euler step with the current velocity.
Owned cells assemble the Q1 SUPG operator; PETSc factors the nonsymmetric
system with LU.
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
    u = problem.uh
    if u === nothing
        D = num_cell_dims(problem.model)
        u = interpolate_everywhere(
            _ -> VectorValue(ntuple(_ -> 0.0, D)...), problem.trial[1],
        )
    end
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
    thermal.Th = _solve_temperature_petsc!(problem, a, l)
    thermal.T_old = copy(get_free_dof_values(thermal.Th))
    _sample_temperature!(problem)
    problem.markers === nothing ? refresh_density!(problem) : refresh_marker_quadrature!(problem)
    refresh_rheology!(problem)
    return thermal.Th
end

function _temperature_cells(problem, a, l)
    thermal = problem.thermal
    T = get_trial_fe_basis(thermal.trial)
    s = get_fe_basis(thermal.test)
    return collect_cell_matrix_and_vector(
        thermal.trial, thermal.test, a(T, s), l(s), zero(thermal.trial),
    )
end

function _temperature_key(problem, data)
    matvec, matonly, veconly = data
    return (
        objectid(problem.thermal.trial),
        _domain_lengths(matvec),
        _domain_lengths(matonly),
        length(veconly[1]),
        num_free_dofs(problem.thermal.trial),
    )
end

function drop_temperature_cache!(problem)
    cache = pop!(_TCACHES, problem, nothing)
    cache === nothing || _destroy_temperature_cache!(cache)
    return nothing
end

function _destroy_temperature_cache!(cache)
    cache.ksp === nothing || PETSc.destroy!(cache.ksp)
    for field in (:A, :b, :x)
        obj = getfield(cache, field)
        obj === nothing || PETSc.destroy!(obj)
        setfield!(cache, field, nothing)
    end
    cache.ksp = nothing
    return nothing
end

function _temperature_cache!(problem, data)
    key = _temperature_key(problem, data)
    cached = get(_TCACHES, problem, nothing)
    if cached !== nothing && cached.key == key
        return cached
    end
    drop_temperature_cache!(problem)
    lib = _petsc_lib()
    comm = MPI.COMM_WORLD
    n = num_free_dofs(problem.thermal.trial)
    _, nloc = _split(n)
    A = _aij(lib, comm, nloc, n)
    b = _vec(lib, comm, n, nloc)
    x = _vec(lib, comm, n, nloc)
    # SUPG advection makes the energy matrix nonsymmetric, so the block is
    # factored with a nonsymmetric LU. MUMPS covers the multi-rank case.
    solver = MPI.Comm_size(comm) == 1 ? "petsc" : "mumps"
    ksp = PETSc.KSP(A;
        options_at = :first_solve,
        ksp_type = "preonly",
        pc_type = "lu",
        pc_factor_mat_solver_type = solver,
    )
    cache = ThermalCache(key, A, b, x, ksp, CooMat(), CooVec(), false)
    _TCACHES[problem] = cache
    return cache
end

function _scatter_temperature!(cache, data)
    refill = cache.numeric
    if refill
        _arm_values!(cache.cooA)
        _arm_values!(cache.cooB)
    else
        _arm_pattern!(cache.cooA)
        _arm_pattern!(cache.cooB)
    end
    _scatter_stokes!(cache.cooA, cache.cooB, data)
    _pad!(cache.cooA)
    _pad!(cache.cooB)
    if !refill
        lib = _petsc_lib()
        PETSc.set_preallocation_coo!(cache.A, cache.cooA.I, cache.cooA.J)
        PETSc.LibPETSc.VecSetPreallocationCOO(
            lib, cache.b, PETSc.LibPETSc.PetscCount(length(cache.cooB.I)), copy(cache.cooB.I),
        )
    end
    lib = _petsc_lib()
    if refill
        PETSc.LibPETSc.MatZeroEntries(lib, cache.A)
        PETSc.LibPETSc.VecZeroEntries(lib, cache.b)
    end
    mode = PETSc.LibPETSc.ADD_VALUES
    PETSc.set_values_coo!(cache.A, cache.cooA.V; mode)
    PETSc.LibPETSc.VecSetValuesCOO(lib, cache.b, cache.cooB.V, mode)
    cache.numeric = true
    return cache
end

function _solve_temperature_petsc!(problem, a, l)
    data = _temperature_cells(problem, a, l)
    cache = _temperature_cache!(problem, data)
    _scatter_temperature!(cache, data)
    copyto!(cache.x, get_free_dof_values(problem.thermal.Th))
    PETSc.solve!(cache.x, cache.ksp, cache.b)
    buffer = temperature_buffer!(problem, num_free_dofs(problem.thermal.trial))
    gather_petsc_vec!(buffer, cache.x)
    return FEFunction(problem.thermal.trial, buffer)
end

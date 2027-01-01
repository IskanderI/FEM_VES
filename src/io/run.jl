"""
    run_setup(path)
    run_setup(setup)

Run one setup file. `mode` selects the solver:
- `monolithic`: one FEM_VES mesh
- `nested`: FEM_VES frame and FEM_VES inner block
- `justrelax`: FEM_VES frame and JustRelax inner block

JustRelax mode needs `using JustRelax` in the same session.
"""
function run_setup(path::AbstractString)
    return run_setup(read_setup(path))
end

function run_setup(setup)
    out = _ensure_output(setup)
    logpath = joinpath(out, "run.log")
    open(logpath, "w") do log
        _log_line(log, "setup $(setup.path)")
        _log_line(log, "problem $(setup.problem)  mode $(setup.mode)  dimension $(setup.dimension)")
        result = _dispatch_setup(setup, log)
        _log_line(log, "wrote $(setup.output)")
        return result
    end
end

function _dispatch_setup(setup, log)
    if setup.problem == "shear_band"
        return _run_shear_band(setup, log)
    elseif setup.problem == "rectangle"
        setup.mode == "justrelax" &&
            throw(ArgumentError("rectangle JustRelax coupling is the rotated viscous case; use problem = \"rotated\""))
        return _run_rectangle(setup, log)
    elseif setup.problem == "rotated"
        return _run_rotated(setup, log)
    elseif setup.problem == "brick"
        return _run_brick(setup, log)
    elseif setup.problem == "prism"
        return _run_prism(setup, log)
    elseif setup.problem == "sinking_inclusion"
        setup.mode == "monolithic" ||
            throw(ArgumentError("sinking_inclusion currently runs in monolithic mode"))
        return _run_sinking(setup, log)
    elseif setup.problem == "simple_shear"
        setup.mode == "monolithic" ||
            throw(ArgumentError("simple_shear currently runs in monolithic mode"))
        return _run_simple_shear(setup, log)
    elseif setup.problem == "thermal_convection"
        setup.mode == "monolithic" ||
            throw(ArgumentError("thermal_convection currently runs in monolithic mode"))
        return _run_thermal_convection(setup, log)
    elseif setup.problem == "subduction"
        setup.mode == "monolithic" ||
            throw(ArgumentError("subduction currently runs in monolithic mode"))
        return _run_subduction(setup, log)
    end
    throw(ArgumentError("unknown problem $(setup.problem)"))
end

function _run_shear_band(setup, log)
    n = setup.n
    steps = setup.steps
    vtk = joinpath(setup.output, "vtk")
    if setup.mode == "monolithic"
        problem = shear_band(; n = n, dimension = setup.dimension, markers = setup_markers(setup))
        wall = 0.0
        for step in 1:steps
            wall += @elapsed solve_stokes!(problem; picard_stol = 5.0e-5, picard_maxit = 400)
            rows = _shear_cell_rows(problem)
            _log_line(
                log,
                @sprintf(
                    "shear band step %d  t=%.2f  tauII %.4f … %.4f  epsII %.4f … %.4f",
                    step, 0.25 * step,
                    minimum(row.tauII for row in rows), maximum(row.tauII for row in rows),
                    minimum(row.epsII for row in rows), maximum(row.epsII for row in rows),
                ),
            )
        end
        _log_line(log, @sprintf("monolithic wall %.3f s", wall))
        _write_velocity_vtk(problem, joinpath(vtk, "monolithic"))
        _write_marker_vtk(problem, joinpath(vtk, "markers"))
        return (; problem, wall)
    elseif setup.mode == "nested"
        coupling = if setup.dimension == 2
            solve_shear_band_coupling(;
                n = n,
                x = _setup_limits(setup, "x", (0.25, 0.75)),
                y = _setup_limits(setup, "y", (0.25, 0.75)),
                steps = steps,
                maxiter = _setup_int(setup, "maxiter", 60),
                ω = _setup_float(setup, "omega", 0.5),
                verbose = setup.verbose,
                markers = setup_markers(setup),
            )
        else
            solve_shear_band_coupling_3d(;
                n = n,
                x = _setup_limits(setup, "x", (0.25, 0.75)),
                y = _setup_limits(setup, "y", (0.25, 0.75)),
                z = _setup_limits(setup, "z", (0.25, 0.75)),
                steps = steps,
                maxiter = _setup_int(setup, "maxiter", 60),
                ω = _setup_float(setup, "omega", 0.5),
                verbose = setup.verbose,
                markers = setup_markers(setup),
            )
        end
        mono = _shear_cell_rows(coupling.monolithic)
        outer = _shear_cell_rows(coupling.outer)
        inner = _shear_cell_rows(coupling.inner)
        _log_line(log, @sprintf("monolithic wall %.3f s", coupling.monolithic_s))
        _log_line(log, @sprintf("coupled wall %.3f s", coupling.coupled_s))
        _log_line(log, @sprintf("coupled / monolithic %.2f", coupling.coupled_s / max(coupling.monolithic_s, eps())))
        _log_line(log, @sprintf("iterations %s", coupling.step_iterations))
        _log_line(log, @sprintf("velocity error %s", coupling.step_error))
        _log_line(log, @sprintf("outer epsII corr %.4f", _corr_rows(mono, outer)))
        _log_line(log, @sprintf("inner epsII corr %.4f", _corr_rows(mono, inner)))
        _write_velocity_vtk(coupling.monolithic, joinpath(vtk, "monolithic"))
        _write_velocity_vtk(coupling.outer, joinpath(vtk, "outer"))
        _write_velocity_vtk(coupling.inner, joinpath(vtk, "inner"))
        _write_marker_vtk(coupling.monolithic, joinpath(vtk, "markers_monolithic"))
        _write_marker_vtk(coupling.outer, joinpath(vtk, "markers"))
        return coupling
    elseif setup.mode == "justrelax"
        return solve_justrelax_shear_band(;
            n = n,
            dimension = setup.dimension,
            steps = steps,
            maxiter = _setup_int(setup, "maxiter", 60),
            ω = _setup_float(setup, "omega", 0.5),
            ninner = _setup_int(setup, "ninner", n ÷ 2),
            output = setup.output,
            verbose = setup.verbose,
            log,
            markers = setup_markers(setup),
        )
    end
    throw(ArgumentError("unknown shear_band mode $(setup.mode)"))
end

function _run_rectangle(setup, log)
    markers = setup_markers(setup)
    if setup.mode == "monolithic"
        n = setup.n
        materials = _rectangle_materials()
        x = _setup_limits(setup, "x", (0.25, 0.75))
        y = _setup_limits(setup, "y", (0.375, 0.625))
        model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
        inside(point) = x[1] < point[1] < x[2] && y[1] < point[2] < y[2] ? 2 : 1
        problem = StokesProblem(
            model, materials, inside, _ -> VectorValue(0.0, 0.0);
            dt = 1.0, degree = 4, markers = markers,
        )
        wall = 0.0
        for _ in 1:setup.steps
            wall += @elapsed solve_stokes!(problem)
        end
        center = sample_velocity(problem, (0.5, 0.5))
        _log_line(log, @sprintf("monolithic wall %.3f s  center Vy %.6e", wall, center[2]))
        _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
        _write_marker_vtk(problem, joinpath(setup.output, "vtk", "markers"))
        return (; problem, wall)
    end
    coupling = solve_rectangle_coupling(;
        n = setup.n,
        x = _setup_limits(setup, "x", (0.25, 0.75)),
        y = _setup_limits(setup, "y", (0.375, 0.625)),
        maxiter = _setup_int(setup, "maxiter", 25),
        ω = _setup_float(setup, "omega", 0.5),
        verbose = setup.verbose,
        markers,
        steps = setup.steps,
    )
    _log_line(log, @sprintf("iterations %d  |ΔV|/|V| %.3e", coupling.iterations, coupling.velocity_error))
    _write_velocity_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "monolithic"))
    _write_velocity_vtk(coupling.outer, joinpath(setup.output, "vtk", "outer"))
    _write_velocity_vtk(coupling.inner, joinpath(setup.output, "vtk", "inner"))
    _write_marker_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "markers_monolithic"))
    _write_marker_vtk(coupling.outer, joinpath(setup.output, "vtk", "markers"))
    return coupling
end

function _run_rotated(setup, log)
    nξ = _setup_int(setup, "nξ", 8)
    nη = _setup_int(setup, "nη", 4)
    n_out = _setup_int(setup, "n_out", 3)
    angle = _setup_float(setup, "angle", 45.0)
    if setup.mode == "monolithic"
        inclusion = rotated_inclusion(; nξ, nη, n_out, angle)
        wall = @elapsed solve_stokes!(inclusion)
        _log_line(log, @sprintf("monolithic wall %.3f s", wall))
        _write_velocity_vtk(inclusion, joinpath(setup.output, "vtk", "monolithic"))
        return (; problem = inclusion, wall)
    elseif setup.mode == "nested"
        coupling = solve_rotated_coupling(;
            nξ, nη, n_out, angle,
            maxiter = _setup_int(setup, "maxiter", 25),
            ω = _setup_float(setup, "omega", 0.5),
            verbose = setup.verbose,
        )
        _log_line(log, @sprintf("iterations %d  |ΔV|/|V| %.3e", coupling.iterations, coupling.velocity_error))
        _write_velocity_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "monolithic"))
        _write_velocity_vtk(coupling.outer, joinpath(setup.output, "vtk", "outer"))
        _write_velocity_vtk(coupling.inner, joinpath(setup.output, "vtk", "inner"))
        return coupling
    end
    return couple_justrelax_rotated(;
        nξ, nη, n_out, angle,
        maxiter = _setup_int(setup, "maxiter", 25),
        ω = _setup_float(setup, "omega", 0.5),
        verbose = setup.verbose,
        log,
    )
end

function _run_brick(setup, log)
    n = setup.n
    markers = setup_markers(setup)
    if setup.mode == "monolithic"
        split = brick_split(n)
        materials = _rectangle_materials()
        inside(point) = in_brick(point, split.box) ? 2 : 1
        problem = StokesProblem(
            split.model, materials, inside, _ -> VectorValue(0.0, 0.0, 0.0);
            dt = 1.0, degree = 4, markers = markers,
        )
        wall = 0.0
        for _ in 1:setup.steps
            wall += @elapsed solve_stokes!(problem)
        end
        center = sample_velocity(problem, (0.5, 0.5, 0.5))
        _log_line(log, @sprintf("monolithic wall %.3f s  center Vz %.6e", wall, center[3]))
        _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
        _write_marker_vtk(problem, joinpath(setup.output, "vtk", "markers"))
        return (; problem, wall)
    elseif setup.mode == "nested"
        coupling = solve_brick_coupling(;
            n,
            maxiter = _setup_int(setup, "maxiter", 20),
            ω = _setup_float(setup, "omega", 0.5),
            verbose = setup.verbose,
            markers,
            steps = setup.steps,
        )
        _log_line(log, @sprintf("iterations %d  |ΔV|/|V| %.3e", coupling.iterations, coupling.velocity_error))
        _write_velocity_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "monolithic"))
        _write_velocity_vtk(coupling.outer, joinpath(setup.output, "vtk", "outer"))
        _write_velocity_vtk(coupling.inner, joinpath(setup.output, "vtk", "inner"))
        _write_marker_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "markers_monolithic"))
        _write_marker_vtk(coupling.outer, joinpath(setup.output, "vtk", "markers"))
        return coupling
    end
    return couple_justrelax_brick(;
        n,
        maxiter = _setup_int(setup, "maxiter", 20),
        ω = _setup_float(setup, "omega", 0.5),
        verbose = setup.verbose,
        log,
    )
end

function _run_prism(setup, log)
    nξ = _setup_int(setup, "nξ", 4)
    nη = _setup_int(setup, "nη", 2)
    n_out = _setup_int(setup, "n_out", 2)
    n_strike = _setup_int(setup, "n_strike", 2)
    angle = _setup_float(setup, "angle", 45.0)
    if setup.mode == "nested" || setup.mode == "monolithic"
        coupling = solve_prism_coupling(;
            nξ, nη, n_out, n_strike, angle,
            maxiter = setup.mode == "monolithic" ? 1 : _setup_int(setup, "maxiter", 20),
            ω = _setup_float(setup, "omega", 0.5),
            verbose = setup.verbose,
        )
        if setup.mode == "monolithic"
            _log_line(log, "prism monolithic uses the nested reference mesh")
            _write_velocity_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "monolithic"))
            return (; problem = coupling.monolithic)
        end
        _log_line(log, @sprintf("iterations %d  |ΔV|/|V| %.3e", coupling.iterations, coupling.velocity_error))
        _write_velocity_vtk(coupling.monolithic, joinpath(setup.output, "vtk", "monolithic"))
        _write_velocity_vtk(coupling.outer, joinpath(setup.output, "vtk", "outer"))
        _write_velocity_vtk(coupling.inner, joinpath(setup.output, "vtk", "inner"))
        return coupling
    end
    return couple_justrelax_prism(;
        nξ = _setup_int(setup, "nξ", 8),
        nη = _setup_int(setup, "nη", 4),
        n_out = _setup_int(setup, "n_out", 3),
        n_strike = _setup_int(setup, "n_strike", 4),
        angle,
        maxiter = _setup_int(setup, "maxiter", 20),
        ω = _setup_float(setup, "omega", 0.5),
        verbose = setup.verbose,
        log,
    )
end

function _run_sinking(setup, log)
    problem = sinking_inclusion(; n = setup.n, markers = setup_markers(setup))
    wall = 0.0
    for _ in 1:setup.steps
        wall += @elapsed solve_stokes!(problem)
    end
    vy = sample_velocity(problem, (0.5, 0.5))[2]
    _log_line(log, @sprintf("sinking inclusion n=%d  wall %.3f s  center Vy %.6e", setup.n, wall, vy))
    _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
    _write_marker_vtk(problem, joinpath(setup.output, "vtk", "markers"))
    if problem.markers !== nothing
        centroid = marker_centroid(problem.markers, 2)
        _log_line(log, @sprintf("marker inclusion centroid %.6e %.6e", centroid[1], centroid[2]))
    end
    return (; problem, wall)
end

function _run_simple_shear(setup, log)
    problem = maxwell_simple_shear(; n = setup.n, dt = setup.dt)
    for _ in 1:setup.steps
        solve_stokes!(problem)
    end
    stress = mean_stress(problem, 1, 2)
    _log_line(log, @sprintf("simple shear  τ_xy %.6e", stress))
    _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
    return (; problem, stress)
end

function _convection_material()
    return SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 3300.0, α = 3.0e-5, β = 0.0, T0 = 1600.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology((
            DislocationCreep(;
                n = 3.5, A = 1.0e-16, E = 530.0e3, V = 15.0e-6, Apparatus = Invariant,
            ),
            DiffusionCreep(;
                n = 1.0, A = 1.0e-20, E = 375.0e3, V = 6.0e-6, d = 1.0e-3, Apparatus = Invariant,
            ),
        )),
        Conductivity = ConstantConductivity(; k = 3.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1050.0),
    )
end

function _run_thermal_convection(setup, log)
    n = setup.n
    width = Float64(get(setup.mesh, "width", 1.0e6))
    height = Float64(get(setup.mesh, "height", 1.0e6))
    model = cartesian_box((0.0, width, 0.0, height), (n, n))
    tags, masks = tag_box_free_slip!(model)
    temperature = setup_temperature(setup)
    temperature === nothing && (temperature = (;
        initial = x -> 1600.0 - 500.0 * (x[2] / height) + 20.0 * cos(2π * x[1] / width),
        dirichlet = x -> 1600.0 - 500.0 * (x[2] / height),
    ))
    problem = StokesProblem(
        model, (_convection_material(),), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = setup.dt,
        dirichlet_tags = tags,
        dirichlet_masks = masks,
        viscosity_cutoff = setup_viscosity_cutoff(setup) == (-Inf, Inf) ?
            (1.0e18, 1.0e26) : setup_viscosity_cutoff(setup),
        T_ref = setup_T_ref(setup),
        temperature = (; temperature..., tags),
    )
    wall = 0.0
    for step in 1:setup.steps
        wall += @elapsed solve_stokes!(problem; velocity_pc = setup_velocity_pc(setup))
        vy = sample_velocity(problem, (0.5 * width, 0.5 * height))[2]
        Tmid = problem.thermal.Th(VectorValue(0.5 * width, 0.5 * height))
        _log_line(log, @sprintf("convection step %d  Vy %.3e  Tmid %.1f", step, vy, Tmid))
    end
    _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
    return (; problem, wall)
end

function _run_subduction(setup, log)
    live = Bool(get(setup.physics, "live", false))
    packed = subduction_problem(;
        dt_years = setup.dt,
        markers = setup_markers(setup),
        ale = Bool(get(setup.physics, "ale", true)),
        live,
        temperature = Bool(get(setup.physics, "temperature", live)),
    )
    problem = packed.problem
    wall = 0.0
    for step in 1:setup.steps
        wall += @elapsed solve_stokes!(problem; velocity_pc = setup_velocity_pc(setup), picard_maxit = 80)
        _log_line(log, @sprintf("subduction step %d  live %s", step, live))
    end
    _write_velocity_vtk(problem, joinpath(setup.output, "vtk", "monolithic"))
    _write_marker_vtk(problem, joinpath(setup.output, "vtk", "markers"))
    return (; problem, wall, viscosity = packed.viscosity)
end

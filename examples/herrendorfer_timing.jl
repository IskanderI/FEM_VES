# Ten Herrendörfer steps on a uniform 150×150-cell mesh.
#
#   julia --project=. examples/herrendorfer_timing.jl julia
#   julia --project=. examples/herrendorfer_timing.jl petsc
#
# 150 is the number of cells on each side, not a length in metres.
# The domain is 150 km × 150 km, so each cell is 1000 m. Wf = 1000 m.
# Both backends invert the velocity block and precondition pressure with the
# viscosity-weighted mass matrix. PETSc writes -log_view.

include("herrendorfer_simple_shear.jl")

const N_CELLS = 150
const N_STEPS = 10

function _add_timer!(total::StokesTimer, step::StokesTimer)
    total.assembly += step.assembly
    total.linear_solve += step.linear_solve
    total.refresh += step.refresh
    total.stress += step.stress
    total.gc += step.gc
    total.picard += step.picard
    total.linear_solves += step.linear_solves
    return total
end

function _say(io, text)
    println(io, text)
    println(text)
    flush(io)
    flush(stdout)
    return nothing
end

function _timer_line(label, seconds, timer::StokesTimer)
    accounted = timer.assembly + timer.linear_solve + timer.refresh + timer.stress + timer.gc
    other = seconds - accounted
    return @sprintf(
        "%s  wall %.3f s  assembly %.3f s  solve %.3f s  refresh %.3f s  stress %.3f s  gc %.3f s  other %.3f s  picard %d  linear %d",
        label, seconds, timer.assembly, timer.linear_solve, timer.refresh, timer.stress, timer.gc,
        other, timer.picard, timer.linear_solves,
    )
end

function run_timing(backend::Symbol)
    backend === :julia || backend === :petsc || error("backend must be julia or petsc")
    directory = joinpath(dirname(@__DIR__), "..", "compare_herrendorfer_timing_$(backend)")
    mkpath(directory)
    log_path = joinpath(directory, "timings.txt")
    petsc_log = joinpath(directory, "petsc_log_view.txt")
    log = open(log_path, "w")
    wall = 0.0
    try
        wall = @elapsed begin
            mesh_s = @elapsed problem = herrendorfer_simple_shear(;
                n = N_CELLS, inertia = true, dt = 500.0, degree = 2, Wf = 1000.0,
            )
            y_edges = _vertical_edges(problem.model)
            dy = diff(y_edges)
            x_nodes = unique(map(point -> point[1], vec(collect(get_node_coordinates(problem.model)))))
            dx = diff(sort!(x_nodes))
            nx = length(dx)
            ny = length(dy)
            nx == N_CELLS && ny == N_CELLS || error("expected $(N_CELLS)×$(N_CELLS) cells, got $(nx)×$(ny)")
            _say(
                log,
                @sprintf(
                    "backend %s   %d × %d cells   cell size %.6g m × %.6g m   Wf = 1000 m   steps %d   rtol 1e-2",
                    backend, nx, ny, dx[1], dy[1], N_STEPS,
                ),
            )
            _say(log, @sprintf("mesh %.3f s", mesh_s))
            sample0 = fault_probe(problem, PROBE[1], PROBE[2])
            csv = open_probe_csv(
                joinpath(directory, "probe_x-50000_y-75000.csv"),
                sample0.point[1], sample0.point[2],
            )
            total = StokesTimer()
            steps_wall = 0.0
            t = 0.0
            try
                write_probe!(csv, problem, sample0, t, 0.0, mesh_s)
                for step in 1:N_STEPS
                    dt_used = problem.dt
                    step_timer = StokesTimer()
                    step_s = @elapsed solve_stokes!(
                        problem;
                        backend = backend,
                        timer = step_timer,
                        rtol = 1.0e-2,
                        petsc_log_view = backend === :petsc,
                        petsc_log_file = backend === :petsc ? petsc_log : nothing,
                    )
                    t += dt_used
                    steps_wall += step_s
                    _add_timer!(total, step_timer)
                    sample = fault_probe(problem, PROBE[1], PROBE[2])
                    probe_s = @elapsed write_probe!(csv, problem, sample, t, dt_used, step_s)
                    adapt_s = @elapsed adapt_rate_state_dt!(problem)
                    _say(log, _timer_line(@sprintf("step %d", step), step_s, step_timer))
                    _say(
                        log,
                        @sprintf(
                            "    probe %.3f s  adapt %.3f s  t=%.6g  dt=%.6g  dt_next=%.6g  τxy=%.6g  Ω=%.6g  Vp_max=%.6g",
                            probe_s, adapt_s, t, dt_used, problem.dt,
                            sample.τ[1, 2], sample.Ω, problem.Vp_max,
                        ),
                    )
                end
            finally
                close(csv)
            end
            _say(log, @sprintf("mesh %.3f s", mesh_s))
            _say(log, _timer_line("all steps", steps_wall, total))
        end
        _say(log, @sprintf("total runtime %.3f s   directory %s", wall, directory))
        backend === :petsc && _say(log, "PETSc -log_view file $petsc_log")
    finally
        close(log)
    end
    return directory
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/herrendorfer_timing.jl julia|petsc")
    run_timing(Symbol(ARGS[1]))
end

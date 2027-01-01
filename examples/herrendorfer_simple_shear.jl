# Herrendörfer viscoelastic simple shear, GeoParams rate-and-state.
#
#   mpiexecjl --project=. -n 2 julia --project=. --startup-file=no examples/herrendorfer_simple_shear.jl
#
# Default launch: 300×300 cells (500 m), fault width 1000 m, integrated to 3e9 s.
# The fault phase is the single cell above y = -75 km.
# Each cell keeps one rate-and-state, so the fault row has one state per column.
# The Schur pressure iteration stops at a relative residual of 1e-2.
# The time step follows the JustRelax driver (LaMEM healing, weakening and
# slip Courant limits, clamped to [0.1, 1e8] s). A probe CSV is written every
# step. VTK frames are written every 10 steps. Terminal timings print every step.

using FEM_VES
using GeoParams
using Gridap
using Gridap.Geometry: get_node_coordinates
using MPI
using Printf

# File output is replicated. One rank writes it.
_root() = MPI.Comm_rank(MPI.COMM_WORLD) == 0

const PROBE = (-50.0e3, -75.0e3)
const OUTPUT = joinpath(dirname(@__DIR__), "..", "compare_herrendorfer_300")

"Sorted vertical node coordinates."
function _vertical_edges(model)
    nodes = vec(collect(get_node_coordinates(model)))
    ys = unique(map(point -> point[2], nodes))
    sort!(ys)
    return ys
end

"Nearest fault quadrature point to (x, y)."
function fault_probe(problem, x, y)
    best = Inf
    found = (1, 1)
    for cell in eachindex(problem.coords)
        for q in eachindex(problem.coords[cell])
            point = problem.coords[cell][q]
            problem.phase_at(point) == 2 || continue
            distance = (point[1] - x)^2 + (point[2] - y)^2
            if distance < best
                best = distance
                found = (cell, q)
            end
        end
    end
    cell, q = found
    point = problem.coords[cell][q]
    return (;
        cell, q, point,
        τ = problem.τ[cell][q],
        Ω = problem.Ω_q[cell][q],
        b = problem.b_q[cell][q],
        Vp = problem.Vp_q[cell][q],
        η = problem.η_q[cell][q],
    )
end

function cell_means(problem)
    n = length(problem.τ)
    τxy = Vector{Float64}(undef, n)
    omega = Vector{Float64}(undef, n)
    slip = Vector{Float64}(undef, n)
    phase = Vector{Float64}(undef, n)
    state = Vector{Float64}(undef, n)
    a_eff = Vector{Float64}(undef, n)
    b_eff = Vector{Float64}(undef, n)
    eta = Vector{Float64}(undef, n)
    eta_v = Vector{Float64}(undef, n)
    law = rate_state_element(problem.composites[2])
    L = float(law.L.val)
    V0 = float(law.V₀.val)
    for cell in 1:n
        values = problem.τ[cell]
        nq = length(values)
        τxy[cell] = sum(value -> value[1, 2], values) / nq
        omega[cell] = sum(problem.Ω_q[cell]) / nq
        slip[cell] = sum(problem.Vp_q[cell]) / nq
        phase[cell] = problem.phase_at(problem.coords[cell][1])
        state[cell] = sum(Ω -> (L / V0) * exp(Ω), problem.Ω_q[cell]) / nq
        a_eff[cell] = 0.011
        b_eff[cell] = sum(problem.b_q[cell]) / nq
        eta[cell] = sum(problem.η_q[cell]) / nq
        eta_v[cell] = sum(q -> _creep_from_effective(problem, cell, q), 1:nq) / nq
    end
    return (; τxy, omega, slip, phase, state, a_eff, b_eff, eta, eta_v)
end

function _creep_from_effective(problem, cell, q)
    η_ve = problem.η_q[cell][q]
    problem.uh === nothing && return 5.0e26
    G = problem.phases[problem.phase_at(problem.coords[cell][q])].G
    denom = G * problem.dt - η_ve
    denom > 0 || return η_ve
    return clamp(η_ve * G * problem.dt / denom, problem.η_min, problem.η_max)
end

"One value per cell, in cell order. Cartesian DG0 dofs follow that order."
function dg0(model, values)
    space = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    length(values) == num_free_dofs(space) || error(
        "DG0 field has $(num_free_dofs(space)) dofs and $(length(values)) cell values",
    )
    return FEFunction(space, values)
end

function write_frame(problem, path; dt = problem.dt, u_old = problem.u_previous)
    _root() || return ""
    fields = cell_means(problem)
    velocity = if problem.uh === nothing
        CellField(problem.Ω) do x
            return VectorValue(0.0, 0.0)
        end
    else
        problem.uh
    end
    pressure = if problem.ph === nothing
        CellField(problem.Ω) do x
            return 0.0
        end
    else
        problem.ph
    end
    vtk = problem.uh === nothing ? Dict{String, Any}() : fem_vtk_fields(problem; velocity)
    residual = stokes_residual_fields(problem; dt, u_old)
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "phase" => dg0(problem.model, fields.phase),
            "phase_cell" => dg0(problem.model, fields.phase),
            "tau_xy" => dg0(problem.model, fields.τxy),
            "eta_v" => dg0(problem.model, fields.eta_v),
            "eta" => dg0(problem.model, fields.eta),
            "Omega" => dg0(problem.model, fields.omega),
            "state" => dg0(problem.model, fields.state),
            "Vp" => dg0(problem.model, fields.slip),
            "a_eff" => dg0(problem.model, fields.a_eff),
            "b_eff" => dg0(problem.model, fields.b_eff),
            "velocity" => velocity,
            "P" => pressure,
            "j2_dev_stress" => haskey(vtk, "tauII") ? vtk["tauII"] : dg0(problem.model, abs.(fields.τxy)),
            "j2_strain_rate" => haskey(vtk, "epsII") ? vtk["epsII"] : dg0(problem.model, zeros(length(fields.τxy))),
            "div_u" => residual.div_u,
            "div_u_cell" => residual.div_u_cell,
            "res_v" => residual.res_v,
            "res_p" => residual.res_p,
            "res_v_norm" => residual.res_v_norm,
        ),
    )
    if problem.uh !== nothing
        @printf(
            "  residual  ||div u||_L2=%.6g  ||res_v||_L2=%.6g  ||res_p||_L2=%.6g\n",
            residual.div_l2, residual.res_v_l2, residual.res_p_l2,
        )
        flush(stdout)
    end
    return path * ".vtu"
end

"Algebraic Stokes residual and continuity residual of the solved velocity and pressure."
function stokes_residual_fields(problem; dt = problem.dt, u_old = problem.u_previous)
    zero_v = CellField(problem.Ω) do x
        return VectorValue(0.0, 0.0)
    end
    zero_s = CellField(problem.Ω) do x
        return 0.0
    end
    n = length(problem.τ)
    if problem.uh === nothing || problem.ph === nothing
        return (;
            div_u = zero_s, div_u_cell = dg0(problem.model, zeros(n)),
            res_v = zero_v, res_p = zero_s, res_v_norm = zero_s,
            div_l2 = 0.0, res_v_l2 = 0.0, res_p_l2 = 0.0,
        )
    end
    # After `solve_stokes!` the stored viscosity is the one used by the last
    # rate-and-state update, and `τ_rhs` is still the history of that step.
    # `u_previous` and `dt` have already moved on, so restore the solved values.
    dt_now = problem.dt
    u_now = problem.u_previous
    problem.dt = float(dt)
    problem.u_previous = u_old
    try
        a, rhs = FEM_VES.stokes_forms(problem)
        free = zeros(num_free_dofs(problem.trial))
        u = get_free_dof_values(problem.uh)
        p = get_free_dof_values(problem.ph)
        copyto!(view(free, 1:length(u)), u)
        copyto!(view(free, length(u) + 1:length(u) + length(p)), p)
        xh = FEFunction(problem.trial, free)
        r = assemble_vector(problem.test) do v
            return a(xh, v) - rhs(v)
        end
        rvals = collect(Float64, r)
        nu = num_free_dofs(problem.trial[1])
        res_v = FEFunction(problem.test[1], rvals[1:nu])
        res_p = FEFunction(problem.test[2], rvals[(nu + 1):end])
        div_u = ∇ ⋅ problem.uh
        div_q = collect(div_u(problem.points))
        div_cell = [sum(values) / length(values) for values in div_q]
        return (;
            div_u,
            div_u_cell = dg0(problem.model, div_cell),
            res_v,
            res_p,
            res_v_norm = Operation(v -> sqrt(v ⋅ v))(res_v),
            div_l2 = sqrt(sum(∫(div_u * div_u) * problem.dΩ)),
            res_v_l2 = sqrt(sum(abs2, rvals[1:nu])),
            res_p_l2 = sqrt(sum(abs2, rvals[(nu + 1):end])),
        )
    finally
        problem.dt = dt_now
        problem.u_previous = u_now
    end
end

function write_pvd(path, frames)
    _root() || return path
    open(path, "w") do io
        println(io, """<?xml version="1.0"?>""")
        println(io, """<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">""")
        println(io, "  <Collection>")
        for (time, file) in frames
            println(io, """    <DataSet timestep="$(time)" group="" part="0" file="$(file)"/>""")
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return path
end

function open_probe_csv(path, x, y)
    _root() || return nothing
    io = open(path, "w")
    println(
        io,
        "Time,x_m,y_m,z_m,Vx,Vy,shear_stress,Vp,Omega,a_eff,b_eff,eta_v,P",
    )
    flush(io)
    println("probe CSV → $path  at ($(x), $(y))")
    return io
end

function write_probe!(io, problem, sample, t, dt, step_s)
    io === nothing && return nothing
    velocity = problem.uh === nothing ?
        VectorValue(0.0, 0.0) :
        sample_velocity(problem, (sample.point[1], sample.point[2]))
    pressure = problem.P_confining + (
        problem.ph === nothing ? 0.0 : sample_pressure(problem, (sample.point[1], sample.point[2]))
    )
    println(
        io,
        join(
            (
                t, sample.point[1], sample.point[2], 0.0,
                velocity[1], velocity[2], sample.τ[1, 2], sample.Vp, sample.Ω,
                0.011, sample.b, sample.η, pressure,
            ),
            ',',
        ),
    )
    flush(io)
    return nothing
end

"""
    run_herrendorfer(; n = 300, Wf = 1000, t_max = 3e9, vtk_every = 10, dt_max = 1e8)

Integrate to `t_max`. `adapt_rate_state_dt!` applies the JustRelax limits,
with the time step clamped to `dt_max`.
"""
function run_herrendorfer(;
        n::Integer = 300,
        Wf = 1000.0,
        t_max = 3.0e9,
        dt = 500.0,
        degree::Integer = 2,
        vtk_every::Integer = 10,
        print_every::Integer = 1,
        dt_max = 1.0e8,
        nsteps::Union{Nothing, Integer} = nothing,
        cell_ratio = nothing,
        h_fault = 1000.0,
        fault_cells::Integer = 2,
        fault_band::Integer = 0,
        h_max = 4000.0,
        ny_max::Integer = 100,
        directory = OUTPUT,
    )
    MPI.Init()
    _root() && mkpath(directory)
    MPI.Barrier(MPI.COMM_WORLD)
    mesh_s = @elapsed problem = herrendorfer_simple_shear(;
        n = n, inertia = true, dt = dt, degree = degree, Wf = Wf,
        cell_ratio = cell_ratio, h_fault = h_fault, fault_cells = fault_cells,
        fault_band = fault_band, h_max = h_max, ny_max = ny_max,
    )
    width = float(rate_state_element(problem.composites[2]).D.val)
    y_edges = _vertical_edges(problem.model)
    dy = diff(y_edges)
    _root() && @printf(
        "mesh %.3f s   ranks=%d  nx=%d  ny=%d  Δy=%.6g…%.6g m  Wf=%.6g m  dt=%.6g s  dt_max=%.6g s  t_max=%.6g s\n",
        mesh_s, MPI.Comm_size(MPI.COMM_WORLD), n, length(dy), minimum(dy), maximum(dy), width, problem.dt, dt_max, t_max,
    )
    frames = Tuple{Float64, String}[]
    vtk_dir = joinpath(directory, "vtk")
    _root() && mkpath(vtk_dir)
    pvd = joinpath(directory, basename(directory) * ".pvd")
    sample0 = fault_probe(problem, PROBE[1], PROBE[2])
    csv = open_probe_csv(
        joinpath(directory, "probe_x-50000_y-75000.csv"),
        sample0.point[1], sample0.point[2],
    )
    t = 0.0
    step = 0
    last_dt = problem.dt
    last_u_old = problem.u_previous
    try
        write_probe!(csv, problem, sample0, t, 0.0, mesh_s)
        frame = write_frame(problem, joinpath(vtk_dir, "frame_000000"))
        if _root()
            push!(frames, (t, relpath(frame, directory)))
            write_pvd(pvd, frames)
            println("VTK t=0 → $pvd")
        end
        MPI.Barrier(MPI.COMM_WORLD)
        while t < t_max && (nsteps === nothing || step < nsteps)
            dt_used = problem.dt
            u_old = problem.u_previous
            last_dt = dt_used
            last_u_old = u_old
            timer = StokesTimer()
            step_s = @elapsed solve_stokes!(problem; rtol = 1.0e-2, timer)
            t += dt_used
            step += 1
            sample = fault_probe(problem, PROBE[1], PROBE[2])
            if isfinite(problem.dt_rsf) && problem.dt_rsf > dt_max
                problem.dt_rsf = float(dt_max)
            end
            probe_s = @elapsed write_probe!(csv, problem, sample, t, dt_used, step_s)
            adapt_rate_state_dt!(problem; dt_max = dt_max)
            vtk_s = 0.0
            if rem(step, vtk_every) == 0
                vtk_s = @elapsed begin
                    frame = write_frame(
                        problem, joinpath(vtk_dir, @sprintf("frame_%06d", step));
                        dt = dt_used, u_old,
                    )
                    if _root()
                        push!(frames, (t, relpath(frame, directory)))
                        write_pvd(pvd, frames)
                    end
                    MPI.Barrier(MPI.COMM_WORLD)
                end
            end
            if _root() && (rem(step, print_every) == 0 || t >= t_max)
                # Picard reassembly and viscosity refresh sit inside the SNES
                # wall, so the solve time printed here is the remainder.
                solve_s = max(step_s - timer.assembly - timer.refresh - timer.stress, 0.0)
                @printf(
                    "step %d  wall %.3f s  assemble %.3f s  refresh %.3f s  solve %.3f s  stress %.3f s  vtk %.3f s  probe %.3f s  picard %d  t=%.6g  dt=%.6g  dt_next=%.6g  dt_rsf=%.6g  τxy=%.6g  Ω=%.6g  Vp=%.6g  Vp_max=%.6g\n",
                    step, step_s, timer.assembly, timer.refresh, solve_s, timer.stress,
                    vtk_s, probe_s, timer.picard, t, dt_used, problem.dt, problem.dt_rsf,
                    sample.τ[1, 2], sample.Ω, sample.Vp, problem.Vp_max,
                )
                flush(stdout)
            end
        end
        if step == 0 || rem(step, vtk_every) != 0
            frame = write_frame(
                problem, joinpath(vtk_dir, @sprintf("frame_%06d", step));
                dt = last_dt, u_old = last_u_old,
            )
            if _root()
                push!(frames, (t, relpath(frame, directory)))
                write_pvd(pvd, frames)
            end
            MPI.Barrier(MPI.COMM_WORLD)
        end
    finally
        csv === nothing || close(csv)
    end
    _root() && @printf("finished step %d  t=%.6g s  → %s\n", step, t, directory)
    return problem
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer()
end

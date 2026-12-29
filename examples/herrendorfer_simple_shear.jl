# Herrendörfer viscoelastic simple shear, GeoParams rate-and-state.
#
#   mpiexecjl --project=. -n 2 julia --project=. --startup-file=no examples/herrendorfer_simple_shear.jl
#
# Default launch: 300×300 cells (500 m), fault width 1000 m, integrated to 3e9 s.
# The fault phase is the single cell above y = -75 km.
# The Schur pressure iteration stops at a relative residual of 1e-2.
# The time step follows the JustRelax driver (LaMEM healing, weakening and
# slip Courant limits, clamped to [0.1, 1e8] s). A probe CSV is written every
# step. VTK frames are written every 20 steps.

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
    for cell in 1:n
        values = problem.τ[cell]
        nq = length(values)
        τxy[cell] = sum(value -> value[1, 2], values) / nq
        omega[cell] = sum(problem.Ω_q[cell]) / nq
        slip[cell] = sum(problem.Vp_q[cell]) / nq
        phase[cell] = problem.phase_at(problem.coords[cell][1])
    end
    return τxy, omega, slip, phase
end

"One value per cell, in cell order. Cartesian DG0 dofs follow that order."
function dg0(model, values)
    space = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    length(values) == num_free_dofs(space) || error(
        "DG0 field has $(num_free_dofs(space)) dofs and $(length(values)) cell values",
    )
    return FEFunction(space, values)
end

function write_frame(problem, path)
    _root() || return ""
    τxy, omega, slip, phase = cell_means(problem)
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
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "Velocity" => velocity,
            "Pressure" => pressure,
            "tau_xy" => dg0(problem.model, τxy),
            "strain_rate" => ε(velocity),
            "stress" => fem_vtk_fields(problem; velocity)["stress"],
            "Omega" => dg0(problem.model, omega),
            "Vp" => dg0(problem.model, slip),
            "phase" => dg0(problem.model, phase),
        ),
    )
    return basename(path) * ".vtu"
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
        "time,X,Y,Z,Vx,Vy,tau_xy,Vp,Omega,a_eff,b_eff,eta,P,dt,dt_rsf,step_s",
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
                0.011, sample.b, sample.η, pressure, dt, problem.dt_rsf, step_s,
            ),
            ',',
        ),
    )
    flush(io)
    return nothing
end

"""
    run_herrendorfer(; n = 300, Wf = 1000, t_max = 3e9, vtk_every = 20, dt_max = 1e8)

Integrate to `t_max`. `adapt_rate_state_dt!` applies the JustRelax limits,
with the time step clamped to `dt_max`.
"""
function run_herrendorfer(;
        n::Integer = 300,
        Wf = 1000.0,
        t_max = 3.0e9,
        dt = 500.0,
        degree::Integer = 2,
        vtk_every::Integer = 20,
        dt_max = 1.0e8,
        nsteps::Union{Nothing, Integer} = nothing,
        cell_ratio = nothing,
        h_fault = 1000.0,
        directory = OUTPUT,
    )
    MPI.Init()
    _root() && mkpath(directory)
    MPI.Barrier(MPI.COMM_WORLD)
    mesh_s = @elapsed problem = herrendorfer_simple_shear(;
        n = n, inertia = true, dt = dt, degree = degree, Wf = Wf,
        cell_ratio = cell_ratio, h_fault = h_fault,
    )
    width = float(rate_state_element(problem.composites[2]).D.val)
    y_edges = _vertical_edges(problem.model)
    dy = diff(y_edges)
    _root() && @printf(
        "mesh %.3f s   ranks=%d  nx=%d  ny=%d  Δy=%.6g…%.6g m  Wf=%.6g m  dt=%.6g s  dt_max=%.6g s  t_max=%.6g s\n",
        mesh_s, MPI.Comm_size(MPI.COMM_WORLD), n, length(dy), minimum(dy), maximum(dy), width, problem.dt, dt_max, t_max,
    )
    frames = Tuple{Float64, String}[]
    pvd = joinpath(directory, "herrendorfer.pvd")
    sample0 = fault_probe(problem, PROBE[1], PROBE[2])
    csv = open_probe_csv(
        joinpath(directory, "probe_x-50000_y-75000.csv"),
        sample0.point[1], sample0.point[2],
    )
    t = 0.0
    step = 0
    try
        write_probe!(csv, problem, sample0, t, 0.0, mesh_s)
        frame = write_frame(problem, joinpath(directory, "frame_000000"))
        push!(frames, (t, frame))
        write_pvd(pvd, frames)
        _root() && println("VTK t=0 → $pvd")
        while t < t_max && (nsteps === nothing || step < nsteps)
            dt_used = problem.dt
            step_s = @elapsed solve_stokes!(problem; rtol = 1.0e-2)
            t += dt_used
            step += 1
            sample = fault_probe(problem, PROBE[1], PROBE[2])
            if isfinite(problem.dt_rsf) && problem.dt_rsf > dt_max
                problem.dt_rsf = float(dt_max)
            end
            write_probe!(csv, problem, sample, t, dt_used, step_s)
            adapt_rate_state_dt!(problem; dt_max = dt_max)
            if step <= 2 || rem(step, vtk_every) == 0
                frame = write_frame(
                    problem, joinpath(directory, @sprintf("frame_%06d", step)),
                )
                push!(frames, (t, frame))
                write_pvd(pvd, frames)
            end
            if _root()
                @printf(
                    "step %d  solve %.3f s  t=%.6g  dt=%.6g  dt_next=%.6g  dt_rsf=%.6g  τxy=%.6g  Ω=%.6g  Vp=%.6g  Vp_max=%.6g\n",
                    step, step_s, t, dt_used, problem.dt, problem.dt_rsf,
                    sample.τ[1, 2], sample.Ω, sample.Vp, problem.Vp_max,
                )
                flush(stdout)
            end
        end
        frame = write_frame(
            problem, joinpath(directory, @sprintf("frame_%06d", step)),
        )
        push!(frames, (t, frame))
        write_pvd(pvd, frames)
    finally
        csv === nothing || close(csv)
    end
    _root() && @printf("finished step %d  t=%.6g s  → %s\n", step, t, directory)
    return problem
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer()
end

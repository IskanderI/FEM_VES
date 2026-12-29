# Standing elastic shear wave. Refines the mesh and the time step separately,
# then writes one period of the wave as a ParaView time series.
#
#   julia --project=. examples/shwave_inertia_vtk.jl
#
# Open compare_shwave/with_inertia/wave.pvd and press play. The companion
# no_inertia/wave.pvd is the same initial sine with the inertia term omitted.

using FEM_VES
using GeoParams
using Gridap
using Printf

const SH_ρ = 3000.0
const SH_μ = 3.0e10
const SH_H = 1000.0
const SH_V0 = 1.0e-4
const SH_k = π / SH_H
const SH_ω = sqrt(SH_μ / SH_ρ) * SH_k
const SH_T = 2π / SH_ω
const SH_WIDTH = 250.0

shwave_vx(y, t) = SH_V0 * sin(SH_k * y) * cos(SH_ω * t)
shwave_ux(y, t) = (SH_V0 / SH_ω) * sin(SH_k * y) * sin(SH_ω * t)
shwave_τ(y, t) = (SH_μ * SH_k * SH_V0 / SH_ω) * cos(SH_k * y) * sin(SH_ω * t)

function new_wave(; ny, dt, inertia)
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = SH_ρ),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((
            LinearViscous(; η = 1.0e20),
            ConstantElasticity(; G = SH_μ),
        )),
    )
    model = CartesianDiscreteModel(
        (0.0, SH_WIDTH, 0.0, SH_H), (4, ny); isperiodic = (true, false),
    )
    problem = StokesProblem(
        model, (material,), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = dt, inertia = inertia,
    )
    if inertia
        set_initial_velocity!(problem, x -> VectorValue(shwave_vx(x[2], 0.0), 0.0))
    end
    return problem
end

function rms(values)
    return sqrt(sum(abs2, values) / length(values))
end

"Errors against the analytic wave at t = T/8."
function wave_errors(; ny, nstep)
    dt = (SH_T / 8) / nstep
    problem = new_wave(; ny = ny, dt = dt, inertia = true)
    ys = [(i + 0.5) * SH_H / ny for i in 0:(ny - 1)]
    displacement = zeros(length(ys))
    t = 0.0
    for _ in 1:nstep
        solve_stokes!(problem)
        t += dt
        for i in eachindex(ys)
            displacement[i] += sample_velocity(problem, (SH_WIDTH / 2, ys[i]))[1] * dt
        end
    end
    velocity = [sample_velocity(problem, (SH_WIDTH / 2, y))[1] for y in ys]
    shear = Float64[]
    shear_exact = Float64[]
    for (cell, points) in zip(problem.τ, problem.coords)
        for (value, point) in zip(cell, points)
            push!(shear, value[1, 2])
            push!(shear_exact, shwave_τ(point[2], t))
        end
    end
    return (
        vx = rms(velocity .- shwave_vx.(ys, t)) / SH_V0,
        ux = rms(displacement .- shwave_ux.(ys, t)) / (SH_V0 / SH_ω),
        tx = rms(shear .- shear_exact) / (SH_μ * SH_k * SH_V0 / SH_ω),
    )
end

function refinement_table()
    cases = (
        (ny = 8, nstep = 8),
        (ny = 32, nstep = 8),
        (ny = 64, nstep = 8),
        (ny = 32, nstep = 32),
        (ny = 32, nstep = 128),
    )
    @printf("%6s %8s %12s %12s %12s %12s\n", "ny", "nstep", "dt", "vx", "ux", "tau")
    for case in cases
        err = wave_errors(; ny = case.ny, nstep = case.nstep)
        @printf(
            "%6d %8d %12.3e %12.3e %12.3e %12.3e\n",
            case.ny, case.nstep, (SH_T / 8) / case.nstep, err.vx, err.ux, err.tx,
        )
    end
end

function write_frame(problem, velocity, t, path)
    analytic = CellField(problem.Ω) do x
        return VectorValue(shwave_vx(x[2], t), 0.0)
    end
    relative = Operation((v, x) -> abs(v[1] - shwave_vx(x[2], t)) / SH_V0)(
        velocity, get_physical_coordinate(problem.Ω),
    )
    writevtk(
        problem.Ω, path;
        nsubcells = 4,
        cellfields = Dict(
            "Velocity" => velocity,
            "Velocity_analytic" => analytic,
            "relative_vx_error" => relative,
            "strain_rate" => ε(velocity),
            "stress" => 2 * ε(velocity),
        ),
    )
    return basename(path) * ".vtu"
end

function write_pvd(path, frames)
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

"One full period, 16 intervals, written for ParaView playback."
function write_period(; inertia, directory, substeps = 8)
    mkpath(directory)
    nframes = 16
    dt = SH_T / (nframes * substeps)
    problem = new_wave(; ny = 32, dt = dt, inertia = inertia)
    frames = Tuple{Float64, String}[]
    t = 0.0
    initial = CellField(problem.Ω) do x
        return VectorValue(shwave_vx(x[2], 0.0), 0.0)
    end
    push!(frames, (t, write_frame(problem, initial, t, joinpath(directory, "frame_0000"))))
    mid0 = shwave_vx(SH_H / 2, 0.0)
    @printf("  t/T = %.3f  mid vx numerical = %.3e  analytic = %.3e\n", 0.0, mid0, mid0)
    for frame in 1:nframes
        for _ in 1:substeps
            solve_stokes!(problem)
            t += dt
        end
        file = write_frame(
            problem, problem.uh, t, joinpath(directory, @sprintf("frame_%04d", frame)),
        )
        push!(frames, (t, file))
        mid = sample_velocity(problem, (SH_WIDTH / 2, SH_H / 2))[1]
        @printf(
            "  t/T = %.3f  mid vx numerical = %.3e  analytic = %.3e\n",
            t / SH_T, mid, shwave_vx(SH_H / 2, t),
        )
    end
    return write_pvd(joinpath(directory, "wave.pvd"), frames)
end

function main()
    println("errors at t = T/8")
    refinement_table()
    root = joinpath(dirname(dirname(@__DIR__)), "compare_shwave")
    println("with inertia")
    with_path = write_period(; inertia = true, directory = joinpath(root, "with_inertia"))
    println("without inertia")
    without_path = write_period(; inertia = false, directory = joinpath(root, "no_inertia"))
    println("wrote ", with_path)
    println("wrote ", without_path)
end

main()

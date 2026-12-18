# Same pure-shear inclusion as shear_band(), on a 100×100 mesh, through t = 2.5.
# Ten steps of dt = 0.25. Cell averages of τII and of the deviatoric strain-rate
# invariant are written for ParaView.

using FEM_VES
using Gridap
using Printf
using Statistics

include(joinpath(@__DIR__, "vtk_grid.jl"))

const N = 100
const NSTEPS = 10
const OUT = @__DIR__
const VTK = joinpath(OUT, "vtk")

"Second invariant of the deviator, √(dev(A) : dev(A) / 2)."
function dev_invariant(A)
    trace = zero(eltype(A))
    for i in 1:2
        trace += A[i, i]
    end
    mean = trace / 2
    contraction = zero(eltype(A))
    for j in 1:2, i in 1:2
        value = A[i, j] - (i == j ? mean : 0)
        contraction += value^2
    end
    return sqrt(contraction / 2)
end

function cell_rows(problem)
    strains = collect(ε(problem.uh)(problem.points))
    rows = Tuple{Float64, Float64, Float64, Float64}[]
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        τII = mean(stress_invariant, problem.τ[cell])
        εII = mean(dev_invariant, strains[cell])
        push!(rows, (cx, cy, τII, εII))
    end
    return rows
end

mkpath(VTK)
problem = shear_band(; n = N)
steps = Float64[]
solve_s = Float64[]
wall = @elapsed begin
    for step in 1:NSTEPS
        seconds = @elapsed solve_stokes!(problem)
        push!(solve_s, seconds)
        push!(steps, problem.dt * step)
        rows = cell_rows(problem)
        τ = [row[3] for row in rows]
        εII = [row[4] for row in rows]
        @printf(
            "fem step %d  solve %.3f s  t=%.2f  τII %.4f … %.4f  εII %.4f … %.4f\n",
            step, seconds, steps[end], minimum(τ), maximum(τ), minimum(εII), maximum(εII),
        )
        flush(stdout)
    end
end

rows = cell_rows(problem)
open(joinpath(OUT, "fem_fields.csv"), "w") do io
    println(io, "x,y,tauII,epsII")
    for (x, y, τII, εII) in rows
        @printf(io, "%.8f,%.8f,%.8f,%.8f\n", x, y, τII, εII)
    end
end
open(joinpath(OUT, "fem_steps.csv"), "w") do io
    println(io, "step,t,solve_s")
    for step in eachindex(steps)
        @printf(io, "%d,%.8f,%.6f\n", step, steps[step], solve_s[step])
    end
end

τ = [row[3] for row in rows]
εII = [row[4] for row in rows]
phase = [
    let points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        (cx - 0.5)^2 + (cy - 0.5)^2 <= 0.1^2 ? 2.0 : 1.0
    end
    for cell in eachindex(problem.τ)
]
grid_τ = fill(NaN, N, N)
grid_ε = fill(NaN, N, N)
for (x, y, τII, eps) in rows
    grid_τ[round(Int, x * N + 0.5), round(Int, y * N + 0.5)] = τII
    grid_ε[round(Int, x * N + 0.5), round(Int, y * N + 0.5)] = eps
end
write_quads(joinpath(VTK, "fem_tauII.vtk"), grid_τ, "tauII")
write_quads(joinpath(VTK, "fem_epsII.vtk"), grid_ε, "epsII")

space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
writevtk(
    problem.Ω, joinpath(VTK, "fem_solution");
    cellfields = Dict(
        "velocity" => problem.uh,
        "pressure" => problem.ph,
        "tauII" => FEFunction(space, τ),
        "epsII" => FEFunction(space, εII),
        "phase" => FEFunction(space, phase),
    ),
)
@printf("fem wall %.3f s  solve sum %.3f s\n", wall, sum(solve_s))

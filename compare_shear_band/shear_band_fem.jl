# Kaus / Lemiale / JustRelax pure-shear band.
# Unit square, circular inclusion of radius 0.1, G = 1 outside and 0.5 inside.
# Same Drucker–Prager law and dt = 0.25 as test/test_shearband2D_DYREL.jl.
# Ten steps reach t = 2.5, where the elastic Maxwell stress would be about 1.84
# and the yield near 1.6 cuts it off.

using FEM_VES
using Printf
using Statistics

const N = 32
const NSTEPS = 10
const OUT = @__DIR__

function cell_rows(problem)
    rows = Tuple{Float64, Float64, Float64}[]
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        τII = mean(stress_invariant, problem.τ[cell])
        push!(rows, (cx, cy, τII))
    end
    return rows
end

function point_stats(problem)
    values = Float64[]
    τxx = Float64[]
    for cell in problem.τ
        for value in cell
            push!(values, stress_invariant(value))
            push!(τxx, value[1, 1])
        end
    end
    return (
        min = minimum(values), max = maximum(values), mean = mean(values),
        τxx_min = minimum(τxx), τxx_max = maximum(τxx),
    )
end

problem = shear_band(; n = N)
steps = Float64[]
solve_s = Float64[]
wall = @elapsed begin
    for step in 1:NSTEPS
        seconds = @elapsed solve_stokes!(problem)
        push!(solve_s, seconds)
        stats = point_stats(problem)
        push!(steps, problem.dt * step)
        @printf(
            "fem step %d  solve %.3f s  t=%.2f  τII %.4f … %.4f  mean %.4f  τxx %.4f … %.4f\n",
            step, seconds, steps[end], stats.min, stats.max, stats.mean, stats.τxx_min, stats.τxx_max,
        )
    end
end

open(joinpath(OUT, "fem_steps.csv"), "w") do io
    println(io, "step,t,solve_s")
    for step in eachindex(steps)
        @printf(io, "%d,%.8f,%.6f\n", step, steps[step], solve_s[step])
    end
end

open(joinpath(OUT, "fem_tau.csv"), "w") do io
    println(io, "x,y,tauII")
    for (x, y, τII) in cell_rows(problem)
        @printf(io, "%.8f,%.8f,%.8f\n", x, y, τII)
    end
end

@printf("fem wall %.3f s  solve sum %.3f s\n", wall, sum(solve_s))

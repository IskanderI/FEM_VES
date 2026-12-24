# Nested free-slip shear band: an inner square inside the unit box, both FEM_VES.
# The monolithic solve of the same mesh is the reference. Existing free-slip
# VTK files are left unchanged.

using FEM_VES
using Gridap
using Printf
using Statistics

include(joinpath(@__DIR__, "vtk_grid.jl"))

const N = 100
const OUT = @__DIR__
const VTK = joinpath(OUT, "vtk")

function dev_invariant(A)
    trace = A[1, 1] + A[2, 2]
    mean_trace = trace / 2
    contraction = (A[1, 1] - mean_trace)^2 + (A[2, 2] - mean_trace)^2 + 2 * A[1, 2]^2
    return sqrt(contraction / 2)
end

function cell_means(problem)
    strains = collect(ε(problem.uh)(problem.points))
    rows = NamedTuple[]
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        τII = mean(stress_invariant, problem.τ[cell])
        εII = mean(dev_invariant, strains[cell])
        push!(rows, (x = cx, y = cy, tauII = τII, epsII = εII))
    end
    return rows
end

function write_piece(problem, path)
    rows = cell_means(problem)
    τ = [row.tauII for row in rows]
    εII = [row.epsII for row in rows]
    space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "velocity" => problem.uh,
            "pressure" => problem.ph,
            "tauII" => FEFunction(space, τ),
            "epsII" => FEFunction(space, εII),
        ),
    )
    return rows
end

function write_grids(name, rows)
    grid_τ = fill(NaN, N, N)
    grid_ε = fill(NaN, N, N)
    for row in rows
        i = round(Int, row.x * N + 0.5)
        j = round(Int, row.y * N + 0.5)
        grid_τ[i, j] = row.tauII
        grid_ε[i, j] = row.epsII
    end
    write_quads(joinpath(VTK, name * "_tauII.vtk"), grid_τ, "tauII")
    write_quads(joinpath(VTK, name * "_epsII.vtk"), grid_ε, "epsII")
end

mkpath(VTK)
logpath = joinpath(OUT, "nested_shear.log")
open(logpath, "w") do log
    result = solve_shear_band_coupling(; n = N, steps = 10, maxiter = 60, verbose = true)
    mono = cell_means(result.monolithic)
    coupled = vcat(cell_means(result.outer), cell_means(result.inner))
    mono_eps = Dict((round(row.x; digits = 8), round(row.y; digits = 8)) => row.epsII for row in mono)
    mono_tau = Dict((round(row.x; digits = 8), round(row.y; digits = 8)) => row.tauII for row in mono)
    deps = 0.0
    dtau = 0.0
    for row in coupled
        key = (round(row.x; digits = 8), round(row.y; digits = 8))
        deps = max(deps, abs(row.epsII - mono_eps[key]))
        dtau = max(dtau, abs(row.tauII - mono_tau[key]))
    end
    lines = String[
        @sprintf("monolithic wall %.3f s", result.monolithic_s),
        @sprintf("coupled wall %.3f s", result.coupled_s),
        @sprintf("coupled / monolithic %.2f", result.coupled_s / result.monolithic_s),
        @sprintf("iterations %s", result.step_iterations),
        @sprintf("velocity error %s", result.step_error),
        @sprintf("monolithic tauII %.4f … %.4f", minimum(row.tauII for row in mono), maximum(row.tauII for row in mono)),
        @sprintf("coupled tauII %.4f … %.4f", minimum(row.tauII for row in coupled), maximum(row.tauII for row in coupled)),
        @sprintf("monolithic epsII %.4f … %.4f", minimum(row.epsII for row in mono), maximum(row.epsII for row in mono)),
        @sprintf("coupled epsII %.4f … %.4f", minimum(row.epsII for row in coupled), maximum(row.epsII for row in coupled)),
        @sprintf("max |Δ tauII| %.4e", dtau),
        @sprintf("max |Δ epsII| %.4e", deps),
    ]
    for line in lines
        println(line)
        println(log, line)
    end
    write_piece(result.monolithic, joinpath(VTK, "nested_monolithic"))
    write_piece(result.outer, joinpath(VTK, "nested_outer"))
    write_piece(result.inner, joinpath(VTK, "nested_inner"))
    write_grids("nested_monolithic", mono)
    write_grids("nested_coupled", coupled)
    println("wrote nested VTK")
    println(log, "wrote nested VTK")
end

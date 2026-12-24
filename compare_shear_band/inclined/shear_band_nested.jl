# Nested free-slip shear band with the inner square rotated 45 degrees.
# The monolithic solve of the same body-fitted mesh is the reference.
# Axis-aligned nested VTK and free-slip VTK are left unchanged.

using FEM_VES
using Gridap
using Printf
using Statistics

const Nξ = 50
const Nη = 50
const N_OUT = 25
const ANGLE = 45.0
const HALF = 0.25
const OUT = @__DIR__
const VTK = joinpath(OUT, "vtk")
const SAMPLE_N = 100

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

function write_quads(path, grid, name)
    n = size(grid, 1)
    size(grid, 2) == n || error("grid is $(size(grid)), expected a square")
    npoints = (n + 1)^2
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, name)
        println(io, "ASCII")
        println(io, "DATASET UNSTRUCTURED_GRID")
        println(io, "POINTS $npoints float")
        for j in 0:n, i in 0:n
            @printf(io, "%.8f %.8f 0\n", i / n, j / n)
        end
        println(io, "CELLS $(n * n) $(5 * n * n)")
        for j in 0:(n - 1), i in 0:(n - 1)
            a = j * (n + 1) + i
            println(io, "4 $a $(a + 1) $(a + n + 2) $(a + n + 1)")
        end
        println(io, "CELL_TYPES $(n * n)")
        for _ in 1:(n * n)
            println(io, "9")
        end
        println(io, "CELL_DATA $(n * n)")
        println(io, "SCALARS $name float 1")
        println(io, "LOOKUP_TABLE default")
        for j in 1:n, i in 1:n
            @printf(io, "%.8f\n", grid[i, j])
        end
    end
    return path
end

function nearest_value(rows, point, field)
    best = Inf
    value = NaN
    for row in rows
        dx = row.x - point[1]
        dy = row.y - point[2]
        distance = dx * dx + dy * dy
        if distance < best
            best = distance
            value = getfield(row, field)
        end
    end
    return value
end

function sample_rows(rows, field)
    grid = fill(NaN, SAMPLE_N, SAMPLE_N)
    for j in 1:SAMPLE_N, i in 1:SAMPLE_N
        point = ((i - 0.5) / SAMPLE_N, (j - 0.5) / SAMPLE_N)
        grid[i, j] = nearest_value(rows, point, field)
    end
    return grid
end

function in_rotated_square(frame, point)
    dx = point[1] - frame.center[1]
    dy = point[2] - frame.center[2]
    ξ = dx * frame.ex[1] + dy * frame.ex[2]
    η = dx * frame.ey[1] + dy * frame.ey[2]
    return abs(ξ) < frame.a && abs(η) < frame.b
end

function main()
mkpath(VTK)
logpath = joinpath(OUT, "nested_shear.log")
open(logpath, "w") do log
    result = solve_shear_band_coupling_rotated(;
        nξ = Nξ, nη = Nη, n_out = N_OUT,
        half_length = HALF, half_width = HALF, angle = ANGLE,
        steps = 10, maxiter = 20, verbose = true,
    )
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
        @sprintf("mesh nξ=%d nη=%d n_out=%d angle=%.1f half=%.3f", Nξ, Nη, N_OUT, ANGLE, HALF),
        @sprintf("cells monolithic %d  outer %d  inner %d",
            length(mono), num_cells(result.outer.model), num_cells(result.inner.model)),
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
    write_quads(joinpath(VTK, "nested_monolithic_tauII.vtk"), sample_rows(mono, :tauII), "tauII")
    write_quads(joinpath(VTK, "nested_monolithic_epsII.vtk"), sample_rows(mono, :epsII), "epsII")
    outer_rows = cell_means(result.outer)
    inner_rows = cell_means(result.inner)
    frame = result.split.frame
    tau_grid = fill(NaN, SAMPLE_N, SAMPLE_N)
    eps_grid = fill(NaN, SAMPLE_N, SAMPLE_N)
    for j in 1:SAMPLE_N, i in 1:SAMPLE_N
        point = ((i - 0.5) / SAMPLE_N, (j - 0.5) / SAMPLE_N)
        rows = in_rotated_square(frame, point) ? inner_rows : outer_rows
        tau_grid[i, j] = nearest_value(rows, point, :tauII)
        eps_grid[i, j] = nearest_value(rows, point, :epsII)
    end
    write_quads(joinpath(VTK, "nested_coupled_tauII.vtk"), tau_grid, "tauII")
    write_quads(joinpath(VTK, "nested_coupled_epsII.vtk"), eps_grid, "epsII")
    println("wrote nested VTK")
    println(log, "wrote nested VTK")
end
end

main()

# Final shear-band fields as VTK, one 32×32 mesh per code, plus the FEM solution.

using FEM_VES
using Gridap
using Printf
using Statistics

include(joinpath(@__DIR__, "read_vtr.jl"))

const OUT = joinpath(@__DIR__, "vtk")
mkpath(OUT)

function load_grid(path, n)
    grid = fill(NaN, n, n)
    for (line_number, line) in enumerate(eachline(path))
        line_number == 1 && continue
        x, y, τ = parse.(Float64, split(line, ','))
        i = round(Int, x * n + 0.5)
        j = round(Int, y * n + 0.5)
        grid[i, j] = τ
    end
    all(isfinite, grid) || error("missing cells in $path")
    return grid
end

function lamem_cell_grid(path, n)
    fields = read_vtr(path)
    x = fields["x"]
    z = fields["z"]
    key = only(filter(name -> startswith(name, "j2_dev_stress"), keys(fields)))
    nodes = reshape(fields[key], length(x), length(fields["y"]), length(z))
    j = clamp(cld(length(fields["y"]), 2), 1, length(fields["y"]))
    grid = zeros(n, n)
    for iz in 1:n, ix in 1:n
        grid[ix, iz] = 0.25 * (
            nodes[ix, j, iz] + nodes[ix + 1, j, iz] +
            nodes[ix, j, iz + 1] + nodes[ix + 1, j, iz + 1]
        )
    end
    return grid
end

function write_quads(path, grid, name)
    n = size(grid, 1)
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
        println(io, "SCALARS tauII float 1")
        println(io, "LOOKUP_TABLE default")
        for j in 1:n, i in 1:n
            @printf(io, "%.8f\n", grid[i, j])
        end
    end
    return path
end

function dg0(model, values)
    space = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    return FEFunction(space, values)
end

n = 32
write_quads(joinpath(OUT, "fem_tauII.vtk"), load_grid(joinpath(@__DIR__, "fem_tau.csv"), n), "FEM_VES")
write_quads(joinpath(OUT, "justrelax_tauII.vtk"), load_grid(joinpath(@__DIR__, "justrelax_tau.csv"), n), "JustRelax")
vtr = joinpath(
    @__DIR__,
    "Timestep_00000160_2.500000000000000000000000000000e+00",
    "shear_band_p00000000.vtr",
)
write_quads(joinpath(OUT, "lamem_tauII.vtk"), lamem_cell_grid(vtr, n), "LaMEM")

problem = shear_band(; n = n)
for _ in 1:10
    solve_stokes!(problem)
end
τII = [mean(stress_invariant, cell) for cell in problem.τ]
phase = [
    let points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        (cx - 0.5)^2 + (cy - 0.5)^2 <= 0.1^2 ? 2.0 : 1.0
    end
    for cell in eachindex(problem.τ)
]
writevtk(
    problem.Ω, joinpath(OUT, "fem_solution");
    cellfields = Dict(
        "velocity" => problem.uh,
        "pressure" => problem.ph,
        "tauII" => dg0(problem.model, τII),
        "strain_rate" => ε(problem.uh),
        "stress" => fem_vtk_fields(problem)["stress"],
        "phase" => dg0(problem.model, phase),
    ),
)
println("wrote ", OUT)

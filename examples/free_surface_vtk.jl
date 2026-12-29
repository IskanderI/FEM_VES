# Closed lid against a traction-free top. Both use the same rotated rectangle.
#
#   julia --project=. examples/free_surface_vtk.jl

using FEM_VES
using Gridap
using Printf

function second_invariant(ε)
    xx, yy, xy = ε[1, 1], ε[2, 2], ε[1, 2]
    divergence = xx + yy
    xxd = xx - divergence / 3
    yyd = yy - divergence / 3
    zzd = -divergence / 3
    return sqrt((xxd^2 + yyd^2 + zzd^2) / 2 + xy^2)
end

function write_problem(problem, path)
    phase_of(x) = problem.phases[problem.phase_at(x)]
    viscosity = CellField(problem.Ω) do x
        return phase_of(x).η
    end
    density = CellField(problem.Ω) do x
        return phase_of(x).ρ
    end
    eps_II = Operation(second_invariant)(ε(problem.uh))
    tau_II = Operation((η, e) -> 2 * η * e)(viscosity, eps_II)
    writevtk(
        problem.Ω, path;
        nsubcells = 2,
        cellfields = Dict(
            "viscosity" => viscosity,
            "density" => density,
            "tau_II" => tau_II,
            "eps_II" => eps_II,
            "Velocity" => problem.uh,
            "strain_rate" => ε(problem.uh),
            "stress" => 2 * ε(problem.uh),
        ),
    )
    return path * ".vtu"
end

function write_multiblock(directory, blocks)
    path = joinpath(directory, "free_surface_comparison.vtm")
    open(path, "w") do io
        println(
            io, """<?xml version="1.0"?>
            <VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian">
              <vtkMultiBlockDataSet>"""
        )
        for (index, (name, file)) in enumerate(blocks)
            println(io, """    <DataSet index="$(index - 1)" name="$(name)" file="$(basename(file))"/>""")
        end
        println(
            io, """  </vtkMultiBlockDataSet>
            </VTKFile>"""
        )
    end
    return path
end

function main()
    closed = rotated_inclusion(; nξ = 16, nη = 8, n_out = 6)
    solve_stokes!(closed)
    opened = rotated_inclusion(; nξ = 16, nη = 8, n_out = 6, free_surface = true)
    solve_stokes!(opened)
    @printf("closed center Vy = %.6e\n", sample_velocity(closed, (0.5, 0.5))[2])
    @printf("open   center Vy = %.6e\n", sample_velocity(opened, (0.5, 0.5))[2])
    @printf("closed top Vy    = %.6e\n", sample_velocity(closed, (0.5, 0.95))[2])
    @printf("open   top Vy    = %.6e\n", sample_velocity(opened, (0.5, 0.95))[2])
    out = joinpath(dirname(dirname(@__DIR__)), "compare_free_surface")
    mkpath(out)
    files = (
        ("closed_lid", write_problem(closed, joinpath(out, "closed_lid"))),
        ("free_surface", write_problem(opened, joinpath(out, "free_surface"))),
    )
    multiblock = write_multiblock(out, files)
    println("wrote ", multiblock)
    return multiblock
end

main()

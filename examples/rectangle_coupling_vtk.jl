# One-mesh viscous rectangle against the same rectangle split into an outer
# frame and an inner block. Both pieces are quadrilaterals cut from the same
# Cartesian grid. ParaView opens the three blocks from one file.
#
#   julia --project=. examples/rectangle_coupling_vtk.jl
#   julia --project=. examples/rectangle_coupling_vtk.jl 16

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
    path = joinpath(directory, "rectangle_comparison.vtm")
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

function main(; n = 32)
    coupling = solve_rectangle_coupling(; n = n, verbose = true)
    @printf(
        "iterations = %d   |ΔV|/|V| = %.3e\n", coupling.iterations, coupling.velocity_error,
    )
    @printf("monolithic center Vy = %.6e\n", sample_velocity(coupling.monolithic, (0.5, 0.5))[2])
    @printf("coupled center Vy    = %.6e\n", sample_velocity(coupling.inner, (0.5, 0.5))[2])
    out = joinpath(dirname(dirname(@__DIR__)), "compare_rectangle")
    mkpath(out)
    files = (
        ("monolithic", write_problem(coupling.monolithic, joinpath(out, "monolithic"))),
        ("coupled_outer", write_problem(coupling.outer, joinpath(out, "coupled_outer"))),
        ("coupled_inner", write_problem(coupling.inner, joinpath(out, "coupled_inner"))),
    )
    multiblock = write_multiblock(out, files)
    println("wrote ", multiblock)
    return coupling.velocity_error
end

n = isempty(ARGS) ? 32 : parse(Int, ARGS[1])
main(; n = n)

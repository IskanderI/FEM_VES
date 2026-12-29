# One mesh: rotated rectangle, frame, and the refined lid. Only the top of the
# uppermost layer is a free surface. Viscosity, stress, and strain rate are
# written on that same grid.
#
#   julia --project=. examples/surface_layers_vtk.jl
#
# ParaView: region 1 is the rectangle, 2 the frame, 3 the lid.
# surface_layer 1 is the free-surface layer and 10 sits on the box.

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

function main()
    mesh = rotated_surface_layers()
    problem = rotated_surface_inclusion(mesh)
    solve_stokes!(problem)
    phase_of(x) = problem.phases[problem.phase_at(x)]
    viscosity = CellField(problem.Ω) do x
        return phase_of(x).η
    end
    density = CellField(problem.Ω) do x
        return phase_of(x).ρ
    end
    eps_II = Operation(second_invariant)(ε(problem.uh))
    tau_II = Operation((η, e) -> 2 * η * e)(viscosity, eps_II)
    path = joinpath(
        dirname(dirname(@__DIR__)),
        "compare_free_surface_layers",
        "refined_top",
    )
    mkpath(dirname(path))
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
            "region" => CellField(Float64.(mesh.region), problem.Ω, PhysicalDomain()),
            "surface_layer" => CellField(Float64.(mesh.surface_layer), problem.Ω, PhysicalDomain()),
        ),
    )
    @printf("center Vy = %.6e\n", sample_velocity(problem, (0.5, 0.5))[2])
    @printf("crest  Vy = %.6e\n", sample_velocity(problem, (0.5, 1.12))[2])
    println("wrote ", path, ".vtu")
    return path
end

main()

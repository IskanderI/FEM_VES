# Viscous sinking inclusion, written for ParaView.
#
# Same box as `sinking_inclusion`: unit square, no-slip walls, circle radius
# 0.15, densities 1 and 2, viscosity 1. Both phases share the viscosity, so that
# field is uniform; density is written as well so the circle is visible.
# `tau_II` and `eps_II` are the second invariants, with the out-of-plane normal
# component equal to minus the in-plane trace, as in JustRelax.
#
#   julia --project=. examples/sinking_inclusion_vtk.jl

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

function main(; n = 64)
    problem = sinking_inclusion(; n = n, G = Inf)
    solve_stokes!(problem)
    vy = sample_velocity(problem, (0.5, 0.5))[2]
    @printf("FEM  %d²  center Vy = %.6e\n", n, vy)

    phase_at(x) = problem.phases[problem.phase_at(x)]
    viscosity = CellField(problem.Ω) do x
        return phase_at(x).η
    end
    density = CellField(problem.Ω) do x
        return phase_at(x).ρ
    end
    eps_II = Operation(second_invariant)(ε(problem.uh))
    tau_II = Operation((η, e) -> 2 * η * e)(viscosity, eps_II)

    out = joinpath(dirname(dirname(@__DIR__)), "compare_sinking_inclusion")
    mkpath(out)
    path = joinpath(out, "fem_sinking_inclusion")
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
    println("wrote ", path, ".vtu")
    return vy
end

main()

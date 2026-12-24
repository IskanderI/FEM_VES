# 3D nested coupling and the 3D shear band. The check is that each case runs
# and that the coupled field looks like the monolithic one. Tight agreement is
# not required.

using FEM_VES
using Gridap
using Printf
import FEM_VES: HexCache, hex_velocity

const OUT = @__DIR__
const VTK = joinpath(OUT, "vtk")

function second_invariant(ε)
    return sqrt((ε ⊙ ε) / 2)
end

function write_problem(problem, path)
    phase_of(x) = problem.phases[problem.phase_at(x)]
    density = CellField(problem.Ω) do x
        return phase_of(x).ρ
    end
    eps_II = Operation(second_invariant)(ε(problem.uh))
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "density" => density,
            "eps_II" => eps_II,
            "pressure" => problem.ph,
            "Velocity" => problem.uh,
        ),
    )
    return path * ".vtu"
end

function write_shear(problem, path)
    strains = collect(ε(problem.uh)(problem.points))
    τII = [sum(stress_invariant, cell) / length(cell) for cell in problem.τ]
    εII = [sum(second_invariant, cell) / length(cell) for cell in strains]
    space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    writevtk(
        problem.Ω, path;
        cellfields = Dict(
            "velocity" => problem.uh,
            "pressure" => problem.ph,
            "tauII" => FEFunction(space, τII),
            "epsII" => FEFunction(space, εII),
        ),
    )
    return path * ".vtu"
end

function center_velocity(problem, hex)
    point = VectorValue(0.5, 0.5, 0.5)
    hex && return hex_velocity(HexCache(problem), point)
    return sample_velocity(problem, point)
end

function report_center(label, monolithic, inner; hex = false)
    mono = center_velocity(monolithic, hex)
    coupled = center_velocity(inner, hex)
    @printf(
        "%s  center V monolithic = (%.4e, %.4e, %.4e)  coupled = (%.4e, %.4e, %.4e)\n",
        label, mono[1], mono[2], mono[3], coupled[1], coupled[2], coupled[3],
    )
end

function main()
    mkpath(VTK)
    logpath = joinpath(OUT, "check_3d.log")
    open(logpath, "w") do log
        brick_s = @elapsed brick = solve_brick_coupling(; n = 8, maxiter = 20, verbose = true)
        @printf(
            "brick n=8  iterations=%d  |ΔV|/|V|=%.3e  wall %.3f s\n",
            brick.iterations, brick.velocity_error, brick_s,
        )
        println(log, @sprintf("brick n=8  iterations=%d  |ΔV|/|V|=%.3e  wall %.3f s",
            brick.iterations, brick.velocity_error, brick_s))
        report_center("brick", brick.monolithic, brick.inner)
        write_problem(brick.monolithic, joinpath(VTK, "brick_monolithic"))
        write_problem(brick.outer, joinpath(VTK, "brick_outer"))
        write_problem(brick.inner, joinpath(VTK, "brick_inner"))

        prism_s = @elapsed prism = solve_prism_coupling(;
            nξ = 8, nη = 4, n_out = 3, n_strike = 4, maxiter = 20, verbose = true,
        )
        @printf(
            "prism 8x4x4  iterations=%d  |ΔV|/|V|=%.3e  wall %.3f s\n",
            prism.iterations, prism.velocity_error, prism_s,
        )
        println(log, @sprintf("prism 8x4x4  iterations=%d  |ΔV|/|V|=%.3e  wall %.3f s",
            prism.iterations, prism.velocity_error, prism_s))
        report_center("prism", prism.monolithic, prism.inner; hex = true)
        write_problem(prism.monolithic, joinpath(VTK, "prism_monolithic"))
        write_problem(prism.outer, joinpath(VTK, "prism_outer"))
        write_problem(prism.inner, joinpath(VTK, "prism_inner"))

        shear = shear_band(; n = 8, dimension = 3)
        shear_s = @elapsed for step in 1:10
            solve_stokes!(shear)
            lo = Inf
            hi = 0.0
            for cell in shear.τ, value in cell
                invariant = stress_invariant(value)
                lo = min(lo, invariant)
                hi = max(hi, invariant)
            end
            @printf("3D shear band step %d  t=%.2f  tauII %.4f … %.4f\n", step, 0.25 * step, lo, hi)
            println(log, @sprintf("3D shear band step %d  t=%.2f  tauII %.4f … %.4f", step, 0.25 * step, lo, hi))
        end
        @printf("3D shear band wall %.3f s\n", shear_s)
        println(log, @sprintf("3D shear band wall %.3f s", shear_s))
        write_shear(shear, joinpath(VTK, "shear_band_3d"))
        println("wrote 3D VTK")
        println(log, "wrote 3D VTK")
    end
end

main()

# Compare the final τII fields and the recorded step times.

using Printf
using Statistics

include(joinpath(@__DIR__, "read_vtr.jl"))

function load_tau(path)
    rows = Tuple{Float64, Float64, Float64}[]
    for (n, line) in enumerate(eachline(path))
        n == 1 && continue
        x, y, τ = parse.(Float64, split(line, ','))
        push!(rows, (x, y, τ))
    end
    return rows
end

function load_steps(path)
    seconds = Float64[]
    for (n, line) in enumerate(eachline(path))
        n == 1 && continue
        push!(seconds, parse(Float64, split(line, ',')[3]))
    end
    return seconds
end

function stats(rows)
    values = [row[3] for row in rows]
    return (min = minimum(values), max = maximum(values), mean = mean(values))
end

function paired_error(reference, other)
    gaps = Float64[]
    for (x, y, τ) in other
        best = Inf
        value = 0.0
        for (xr, yr, τr) in reference
            distance = (x - xr)^2 + (y - yr)^2
            if distance < best
                best = distance
                value = τr
            end
        end
        push!(gaps, τ - value)
    end
    return (mean_abs = mean(abs, gaps), max_abs = maximum(abs, gaps))
end

const OUT = @__DIR__
fem = load_tau(joinpath(OUT, "fem_tau.csv"))
jr = load_tau(joinpath(OUT, "justrelax_tau.csv"))
vtr = joinpath(
    OUT,
    "Timestep_00000160_2.500000000000000000000000000000e+00",
    "shear_band_p00000000.vtr",
)
lamem = lamem_tau_plane(vtr)

for (name, rows) in (("FEM_VES", fem), ("JustRelax", jr), ("LaMEM", lamem))
    s = stats(rows)
    @printf("%-10s  n=%4d  τII %.4f … %.4f  mean %.4f\n", name, length(rows), s.min, s.max, s.mean)
end

fem_jr = paired_error(jr, fem)
@printf("FEM minus nearest JustRelax cell   mean |ΔτII| %.4f   max |ΔτII| %.4f\n", fem_jr.mean_abs, fem_jr.max_abs)

# LaMEM nodes sit on the grid lines. Compare each JustRelax cell with the
# nearest LaMEM node in the x–z plane.
jr_lamem = paired_error(lamem, jr)
@printf("JustRelax minus nearest LaMEM node mean |ΔτII| %.4f   max |ΔτII| %.4f\n", jr_lamem.mean_abs, jr_lamem.max_abs)

fem_s = load_steps(joinpath(OUT, "fem_steps.csv"))
jr_s = load_steps(joinpath(OUT, "justrelax_steps.csv"))
snes = Float64[]
for line in eachline(joinpath(OUT, "lamem.log"))
    occursin("SNES solution time", line) || continue
        push!(snes, parse(Float64, split(line)[5]))
end
@printf("\nsolve time, one thread\n")
@printf("FEM_VES    10 steps of dt=0.25     sum %.3f s   first %.3f s   later mean %.3f s\n",
    sum(fem_s), fem_s[1], mean(fem_s[2:end]))
@printf("JustRelax  10 steps of dt=0.25     sum %.3f s   first %.3f s   later mean %.3f s\n",
    sum(jr_s), jr_s[1], mean(jr_s[2:end]))
@printf("LaMEM      %d steps of dt=0.015625 sum %.3f s   mean %.3f s\n",
    length(snes), sum(snes), mean(snes))

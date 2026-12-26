function _ensure_output(setup)
    mkpath(setup.output)
    mkpath(joinpath(setup.output, "vtk"))
    return setup.output
end

function _log_line(io, line)
    println(line)
    println(io, line)
    flush(stdout)
    return nothing
end

function _write_velocity_vtk(problem, path)
    problem.uh === nothing && return path
    writevtk(problem.Ω, path; cellfields = Dict("velocity" => problem.uh, "pressure" => problem.ph))
    return path
end

function _shear_cell_rows(problem)
    strains = collect(ε(problem.uh)(problem.points))
    rows = NamedTuple[]
    dimension = length(problem.coords[1][1])
    for cell in eachindex(problem.τ)
        points = problem.coords[cell]
        cx = mean(point -> point[1], points)
        cy = mean(point -> point[2], points)
        cz = dimension == 3 ? mean(point -> point[3], points) : 0.0
        εII = if dimension == 2
            mean(strains[cell]) do A
                trace = A[1, 1] + A[2, 2]
                mean_trace = trace / 2
                contraction = (A[1, 1] - mean_trace)^2 + (A[2, 2] - mean_trace)^2 + 2 * A[1, 2]^2
                return sqrt(contraction / 2)
            end
        else
            mean(strains[cell]) do A
                contraction = 0.0
                mean_trace = (A[1, 1] + A[2, 2] + A[3, 3]) / 3
                for j in 1:3, i in 1:3
                    value = A[i, j] - (i == j ? mean_trace : 0.0)
                    contraction += value^2
                end
                return sqrt(contraction / 2)
            end
        end
        push!(
            rows,
            (
                x = cx, y = cy, z = cz,
                tauII = mean(stress_invariant, problem.τ[cell]),
                epsII = εII,
            ),
        )
    end
    return rows
end

function _corr_rows(reference, other; field = :epsII)
    lookup = Dict{NTuple{3, Float64}, Float64}()
    for row in reference
        lookup[(round(row.x; digits = 8), round(row.y; digits = 8), round(row.z; digits = 8))] =
            getfield(row, field)
    end
    a = Float64[]
    b = Float64[]
    for row in other
        key = (round(row.x; digits = 8), round(row.y; digits = 8), round(row.z; digits = 8))
        haskey(lookup, key) || continue
        push!(a, lookup[key])
        push!(b, getfield(row, field))
    end
    isempty(a) && return NaN
    da = a .- mean(a)
    db = b .- mean(b)
    denom = sqrt(sum(abs2, da) * sum(abs2, db))
    return denom == 0 ? 1.0 : sum(da .* db) / denom
end

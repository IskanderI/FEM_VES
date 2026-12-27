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

function _marker_vtk_path(path)
    return endswith(path, ".vtk") ? path : path * ".vtk"
end

"""
    write_marker_vtk(markers, path)

Write marker coordinates, phase, and optional stress / plastic strain as VTK
polydata. `path` may omit the `.vtk` suffix.
"""
function write_marker_vtk(markers::MarkerSet{D}, path) where {D}
    points = NTuple{D, Float64}[]
    phases = Int[]
    stresses = NTuple{D == 2 ? 3 : 6, Float64}[]
    plastic = Float64[]
    foreach_marker(markers) do ip, I, x
        push!(points, x)
        push!(phases, marker_phase(markers, ip, I))
        if markers.history
            push!(stresses, _marker_stress(markers, ip, I))
            push!(plastic, Float64(_pget(markers.εpl, ip, I)))
        end
    end
    vtk = _marker_vtk_path(path)
    open(vtk, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, "FEM_VES markers")
        println(io, "ASCII")
        println(io, "DATASET POLYDATA")
        println(io, "POINTS ", length(points), " float")
        for x in points
            if D == 2
                println(io, x[1], " ", x[2], " 0")
            else
                println(io, x[1], " ", x[2], " ", x[3])
            end
        end
        println(io, "VERTICES ", length(points), " ", 2 * length(points))
        for i in 0:(length(points) - 1)
            println(io, "1 ", i)
        end
        println(io, "POINT_DATA ", length(points))
        println(io, "SCALARS phase int 1")
        println(io, "LOOKUP_TABLE default")
        for phase in phases
            println(io, phase)
        end
        if markers.history
            println(io, "SCALARS tau_xx float 1")
            println(io, "LOOKUP_TABLE default")
            for τ in stresses
                println(io, τ[1])
            end
            println(io, "SCALARS plastic_strain float 1")
            println(io, "LOOKUP_TABLE default")
            for value in plastic
                println(io, value)
            end
        end
    end
    return vtk
end

function _write_marker_vtk(problem, path)
    problem.markers === nothing && return nothing
    return write_marker_vtk(problem.markers, path)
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

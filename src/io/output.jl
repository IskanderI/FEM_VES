function _ensure_output(setup)
    mkpath(setup.output)
    mkpath(joinpath(setup.output, "vtk"))
    return setup.output
end

"""
    write_pvd(path, frames)

Write a ParaView collection. `frames` is a list of `(time, file)` pairs.
`file` is stored relative to the `.pvd` directory.
"""
function write_pvd(path, frames)
    mpi_root() || return path
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\"?>")
        println(io, "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">")
        println(io, "  <Collection>")
        for (time, file) in frames
            println(io, "    <DataSet timestep=\"$(time)\" group=\"\" part=\"0\" file=\"$(file)\"/>")
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return path
end

function _log_line(io, line)
    println(line)
    println(io, line)
    flush(stdout)
    return nothing
end

function _epsII_value(A)
    dimension = size(A, 1)
    if dimension == 2
        trace = A[1, 1] + A[2, 2]
        mean_trace = trace / 2
        contraction = (A[1, 1] - mean_trace)^2 + (A[2, 2] - mean_trace)^2 + 2 * A[1, 2]^2
        return sqrt(contraction / 2)
    end
    mean_trace = (A[1, 1] + A[2, 2] + A[3, 3]) / 3
    contraction = 0.0
    for j in 1:3, i in 1:3
        value = A[i, j] - (i == j ? mean_trace : 0.0)
        contraction += value^2
    end
    return sqrt(contraction / 2)
end

function _pack_stress_vtk(means, model)
    space = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    D = num_cell_dims(model)
    if D == 2
        sxx = FEFunction(space, [mean[1, 1] for mean in means])
        syy = FEFunction(space, [mean[2, 2] for mean in means])
        sxy = FEFunction(space, [mean[1, 2] for mean in means])
        return Operation((xx, yy, xy) -> SymTensorValue(xx, xy, yy))(sxx, syy, sxy)
    end
    sxx = FEFunction(space, [mean[1, 1] for mean in means])
    syy = FEFunction(space, [mean[2, 2] for mean in means])
    szz = FEFunction(space, [mean[3, 3] for mean in means])
    sxy = FEFunction(space, [mean[1, 2] for mean in means])
    sxz = FEFunction(space, [mean[1, 3] for mean in means])
    syz = FEFunction(space, [mean[2, 3] for mean in means])
    return Operation((xx, yy, zz, xy, xz, yz) -> SymTensorValue(xx, xy, xz, yy, yz, zz))(
        sxx, syy, szz, sxy, sxz, syz,
    )
end

function _stored_stress_field(problem)
    τ = problem.τ
    (τ === nothing || isempty(τ)) && return nothing
    any(cell -> any(!iszero, cell), τ) || return nothing
    means = [sum(cell) / length(cell) for cell in τ]
    return _pack_stress_vtk(means, problem.model)
end

"""
    fem_vtk_fields(problem; velocity = problem.uh)

Velocity, pressure, strain rate, and stress for ParaView. Strain rate is
`ε(v)`. Stress is the stored Maxwell / plastic stress when that history is
nonzero, otherwise `2 ε(v)`. Both tensors and their second invariants are
written.
"""
function fem_vtk_fields(problem; velocity = problem.uh)
    velocity === nothing && throw(ArgumentError("VTK output needs a velocity field"))
    strain = ε(velocity)
    stored = _stored_stress_field(problem)
    stress = stored === nothing ? 2 * strain : stored
    fields = Dict{String, Any}(
        "velocity" => velocity,
        "strain_rate" => strain,
        "stress" => stress,
        "epsII" => Operation(_epsII_value)(strain),
        "tauII" => Operation(_epsII_value)(stress),
    )
    problem.ph === nothing || (fields["pressure"] = problem.ph)
    problem.thermal === nothing || (fields["temperature"] = problem.thermal.Th)
    if problem.η_q !== nothing
        η_mean = [sum(cell) / length(cell) for cell in problem.η_q]
        space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
        fields["viscosity"] = FEFunction(space, η_mean)
    end
    return fields
end

function _write_velocity_vtk(problem, path)
    problem.uh === nothing && return path
    mpi_root() || return path
    writevtk(problem.Ω, path; cellfields = fem_vtk_fields(problem))
    return path
end

function _marker_vtk_path(path)
    endswith(path, ".vtp") && return path
    endswith(path, ".vtk") && return path[1:(end - 4)] * ".vtp"
    return path * ".vtp"
end

"""
    write_marker_vtk(markers, path)

Write marker coordinates, phase, and optional stress / plastic strain as XML
VTK polydata (`.vtp`). ParaView PVD collections need that XML format.
`path` may omit the suffix, or pass `.vtk`, which is rewritten to `.vtp`.
"""
function write_marker_vtk(markers::MarkerSet{D}, path) where {D}
    mpi_root() || return _marker_vtk_path(path)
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
    n = length(points)
    open(vtk, "w") do io
        println(io, "<?xml version=\"1.0\"?>")
        println(io, "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">")
        println(io, "  <PolyData>")
        println(io, "    <Piece NumberOfPoints=\"$n\" NumberOfVerts=\"$n\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">")
        println(io, "      <Points>")
        println(io, "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">")
        for x in points
            if D == 2
                println(io, "          ", x[1], " ", x[2], " 0")
            else
                println(io, "          ", x[1], " ", x[2], " ", x[3])
            end
        end
        println(io, "        </DataArray>")
        println(io, "      </Points>")
        println(io, "      <Verts>")
        println(io, "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">")
        for i in 0:(n - 1)
            println(io, "          ", i)
        end
        println(io, "        </DataArray>")
        println(io, "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">")
        for i in 1:n
            println(io, "          ", i)
        end
        println(io, "        </DataArray>")
        println(io, "      </Verts>")
        println(io, "      <PointData Scalars=\"phase\">")
        println(io, "        <DataArray type=\"Int32\" Name=\"phase\" format=\"ascii\">")
        for phase in phases
            println(io, "          ", phase)
        end
        println(io, "        </DataArray>")
        if markers.history
            println(io, "        <DataArray type=\"Float64\" Name=\"tau_xx\" format=\"ascii\">")
            for τ in stresses
                println(io, "          ", τ[1])
            end
            println(io, "        </DataArray>")
            println(io, "        <DataArray type=\"Float64\" Name=\"plastic_strain\" format=\"ascii\">")
            for value in plastic
                println(io, "          ", value)
            end
            println(io, "        </DataArray>")
        end
        println(io, "      </PointData>")
        println(io, "    </Piece>")
        println(io, "  </PolyData>")
        println(io, "</VTKFile>")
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

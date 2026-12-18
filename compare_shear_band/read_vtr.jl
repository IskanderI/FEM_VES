# Read one LaMEM .vtr (raw appended Float32) and return named point arrays.

function _find_bytes(hay, needle)
    n, m = length(hay), length(needle)
    for i in 1:(n - m + 1)
        hay[i:(i + m - 1)] == needle && return i
    end
    return nothing
end

function read_vtr(path)
    bytes = read(path)
    header_end = _find_bytes(bytes, Vector{UInt8}("<AppendedData encoding=\"raw\">"))
    header_end === nothing && error("no appended data in $path")
    header = String(bytes[1:(header_end - 1)])
    underscore = findnext(isequal(UInt8('_')), bytes, header_end)
    data = bytes[(underscore + 1):end]
    names = String[]
    components = Int[]
    for match in eachmatch(r"DataArray type=\"Float32\" Name=\"([^\"]+)\" NumberOfComponents=\"(\d+)\"", header)
        push!(names, match.captures[1])
        push!(components, parse(Int, match.captures[2]))
    end
    fields = Dict{String, Array{Float32}}()
    cursor = 1
    for (name, ncomp) in zip(names, components)
        nbytes = Int(reinterpret(UInt64, data[cursor:(cursor + 7)])[1])
        cursor += 8
        payload = data[cursor:(cursor + nbytes - 1)]
        cursor += nbytes
        values = collect(reinterpret(Float32, payload))
        n = length(values) ÷ ncomp
        fields[name] = ncomp == 1 ? values : reshape(values, ncomp, n)
    end
    return fields
end

function lamem_tau_plane(path)
    fields = read_vtr(path)
    x = fields["x"]
    y = fields["y"]
    z = fields["z"]
    key = only(filter(name -> startswith(name, "j2_dev_stress"), keys(fields)))
    τ = fields[key]
    nx, ny, nz = length(x), length(y), length(z)
    length(τ) == nx * ny * nz || error("j2 size $(length(τ)) is not $nx×$ny×$nz")
    grid = reshape(τ, nx, ny, nz)
    j = clamp(cld(ny, 2), 1, ny)
    rows = Tuple{Float64, Float64, Float64}[]
    for k in 1:nz, i in 1:nx
        push!(rows, (Float64(x[i]), Float64(z[k]), Float64(grid[i, j, k])))
    end
    return rows
end

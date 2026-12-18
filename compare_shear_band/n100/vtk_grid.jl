# One Cartesian quad mesh on the unit square, cell data in (i, j) order.

using Printf

function write_quads(path, grid, name)
    n = size(grid, 1)
    size(grid, 2) == n || error("grid is $(size(grid)), expected a square")
    npoints = (n + 1)^2
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, name)
        println(io, "ASCII")
        println(io, "DATASET UNSTRUCTURED_GRID")
        println(io, "POINTS $npoints float")
        for j in 0:n, i in 0:n
            @printf(io, "%.8f %.8f 0\n", i / n, j / n)
        end
        println(io, "CELLS $(n * n) $(5 * n * n)")
        for j in 0:(n - 1), i in 0:(n - 1)
            a = j * (n + 1) + i
            println(io, "4 $a $(a + 1) $(a + n + 2) $(a + n + 1)")
        end
        println(io, "CELL_TYPES $(n * n)")
        for _ in 1:(n * n)
            println(io, "9")
        end
        println(io, "CELL_DATA $(n * n)")
        println(io, "SCALARS $name float 1")
        println(io, "LOOKUP_TABLE default")
        for j in 1:n, i in 1:n
            @printf(io, "%.8f\n", grid[i, j])
        end
    end
    return path
end

function load_grid(path, n, column)
    grid = fill(NaN, n, n)
    header = split(readline(path), ',')
    k = findfirst(==(column), header)
    k === nothing && error("$path has no column $column")
    for line in eachline(path)
        startswith(line, header[1]) && continue
        parts = split(line, ',')
        x = parse(Float64, parts[1])
        y = parse(Float64, parts[2])
        value = parse(Float64, parts[k])
        i = round(Int, x * n + 0.5)
        j = round(Int, y * n + 0.5)
        grid[i, j] = value
    end
    all(isfinite, grid) || error("missing cells in $path column $column")
    return grid
end

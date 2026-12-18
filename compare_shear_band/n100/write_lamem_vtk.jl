# Final LaMEM fields on the same unit-square mesh as the other two codes.

using Printf
using Statistics

include(joinpath(@__DIR__, "..", "read_vtr.jl"))
include(joinpath(@__DIR__, "vtk_grid.jl"))

function last_vtr(dir)
    pvd = joinpath(dir, "shear_band.pvd")
    isfile(pvd) || error("no shear_band.pvd in $dir")
    text = read(pvd, String)
    hits = collect(eachmatch(r"timestep=\"([^\"]+)\" file=\"([^\"]+)\"", text))
    isempty(hits) && error("pvd has no datasets")
    best = hits[argmax(parse.(Float64, getfield.(hits, :captures) .|> first))]
    pvtr = joinpath(dir, best.captures[2])
    piece = read(pvtr, String)
    source = match(r"Source=\"([^\"]+)\"", piece)
    source === nothing && error("no piece in $pvtr")
    return joinpath(dirname(pvtr), source.captures[1]), parse(Float64, best.captures[1])
end

function plane_grid(path, prefix, n)
    fields = read_vtr(path)
    x = Float64.(fields["x"])
    z = Float64.(fields["z"])
    y = fields["y"]
    maximum(x) < 1.01 && minimum(x) > -0.01 || error("x coordinates moved: $(extrema(x))")
    maximum(z) < 1.01 && minimum(z) > -0.01 || error("z coordinates moved: $(extrema(z))")
    key = only(filter(name -> startswith(name, prefix), keys(fields)))
    nodes = reshape(fields[key], length(x), length(y), length(z))
    plane = dropdims(mean(nodes, dims = 2), dims = 2)
    nx, nz = length(x) - 1, length(z) - 1
    (nx, nz) == (n, n) || error("grid is $nx×$nz, expected $n")
    grid = zeros(n, n)
    for iz in 1:n, ix in 1:n
        grid[ix, iz] = 0.25 * (
            plane[ix, iz] + plane[ix + 1, iz] + plane[ix, iz + 1] + plane[ix + 1, iz + 1]
        )
    end
    return grid
end

const DIR = @__DIR__
const N = 100
path, time = last_vtr(DIR)
println("last LaMEM frame t=$time  $path")
vtk = joinpath(DIR, "vtk")
mkpath(vtk)
τ = plane_grid(path, "j2_dev_stress", N)
ε = plane_grid(path, "j2_strain_rate", N)
write_quads(joinpath(vtk, "lamem_tauII.vtk"), τ, "tauII")
write_quads(joinpath(vtk, "lamem_epsII.vtk"), ε, "epsII")
@printf("lamem τII %.4f … %.4f   εII %.4f … %.4f\n", minimum(τ), maximum(τ), minimum(ε), maximum(ε))

# Grid-only check of the simplified subduction setup. No Stokes solve.
# The FEM body outside the JustRelax halo is meshed with Gmsh quads.
#
#   julia --project=. examples/subduction_setup_vtk.jl
#
# ParaView:
#   region 1 = JustRelax block, 2 = FEM frame, 3 = free-surface lid
#   phase 1/2 oceanic crust, 3/4 continental crust, 5 lithospheric mantle,
#   6 asthenosphere
# Open full.vtu, outer.vtu, and inner.vtu. Coordinates are kilometres.

t_startup = @elapsed begin
    using FEM_VES
    using Gridap
    using Printf
end

function cell_size(Ω)
    coords = get_cell_coordinates(Ω)
    dx = Float64[]
    dy = Float64[]
    for cell in coords
        xs = [p[1] for p in cell]
        ys = [p[2] for p in cell]
        push!(dx, maximum(xs) - minimum(xs))
        push!(dy, maximum(ys) - minimum(ys))
    end
    return dx, dy
end

function write_mesh(model, region, surface_layer, trench, path)
    Ω = Triangulation(model)
    centers = collect(
        map(get_cell_coordinates(Ω)) do vertices
            return sum(vertices) / length(vertices)
        end,
    )
    phase = [subduction_phase(c[1], c[2]; trench) for c in centers]
    temperature = [subduction_temperature(c[1], c[2]; trench) for c in centers]
    density = Float64[]
    shear = Float64[]
    viscosity = Float64[]
    friction = Float64[]
    for (p, T, c) in zip(phase, temperature, centers)
        rheology = subduction_rheology(p)
        push!(density, rheology.ρ)
        push!(shear, rheology.G)
        push!(friction, rheology.μ)
        pressure = rheology.ρ * 9.81 * max(-c[2], 0.0) * 1.0e3
        push!(viscosity, subduction_viscosity(p, T, pressure))
    end
    dx, dy = cell_size(Ω)
    writevtk(
        Ω, path;
        cellfields = Dict(
            "region" => CellField(Float64.(region), Ω),
            "surface_layer" => CellField(Float64.(surface_layer), Ω),
            "phase" => CellField(Float64.(phase), Ω),
            "temperature" => CellField(temperature, Ω),
            "density" => CellField(density, Ω),
            "G" => CellField(shear, Ω),
            "friction" => CellField(friction, Ω),
            "viscosity" => CellField(viscosity, Ω),
            "dx" => CellField(dx, Ω),
            "dy" => CellField(dy, Ω),
        ),
    )
    return dx, dy
end

function region_of(model, mesh)
    centers = collect(
        map(get_cell_coordinates(Triangulation(model))) do vertices
            return sum(vertices) / length(vertices)
        end,
    )
    region = Int[]
    layers = Int[]
    for c in centers
        if c[2] > -mesh.lid
            push!(region, 3)
            level = clamp(ceil(Int, (c[2] + mesh.lid) / (mesh.lid / mesh.layers)), 1, mesh.layers)
            push!(layers, mesh.layers - level + 1)
        elseif mesh.jr_box[1] < c[1] < mesh.jr_box[2] && mesh.jr_box[3] < c[2] < mesh.jr_box[4]
            push!(region, 1)
            push!(layers, 0)
        else
            push!(region, 2)
            push!(layers, 0)
        end
    end
    return region, layers
end

function report_quality(model)
    Ω = Triangulation(model)
    min_angle = Inf
    n_bad = 0
    n_cells = 0
    for vertices in get_cell_coordinates(Ω)
        n_cells += 1
        pts = [(Float64(p[1]), Float64(p[2])) for p in vertices]
        # Gridap QUAD4 order is (0,0), (1,0), (0,1), (1,1).
        ring = (pts[1], pts[2], pts[4], pts[3])
        angles = Float64[]
        for i in 1:4
            a = ring[mod1(i - 1, 4)]
            b = ring[i]
            c = ring[mod1(i + 1, 4)]
            v1 = (a[1] - b[1], a[2] - b[2])
            v2 = (c[1] - b[1], c[2] - b[2])
            n1 = hypot(v1[1], v1[2])
            n2 = hypot(v2[1], v2[2])
            cosine = clamp((v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2), -1.0, 1.0)
            push!(angles, acos(cosine) * 180 / π)
        end
        cell_min = minimum(angles)
        min_angle = min(min_angle, cell_min)
        cell_min < 20 && (n_bad += 1)
    end
    @printf("min interior angle = %.2f deg, cells below 20 deg = %d / %d\n", min_angle, n_bad, n_cells)
    return nothing
end

function size_histogram(dx, dy)
    sizes = max.(dx, dy)
    bins = (1.0, 2.0, 4.0, 5.0, 10.0, 20.0, 40.0, 50.0, Inf)
    labels = ("≤1", "≤2", "≤4", "≤5", "≤10", "≤20", "≤40", "≤50", ">50")
    previous = 0.0
    for (limit, label) in zip(bins, labels)
        count_bin = count(s -> previous < s <= limit + 1.0e-8, sizes)
        @printf("  %4s km : %d\n", label, count_bin)
        previous = limit
    end
    return nothing
end

function main()
    t_mesh = @elapsed mesh = subduction_setup_mesh()
    out = joinpath(dirname(@__DIR__), "output", "subduction_setup_free_surface")
    mkpath(out)

    t_full = @elapsed dx, dy = write_mesh(mesh.model, mesh.region, mesh.surface_layer, mesh.trench, joinpath(out, "full"))

    outer_region, outer_layers = region_of(mesh.outer, mesh)
    t_outer = @elapsed write_mesh(mesh.outer, outer_region, outer_layers, mesh.trench, joinpath(out, "outer"))

    inner_region = fill(1, num_cells(mesh.inner))
    inner_layers = fill(0, num_cells(mesh.inner))
    t_inner = @elapsed write_mesh(mesh.inner, inner_region, inner_layers, mesh.trench, joinpath(out, "inner"))

    n_inner = count(==(1), mesh.region)
    n_outer = count(==(2), mesh.region)
    n_lid = count(==(3), mesh.region)
    @printf("domain x = [%.0f, %.0f] km, y = [%.0f, 0] km, free-surface lid = %.0f km / %d layers\n",
        mesh.box[1], mesh.box[2], mesh.box[3], mesh.lid, mesh.layers)
    @printf("JustRelax box x = [%.0f, %.0f] km, y = [%.0f, %.0f] km, cells %d\n",
        mesh.jr_box[1], mesh.jr_box[2], mesh.jr_box[3], mesh.jr_box[4], n_inner)
    @printf("halo x = [%.0f, %.0f] km, y = [%.0f, %.0f] km\n",
        mesh.halo_box[1], mesh.halo_box[2], mesh.halo_box[3], mesh.halo_box[4])
    @printf("cells: inner %d, FEM body %d, lid %d, total %d\n",
        n_inner, n_outer, n_lid, length(mesh.region))
    @printf("cell size min/max = %.3f / %.3f km\n", min(minimum(dx), minimum(dy)), max(maximum(dx), maximum(dy)))
    println("cell-size histogram:")
    size_histogram(dx, dy)
    report_quality(mesh.model)
    @printf("time startup %.3f s\n", t_startup)
    @printf("time mesh generation %.3f s\n", t_mesh)
    @printf("time VTK full/outer/inner %.3f / %.3f / %.3f s\n", t_full, t_outer, t_inner)
    println("wrote ", out)
    return out
end

main()

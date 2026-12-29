# Marker and advection checks in the style of JustPIC, LaMEM, and pTatin:
# occupancy, regular layout, phase assignment, Q1 projection, uniform
# translation, solid-body rotation, stretched-grid seeding, marker control
# under pure shear, and a sinking inclusion whose markers move.

using Test
using FEM_VES
using Gridap: VectorValue

function _circle_phase(x, radius = 0.15)
    return (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= radius^2 ? 2 : 1
end

function _unit_vertices(n)
    axis = collect(range(0.0, 1.0; length = n))
    return (axis, axis)
end

@testset "marker initialisation occupancy" begin
    vertices = _unit_vertices(5)
    markers = MarkerSet(vertices, x -> _circle_phase(x), 2; nxcell = (2, 2), history = false)
    counts = marker_cell_counts(markers)
    @test length(counts) == 16
    @test all(==(4), counts)
    @test marker_count(markers) == 64
    n_inc = 0
    foreach_marker(markers) do ip, I, x
        n_inc += marker_phase(markers, ip, I) == 2
        @test 0 < x[1] < 1
        @test 0 < x[2] < 1
    end
    @test n_inc > 0
    @test n_inc < marker_count(markers)
end

@testset "regular marker layout matches JustPIC spacing" begin
    vertices = _unit_vertices(5)
    markers = MarkerSet(vertices, _ -> 1, 1; nxcell = (3, 2), history = false)
    @test all(==(6), marker_cell_counts(markers))
    dx = 0.25
    xs = Float64[]
    ys = Float64[]
    foreach_marker(markers) do _, I, x
        I == (2, 2) || return
        push!(xs, x[1])
        push!(ys, x[2])
    end
    @test sort(unique(xs)) ≈ [0.0 + (i - 0.5) * dx / 3 for i in 1:3]
    @test sort(unique(ys)) ≈ [0.0 + (j - 0.5) * dx / 2 for j in 1:2]
end

@testset "3D marker occupancy" begin
    axis = collect(range(0.0, 1.0; length = 3))
    markers = MarkerSet((axis, axis, axis), _ -> 1, 1; nxcell = (2, 2, 2), history = false)
    counts = marker_cell_counts(markers)
    @test length(counts) == 8
    @test all(==(8), counts)
    @test marker_count(markers) == 64
end

@testset "3D uniform translation" begin
    axis = collect(range(0.0, 1.0; length = 5))
    markers = MarkerSet((axis, axis, axis), _ -> 1, 1; nxcell = (2, 2, 2), history = false)
    before = marker_points(markers)
    velocity(x) = (0.15, -0.1, 0.05)
    dt = 0.2
    advect_markers!(markers, velocity, dt; inject = false)
    after = marker_points(markers)
    @test length(after) == length(before)
    moved = 0
    for p in before
        q = (p[1] + 0.15 * dt, p[2] - 0.1 * dt, p[3] + 0.05 * dt)
        (0.02 < q[1] < 0.98 && 0.02 < q[2] < 0.98 && 0.02 < q[3] < 0.98) || continue
        nearest = minimum(hypot(a[1] - q[1], a[2] - q[2], a[3] - q[3]) for a in after)
        @test nearest < 1.0e-12
        moved += 1
    end
    @test moved > 0
end

@testset "Q1 phase projection recovers a constant field" begin
    markers = MarkerSet(_unit_vertices(5), _ -> 1, 2; nxcell = 4, history = false)
    project_phase_ratios!(markers)
    ratios = phase_ratios_at(markers, (0.37, 0.62))
    @test ratios[1] ≈ 1.0 atol = 1.0e-12
    @test ratios[2] ≈ 0.0 atol = 1.0e-12
    @test sum(ratios) ≈ 1.0 atol = 1.0e-12
end

@testset "Q1 phase projection of a circle" begin
    markers = MarkerSet(_unit_vertices(9), x -> _circle_phase(x), 2; nxcell = 4, history = false)
    project_phase_ratios!(markers)
    inside = phase_ratios_at(markers, (0.5, 0.5))
    outside = phase_ratios_at(markers, (0.05, 0.05))
    @test inside[2] > 0.8
    @test outside[1] > 0.8
    @test sum(inside) ≈ 1.0 atol = 1.0e-12
    @test sum(outside) ≈ 1.0 atol = 1.0e-12
end

@testset "uniform translation" begin
    markers = MarkerSet(_unit_vertices(5), _ -> 1, 1; nxcell = (2, 2), history = false)
    before = marker_points(markers)
    velocity(x) = (0.2, -0.1)
    dt = 0.25
    advect_markers!(markers, velocity, dt; inject = false)
    after = marker_points(markers)
    @test length(after) == length(before)
    # Interior markers that stay inside the box move by v dt. Boundary
    # clamping can hold a marker that would otherwise leave.
    moved = 0
    for p in before
        q = (p[1] + 0.2 * dt, p[2] - 0.1 * dt)
        (0.02 < q[1] < 0.98 && 0.02 < q[2] < 0.98) || continue
        nearest = minimum(hypot(a[1] - q[1], a[2] - q[2]) for a in after)
        @test nearest < 1.0e-12
        moved += 1
    end
    @test moved > 0
    foreach_marker(markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
end

@testset "phase labels travel with uniform translation" begin
    markers = MarkerSet(_unit_vertices(9), x -> _circle_phase(x), 2; nxcell = (2, 2), history = false)
    c0 = marker_centroid(markers, 2)
    velocity(x) = (0.1, 0.0)
    dt = 0.5
    advect_markers!(markers, velocity, dt; inject = false)
    c1 = marker_centroid(markers, 2)
    @test c1[1] ≈ c0[1] + 0.05 atol = 1.0e-3
    @test c1[2] ≈ c0[2] atol = 1.0e-3
end

@testset "solid-body rotation returns after one turn" begin
    markers = MarkerSet(_unit_vertices(9), _ -> 1, 1; nxcell = (2, 2), history = false)
    before = marker_points(markers)
    ω = 2π
    velocity(x) = (-ω * (x[2] - 0.5), ω * (x[1] - 0.5))
    dt = 0.02
    nstep = round(Int, 1 / dt)
    for _ in 1:nstep
        advect_markers!(markers, velocity, dt; inject = false, method = :rk2)
    end
    after = marker_points(markers)
    # RK2 on a circular orbit is not exact, but one full turn should return
    # close to the start. JustPIC and LaMEM use the same closed-orbit check.
    err = 0.0
    for p in before
        0.2 < p[1] < 0.8 && 0.2 < p[2] < 0.8 || continue
        nearest = minimum(hypot(a[1] - p[1], a[2] - p[2]) for a in after)
        err = max(err, nearest)
    end
    @test err < 0.03
end

@testset "RK4 returns closer than RK2 after one turn" begin
    ω = 2π
    velocity(x) = (-ω * (x[2] - 0.5), ω * (x[1] - 0.5))
    dt = 0.02
    nstep = round(Int, 1 / dt)
    errors = Dict{Symbol, Float64}()
    for method in (:rk2, :rk4)
        markers = MarkerSet(_unit_vertices(9), _ -> 1, 1; nxcell = (2, 2), history = false)
        before = marker_points(markers)
        for _ in 1:nstep
            advect_markers!(markers, velocity, dt; inject = false, method = method)
        end
        after = marker_points(markers)
        err = 0.0
        for p in before
            0.2 < p[1] < 0.8 && 0.2 < p[2] < 0.8 || continue
            nearest = minimum(hypot(a[1] - p[1], a[2] - p[2]) for a in after)
            err = max(err, nearest)
        end
        errors[method] = err
    end
    @test errors[:rk4] < errors[:rk2]
    @test errors[:rk4] < 0.01
end

@testset "rotating circle keeps its centroid and radius" begin
    markers = MarkerSet(_unit_vertices(9), x -> _circle_phase(x, 0.12), 2; nxcell = 4, history = false)
    c0 = marker_centroid(markers, 2)
    radii0 = Float64[]
    foreach_marker(markers) do ip, I, x
        marker_phase(markers, ip, I) == 2 || return
        push!(radii0, hypot(x[1] - 0.5, x[2] - 0.5))
    end
    ω = 2π
    velocity(x) = (-ω * (x[2] - 0.5), ω * (x[1] - 0.5))
    dt = 0.02
    for _ in 1:round(Int, 1 / dt)
        advect_markers!(markers, velocity, dt; inject = false, method = :rk2)
    end
    c1 = marker_centroid(markers, 2)
    radii1 = Float64[]
    foreach_marker(markers) do ip, I, x
        marker_phase(markers, ip, I) == 2 || return
        push!(radii1, hypot(x[1] - 0.5, x[2] - 0.5))
    end
    @test hypot(c1[1] - c0[1], c1[2] - c0[2]) < 0.02
    @test abs(sum(radii1) / length(radii1) - sum(radii0) / length(radii0)) < 0.02
end

@testset "stretched marker vertices refine the inner band" begin
    uniform = stretched_marker_vertices(; n = 8, ninner = 4)
    @test length(uniform[1]) == 9
    @test uniform[1][1] == 0.0
    @test uniform[1][end] == 1.0
    @test 0.25 in uniform[1]
    @test 0.75 in uniform[1]
    fine = stretched_marker_vertices(; n = 8, ninner = 8)
    @test length(fine[1]) > length(uniform[1])
    @test all(diff(fine[1]) .> 0)
    markers = MarkerSet(fine, x -> _circle_phase(x), 2; nxcell = (2, 2), history = false)
    @test all(==(4), marker_cell_counts(markers))
    cube = stretched_marker_vertices(;
        n = 8, ninner = 4,
        box = (0.25, 0.75, 0.25, 0.75, 0.25, 0.75),
        domain = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    )
    @test length(cube) == 3
    @test length(cube[1]) == 9
    @test 0.25 in cube[3]
end

@testset "stretched grid keeps the same marker count in every cell" begin
    xv = [0.0, 0.1, 0.3, 0.6, 1.0]
    yv = [0.0, 0.2, 0.5, 0.7, 1.0]
    markers = MarkerSet((xv, yv), _ -> 1, 1; nxcell = (2, 2), history = false)
    counts = marker_cell_counts(markers)
    @test all(==(4), counts)
    velocity(x) = (0.05, 0.0)
    advect_markers!(markers, velocity, 0.2; inject = false)
    @test all(>=(1), marker_cell_counts(markers))
    foreach_marker(markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
end

@testset "pure shear keeps occupancy with injection" begin
    markers = MarkerSet(_unit_vertices(5), x -> _circle_phase(x, 0.2), 2; nxcell = (2, 2), history = false)
    velocity(x) = (x[1] - 0.5, -(x[2] - 0.5))
    dt = 0.05
    for _ in 1:8
        advect_markers!(markers, velocity, dt; inject = true)
    end
    @test all(>=(1), marker_cell_counts(markers))
    foreach_marker(markers) do ip, I, x
        @test marker_phase(markers, ip, I) in (1, 2)
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
    project_phase_ratios!(markers)
    ratios = phase_ratios_at(markers, (0.5, 0.5))
    @test sum(ratios) ≈ 1.0 atol = 1.0e-12
end

@testset "Q2 velocity interpolation is exact for a linear field" begin
    problem = maxwell_simple_shear(; n = 4, dt = 0.01)
    solve_stokes!(problem)
    sample = FEM_VES._fe_velocity(problem.uh)
    for x in ((0.25, 0.25), (0.5, 0.75), (0.1, 0.9))
        v = sample(x)
        @test v[1] ≈ 2 * (x[2] - 0.5) atol = 1.0e-10
        @test v[2] ≈ 0.0 atol = 1.0e-10
    end
end

@testset "marker sinking inclusion" begin
    problem = sinking_inclusion(; n = 8, G = Inf, markers = (; nxcell = 4, history = false))
    y0 = marker_centroid(problem.markers, 2)[2]
    for _ in 1:4
        solve_stokes!(problem)
    end
    y1 = marker_centroid(problem.markers, 2)[2]
    @test sample_velocity(problem, (0.5, 0.5))[2] < 0
    @test y1 < y0
    foreach_marker(problem.markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
end

@testset "Eulerian sinking inclusion stays the default" begin
    problem = sinking_inclusion(; n = 8, G = Inf)
    @test problem.markers === nothing
    solve_stokes!(problem)
    @test sample_velocity(problem, (0.5, 0.5))[2] < 0
end

@testset "marker Maxwell simple shear" begin
    eulerian = maxwell_simple_shear(; n = 4, dt = 0.01)
    marked = maxwell_simple_shear(; n = 4, dt = 0.01)
    enable_markers!(marked; nxcell = 4, history = true, rotate = true)
    for _ in 1:5
        solve_stokes!(eulerian)
        solve_stokes!(marked)
    end
    @test mean_stress(marked, 1, 2) > 0
    @test mean_stress(marked, 1, 2) ≈ mean_stress(eulerian, 1, 2) rtol = 0.05
end

@testset "marker setup reader" begin
    setup = read_setup(joinpath(@__DIR__, "..", "setups", "sinking_inclusion_markers.toml"))
    @test setup.problem == "sinking_inclusion"
    markers = FEM_VES.setup_markers(setup)
    @test markers.enabled
    @test markers.nxcell == 4
    @test markers.history == false
end

function _phase_radius_span(markers, phase)
    centre = marker_centroid(markers, phase)
    radii = Float64[]
    foreach_marker(markers) do ip, I, x
        marker_phase(markers, ip, I) == phase || return
        push!(radii, hypot(x[1] - centre[1], x[2] - centre[2]))
    end
    return maximum(radii) - minimum(radii)
end

@testset "commit=false leaves markers frozen" begin
    problem = sinking_inclusion(; n = 8, G = Inf, markers = (; nxcell = 2, history = false))
    before = marker_points(problem.markers)
    solve_stokes!(problem; commit = false)
    @test marker_points(problem.markers) == before
    solve_stokes!(problem; commit = true)
    @test marker_points(problem.markers) != before
end

@testset "marker shear band deforms the weak circle" begin
    problem = shear_band(; n = 8, markers = (; nxcell = 2, history = true, rotate = true))
    span0 = _phase_radius_span(problem.markers, 2)
    for _ in 1:2
        solve_stokes!(problem; picard_stol = 5.0e-5, picard_maxit = 400)
    end
    span1 = _phase_radius_span(problem.markers, 2)
    @test span1 > span0
    @test all(>=(1), marker_cell_counts(problem.markers))
    foreach_marker(problem.markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
    mktempdir() do dir
        path = write_marker_vtk(problem.markers, joinpath(dir, "markers"))
        @test isfile(path)
        text = read(path, String)
        @test endswith(path, ".vtp")
        @test occursin("PolyData", text)
        @test occursin("Name=\"phase\"", text)
    end
end

@testset "nested rectangle markers share one set and sink" begin
    coupling = solve_rectangle_coupling(;
        n = 8, maxiter = 15, markers = (; nxcell = 2, history = false), steps = 2,
    )
    @test coupling.outer.markers === coupling.inner.markers
    @test coupling.monolithic.markers !== coupling.outer.markers
    y0 = 0.5
    y1 = marker_centroid(coupling.outer.markers, 2)[2]
    @test y1 < y0
    @test sample_velocity(coupling.inner, (0.5, 0.5))[2] < 0
    frozen = marker_points(coupling.outer.markers)
    solve_stokes!(coupling.outer; commit = false)
    @test marker_points(coupling.outer.markers) == frozen
    foreach_marker(coupling.outer.markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
end

@testset "nested shear band markers stay shared" begin
    coupling = solve_shear_band_coupling(;
        n = 8, steps = 1, maxiter = 15, verbose = false,
        markers = (; nxcell = 2, history = true, rotate = true),
    )
    @test coupling.outer.markers === coupling.inner.markers
    @test coupling.monolithic.markers !== coupling.outer.markers
    @test marker_count(coupling.outer.markers) > 0
    nested = marker_centroid(coupling.outer.markers, 2)
    mono = marker_centroid(coupling.monolithic.markers, 2)
    @test hypot(nested[1] - 0.5, nested[2] - 0.5) > 0.05
    @test hypot(nested[1] - mono[1], nested[2] - mono[2]) < 0.05
    @test _phase_radius_span(coupling.outer.markers, 2) > 0
    frozen = marker_points(coupling.outer.markers)
    solve_stokes!(coupling.outer; commit = false, picard_stol = 5.0e-5, picard_maxit = 400)
    @test marker_points(coupling.outer.markers) == frozen
    foreach_marker(coupling.outer.markers) do ip, I, x
        @test marker_phase(coupling.outer.markers, ip, I) in (1, 2)
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
    end
end

@testset "nested brick markers share one set and sink" begin
    coupling = solve_brick_coupling(;
        n = 4, maxiter = 15, markers = (; nxcell = 2, history = false), steps = 2,
    )
    @test coupling.outer.markers === coupling.inner.markers
    @test coupling.monolithic.markers !== coupling.outer.markers
    z1 = marker_centroid(coupling.outer.markers, 2)[3]
    @test z1 < 0.5
    @test sample_velocity(coupling.inner, (0.5, 0.5, 0.5))[3] < 0
    frozen = marker_points(coupling.outer.markers)
    solve_stokes!(coupling.outer; commit = false)
    @test marker_points(coupling.outer.markers) == frozen
    foreach_marker(coupling.outer.markers) do _, _, x
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
        @test 0 <= x[3] <= 1
    end
end

@testset "nested 3D shear band markers stay shared" begin
    coupling = solve_shear_band_coupling_3d(;
        n = 8, steps = 1, maxiter = 12, verbose = false,
        markers = (; nxcell = 2, history = true, rotate = true),
    )
    @test coupling.outer.markers === coupling.inner.markers
    @test coupling.monolithic.markers !== coupling.outer.markers
    @test marker_count(coupling.outer.markers) > 0
    nested = marker_centroid(coupling.outer.markers, 2)
    mono = marker_centroid(coupling.monolithic.markers, 2)
    @test hypot(nested[1] - 0.5, nested[2] - 0.5, nested[3] - 0.5) > 0.04
    @test hypot(nested[1] - mono[1], nested[2] - mono[2], nested[3] - mono[3]) < 0.08
    frozen = marker_points(coupling.outer.markers)
    solve_stokes!(coupling.outer; commit = false, picard_stol = 5.0e-5, picard_maxit = 400)
    @test marker_points(coupling.outer.markers) == frozen
    foreach_marker(coupling.outer.markers) do ip, I, x
        @test marker_phase(coupling.outer.markers, ip, I) in (1, 2)
        @test 0 <= x[1] <= 1
        @test 0 <= x[2] <= 1
        @test 0 <= x[3] <= 1
    end
end

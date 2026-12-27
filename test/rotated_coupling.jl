# Rotated rectangle, body-fitted on both sides of the cut, against one solve of
# that same mesh. Positive angles point northeast and negative angles point
# southeast.
#
#   julia --project=. test/rotated_coupling.jl

using Test
using FEM_VES
import Gridap

@testset "rotated mesh" begin
    s = sin(π / 4)
    northeast = rotated_split()
    @test northeast.frame.ex[1] ≈ s
    @test northeast.frame.ex[2] ≈ s
    southeast = rotated_split(; angle = -45)
    @test southeast.frame.ex[1] ≈ s
    @test southeast.frame.ex[2] ≈ -s
    for angle in (-135, -30, 30, 135, 225)
        rotated_split(; angle = angle)
    end
    @test_throws ArgumentError rotated_split(; angle = 0)
    @test_throws ArgumentError rotated_split(; angle = 90)
    cropped = rotated_split(; half_length = 0.6)
    @test Gridap.Geometry.num_cells(cropped.inner) > 0
    @test Gridap.Geometry.num_cells(cropped.outer) > 0
end

function _quad_area(coords, ids)
    bl, br, tl, tr = coords[Int(ids[1])], coords[Int(ids[2])], coords[Int(ids[3])], coords[Int(ids[4])]
    return (br[1] - bl[1]) * (tr[2] - bl[2]) - (br[2] - bl[2]) * (tr[1] - bl[1]) +
        (tr[1] - bl[1]) * (tl[2] - bl[2]) - (tr[2] - bl[2]) * (tl[1] - bl[1])
end

@testset "cropped polygon inclusion" begin
    split = rotated_split(; nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45)
    polygon = clip_rectangle_to_unit_square(split.frame)
    @test length(polygon) == 8
    coords = collect(Gridap.Geometry.get_node_coordinates(split.model))
    cells = Gridap.Geometry.get_cell_node_ids(split.model)
    areas = [_quad_area(coords, ids) for ids in cells]
    @test all(>(0), areas)
    @test sum(areas) ≈ 2.0 atol = 1.0e-8
    inner_coords = collect(Gridap.Geometry.get_node_coordinates(split.inner))
    @test all(p -> -1.0e-10 <= p[1] <= 1 + 1.0e-10 && -1.0e-10 <= p[2] <= 1 + 1.0e-10, inner_coords)
    coupling = solve_rotated_coupling(;
        nξ = 8, nη = 8, n_out = 3, half_length = 0.45, half_width = 0.45, angle = 45, maxiter = 20,
    )
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    @test monolithic < 0
    @test coupled < 0
    @test coupling.velocity_error < 0.08
end

function _coupling_matches(; angle)
    coupling = solve_rotated_coupling(; nξ = 8, nη = 4, n_out = 3, angle = angle, maxiter = 20)
    monolithic = sample_velocity(coupling.monolithic, (0.5, 0.5))[2]
    coupled = sample_velocity(coupling.inner, (0.5, 0.5))[2]
    @test monolithic < 0
    @test coupled < 0
    # The cut stress is one-sided, so this coarse mesh levels off near 5%.
    @test coupling.velocity_error < 0.08
    @test abs(coupled - monolithic) / abs(monolithic) < 0.02
    return coupling.velocity_error
end

@testset "rotated rectangle coupling" begin
    _coupling_matches(; angle = 45)
    _coupling_matches(; angle = -45)
end

@testset "inclined plastic coupling" begin
    coupling = solve_shear_band_coupling_rotated(;
        nξ = 8, nη = 8, n_out = 4, steps = 8, maxiter = 20, ω = 0.2, verbose = false,
    )
    # Direct nodal-force transfer stays close through yield. The earlier
    # sampled-traction loop drifted past 3e-3 at step 7 on this mesh.
    @test coupling.step_error[6] < 5.0e-4
    @test coupling.step_error[end] < 3.0e-3
    @test all(error -> error < 3.0e-3, coupling.step_error)
end

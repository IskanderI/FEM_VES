# Analytic checks of the Schur KSP. The same tests run on one rank and on two.

using Test
using FEM_VES
using GeoParams
using Gridap
using Gridap: ε, get_free_dof_values

function _shear_range(problem)
    strains = collect(ε(problem.uh)(problem.points))
    exy = [float(q[1, 2]) for cell in strains for q in cell]
    return minimum(exy), maximum(exy)
end

function _viscous(; g = 0.0)
    return SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = g),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
    )
end

@testset "viscosity-weighted Schur" begin
    dt = 0.01
    εdot = 1.0
    η = 1.0
    G = 1.0
    problem = maxwell_simple_shear(; n = 4, dt = dt, η = η, G = G, εdot = εdot)
    solve_stokes!(problem)
    η_ve = effective_viscosity(η, G, dt)
    @test mean_stress(problem, 1, 2) ≈ 2 * η_ve * εdot rtol = 1.0e-8
    gamg = maxwell_simple_shear(; n = 4, dt = dt, η = η, G = G, εdot = εdot)
    solve_stokes!(gamg; velocity_pc = :gamg, rtol = 1.0e-10)
    @test mean_stress(gamg, 1, 2) ≈ 2 * η_ve * εdot rtol = 1.0e-6
    @test abs(mean_stress(problem, 1, 1)) < 1.0e-8
    @test abs(mean_stress(problem, 2, 2)) < 1.0e-8

    herrendorfer = herrendorfer_simple_shear(; n = 4, dt = 500.0, inertia = true)
    solve_stokes!(herrendorfer)
    @test mean_stress(herrendorfer, 1, 2) ≈ 0.4 rtol = 1.0e-6
    lo, hi = _shear_range(herrendorfer)
    @test hi - lo < 1.0e-16
    @test (lo + hi) / 2 ≈ 4.0e-9 / (2 * 150.0e3) rtol = 1.0e-3

    rotated = rotated_split(; nξ = 4, nη = 2, n_out = 2)
    unstructured = StokesProblem(
        rotated.model, (_viscous(; g = 1.0),), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4,
    )
    solve_stokes!(unstructured)
    velocity = sample_velocity(unstructured, (0.5, 0.5))
    @test sqrt(velocity ⋅ velocity) < 1.0e-8
    @test isfinite(sample_pressure(unstructured, (0.5, 0.5)))

    mantle = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 3300.0),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
    )
    hydrostatic = StokesProblem(
        cartesian_box((0.0, 1.0e6, 0.0, 1.0e6), (4, 4)),
        (mantle,), _ -> 1, _ -> VectorValue(0.0, 0.0); dt = 1.0e10,
    )
    solve_stokes!(hydrostatic)
    @test sqrt(sample_velocity(hydrostatic, (5.0e5, 5.0e5)) ⋅ sample_velocity(hydrostatic, (5.0e5, 5.0e5))) < 1.0e-12
    @test sample_pressure(hydrostatic, (5.0e5, 1.0e5)) > sample_pressure(hydrostatic, (5.0e5, 9.0e5))

    split = rectangle_split(8; x = (0.25, 0.75), y = (0.25, 0.75))
    function framed(traction)
        framed_problem = StokesProblem(
            split.outer, (_viscous(),), _ -> 1, _ -> VectorValue(0.0, 0.0);
            dt = 1.0, degree = 4, neumann_tag = "interface",
        )
        framed_problem.traction.f = traction
        solve_stokes!(framed_problem)
        return framed_problem
    end
    still = framed(_ -> VectorValue(0.0, 0.0))
    pushed = framed(_ -> VectorValue(1.0, 0.0))
    quiet = sample_velocity(still, (0.1, 0.1))
    moving = sample_velocity(pushed, (0.1, 0.1))
    @test sqrt(quiet ⋅ quiet) < 1.0e-8
    @test sqrt(moving ⋅ moving) > 1.0e-6
end

@testset "owned cell split" begin
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (4, 4))
    n = num_cells(model)
    @test collect(owned_cells(n)) ⊆ 1:n
    @test cell_owner(1, n) isa Integer
    mpi_nprocs() == 1 && @test isempty(ghost_cells(model))
end

@testset "serial runs skip shared windows" begin
    problem = maxwell_simple_shear(; n = 4)
    solve_stokes!(problem)
    if mpi_nprocs() == 1
        @test !shared_enabled()
        @test shared_window_count() == 0
    end
end

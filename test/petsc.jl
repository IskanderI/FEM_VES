# The default Stokes solver and backend = :petsc solve the same saddle:
# exact velocity block, pressure preconditioned by ∫ p q / η dΩ.

using Gridap: ε, get_free_dof_values

function _shear_range(problem)
    strains = collect(ε(problem.uh)(problem.points))
    exy = [float(q[1, 2]) for cell in strains for q in cell]
    return minimum(exy), maximum(exy)
end

@testset "viscosity-weighted Schur" begin
    dt = 0.01
    εdot = 1.0
    η = 1.0
    G = 1.0
    julia_problem = maxwell_simple_shear(; n = 4, dt = dt, η = η, G = G, εdot = εdot)
    petsc_problem = maxwell_simple_shear(; n = 4, dt = dt, η = η, G = G, εdot = εdot)
    for _ in 1:2
        solve_stokes!(julia_problem)
        solve_stokes!(petsc_problem; backend = :petsc)
        @test get_free_dof_values(julia_problem.uh) ≈ get_free_dof_values(petsc_problem.uh) atol = 1e-8 rtol = 1e-8
        @test get_free_dof_values(julia_problem.ph) ≈ get_free_dof_values(petsc_problem.ph) atol = 1e-8 rtol = 1e-8
        @test mean_stress(julia_problem, 1, 2) ≈ mean_stress(petsc_problem, 1, 2) atol = 1e-8 rtol = 1e-8
    end

    julia_h = herrendorfer_simple_shear(; n = 4, dt = 500.0, inertia = true)
    petsc_h = herrendorfer_simple_shear(; n = 4, dt = 500.0, inertia = true)
    solve_stokes!(julia_h)
    solve_stokes!(petsc_h; backend = :petsc)
    @test mean_stress(julia_h, 1, 2) ≈ 0.4 rtol = 1e-6
    @test mean_stress(petsc_h, 1, 2) ≈ 0.4 rtol = 1e-6
    @test get_free_dof_values(julia_h.uh) ≈ get_free_dof_values(petsc_h.uh) atol = 1e-14 rtol = 1e-6
    lo, hi = _shear_range(julia_h)
    @test hi - lo < 1.0e-16
    @test (lo + hi) / 2 ≈ 4.0e-9 / (2 * 150.0e3) rtol = 1.0e-3
end

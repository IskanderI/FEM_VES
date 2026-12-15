# Maxwell simple shear on a unit square.
#
#   julia --project=. examples/simple_shear.jl

using FEM_VES
using Printf

dt = 0.01
steps = 100
problem = maxwell_simple_shear(; n = 4, dt = dt)
for _ in 1:steps
    solve_stokes!(problem)
end
t = steps * dt
numerical = mean_stress(problem, 1, 2)
exact = maxwell_shear_stress(t; εdot = 1.0, η = 1.0, G = 1.0)
@printf("t = %.3f   τ_xy = %.6e   exact = %.6e   rel = %.3e\n", t, numerical, exact, abs(numerical - exact) / exact)

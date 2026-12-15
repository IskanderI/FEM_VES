# Heavier circle in a no-slip box. Viscous speed on two meshes, then a Maxwell
# run on the coarser mesh compared with its viscous limit.
#
#   julia --project=. examples/sinking_inclusion.jl

using FEM_VES
using Printf

function center_speed(problem)
    solve_stokes!(problem)
    return sample_velocity(problem, (0.5, 0.5))[2]
end

viscous_16 = sinking_inclusion(; n = 16, G = Inf)
viscous_32 = sinking_inclusion(; n = 32, G = Inf)
v16 = center_speed(viscous_16)
v32 = center_speed(viscous_32)
@printf("viscous center Vy   16² = %.6e   32² = %.6e   rel = %.3e\n", v16, v32, abs(v16 - v32) / abs(v32))

maxwell = sinking_inclusion(; n = 16, dt = 0.25, G = 1.0)
vy = 0.0
for step in 1:20
    global vy
    solve_stokes!(maxwell)
    vy = sample_velocity(maxwell, (0.5, 0.5))[2]
end
@printf("Maxwell t = %.2f   Vy = %.6e   viscous = %.6e   rel = %.3e\n", 20 * 0.25, vy, v16, abs(vy - v16) / abs(v16))

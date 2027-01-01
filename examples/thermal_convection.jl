# Bottom-heated box with temperature-dependent density and dislocation creep.
#
#   julia --project=. --startup-file=no examples/thermal_convection.jl

using FEM_VES
using GeoParams
using Gridap: VectorValue
using Printf

function convection_material()
    return SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 3300.0, α = 3.0e-5, β = 0.0, T0 = 1600.0, P0 = 0.0),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology((
            DislocationCreep(;
                n = 3.5, A = 1.0e-16, E = 530.0e3, V = 15.0e-6, Apparatus = Invariant,
            ),
            DiffusionCreep(;
                n = 1.0, A = 1.0e-20, E = 375.0e3, V = 6.0e-6, d = 1.0e-3, Apparatus = Invariant,
            ),
        )),
        Conductivity = ConstantConductivity(; k = 3.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1050.0),
    )
end

function run_thermal_convection(; n = 16, steps = 5, dt = 1.0e10)
    model = cartesian_box((0.0, 1.0e6, 0.0, 1.0e6), (n, n))
    tags, masks = tag_box_free_slip!(model)
    problem = StokesProblem(
        model, (convection_material(),), _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = dt,
        dirichlet_tags = tags,
        dirichlet_masks = masks,
        viscosity_cutoff = (1.0e18, 1.0e26),
        temperature = (;
            initial = x -> 1600.0 - 500.0 * (x[2] / 1.0e6) + 20.0 * cos(2π * x[1] / 1.0e6),
            dirichlet = x -> 1600.0 - 500.0 * (x[2] / 1.0e6),
            tags = tags,
        ),
    )
    for step in 1:steps
        solve_stokes!(problem)
        vy = sample_velocity(problem, (5.0e5, 5.0e5))[2]
        Tmid = problem.thermal.Th(VectorValue(5.0e5, 5.0e5))
        @printf("step %d  Vy %.3e  Tmid %.1f\n", step, vy, Tmid)
    end
    return problem
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_thermal_convection()
end

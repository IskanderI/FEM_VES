"""
    maxwell_simple_shear(; n = 4, dt = 0.01, η = 1, G = 1, εdot = 1)

Unit square, one Maxwell material, Dirichlet velocity `u_x = 2 εdot (y - 1/2)`,
`u_y = 0`. The tensor shear rate is `εdot`.
"""
function maxwell_simple_shear(; n::Integer = 4, dt = 0.01, η = 1.0, G = 1.0, εdot = 1.0)
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(
            (
                LinearViscous(; η = η),
                ConstantElasticity(; G = G),
            )
        ),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    udiri(x) = VectorValue(2 * εdot * (x[2] - 0.5), 0.0)
    return StokesProblem(model, (material,), _ -> 1, udiri; dt = dt)
end

"""
    sinking_inclusion(; n = 16, dt = 0.25, G = Inf, radius = 0.15)

No-slip unit square. A circle of radius `radius` has density 2 and the
surroundings density 1. Viscosity is 1. `G == Inf` omits elasticity.
"""
function sinking_inclusion(; n::Integer = 16, dt = 0.25, G = Inf, radius = 0.15)
    materials = (
        _inclusion_material(1, 1.0, G),
        _inclusion_material(2, 2.0, G),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= radius^2 ? 2 : 1
    udiri(x) = VectorValue(0.0, 0.0)
    # The density jump is discontinuous. A higher quadrature degree than the
    # polynomial degree of the Q2 form keeps the circle from aliasing onto one cell.
    return StokesProblem(model, materials, phase_at, udiri; dt = dt, degree = 6)
end

function _inclusion_material(phase, ρ, G)
    viscous = LinearViscous(; η = 1.0)
    rheology = isinf(G) ? (viscous,) : (viscous, ConstantElasticity(; G = G))
    return SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = ρ),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology(rheology),
    )
end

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

"""
    rotated_inclusion(; nξ = 8, nη = 4, n_out = 3, angle = 45, free_surface = false)

Unit square with the heavier rotated rectangle in the middle. Viscosity is 1
and the density is 2 inside the rectangle and 1 outside. The walls are no-slip.
`free_surface` opens the top.
"""
function rotated_inclusion(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        angle::Real = 45,
        free_surface::Bool = false,
    )
    split = rotated_split(; nξ = nξ, nη = nη, n_out = n_out, angle = angle)
    free_surface && tag_free_surface!(split.model)
    materials = (
        _inclusion_material(1, 1.0, Inf),
        _inclusion_material(2, 2.0, Inf),
    )
    frame = split.frame
    phase_at(x) = in_slab(frame, x) ? 2 : 1
    return StokesProblem(
        split.model, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = !free_surface,
    )
end

"""
    rotated_surface_inclusion(mesh::SurfaceLayerMesh)
    rotated_surface_inclusion(; nξ = 16, nη = 8, n_out = 6)

The rotated inclusion on one mesh: the box, the rectangle, and the refined lid.
Only the top boundary of the uppermost layer is a free surface. The side walls
and the bottom are no-slip.
"""
function rotated_surface_inclusion(mesh::SurfaceLayerMesh)
    model = _model_from_grid(mesh.grid)
    tag_open_top!(model)
    materials = (
        _inclusion_material(1, 1.0, Inf),
        _inclusion_material(2, 2.0, Inf),
    )
    frame = mesh.frame
    phase_at(x) = in_slab(frame, x) ? 2 : 1
    return StokesProblem(
        model, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
end

function rotated_surface_inclusion(;
        nξ::Integer = 16,
        nη::Integer = 8,
        n_out::Integer = 6,
        angle::Real = 45,
        layers::Integer = 10,
        band::Real = 0.1,
        growth::Real = 4,
        amplitude::Real = 0.04,
    )
    return rotated_surface_inclusion(
        rotated_surface_layers(;
            nξ = nξ,
            nη = nη,
            n_out = n_out,
            angle = angle,
            layers = layers,
            band = band,
            growth = growth,
            amplitude = amplitude,
        ),
    )
end

"""
    shear_band(; n = 16, dimension = 2, plastic = true)

Pure shear of a unit box around a soft inclusion of radius 0.1. This is the
JustRelax shear-band test, which is the Kaus / Lemiale / pTatin benchmark.
Both phases use one regularised Drucker–Prager law: friction 30°, dilation 0,
cohesion `1.6 / cos(30°)`, so the yield stress at zero pressure is 1.6, and
`η_vp = 0.01`. The shear modulus is 1 outside the inclusion and 0.5 inside.
`dt = 0.25`. The boundary velocity is the pure shear `(x, −y)` in 2D and
`(x, 0, −z)` in 3D. `plastic = false` drops the yield law and leaves Maxwell.
"""
function shear_band(; n::Integer = 16, dimension::Integer = 2, plastic::Bool = true)
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    materials = (
        _shear_band_material(1.0, C, ϕ, plastic),
        _shear_band_material(0.5, C, ϕ, plastic),
    )
    dimension == 2 || dimension == 3 || throw(ArgumentError("shear_band dimension is 2 or 3"))
    model, phase_at, udiri = _shear_setup(Val(dimension), n)
    return StokesProblem(model, materials, phase_at, udiri; dt = 0.25, degree = 4)
end

function _shear_setup(::Val{2}, n)
    radius2 = 0.1^2
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    udiri(x) = VectorValue(x[1], -x[2])
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= radius2 ? 2 : 1
    return model, phase_at, udiri
end

function _shear_setup(::Val{3}, n)
    radius2 = 0.1^2
    model = cartesian_box((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), (n, n, n))
    udiri(x) = VectorValue(x[1], 0.0, -x[3])
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2 <= radius2 ? 2 : 1
    return model, phase_at, udiri
end

function _shear_band_material(G, C, ϕ, plastic)
    viscous = LinearViscous(; η = 1.0)
    elastic = ConstantElasticity(; G = G, Kb = 5.0)
    rheology = plastic ?
        (viscous, elastic, DruckerPrager_regularised(; C = C, ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0.0)) :
        (viscous, elastic)
    return SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(rheology),
    )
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

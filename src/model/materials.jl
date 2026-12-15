"""
Scalar phase properties taken from a GeoParams `MaterialParams`.

`G == 0` or `NaN` means no elasticity, stored here as `Inf`, matching JustRelax:
the Maxwell viscosity then falls back to the viscous viscosity.
"""
struct PhaseProperties
    ρ::Float64
    η::Float64
    G::Float64
    g::Float64
end

function PhaseProperties(material)
    return PhaseProperties(
        float(compute_density(material.Density[1])),
        linear_viscosity(material),
        shear_modulus(material),
        float(compute_gravity(material.Gravity[1])),
    )
end

function linear_viscosity(material)
    for element in material.CompositeRheology[1].elements
        element isa LinearViscous && return float(element.η.val)
    end
    error("FEM_VES needs a LinearViscous element in the composite rheology")
end

function shear_modulus(material)
    G = float(get_G(material))
    return (isnan(G) || iszero(G)) ? Inf : G
end

"Downward body force. +y is up in 2D and +z is up in 3D, and `g` is positive."
function body_force(phase::PhaseProperties, ::Val{2})
    return VectorValue(0.0, -phase.ρ * phase.g)
end

function body_force(phase::PhaseProperties, ::Val{3})
    return VectorValue(0.0, 0.0, -phase.ρ * phase.g)
end

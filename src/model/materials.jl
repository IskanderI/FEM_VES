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
    "Regularised Drucker–Prager is present."
    plastic::Bool
    C::Float64
    sinϕ::Float64
    cosϕ::Float64
    sinΨ::Float64
    η_vp::Float64
    Kb::Float64
end

function PhaseProperties(material; T_ref = 1600.0)
    plastic = drucker_prager(material)
    return PhaseProperties(
        material_density(material; T = T_ref, P = 0.0),
        linear_viscosity(material; T = T_ref),
        shear_modulus(material),
        float(compute_gravity(material.Gravity[1])),
        plastic !== nothing,
        plastic === nothing ? 0.0 : float(plastic.C.val),
        plastic === nothing ? 0.0 : float(plastic.sinϕ.val),
        plastic === nothing ? 1.0 : float(plastic.cosϕ.val),
        plastic === nothing ? 0.0 : float(plastic.sinΨ.val),
        plastic === nothing ? 0.0 : float(plastic.η_vp.val),
        bulk_modulus(material),
    )
end

"The regularised Drucker–Prager law, or `nothing` when the phase is viscoelastic only."
function drucker_prager(material)
    found = nothing
    for element in material.CompositeRheology[1].elements
        element isa DruckerPrager && error(
            "use DruckerPrager_regularised; the non-regularised law has no viscoplastic viscosity",
        )
        if element isa DruckerPrager_regularised
            element.softening_C isa NoSoftening && element.softening_ϕ isa NoSoftening || error(
                "cohesion and friction softening are not applied in the return map yet",
            )
            found = element
        end
    end
    return found
end

function linear_viscosity(material; T = 1600.0, P = 0.0, εII = 1.0e-15)
    for element in material.CompositeRheology[1].elements
        element isa LinearViscous && return float(element.η.val)
    end
    live_creep(material) && return creep_viscosity(material, εII; T, P)
    error("FEM_VES needs a LinearViscous element or a live creep law in the composite rheology")
end

function shear_modulus(material)
    G = float(get_G(material))
    return (isnan(G) || iszero(G)) ? Inf : G
end

function bulk_modulus(material)
    for element in material.CompositeRheology[1].elements
        element isa ConstantElasticity || continue
        Kb = float(element.Kb.val)
        return isfinite(Kb) ? Kb : Inf
    end
    return Inf
end

"Downward body force. +y is up in 2D and +z is up in 3D, and `g` is positive."
function body_force(phase::PhaseProperties, ::Val{2})
    return VectorValue(0.0, -phase.ρ * phase.g)
end

function body_force(phase::PhaseProperties, ::Val{3})
    return VectorValue(0.0, 0.0, -phase.ρ * phase.g)
end

function body_force_density(ρ, g, ::Val{2})
    return VectorValue(0.0, -ρ * g)
end

function body_force_density(ρ, g, ::Val{3})
    return VectorValue(0.0, 0.0, -ρ * g)
end

# Live GeoParams creep: diffusion, dislocation, Peierls, and any other viscous
# law that is not a constant LinearViscous dashpot. Elasticity, plasticity, and
# rate-and-state stay outside this viscosity; FEM_VES applies those separately.

const _CREEP_STRAIN_REF = 1.0e-15

"True when the composite contains a temperature- or strain-rate-dependent creep law."
function live_creep(material)
    composite = material.CompositeRheology[1]
    return _live_creep_elements(composite.elements)
end

function _live_creep_elements(elements)
    for element in elements
        element isa Parallel && _live_creep_elements(element.elements) && return true
        _live_creep_element(element) && return true
    end
    return false
end

function _live_creep_element(element)
    element isa LinearViscous && return false
    element isa ConstantElasticity && return false
    has_rate_state_friction(element) && return false
    isplastic(element) && return false
    return element isa AbstractCreepLaw
end

"""
    creep_viscosity(material, εII; T, P)

Creep viscosity from GeoParams at the given strain-rate invariant, temperature,
and pressure. Series laws combine harmonically. Elastic, plastic, and
rate-and-state elements are skipped.
"""
function creep_viscosity(material, εII; T, P = 0.0)
    rate = max(abs(float(εII)), _CREEP_STRAIN_REF)
    η = compute_viscosity_εII(material, rate, (; T = float(T), P = float(P)))
    η = float(η)
    return (isfinite(η) && η > 0) ? η : Inf
end

"Second invariant of a strain-rate or stress tensor, GeoParams plane-strain convention."
function strain_invariant(ε::SymTensorValue{2})
    return GeoParams.second_invariant(ε[1, 1], ε[2, 2], ε[1, 2])
end

function strain_invariant(ε::SymTensorValue{3})
    return GeoParams.second_invariant(
        ε[1, 1], ε[2, 2], ε[3, 3], ε[2, 3], ε[1, 3], ε[1, 2],
    )
end

function material_density(material; T, P = 0.0)
    return float(compute_density(material.Density[1], (; T = float(T), P = float(P))))
end

function material_conductivity(material; T, P = 0.0)
    isempty(material.Conductivity) && throw(
        ArgumentError("temperature needs a Conductivity on every phase"),
    )
    return float(compute_conductivity(material, (; T = float(T), P = float(P))))
end

function material_heat_capacity(material; T, P = 0.0)
    isempty(material.HeatCapacity) && throw(
        ArgumentError("temperature needs a HeatCapacity on every phase"),
    )
    return float(compute_heatcapacity(material, (; T = float(T), P = float(P))))
end

function material_radioactive_heat(material; T = 0.0)
    isempty(material.RadioactiveHeat) && return 0.0
    return float(compute_radioactive_heat(material, (; T = float(T))))
end

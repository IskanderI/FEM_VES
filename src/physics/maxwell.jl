# Gauss-point tensor. Integration evaluates the field on the quadrature points
# of one cell and receives the stored values in that order. The coordinates are
# not used, so the array must stay aligned with the measure that built it.
struct QPointField{T, V <: AbstractVector{T}} <: Field
    values::V
end

function Gridap.Arrays.evaluate!(cache, field::QPointField, x::Point)
    return first(field.values)
end

function Gridap.Arrays.return_cache(field::QPointField, x::AbstractVector{<:Point})
    _check_qpoints(field, x)
    return nothing
end

function Gridap.Arrays.evaluate!(cache, field::QPointField, x::AbstractVector{<:Point})
    _check_qpoints(field, x)
    return field.values
end

function _check_qpoints(field::QPointField, x)
    length(x) == length(field.values) || throw(
        DimensionMismatch(
            "quadrature field has $(length(field.values)) points and was evaluated at $(length(x))",
        ),
    )
    return nothing
end

"Deviatoric part of a D×D tensor. A divergence-free strain is unchanged."
function deviatoric(ε::Union{TensorValue{D, D}, SymTensorValue{D}}) where {D}
    trace = zero(eltype(ε))
    for i in 1:D
        trace += ε[i, i]
    end
    return ε - (trace / D) * one(ε)
end

"""
    effective_viscosity(η, G, dt)

Maxwell viscosity `η / (1 + η / (G dt))`. `G == Inf` returns `η`.
"""
function effective_viscosity(η, G, dt)
    isinf(G) && return η
    return η / (1 + η / (G * dt))
end

"Factor in front of the stored stress in the Stokes linear form. Zero when `G == Inf`."
function history_factor(η, G, dt)
    isinf(G) && return 0.0
    return effective_viscosity(η, G, dt) / (G * dt)
end

"""
    maxwell_stress(ε, τ_old, η, G, dt)

One backward-Euler Maxwell step. `ε` is the symmetric gradient of velocity.
`G == Inf` is linear viscous, `τ = 2 η dev(ε)`.
"""
function maxwell_stress(ε, τ_old, η, G, dt)
    ε_dev = deviatoric(ε)
    η_ve = effective_viscosity(η, G, dt)
    isinf(G) && return 2 * η_ve * ε_dev
    return 2 * η_ve * (ε_dev + τ_old / (2 * G * dt))
end

"""
    maxwell_shear_stress(t; εdot, η, G)

Tensor shear stress of a Maxwell body at constant tensor shear rate `εdot`,
starting from zero stress. This is the exact continuous-time value.
"""
function maxwell_shear_stress(t; εdot, η, G)
    return 2 * εdot * η * (1 - exp(-G * t / η))
end

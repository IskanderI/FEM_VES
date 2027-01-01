# Regularised Drucker–Prager return map used by JustRelax for a non-cap law.
# GeoParams supplies C, ϕ, Ψ and η_vp. The yield function there is
#   F = τII − C cos ϕ − P sin ϕ − η_vp λ
# with P positive in compression, and λ = F_trial / (η_ve + η_vp + Kb dt sinϕ sinΨ)
# when the trial stress is outside the envelope. The corrected stress is the
# trial stress scaled by α = 1 − η_ve λ / τII, which lands on F = 0.

"Second invariant √(τ : τ / 2), the same contraction GeoParams uses."
function stress_invariant(τ::SymTensorValue{D}) where {D}
    contraction = zero(eltype(τ))
    for j in 1:D, i in 1:D
        contraction += τ[i, j]^2
    end
    return sqrt(contraction / 2)
end

"""
    drucker_prager_return(trial, pressure, phase, dt; η = phase.η)

Radial return of a Maxwell trial stress. Returns `(α, λ, τII)` where the
corrected stress is `α * trial`. `α` is 1 when the trial stress is inside
the envelope or the phase is not plastic. `η` is the dashpot viscosity used
to build the Maxwell viscosity; live creep passes the local creep viscosity.
"""
function drucker_prager_return(trial, pressure, phase, dt; η = phase.η)
    phase.plastic || return (α = 1.0, λ = 0.0, τII = stress_invariant(trial))
    τII = stress_invariant(trial)
    τII > 0 || return (α = 1.0, λ = 0.0, τII = 0.0)
    τy = phase.cosϕ * phase.C + phase.sinϕ * pressure
    excess = τII - τy
    excess > 0 || return (α = 1.0, λ = 0.0, τII = τII)
    η_ve = effective_viscosity(η, phase.G, dt)
    # Volumetric plastic work. Zero for an incompressible flow (Ψ = 0) and for
    # a phase with no finite bulk modulus.
    volume = isfinite(phase.Kb) ? phase.Kb * dt * phase.sinϕ * phase.sinΨ : 0.0
    λ = excess / (η_ve + phase.η_vp + volume)
    return (α = max(1 - η_ve * λ / τII, 0.0), λ = λ, τII = τII)
end

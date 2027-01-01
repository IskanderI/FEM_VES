# GeoParams rate-and-state friction in series with a linear dashpot and elasticity.
# The creep viscosity is `GeoParams.maxwell_creep_viscosity`: Ω stays frozen during
# the Stokes solve and the aging law advances it afterwards, as in JustRelax.
# The 2D invariant includes the plane-strain component τzz = -(τxx + τyy).
# Each cell carries one state: one Ω, one slip rate, and one viscosity. On a
# fault row that is one state per column, as on a JustRelax fault vertex.

"Second invariant in the GeoParams Voigt convention."
function rate_state_invariant(τ::SymTensorValue{2})
    return GeoParams.second_invariant(τ[1, 1], τ[2, 2], τ[1, 2])
end

function rate_state_invariant(τ::SymTensorValue{3})
    return GeoParams.second_invariant(
        τ[1, 1], τ[2, 2], τ[3, 3], τ[2, 3], τ[1, 3], τ[1, 2],
    )
end

"Piecewise-linear `b(x)`. Outside the knots the value stays at the nearest end."
function rate_state_profile(x, knots, values)
    n = length(knots)
    n == length(values) && n >= 1 || throw(
        ArgumentError("rate-and-state profile knots and values must have the same length"),
    )
    x <= knots[1] && return float(values[1])
    x >= knots[n] && return float(values[n])
    for i in 1:(n - 1)
        x0, x1 = knots[i], knots[i + 1]
        if x0 <= x <= x1
            t = (x - x0) / (x1 - x0)
            return float(values[i]) * (1 - t) + float(values[i + 1]) * t
        end
    end
    return float(values[n])
end

function rate_state_composite(material)
    composite = material.CompositeRheology[1]
    return has_rate_state_friction(composite) ? composite : nothing
end

"""
    rate_state_creep_viscosity(composite, rate; P, Ω, b, dt)

Creep viscosity of a series composite at a frozen state. `rate` is the trial
invariant `‖ε + τ_old / (2 G dt)‖`. A locked fault returns the linear dashpot.
"""
function rate_state_creep_viscosity(composite, rate; P, Ω, b, dt)
    η = maxwell_creep_viscosity(
        composite, rate, (; P = P, Ω_old = Ω, b = b, dt = dt, τII_old = 0.0),
    )
    return float(η)
end

"Trial tensor `dev(ε) + τ_old / (2 G dt)` whose invariant enters the series law."
function trial_rate(ε, τ_old, G, dt)
    ε_dev = deviatoric(ε)
    (isinf(G) || !(dt > 0)) && return ε_dev
    return ε_dev + τ_old / (2 * G * dt)
end

# LaMEM / Lapusta steps used by the JustRelax Herrendörfer driver.
function _dteta_max(a, b, L, Wf, G, ν, pressure)
    pressure = max(pressure, 1.0e-30)
    k = (2 / 3.14) * ((G / (1 - ν)) / Wf)
    ξ = 0.25 * ((k * L) / (a * pressure) - (b - a) / a)^2 - (k * L) / (a * pressure)
    dteta = ξ > 0 ? a * pressure / (k * L - (b - a) * pressure) : 1 - (b - a) * pressure / (k * L)
    dteta = min(dteta, 0.2)
    return dteta < 0.1 ? 0.1 : dteta
end

"Stable rate-and-state step from the slip rate and the updated state."
function rate_state_dt(; Wf, L, V0, a, b, G, ν, P, Vp, Ω)
    pressure = max(abs(P), 1.0e-30)
    slip = max(Vp, 1.0e-30)
    weakening = min(_dteta_max(a, b, L, Wf, G, ν, pressure) * L / slip, 1.0e9)
    healing = 0.2 * L / (V0 * exp(-Ω))
    courant = 1.0e-3 * Wf / slip
    return min(weakening, healing, courant, 1.0e9)
end

"""
    adapt_rate_state_dt!(problem; dt_min = 0.1, dt_max = 1e7, switch = 1e9)

Replace `problem.dt` with the rate-and-state step when that step is below
`switch`. This is the Herrendörfer driver: the solve just finished keeps the
step it used, and the next solve sees the new value.
"""
function adapt_rate_state_dt!(
        problem; dt_min = 0.1, dt_max = 1.0e7, switch = 1.0e9,
    )
    if isfinite(problem.dt_rsf) && problem.dt_rsf < switch
        problem.dt = clamp(problem.dt_rsf, dt_min, dt_max)
        problem.dt_rsf = problem.dt
    end
    return problem.dt
end

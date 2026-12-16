using Gridap
using Gridap.TensorValues: SymTensorValue

# JustRelax test/test_shearband2D_DYREL.jl is the regression target: a unit
# square in pure shear, a soft inclusion of radius 0.1, and a regularised
# Drucker–Prager law whose yield stress at P = 0 is 1.6. The finite-difference
# stress extrema are grid-specific, so the check here is that the stress stays
# on that yield while the same Maxwell run, without the yield law, climbs past
# it. The 3D case uses the same cohesion. The JustRelax 3D miniapp sets C = 1.6
# without dividing by cos ϕ, which would move the yield to 1.386.

function stress_bounds(problem)
    lo = Inf
    hi = 0.0
    for cell in problem.τ
        for value in cell
            invariant = stress_invariant(value)
            lo = min(lo, invariant)
            hi = max(hi, invariant)
        end
    end
    return lo, hi
end

function advance!(problem, steps)
    for _ in 1:steps
        solve_stokes!(problem)
    end
    return stress_bounds(problem)
end

@testset "Drucker-Prager return" begin
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    phase = shear_band(; n = 2).phases[1]
    @test phase.plastic
    @test phase.C ≈ C
    @test phase.cosϕ ≈ cosd(ϕ)
    @test phase.sinϕ ≈ sind(ϕ)
    @test phase.η_vp ≈ 1.0e-2
    @test phase.sinΨ == 0.0
    @test phase.Kb == 5.0

    # Gridap stores a 2D symmetric tensor as (τxx, τxy, τyy).
    trial = SymTensorValue(2.0, 0.0, -2.0)
    @test trial[1, 1] == 2.0 && trial[2, 2] == -2.0 && trial[1, 2] == 0.0
    correction = drucker_prager_return(trial, 0.0, phase, 0.25)
    @test correction.τII ≈ 2.0
    @test 0 < correction.α < 1
    law = DruckerPrager_regularised(; C = C, ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0.0)
    residual = compute_yieldfunction(
        law; P = 0.0, τII = correction.α * correction.τII, λ = correction.λ,
    )
    @test abs(residual) < 1.0e-10

    inside = drucker_prager_return(SymTensorValue(1.0, 0.0, -1.0), 0.0, phase, 0.25)
    @test inside.α == 1.0
    @test inside.λ == 0.0
    @test !shear_band(; n = 2, plastic = false).plastic
end

@testset "2D shear band" begin
    plastic = shear_band(; n = 16)
    elastic = shear_band(; n = 16, plastic = false)
    plo, phi = advance!(plastic, 10)
    elo, ehi = advance!(elastic, 10)
    println("2D shear band  plastic τII ", plo, " … ", phi, "   elastic ", elo, " … ", ehi)
    # At t = 2.5 the Maxwell stress is about 1.84. The yield cuts it off near 1.6,
    # with a small viscoplastic overstress. On this mesh the plastic range is
    # about 1.49–1.65. The JustRelax finite-difference extrema are 1.544 and 1.639.
    @test phi < 1.75
    @test phi > 1.5
    @test phi < ehi
    @test ehi > 1.7
    @test plo > 1.3
end

@testset "3D shear band" begin
    plastic = shear_band(; n = 6, dimension = 3)
    elastic = shear_band(; n = 6, dimension = 3, plastic = false)
    plo, phi = advance!(plastic, 10)
    _, ehi = advance!(elastic, 10)
    println("3D shear band  plastic τII ", plo, " … ", phi, "   elastic max ", ehi)
    @test phi < 1.75
    @test phi > 1.5
    @test phi < ehi
    @test ehi > 1.7
    @test plo > 1.3
end

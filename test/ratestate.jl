# Herrendörfer simple shear, the JustRelax GeoParams rate-and-state setup.
# On an n×n mesh the fault width stored on the law is the cell height.
# Each cell keeps one rate-and-state, so the fault row has one state per column.

function _nearest_state(problem, x, y)
    best = Inf
    cell_q = (1, 1)
    for cell in eachindex(problem.coords)
        for q in eachindex(problem.coords[cell])
            point = problem.coords[cell][q]
            problem.phase_at(point) == 2 || continue
            distance = (point[1] - x)^2 + (point[2] - y)^2
            if distance < best
                best = distance
                cell_q = (cell, q)
            end
        end
    end
    cell, q = cell_q
    return (b = problem.b_q[cell][q], Ω = problem.Ω_q[cell][q])
end

function _cell_center_for_test(xs)
    n = length(xs)
    return (sum(x -> x[1], xs) / n, sum(x -> x[2], xs) / n)
end

@testset "rate-and-state creep viscosity" begin
    problem = herrendorfer_simple_shear(; n = 8, inertia = false)
    dy = 150.0e3 / 8
    host = problem.composites[1]
    fault = problem.composites[2]
    @test float(rate_state_element(host).D.val) ≈ dy
    @test float(rate_state_element(fault).D.val) ≈ dy
    # Ω = 40 locks the host: the series law returns the linear dashpot.
    locked = rate_state_creep_viscosity(host, 1.0e-14; P = 5.0e6, Ω = 40.0, b = 0.017, dt = 500.0)
    @test locked ≈ 5.0e26 rtol = 1.0e-6
    # A trial rate whose elastic stress is 30 MPa has to slip. The creep
    # viscosity then drops far below the background dashpot.
    slipping = rate_state_creep_viscosity(fault, 1.0e-6; P = 5.0e6, Ω = -1.0, b = 0.017, dt = 500.0)
    @test slipping < 1.0e20
    @test slipping > 0
end

@testset "Herrendörfer simple shear" begin
    n = 8
    dt = 500.0
    dy = 150.0e3 / n
    problem = herrendorfer_simple_shear(; n = n, inertia = false, dt = dt)
    # Velocity strengthening at the probe, weakening at the centre of the fault.
    # -50 km is inside the b(x) ramp on this coarse mesh. -60 km is still
    # on the flat velocity-strengthening end of the JustRelax profile.
    # One cell above the fault line, the same cell JustRelax takes from its fault vertex.
    fault_y = Float64[
        point[2]
        for cell in eachindex(problem.coords)
        for point in problem.coords[cell]
        if problem.phase_at(point) == 2
    ]
    @test minimum(fault_y) > -75.0e3
    @test maximum(fault_y) < -75.0e3 + dy
    strengthen = _nearest_state(problem, -60.0e3, -75.0e3)
    weaken = _nearest_state(problem, 0.0, -75.0e3)
    @test strengthen.b ≈ 0.001
    @test weaken.b ≈ 0.017
    @test strengthen.Ω ≈ -1.0
    solve_stokes!(problem)
    G = 3.0e10
    V = 4.0e-9
    Ly = 150.0e3
    # Locked fault: one elastic step, τ_xy = G (V / Ly) dt.
    @test mean_stress(problem, 1, 2) ≈ G * (V / Ly) * dt rtol = 1.0e-3
    @test abs(mean_stress(problem, 1, 1)) < 1.0
    @test abs(mean_stress(problem, 2, 2)) < 1.0
    healed = _nearest_state(problem, -60.0e3, -75.0e3)
    @test healed.Ω > -1.0
    @test healed.Ω < 0.0
    @test 1.5e5 < problem.dt_rsf < 2.5e5
    @test problem.Vp_max < 1.0e-12
    adapt_rate_state_dt!(problem)
    @test problem.dt ≈ problem.dt_rsf
    for cell in eachindex(problem.Ω_q)
        problem.phase_at(_cell_center_for_test(problem.coords[cell])) == 2 || continue
        @test all(Ω -> Ω ≈ problem.Ω_q[cell][1], problem.Ω_q[cell])
        @test all(η -> η ≈ problem.η_q[cell][1], problem.η_q[cell])
        @test all(b -> b ≈ problem.b_q[cell][1], problem.b_q[cell])
        @test all(Vp -> Vp ≈ problem.Vp_q[cell][1], problem.Vp_q[cell])
    end
end

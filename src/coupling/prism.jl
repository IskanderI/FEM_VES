"""
    solve_prism_coupling(; nξ, nη, n_out, n_strike, angle, maxiter, ω)

Viscous Stokes on the unit cube with a heavier prism: the rotated rectangle
extruded along strike. `monolithic` is one mesh. `outer` and `inner` iterate
Dirichlet–Neumann. The strike ends are no-slip walls. The mantle carries the
interface traction.
"""
function solve_prism_coupling(;
        nξ::Integer = 4,
        nη::Integer = 2,
        n_out::Integer = 2,
        n_strike::Integer = 2,
        angle::Real = 45,
        maxiter::Integer = 20,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = prism_split(;
        nξ = nξ, nη = nη, n_out = n_out, n_strike = n_strike, angle = angle,
    )
    return _solve_prism(split, _ -> VectorValue(0.0, 0.0, 0.0); maxiter, ω, verbose)
end

"""
    couple_prism_exchange(; exchange, nξ, nη, n_out, n_strike, angle)

The frame is the FEM problem. `exchange(outer, coordinates, geometry)` replaces
the inner FEM solve. `proposed` is the traction on the outer side of the mantle,
flattened `x, y, z` at each interface quadrature point.
"""
function couple_prism_exchange(;
        exchange,
        nξ::Integer = 4,
        nη::Integer = 2,
        n_out::Integer = 2,
        n_strike::Integer = 2,
        angle::Real = 45,
        maxiter::Integer = 20,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = prism_split(;
        nξ = nξ, nη = nη, n_out = n_out, n_strike = n_strike, angle = angle,
    )
    geometry = _prism_geometry(split.frame)
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    zero_velocity = _ -> VectorValue(0.0, 0.0, 0.0)
    monolithic = StokesProblem(
        split.model, materials, inside, zero_velocity; dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
        shared = false,
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    ntraction = 3 * sum(length, coordinates)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_traction = Float64[]
    stalled = 0
    iterations = 0
    interior_velocity = point -> VectorValue(0.0, 0.0, 0.0)
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(outer)
        proposed, interior_velocity = exchange(outer, coordinates, geometry)
        length(proposed) == ntraction || throw(
            ArgumentError(
                "exchange returned $(length(proposed)) traction values, expected $ntraction",
            ),
        )
        applied = _flatten_traction3(samples)
        velocity_error = _prism_exchange_error(monolithic, outer, interior_velocity, geometry)
        if verbose
            traction_gap = sqrt(sum(abs2, proposed .- applied))
            traction_scale = max(sqrt(sum(abs2, applied)), eps())
            println(
                "couple ", iter, "  |ΔV|/|V| = ", velocity_error,
                "  |Δt|/|t| = ", traction_gap / traction_scale,
            )
        end
        if velocity_error < best_error * 0.99
            best_error = velocity_error
            best_traction = applied
            stalled = 0
        else
            stalled += 1
        end
        (velocity_error < 1.0e-3 || (best_error < 1.0e-2 && stalled >= 2)) && break
        updated = _anderson(
            history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω),
        )
        _scatter_traction3!(samples, updated)
    end
    if best_error < velocity_error
        _scatter_traction3!(samples, best_traction)
        solve_stokes!(outer)
        _, interior_velocity = exchange(outer, coordinates, geometry)
        velocity_error = _prism_exchange_error(monolithic, outer, interior_velocity, geometry)
    end
    return (;
        monolithic, outer, split, iterations, velocity_error, interior_velocity,
    )
end

function _prism_geometry(frame)
    return CutGeometry(
        point -> in_prism(frame, point),
        point -> prism_normal(frame, point),
        point -> on_prism_boundary(frame, point),
        prism_pin(frame),
    )
end

function _solve_prism(split, zero_velocity; maxiter, ω, verbose)
    geometry = _prism_geometry(split.frame)
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    monolithic = StokesProblem(
        split.model, materials, inside, zero_velocity; dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
        shared = false,
    )
    inner = StokesProblem(
        split.inner, materials, _ -> 2, zero_velocity;
        dt = 1.0, degree = 4,
        dirichlet_tags = ["boundary", "interface"],
        zero_pressure_mean = true,
        shared = false,
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_traction = Float64[]
    stalled = 0
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(outer)
        outer_cache = HexCache(outer)
        rebind_dirichlet!(
            inner, point -> _outer_trace3(point -> hex_velocity(outer_cache, point), point, geometry),
        )
        solve_stokes!(inner)
        inner_cache = HexCache(inner)
        outer_pressure = HexCache(outer)
        shift = hex_pressure(inner_cache, _nudge(geometry.pin, geometry, true)) -
            hex_pressure(outer_pressure, _nudge(geometry.pin, geometry, false))
        applied = _flatten_traction3(samples)
        proposed = similar(applied)
        index = 1
        for cell in coordinates
            for point in cell
                value = -_inner_traction(
                    point -> hex_gradient(inner_cache, point),
                    point -> hex_pressure(inner_cache, point),
                    point, geometry, shift,
                )
                proposed[index] = value[1]
                proposed[index + 1] = value[2]
                proposed[index + 2] = value[3]
                index += 3
            end
        end
        velocity_error = _prism_fem_error(monolithic, outer, inner, geometry)
        verbose && println(
            "couple ", iter, "  |ΔV|/|V| = ", velocity_error, "  pressure shift = ", shift,
        )
        if velocity_error < best_error * 0.99
            best_error = velocity_error
            best_traction = applied
            stalled = 0
        else
            stalled += 1
        end
        (velocity_error < 1.0e-3 || (best_error < 1.0e-2 && stalled >= 2)) && break
        updated = _anderson(
            history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω),
        )
        _scatter_traction3!(samples, updated)
    end
    if best_error < velocity_error
        _scatter_traction3!(samples, best_traction)
        solve_stokes!(outer)
        outer_cache = HexCache(outer)
        rebind_dirichlet!(
            inner, point -> _outer_trace3(point -> hex_velocity(outer_cache, point), point, geometry),
        )
        solve_stokes!(inner)
        velocity_error = _prism_fem_error(monolithic, outer, inner, geometry)
    end
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
end

function _prism_fem_error(monolithic, outer, inner, geometry)
    reference = HexCache(monolithic)
    inside = HexCache(inner)
    outside = HexCache(outer)
    coupled(point) = geometry.inside(point) ? hex_velocity(inside, point) : hex_velocity(outside, point)
    return _velocity_mismatch3(point -> hex_velocity(reference, point), coupled)
end

function _prism_exchange_error(monolithic, outer, interior_velocity, geometry)
    reference = HexCache(monolithic)
    outside = HexCache(outer)
    coupled(point) =
        geometry.inside(point) ? interior_velocity(point) : hex_velocity(outside, point)
    return _velocity_mismatch3(point -> hex_velocity(reference, point), coupled)
end

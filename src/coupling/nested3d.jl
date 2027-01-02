"""
    solve_brick_coupling(; n, x, y, z, maxiter, ω, markers, steps)

Viscous Stokes on the unit cube with a heavier axis-aligned brick. `+z` is up.
`monolithic` is one mesh. `outer` and `inner` are the frame and the brick,
coupled by the same Dirichlet–Neumann iteration as the 2D rectangle.
With `markers`, outer and inner share one JustPIC set on the parent cube.
"""
function solve_brick_coupling(;
        n::Integer = 4,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.25, 0.75),
        z::NTuple{2, <:Real} = (0.25, 0.75),
        maxiter::Integer = 20,
        ω::Real = 0.5,
        verbose::Bool = false,
        markers = nothing,
        steps::Integer = 1,
    )
    split = brick_split(n; x = x, y = y, z = z)
    marker_opts = marker_kwargs(markers)
    marker_opts === nothing && return _solve_brick(
        split, _ -> VectorValue(0.0, 0.0, 0.0); maxiter, ω, verbose,
    )
    return _solve_brick_markers(split; maxiter, ω, verbose, steps, marker_opts)
end

"""
    couple_brick_exchange(; exchange, n = 4, x, y, z, maxiter = 20, ω = 0.5)

The frame is the FEM problem. `exchange(outer, coordinates, geometry)` replaces
the inner FEM solve and returns `(proposed, interior_velocity)`. `proposed` is
the traction applied on the outer side of the cut, flattened `x, y, z` at each
interface quadrature point. The monolithic FEM solve is the reference.
"""
function couple_brick_exchange(;
        exchange,
        n::Integer = 4,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.25, 0.75),
        z::NTuple{2, <:Real} = (0.25, 0.75),
        maxiter::Integer = 20,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = brick_split(n; x = x, y = y, z = z)
    box = split.box
    geometry = _brick_geometry(box)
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
        velocity_error = _velocity_error3(monolithic, outer, interior_velocity, geometry)
        verbose && println("couple ", iter, "  |ΔV|/|V| = ", velocity_error)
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
        velocity_error = _velocity_error3(monolithic, outer, interior_velocity, geometry)
    end
    return (;
        monolithic, outer, split, iterations, velocity_error, interior_velocity,
    )
end

function _brick_geometry(box)
    return CutGeometry(
        point -> in_brick(point, box),
        point -> brick_normal(point, box),
        point -> on_brick_boundary(point, box),
        VectorValue(0.5 * (box[1] + box[2]), 0.5 * (box[3] + box[4]), box[5]),
    )
end

function _solve_brick(split, zero_velocity; maxiter, ω, verbose)
    box = split.box
    geometry = _brick_geometry(box)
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
        dt = 1.0, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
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
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace3(outer_velocity, point, geometry))
        solve_stokes!(inner)
        shift = _pressure_shift(inner, outer, geometry)
        inner_gradient = _sampler(∇(inner.uh))
        inner_pressure = _sampler(inner.ph)
        applied = _flatten_traction3(samples)
        proposed = similar(applied)
        index = 1
        for cell in coordinates
            for point in cell
                value = -_inner_traction(inner_gradient, inner_pressure, point, geometry, shift)
                proposed[index] = value[1]
                proposed[index + 1] = value[2]
                proposed[index + 2] = value[3]
                index += 3
            end
        end
        velocity_error = _velocity_error_fem3(monolithic, outer, inner, geometry)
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
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace3(outer_velocity, point, geometry))
        solve_stokes!(inner)
        velocity_error = _velocity_error_fem3(monolithic, outer, inner, geometry)
    end
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
end

function _couple_brick_markers!(
        monolithic, outer, inner, geometry, coordinates, samples; maxiter, ω, verbose,
    )
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_traction = Float64[]
    stalled = 0
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(outer; commit = false)
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace3(outer_velocity, point, geometry))
        solve_stokes!(inner; commit = false)
        shift = _pressure_shift(inner, outer, geometry)
        inner_gradient = _sampler(∇(inner.uh))
        inner_pressure = _sampler(inner.ph)
        applied = _flatten_traction3(samples)
        proposed = similar(applied)
        index = 1
        for cell in coordinates
            for point in cell
                value = -_inner_traction(inner_gradient, inner_pressure, point, geometry, shift)
                proposed[index] = value[1]
                proposed[index + 1] = value[2]
                proposed[index + 2] = value[3]
                index += 3
            end
        end
        velocity_error = _velocity_error_fem3(monolithic, outer, inner, geometry)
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
        solve_stokes!(outer; commit = false)
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace3(outer_velocity, point, geometry))
        solve_stokes!(inner; commit = false)
        velocity_error = _velocity_error_fem3(monolithic, outer, inner, geometry)
    end
    return iterations, velocity_error
end

function _solve_brick_markers(split; maxiter, ω, verbose, steps, marker_opts)
    box = split.box
    geometry = _brick_geometry(box)
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    zero_velocity = _ -> VectorValue(0.0, 0.0, 0.0)
    history = Bool(get(marker_opts, :history, false))
    rotate = Bool(get(marker_opts, :rotate, true))
    nxcell = get(marker_opts, :nxcell, 4)
    monolithic = StokesProblem(
        split.model, materials, inside, zero_velocity; dt = 1.0, degree = 4,
    )
    outer = StokesProblem(
        split.outer, materials, inside, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
        shared = false,
    )
    inner = StokesProblem(
        split.inner, materials, inside, zero_velocity;
        dt = 1.0, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
        shared = false,
    )
    vertices = marker_vertices(split.model)
    share_markers!(vertices, inside, 2, (monolithic,); nxcell, history, rotate)
    share_markers!(vertices, inside, 2, (outer, inner); nxcell, history, rotate)
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{3, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    iterations = 0
    velocity_error = Inf
    for _ in 1:steps
        solve_stokes!(monolithic)
        iterations, velocity_error = _couple_brick_markers!(
            monolithic, outer, inner, geometry, coordinates, samples; maxiter, ω, verbose,
        )
        commit_nested_markers!(outer, inner, geometry)
    end
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
end

function _flatten_traction3(samples)
    values = Float64[]
    for cell in samples
        for value in cell
            push!(values, value[1], value[2], value[3])
        end
    end
    return values
end

function _scatter_traction3!(samples, values)
    index = 1
    for cell in samples
        for q in eachindex(cell)
            cell[q] = VectorValue(values[index], values[index + 1], values[index + 2])
            index += 3
        end
    end
    return samples
end

function _outer_trace3(velocity, point, geometry)
    geometry.on_boundary(point) || return VectorValue(0.0, 0.0, 0.0)
    return velocity(_nudge(point, geometry, false))
end

function _velocity_mismatch3(reference, coupled)
    scale = 0.0
    mismatch = 0.0
    for i in 1:4, j in 1:4, k in 1:4
        point = VectorValue(i / 5, j / 5, k / 5)
        reference_value = reference(point)
        value = coupled(point)
        scale = max(scale, sqrt(reference_value ⋅ reference_value))
        difference = value - reference_value
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

function _velocity_error3(monolithic, outer, interior_velocity, geometry)
    reference = _sampler(monolithic.uh)
    outer_velocity = _sampler(outer.uh)
    coupled(point) = geometry.inside(point) ? interior_velocity(point) : outer_velocity(point)
    return _velocity_mismatch3(reference, coupled)
end

function _velocity_error_fem3(monolithic, outer, inner, geometry)
    reference = _sampler(monolithic.uh)
    inner_velocity = _sampler(inner.uh)
    outer_velocity = _sampler(outer.uh)
    coupled(point) = geometry.inside(point) ? inner_velocity(point) : outer_velocity(point)
    return _velocity_mismatch3(reference, coupled)
end

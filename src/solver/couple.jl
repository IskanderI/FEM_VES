"""
    solve_rectangle_coupling(; n, x, y, maxiter, ω)

Viscous Stokes on the unit square with a heavier axis-aligned rectangle.
`monolithic` is one mesh. `outer` and `inner` are the frame and the rectangle,
coupled by Dirichlet–Neumann iteration: the inner problem takes the outer
velocity as Dirichlet data and returns the traction `σ·n`. Anderson mixing on
the interface traction handles the case where a fixed relaxation diverges.
The two results are the same field when the iteration has converged.
"""
struct RectangleCoupling{S}
    monolithic::StokesProblem
    outer::StokesProblem
    inner::StokesProblem
    split::S
    iterations::Int
    velocity_error::Float64
end

struct CutGeometry{I, N, B}
    inside::I
    normal::N
    on_boundary::B
    pin::VectorValue{2, Float64}
end

function solve_rectangle_coupling(;
        n::Integer = 32,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.375, 0.625),
        maxiter::Integer = 25,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = rectangle_split(n; x = x, y = y)
    box = split.box
    geometry = CutGeometry(
        point -> in_rectangle(point, box),
        point -> rectangle_normal(point, box),
        point -> _on_box_boundary(point, box),
        VectorValue(0.5 * (box[1] + box[2]), box[3]),
    )
    return _solve_coupling(
        split.model, split.inner, split.outer, split, geometry; maxiter, ω, verbose,
    )
end

"""
    solve_rotated_coupling(; nξ, nη, n_out, half_length, half_width, angle = 45, maxiter, ω)

Same viscous rectangle as `solve_rectangle_coupling`, rotated by `angle`
degrees about the center of the unit square. Positive angles point the long
axis northeast; negative angles point it southeast. The frame is meshed with
quadrilaterals that share the rectangle's boundary nodes. The monolithic solve
uses that whole mesh.
"""
function solve_rotated_coupling(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        maxiter::Integer = 25,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = rotated_split(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
    )
    frame = split.frame
    geometry = CutGeometry(
        point -> in_slab(frame, point),
        point -> slab_normal(frame, point),
        point -> on_slab_boundary(frame, point),
        frame.center - frame.b * frame.ey,
    )
    return _solve_coupling(
        split.model, split.inner, split.outer, split, geometry; maxiter, ω, verbose,
    )
end

"""
    couple_rotated_exchange(; exchange, nξ = 8, nη = 4, n_out = 3, angle = 45, maxiter = 25, ω = 0.5)

Closed unit box, same rotated rectangle as `solve_rotated_coupling`. The frame is
the FEM problem. `exchange(outer, coordinates, geometry)` replaces the inner FEM
solve: it returns `(proposed, interior_velocity)`, where `proposed` is the
geographic traction applied on the outer side of the cut, flattened `x, y` at
each quadrature point of `coordinates`, and `interior_velocity(point)` is the
geographic velocity inside the rectangle. The monolithic FEM solve of the whole
mesh is the reference. The free surface stays closed.
"""
function couple_rotated_exchange(;
        exchange,
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        maxiter::Integer = 25,
        ω::Real = 0.5,
        verbose::Bool = false,
    )
    split = rotated_split(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
    )
    frame = split.frame
    geometry = CutGeometry(
        point -> in_slab(frame, point),
        point -> slab_normal(frame, point),
        point -> on_slab_boundary(frame, point),
        frame.center - frame.b * frame.ey,
    )
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    monolithic = StokesProblem(
        split.model, materials, inside, _ -> VectorValue(0.0, 0.0); dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    ntraction = 2 * sum(length, coordinates)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_traction = Float64[]
    stalled = 0
    iterations = 0
    interior_velocity = point -> VectorValue(0.0, 0.0)
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(outer)
        proposed, interior_velocity = exchange(outer, coordinates, geometry)
        length(proposed) == ntraction || throw(
            ArgumentError(
                "exchange returned $(length(proposed)) traction values, expected $ntraction",
            ),
        )
        applied = _flatten_traction(samples)
        velocity_error = _velocity_error_from(monolithic, outer, interior_velocity, geometry)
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
        _scatter_traction!(samples, updated)
    end
    if best_error < velocity_error
        _scatter_traction!(samples, best_traction)
        solve_stokes!(outer)
        _, interior_velocity = exchange(outer, coordinates, geometry)
        velocity_error = _velocity_error_from(monolithic, outer, interior_velocity, geometry)
    end
    return (;
        monolithic, outer, split, iterations, velocity_error, interior_velocity,
    )
end

function _solve_coupling(model, inner_model, outer_model, split, geometry; maxiter, ω, verbose)
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    monolithic = StokesProblem(
        model, materials, inside, _ -> VectorValue(0.0, 0.0); dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)

    outer = StokesProblem(
        outer_model, materials, _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    inner = StokesProblem(
        inner_model, materials, _ -> 2, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
    )
    interface = Boundary(outer_model, tags = "interface")
    coordinates = collect(get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))))
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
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
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, geometry))
        solve_stokes!(inner)
        shift = _pressure_shift(inner, outer, geometry)
        inner_gradient = _sampler(∇(inner.uh))
        inner_pressure = _sampler(inner.ph)
        applied = _flatten_traction(samples)
        proposed = similar(applied)
        index = 1
        for cell in eachindex(coordinates)
            for point in coordinates[cell]
                # The outer side of the cut faces the opposite way, so the traction flips.
                value = -_inner_traction(inner_gradient, inner_pressure, point, geometry, shift)
                proposed[index] = value[1]
                proposed[index + 1] = value[2]
                index += 2
            end
        end
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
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
        updated = _anderson(history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω))
        _scatter_traction!(samples, updated)
    end
    # The velocity above belongs to `best_traction`. Later mixes can wander in
    # the pressure gauge without changing the velocity, so restore that traction.
    if best_error < velocity_error
        _scatter_traction!(samples, best_traction)
        solve_stokes!(outer)
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, geometry))
        solve_stokes!(inner)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
    end
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
end

function _flatten_traction(samples)
    values = Float64[]
    for cell in samples
        for value in cell
            push!(values, value[1], value[2])
        end
    end
    return values
end

function _scatter_traction!(samples, values)
    index = 1
    for cell in samples
        for q in eachindex(cell)
            cell[q] = VectorValue(values[index], values[index + 1])
            index += 2
        end
    end
    return samples
end

# Anderson mixing. `β` is the damping used when the history is still short.
# A fixed `β` alone diverges here: the interface map has eigenvalues on both
# sides of one, so one relaxation cannot damp every mode.
function _anderson(gs, rs, g, residual; depth, β)
    push!(gs, copy(g))
    push!(rs, copy(residual))
    while length(gs) > depth + 1
        popfirst!(gs)
        popfirst!(rs)
    end
    step = g .+ β .* residual
    cols = length(rs) - 1
    cols == 0 && return step
    ΔR = zeros(length(residual), cols)
    ΔG = zeros(length(g), cols)
    for column in 1:cols
        ΔR[:, column] = rs[column + 1] .- rs[column]
        ΔG[:, column] = gs[column + 1] .- gs[column]
    end
    gram = ΔR' * ΔR
    rhs = ΔR' * residual
    ridge = 1.0e-10 * (maximum(abs, gram) + 1)
    for i in 1:cols
        gram[i, i] += ridge
    end
    coefficients = _solve_dense(gram, rhs)
    return step .- (ΔG .+ β .* ΔR) * coefficients
end

function _solve_dense(A, b)
    A = copy(A)
    b = copy(b)
    n = length(b)
    for k in 1:n
        pivot = k
        for i in (k + 1):n
            abs(A[i, k]) > abs(A[pivot, k]) && (pivot = i)
        end
        A[k, :], A[pivot, :] = A[pivot, :], A[k, :]
        b[k], b[pivot] = b[pivot], b[k]
        scale = A[k, k]
        abs(scale) < 1.0e-14 && continue
        for i in (k + 1):n
            factor = A[i, k] / scale
            for j in k:n
                A[i, j] -= factor * A[k, j]
            end
            b[i] -= factor * b[k]
        end
    end
    x = zeros(n)
    for i in n:-1:1
        total = b[i]
        for j in (i + 1):n
            total -= A[i, j] * x[j]
        end
        x[i] = abs(A[i, i]) < 1.0e-14 ? 0.0 : total / A[i, i]
    end
    return x
end

function _rectangle_materials()
    phase = function (id, ρ)
        return SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        )
    end
    return (phase(1, 1.0), phase(2, 2.0))
end

function _sampler(field)
    return Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = 12, tol = 1.0e-10))
end

function _on_box_boundary(point, box)
    x, y = point[1], point[2]
    xmin, xmax, ymin, ymax = box
    tol = 1.0e-8
    vertical = (abs(x - xmin) ≤ tol || abs(x - xmax) ≤ tol) && (ymin - tol ≤ y ≤ ymax + tol)
    horizontal = (abs(y - ymin) ≤ tol || abs(y - ymax) ≤ tol) && (xmin - tol ≤ x ≤ xmax + tol)
    return vertical || horizontal
end

function _nudge(point, geometry, into_inner::Bool)
    normal = geometry.normal(point)
    return point + (into_inner ? -1.0e-5 : 1.0e-5) * normal
end

function _outer_trace(velocity, point, geometry)
    geometry.on_boundary(point) || return VectorValue(0.0, 0.0)
    return velocity(_nudge(point, geometry, false))
end

function _pressure_shift(inner, outer, geometry)
    pin = geometry.pin
    return _sampler(inner.ph)(_nudge(pin, geometry, true)) - _sampler(outer.ph)(_nudge(pin, geometry, false))
end

function _inner_traction(gradient, pressure, point, geometry, shift)
    normal = geometry.normal(point)
    inside = _nudge(point, geometry, true)
    grad = gradient(inside)
    strain = 0.5 * (grad + transpose(grad))
    return (2 * strain - pressure(inside) * one(strain)) ⋅ normal + shift * normal
end

function _velocity_error_from(monolithic, outer, interior_velocity, geometry)
    reference = _sampler(monolithic.uh)
    outer_velocity = _sampler(outer.uh)
    scale = 0.0
    mismatch = 0.0
    for i in 1:9, j in 1:9
        point = VectorValue(i / 10, j / 10)
        reference_value = reference(point)
        coupled = geometry.inside(point) ? interior_velocity(point) : outer_velocity(point)
        scale = max(scale, sqrt(reference_value ⋅ reference_value))
        difference = coupled - reference_value
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

function _velocity_error(monolithic, outer, inner, geometry)
    reference = _sampler(monolithic.uh)
    inner_velocity = _sampler(inner.uh)
    outer_velocity = _sampler(outer.uh)
    scale = 0.0
    mismatch = 0.0
    for i in 1:9, j in 1:9
        point = VectorValue(i / 10, j / 10)
        reference_value = reference(point)
        coupled = geometry.inside(point) ? inner_velocity(point) : outer_velocity(point)
        scale = max(scale, sqrt(reference_value ⋅ reference_value))
        difference = coupled - reference_value
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

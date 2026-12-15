"""
    solve_rectangle_coupling(; n, x, y, maxiter, ω)

Viscous Stokes on the unit square with a heavier axis-aligned rectangle.
`monolithic` is one mesh. `outer` and `inner` are the frame and the rectangle,
coupled by Dirichlet–Neumann iteration: the inner problem takes the outer
velocity as Dirichlet data and returns the traction `σ·n`. Anderson mixing on
the interface traction handles the case where a fixed relaxation diverges.
The two results are the same field when the iteration has converged.
"""
struct RectangleCoupling
    monolithic::StokesProblem
    outer::StokesProblem
    inner::StokesProblem
    split::RectangleSplit
    iterations::Int
    velocity_error::Float64
end

function solve_rectangle_coupling(;
        n::Integer = 32,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.375, 0.625),
        maxiter::Integer = 25,
        ω::Real = 0.5,
    )
    split = rectangle_split(n; x = x, y = y)
    materials = _rectangle_materials()
    inside(point) = in_rectangle(point, split.box) ? 2 : 1
    monolithic = StokesProblem(
        split.model, materials, inside, _ -> VectorValue(0.0, 0.0); dt = 1.0, degree = 4,
    )
    solve_stokes!(monolithic)

    outer = StokesProblem(
        split.outer, materials, _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, _ -> 2, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "interface", zero_pressure_mean = true,
    )
    interface = Boundary(split.outer, tags = "interface")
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
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, split.box))
        solve_stokes!(inner)
        shift = _pressure_shift(inner, outer, split.box)
        inner_gradient = _sampler(∇(inner.uh))
        inner_pressure = _sampler(inner.ph)
        applied = _flatten_traction(samples)
        proposed = similar(applied)
        index = 1
        for cell in eachindex(coordinates)
            for point in coordinates[cell]
                # The outer side of the cut faces the opposite way, so the traction flips.
                value = -_inner_traction(inner_gradient, inner_pressure, point, split.box, shift)
                proposed[index] = value[1]
                proposed[index + 1] = value[2]
                index += 2
            end
        end
        velocity_error = _velocity_error(monolithic, outer, inner, split.box)
        println(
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
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, split.box))
        solve_stokes!(inner)
        velocity_error = _velocity_error(monolithic, outer, inner, split.box)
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
    return Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = 4, tol = 1.0e-8))
end

function _on_interface(point, box)
    x, y = point[1], point[2]
    xmin, xmax, ymin, ymax = box
    tol = 1.0e-8
    vertical = (abs(x - xmin) ≤ tol || abs(x - xmax) ≤ tol) && (ymin - tol ≤ y ≤ ymax + tol)
    horizontal = (abs(y - ymin) ≤ tol || abs(y - ymax) ≤ tol) && (xmin - tol ≤ x ≤ xmax + tol)
    return vertical || horizontal
end

function _nudge(point, box, into_inner::Bool)
    normal = rectangle_normal(point, box)
    return point + (into_inner ? -1.0e-5 : 1.0e-5) * normal
end

function _outer_trace(velocity, point, box)
    _on_interface(point, box) || return VectorValue(0.0, 0.0)
    return velocity(_nudge(point, box, false))
end

function _pressure_shift(inner, outer, box)
    pin = VectorValue(0.5 * (box[1] + box[2]), box[3])
    return _sampler(inner.ph)(_nudge(pin, box, true)) - _sampler(outer.ph)(_nudge(pin, box, false))
end

function _inner_traction(gradient, pressure, point, box, shift)
    normal = rectangle_normal(point, box)
    inside = _nudge(point, box, true)
    grad = gradient(inside)
    strain = 0.5 * (grad + transpose(grad))
    return (2 * strain - pressure(inside) * one(strain)) ⋅ normal + shift * normal
end

function _velocity_error(monolithic, outer, inner, box)
    scale = 0.0
    mismatch = 0.0
    for i in 1:9, j in 1:9
        point = VectorValue(i / 10, j / 10)
        reference = monolithic.uh(point)
        coupled = in_rectangle(point, box) ? inner.uh(point) : outer.uh(point)
        scale = max(scale, sqrt(reference ⋅ reference))
        difference = coupled - reference
        mismatch = max(mismatch, sqrt(difference ⋅ difference))
    end
    return mismatch / max(scale, eps())
end

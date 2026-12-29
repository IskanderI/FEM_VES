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

struct CutGeometry{I, N, B, P}
    inside::I
    normal::N
    on_boundary::B
    pin::P
end

function solve_rectangle_coupling(;
        n::Integer = 32,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.375, 0.625),
        maxiter::Integer = 25,
        ω::Real = 0.5,
        verbose::Bool = false,
        markers = nothing,
        steps::Integer = 1,
    )
    split = rectangle_split(n; x = x, y = y)
    box = split.box
    geometry = CutGeometry(
        point -> in_rectangle(point, box),
        point -> rectangle_normal(point, box),
        point -> _on_box_boundary(point, box),
        VectorValue(0.5 * (box[1] + box[2]), box[3]),
    )
    marker_opts = marker_kwargs(markers)
    marker_opts === nothing && return _solve_coupling(
        split.model, split.inner, split.outer, split, geometry; maxiter, ω, verbose,
    )
    return _solve_rectangle_coupling_markers(
        split, geometry; maxiter, ω, verbose, steps, marker_opts,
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
    return _solve_coupling(
        split.model, split.inner, split.outer, split, _rotated_geometry(split.frame);
        maxiter, ω, verbose,
    )
end

function _cropped_pin(frame)
    polygon = clip_rectangle_to_unit_square(frame)
    best = nothing
    best_length = -1.0
    n = length(polygon)
    for i in 1:n
        a = polygon[i]
        b = polygon[mod1(i + 1, n)]
        _same_square_wall(a, b) && continue
        length_ab = hypot(Float64(b[1] - a[1]), Float64(b[2] - a[2]))
        if length_ab > best_length
            best_length = length_ab
            best = (a + b) / 2
        end
    end
    best === nothing && throw(ArgumentError("the cropped inclusion has no remaining cut"))
    return best
end

function _rotated_geometry(frame)
    if _slab_fits(frame)
        return CutGeometry(
            point -> in_slab(frame, point),
            point -> slab_normal(frame, point),
            point -> on_slab_boundary(frame, point),
            frame.center - frame.b * frame.ey,
        )
    end
    return CutGeometry(
        point -> in_slab(frame, point) && _in_closed_square(point),
        point -> slab_normal(frame, point),
        point -> on_slab_boundary(frame, point) && !_on_square_wall(point),
        _cropped_pin(frame),
    )
end

function _surface_pin(polygon; box = (0.0, 1.0, 0.0, 1.0))
    best = nothing
    best_length = -1.0
    n = length(polygon)
    for i in 1:n
        a = polygon[i]
        b = polygon[mod1(i + 1, n)]
        mid = (a + b) / 2
        on_surface_wall(mid; box) && continue
        length_ab = hypot(Float64(b[1] - a[1]), Float64(b[2] - a[2]))
        if length_ab > best_length
            best_length = length_ab
            best = mid
        end
    end
    best === nothing && throw(ArgumentError("the cropped inclusion has no remaining cut"))
    return best
end

function _surface_geometry(mesh)
    box = hasproperty(mesh, :box) ? mesh.box : (0.0, 1.0, 0.0, 1.0)
    if _slab_fits(mesh.frame, box)
        return _rotated_geometry(mesh.frame)
    end
    polygon = mesh.polygon
    return CutGeometry(
        point -> in_convex_polygon(polygon, point),
        point -> polygon_normal(polygon, point),
        point -> on_polygon_boundary(polygon, point) && !on_surface_wall(point; box),
        _surface_pin(polygon; box),
    )
end

"""
    solve_rotated_surface_coupling(; nξ, nη, n_out, half_length, half_width, angle, maxiter, ω)

Viscous nested coupling on the rotated inclusion with a `surface_layers` lid.
The inner block stops at the lid base. The moving layers stay in the outer
FEM mesh. If the rectangle would enter those layers, it is cropped to a
polygon whose top lies on the lid base, and that top is part of the cut.
"""
function solve_rotated_surface_coupling(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        half_length::Real = 0.25,
        half_width::Real = 0.125,
        angle::Real = 45,
        layers::Integer = 10,
        maxiter::Integer = 40,
        ω::Real = 0.4,
        verbose::Bool = false,
    )
    split = rotated_surface_split(;
        nξ = nξ,
        nη = nη,
        n_out = n_out,
        half_length = half_length,
        half_width = half_width,
        angle = angle,
        layers = layers,
    )
    geometry = _surface_geometry(split.mesh)
    materials = _rectangle_materials()
    monolithic = rotated_surface_inclusion(split.mesh)
    solve_stokes!(monolithic)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, _ -> 2, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
        zero_pressure_mean = true,
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    outer.traction.f = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    keys = _cut_force_keys(split.outer, geometry)
    force = _surface_hydrostatic_force!(inner, monolithic.model, materials, geometry, keys)
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    best_error = Inf
    best_force = copy(force)
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        _set_nodal_force!(outer, keys, force)
        solve_stokes!(outer)
        table, flux = _flux_corrected_cut(outer, split.inner, geometry)
        _bind_cut_velocity!(inner, geometry, table)
        solve_stokes!(inner)
        shift = _mean_pressure_shift(inner, outer)
        proposed = _shifted_interface_force(inner, keys, shift)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
        residual = norm(proposed .- force) / max(norm(force), eps())
        verbose && println(
            "couple ", iter, "  |ΔV|/|V| = ", velocity_error,
            "  force residual = ", residual, "  pressure shift = ", shift,
            "  cut flux = ", flux,
        )
        if velocity_error < best_error
            best_error = velocity_error
            best_force = copy(force)
        end
        residual < 1.0e-3 && (force = proposed; break)
        force = _anderson(
            history_g, history_r, force, proposed .- force; depth = 8, β = float(ω),
        )
    end
    if best_error < velocity_error
        force = best_force
        _set_nodal_force!(outer, keys, force)
        solve_stokes!(outer)
        table, _ = _flux_corrected_cut(outer, split.inner, geometry)
        _bind_cut_velocity!(inner, geometry, table)
        solve_stokes!(inner)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
    else
        _set_nodal_force!(outer, keys, force)
        solve_stokes!(outer)
        table, _ = _flux_corrected_cut(outer, split.inner, geometry)
        _bind_cut_velocity!(inner, geometry, table)
        solve_stokes!(inner)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
    end
    return RectangleCoupling(monolithic, outer, inner, split, iterations, velocity_error)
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
    geometry = _rotated_geometry(split.frame)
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

function _model_touches_wall(model)
    labels = Gridap.Geometry.get_face_labeling(model)
    "boundary" in labels.tag_to_name || return false
    tag = Gridap.Geometry.get_tag_from_name(labels, "boundary")
    entities = labels.tag_to_entities[tag]
    isempty(entities) && return false
    D = Gridap.Geometry.num_cell_dims(model)
    topo = Gridap.Geometry.get_grid_topology(model)
    for d in 0:(D - 1)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        on_boundary = Gridap.Geometry.get_isboundary_face(topo, d)
        for face in 1:Gridap.Geometry.num_faces(topo, d)
            on_boundary[face] || continue
            face_entity[face] in entities && return true
        end
    end
    return false
end

"Inner Dirichlet tags: the cut, plus any model wall the cropped inclusion still touches."
function inner_dirichlet_tags(model)
    _model_touches_wall(model) || return "interface"
    return ["interface", "boundary"]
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
        dt = 1.0, degree = 4, dirichlet_tags = inner_dirichlet_tags(inner_model),
        zero_pressure_mean = true,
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

function _couple_rectangle_markers!(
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
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, geometry))
        solve_stokes!(inner; commit = false)
        shift = _pressure_shift(inner, outer, geometry)
        inner_gradient = _sampler(∇(inner.uh))
        inner_pressure = _sampler(inner.ph)
        applied = _flatten_traction(samples)
        proposed = similar(applied)
        index = 1
        for cell in eachindex(coordinates)
            for point in coordinates[cell]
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
    if best_error < velocity_error
        _scatter_traction!(samples, best_traction)
        solve_stokes!(outer; commit = false)
        outer_velocity = _sampler(outer.uh)
        rebind_dirichlet!(inner, point -> _outer_trace(outer_velocity, point, geometry))
        solve_stokes!(inner; commit = false)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
    end
    return iterations, velocity_error
end

function _solve_rectangle_coupling_markers(split, geometry; maxiter, ω, verbose, steps, marker_opts)
    materials = _rectangle_materials()
    inside(point) = geometry.inside(point) ? 2 : 1
    history = Bool(get(marker_opts, :history, false))
    rotate = Bool(get(marker_opts, :rotate, true))
    nxcell = get(marker_opts, :nxcell, 4)
    monolithic = StokesProblem(
        split.model, materials, inside, _ -> VectorValue(0.0, 0.0); dt = 1.0, degree = 4,
    )
    outer = StokesProblem(
        split.outer, materials, inside, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = "boundary", zero_pressure_mean = false,
        neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, inside, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
        zero_pressure_mean = true,
    )
    vertices = marker_vertices(split.model)
    share_markers!(
        vertices, inside, 2, (monolithic,);
        nxcell, history, rotate,
    )
    share_markers!(
        vertices, inside, 2, (outer, inner);
        nxcell, history, rotate,
    )
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))))
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    iterations = 0
    velocity_error = Inf
    for _ in 1:steps
        solve_stokes!(monolithic)
        iterations, velocity_error = _couple_rectangle_markers!(
            monolithic, outer, inner, geometry, coordinates, samples; maxiter, ω, verbose,
        )
        commit_nested_markers!(outer, inner, geometry)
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

"""
    solve_shear_band_coupling(; n = 100, x = (0.25, 0.75), y = (0.25, 0.75), steps = 10, maxiter = 60, ω = 0.5)

Plastic shear band on the unit square, split into an outer frame and an inner
square. Both pieces are cut from the same `n` by `n` mesh. The outer walls are
free slip. Each time step iterates the Dirichlet–Neumann exchange until the
interface traction stops changing, then both histories advance together. The
interface load is the consistent residual of the inner solve, and its pressure
is the inner pressure. Shifting that pressure onto the outer gauge changes the
Drucker–Prager yield stress. The plastic iteration uses a tighter velocity
tolerance than the default Stokes solve, because the default stop leaves the
yielded strain unsettled. The returned times are the monolithic solve and the
coupled solve.
"""
function solve_shear_band_coupling(;
        n::Integer = 100,
        x::NTuple{2, <:Real} = (0.25, 0.75),
        y::NTuple{2, <:Real} = (0.25, 0.75),
        steps::Integer = 10,
        maxiter::Integer = 60,
        ω::Real = 0.5,
        verbose::Bool = true,
        markers = nothing,
    )
    split = rectangle_split(n; x = x, y = y)
    box = split.box
    geometry = CutGeometry(
        point -> in_rectangle(point, box),
        point -> rectangle_normal(point, box),
        point -> _on_box_boundary(point, box),
        VectorValue(0.5 * (box[1] + box[2]), box[3]),
    )
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    materials = (
        _shear_band_material(1.0, C, ϕ, true),
        _shear_band_material(0.5, C, ϕ, true),
    )
    _, phase_at, udiri = _shear_setup(Val(2), n)
    marker_opts = marker_kwargs(markers)
    monolithic = shear_band(; n = n, markers = marker_opts)
    tags, masks = tag_box_free_slip!(split.outer)
    outer_phase = marker_opts === nothing ? (_ -> 1) : phase_at
    outer = StokesProblem(
        split.outer, materials, outer_phase, udiri;
        dt = 0.25, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 0.25, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
        zero_pressure_mean = true,
    )
    if marker_opts !== nothing
        share_markers!(
            marker_vertices(split.model), phase_at, 2, (outer, inner);
            nxcell = get(marker_opts, :nxcell, 4),
            history = Bool(get(marker_opts, :history, true)),
            rotate = Bool(get(marker_opts, :rotate, true)),
        )
    end
    # The default plastic stop, a 1e-4 velocity change, leaves the strain
    # unsettled once the band yields. The next step then follows that strain.
    # 5e-5 still finishes the n = 100 shear band; 1e-6 does not, within 400 iterations.
    picard_stol = 5.0e-5
    picard_maxit = 400
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples

    monolithic_s = 0.0
    coupled_s = 0.0
    step_iterations = Int[]
    step_error = Float64[]
    for step in 1:steps
        monolithic_s += @elapsed solve_stokes!(
            monolithic; picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        coupled_s += @elapsed begin
            iterations, velocity_error = _couple_shear_step!(
                monolithic, outer, inner, geometry, coordinates, samples;
                maxiter, ω, verbose, step, picard_stol, picard_maxit,
            )
            outer.markers !== nothing && commit_nested_markers!(outer, inner, geometry)
            push!(step_iterations, iterations)
            push!(step_error, velocity_error)
        end
        verbose && println(
            "shear couple step ", step, "  t=", 0.25 * step,
            "  iterations=", step_iterations[end],
            "  |ΔV|/|V|=", step_error[end],
        )
    end
    return (;
        monolithic, outer, inner, split, geometry,
        monolithic_s, coupled_s, step_iterations, step_error,
    )
end

"""
    solve_shear_band_coupling_rotated(; nξ = 50, nη = 50, n_out = 25, half_length = 0.25, half_width = 0.25, angle = 45, steps = 10, maxiter = 60, ω = 0.2)

Same plastic shear band as `solve_shear_band_coupling`, with the inner square
rotated by `angle` degrees about the center of the unit square. The default
half-sizes recover the `[0.25, 0.75]²` square after that rotation. Both pieces
are cut from one body-fitted mesh, and the monolithic solve uses that mesh.
The outer walls stay free slip. Each step starts from the previous interface
velocity, because a zero interface load drives the inner pressure far enough
that the yield law returns a zero viscosity. After the band yields that
velocity guess can drive the inner pressure far from the committed span. The
step keeps that solved start and continues the force iteration. The previous
interface force is used only when the velocity start itself fails to solve.
The interface load is the inner residual on the cut, added to the outer
velocity equations as a nodal force. Converting that residual to a continuous
traction and assembling it on the outer cut does not recover the same nodal
force. The returned times are the monolithic solve and the coupled solve.
"""
function solve_shear_band_coupling_rotated(;
        nξ::Integer = 50,
        nη::Integer = 50,
        n_out::Integer = 25,
        half_length::Real = 0.25,
        half_width::Real = 0.25,
        angle::Real = 45,
        steps::Integer = 10,
        maxiter::Integer = 60,
        ω::Real = 0.2,
        verbose::Bool = true,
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
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    materials = (
        _shear_band_material(1.0, C, ϕ, true),
        _shear_band_material(0.5, C, ϕ, true),
    )
    _, phase_at, udiri = _shear_setup(Val(2), 2)
    tags_m, masks_m = tag_box_free_slip!(split.model)
    monolithic = StokesProblem(
        split.model, materials, phase_at, udiri;
        dt = 0.25, degree = 4, dirichlet_tags = tags_m, dirichlet_masks = masks_m,
    )
    tags, masks = tag_box_free_slip!(split.outer)
    outer = StokesProblem(
        split.outer, materials, _ -> 1, udiri;
        dt = 0.25, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, neumann_tag = "interface",
    )
    inner = StokesProblem(
        split.inner, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 0.25, degree = 4, dirichlet_tags = inner_dirichlet_tags(split.inner),
        zero_pressure_mean = true,
    )
    picard_stol = 5.0e-5
    picard_maxit = 400
    interface = Boundary(split.outer, tags = "interface")
    coordinates = collect(
        get_physical_coordinate(interface)(get_cell_points(Measure(interface, outer.degree))),
    )
    samples = [zeros(VectorValue{2, Float64}, length(cell)) for cell in coordinates]
    outer.traction.f = samples
    keys = _cut_force_keys(split.outer, geometry)

    monolithic_s = 0.0
    coupled_s = 0.0
    step_iterations = Int[]
    step_error = Float64[]
    previous_velocity = udiri
    previous_force = zeros(length(keys))
    prefer_force = false
    for step in 1:steps
        monolithic_s += @elapsed solve_stokes!(
            monolithic; picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        coupled_s += @elapsed begin
            iterations, velocity_error, prefer_force, previous_force = _couple_shear_step_rotated!(
                monolithic, outer, inner, geometry, keys, previous_velocity, previous_force;
                maxiter, ω, verbose, step, picard_stol, picard_maxit, prefer_force,
            )
            push!(step_iterations, iterations)
            push!(step_error, velocity_error)
        end
        previous_velocity = _sampler(outer.uh)
        verbose && println(
            "shear couple step ", step, "  t=", 0.25 * step,
            "  iterations=", step_iterations[end],
            "  |ΔV|/|V|=", step_error[end],
        )
    end
    return (;
        monolithic, outer, inner, split, geometry,
        monolithic_s, coupled_s, step_iterations, step_error,
    )
end

function _pressure_span(problem)
    lo = Inf
    hi = -Inf
    for cell in problem.ph(problem.points), value in cell
        lo = min(lo, value)
        hi = max(hi, value)
    end
    return hi - lo
end

function _solve_shear_pair!(outer, inner, geometry; picard_stol, picard_maxit)
    solve_stokes!(
        outer; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
    )
    # Direct evaluation of the outer velocity misses some interface points on
    # this unstructured cut, so the trace is sampled.
    outer_velocity = _sampler(outer.uh)
    rebind_dirichlet!(
        inner,
        point -> geometry.on_boundary(point) ? outer_velocity(point) : VectorValue(0.0, 0.0),
    )
    solve_stokes!(
        inner; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
    )
    return nothing
end

"Q2 nodes of the cut, each with both velocity components."
function _cut_force_keys(model, geometry)
    reffe = ReferenceFE(lagrangian, VectorValue{2, Float64}, 2)
    volume = TestFESpace(model, reffe; conformity = :H1)
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    nodes = Tuple{Float64, Float64}[]
    seen = Set{Tuple{Float64, Float64}}()
    for point in coords
        geometry.on_boundary(point) || continue
        node = _traction_key(point)
        node in seen && continue
        push!(seen, node)
        push!(nodes, node)
    end
    keys = Tuple{Tuple{Float64, Float64}, Int}[]
    for node in nodes, component in 1:2
        push!(keys, (node, component))
    end
    isempty(keys) && throw(ArgumentError("the rotated cut has no velocity nodes"))
    return keys
end

"""
Mean pressure on the cut, inner minus outer.

A free-surface outer problem fixes the absolute pressure. Matching only one
pin leaves a cut-pressure error that the free surface turns into a velocity
error. The mean over the cut is the gauge used by the surface coupler.
"""
function _mean_pressure_shift(inner, outer)
    inner_cut = BoundaryTriangulation(inner.model, tags = "interface")
    outer_cut = BoundaryTriangulation(outer.model, tags = "interface")
    dinner = Measure(inner_cut, 4)
    douter = Measure(outer_cut, 4)
    inner_mean = sum(∫(inner.ph) * dinner) / sum(∫(1) * dinner)
    outer_mean = sum(∫(outer.ph) * douter) / sum(∫(1) * douter)
    return inner_mean - outer_mean
end

"Inner residual on the cut after the pressure is moved by `shift`."
function _shifted_interface_force(inner, keys, shift)
    reffe = ReferenceFE(lagrangian, VectorValue{2, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, 0 * inner.ph)) - l((v, 0 * inner.ph)) +
            ∫(shift * (∇ ⋅ v)) * inner.dΩ
    end
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    force = Dict{Tuple{Tuple{Float64, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        force[(_traction_key(coords[i]), isodd(i) ? 1 : 2)] = -residual[i]
    end
    values = Vector{Float64}(undef, length(keys))
    for (i, key) in enumerate(keys)
        haskey(force, key) || throw(ArgumentError("inner residual is missing cut dof $key"))
        values[i] = force[key]
    end
    return values
end

"Uniform-density start: hydrostatic load of the inclusion, no monolithic field."
function _surface_hydrostatic_force!(inner, parent, materials, geometry, keys)
    uniform = StokesProblem(
        parent, materials, _ -> 1, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
    solve_stokes!(uniform; commit = false)
    rebind_dirichlet!(inner, _ -> VectorValue(0.0, 0.0))
    solve_stokes!(inner; commit = false)
    pin = geometry.pin
    shift = _sampler(inner.ph)(_nudge(pin, geometry, true)) -
        _sampler(uniform.ph)(_nudge(pin, geometry, false))
    return _shifted_interface_force(inner, keys, shift)
end

"Outer Q2 velocity on the cut, keyed by node."
function _outer_cut_table(outer, geometry)
    coords = Gridap.FESpaces.get_free_dof_coordinates(outer.trial[1])
    values = get_free_dof_values(outer.uh)
    components = Dict{Tuple{Float64, Float64}, Vector{Float64}}()
    for i in eachindex(coords)
        key = _traction_key(coords[i])
        geometry.on_boundary(VectorValue(key...)) || continue
        push!(get!(components, key, Float64[]), values[i])
    end
    table = Dict{Tuple{Float64, Float64}, VectorValue{2, Float64}}()
    for (key, component) in components
        length(component) == 2 || throw(
            ArgumentError("cut node $key has $(length(component)) free velocity components"),
        )
        table[key] = VectorValue(component[1], component[2])
    end
    isempty(table) && throw(ArgumentError("the outer cut has no velocity nodes"))
    return table
end

function _cut_flux(inner_model, table)
    Γ = BoundaryTriangulation(inner_model, tags = "interface")
    normal = get_normal_vector(Γ)
    dΓ = Measure(Γ, 4)
    reffe = ReferenceFE(lagrangian, VectorValue{2, Float64}, 2)
    volume = TestFESpace(inner_model, reffe; conformity = :H1)
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    values = zeros(length(coords))
    seen = Dict{Tuple{Float64, Float64}, Int}()
    for i in eachindex(coords)
        key = _traction_key(coords[i])
        component = get(seen, key, 0) + 1
        seen[key] = component
        haskey(table, key) || continue
        values[i] = table[key][component]
    end
    velocity = FEFunction(volume, values)
    return sum(∫(velocity ⋅ normal) * dΓ), sum(∫(1) * dΓ)
end

"""
Remove the net cut flux from the outer trace.

The free surface lets the outer cut carry a small net flux. The inner
Dirichlet problem is compatible only when that flux is zero, so the trace is
corrected by a uniform normal velocity before the inner solve.
"""
function _flux_corrected_cut(outer, inner_model, geometry)
    table = _outer_cut_table(outer, geometry)
    flux, cut_length = _cut_flux(inner_model, table)
    cut_length > 0 || throw(ArgumentError("the inner cut has zero length"))
    corrected = Dict{Tuple{Float64, Float64}, VectorValue{2, Float64}}()
    for (key, velocity) in table
        normal = geometry.normal(VectorValue(key...))
        corrected[key] = velocity - (flux / cut_length) * normal
    end
    return corrected, flux
end

function _bind_cut_velocity!(inner, geometry, table)
    rebind_dirichlet!(inner, point -> begin
        geometry.on_boundary(point) || return VectorValue(0.0, 0.0)
        key = _traction_key(point)
        haskey(table, key) || throw(ArgumentError("the cut velocity is missing node $key"))
        return table[key]
    end)
    return inner
end

"Inner residual on the cut, stored as the force the outer frame has to carry."
function _inner_interface_force(inner, keys)
    inner.plastic && refresh_plastic!(inner)
    reffe = ReferenceFE(lagrangian, VectorValue{2, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, 0 * inner.ph)) - l((v, 0 * inner.ph))
    end
    coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    force = Dict{Tuple{Tuple{Float64, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        force[(_traction_key(coords[i]), isodd(i) ? 1 : 2)] = -residual[i]
    end
    values = Vector{Float64}(undef, length(keys))
    for (i, key) in enumerate(keys)
        haskey(force, key) || throw(ArgumentError("inner residual is missing cut dof $key"))
        values[i] = force[key]
    end
    return values
end

function _set_nodal_force!(outer, keys, values)
    force = Dict{Any, Float64}()
    for i in eachindex(keys)
        force[keys[i]] = values[i]
    end
    outer.nodal_force = force
    return force
end

function _velocity_warm_start!(inner, geometry, previous_velocity; picard_stol, picard_maxit)
    rebind_dirichlet!(
        inner,
        point -> geometry.on_boundary(point) ? previous_velocity(point) : VectorValue(0.0, 0.0),
    )
    solve_stokes!(
        inner; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
    )
    return nothing
end

function _couple_shear_step_rotated!(
        monolithic, outer, inner, geometry, keys, previous_velocity, previous_force;
        maxiter, ω, verbose, step, picard_stol, picard_maxit, prefer_force,
    )
    committed_span = step == 1 ? Inf : _pressure_span(inner)
    used_previous_force = prefer_force
    tried_velocity = !prefer_force
    tried_force = prefer_force
    force = copy(previous_force)
    if used_previous_force
        verbose && println("  step ", step, " starting from the previous force")
    else
        try
            _velocity_warm_start!(
                inner, geometry, previous_velocity; picard_stol, picard_maxit,
            )
            force = _inner_interface_force(inner, keys)
        catch err
            step == 1 && rethrow(err)
            verbose && println("  step ", step, " velocity warm start failed; keeping the previous force")
            used_previous_force = true
            tried_force = true
            force = copy(previous_force)
        end
    end
    _set_nodal_force!(outer, keys, force)

    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    iterations = 0
    iter = 0
    while iter < maxiter
        iter += 1
        iterations = iter
        try
            _solve_shear_pair!(outer, inner, geometry; picard_stol, picard_maxit)
        catch err
            if step > 1 && iter == 1 && !used_previous_force && !tried_force
                verbose && println("  step ", step, " velocity start failed; keeping the previous force")
                used_previous_force = true
                tried_force = true
                force = copy(previous_force)
                _set_nodal_force!(outer, keys, force)
                empty!(history_g)
                empty!(history_r)
                iter = 0
                continue
            end
            if step > 1 && iter == 1 && used_previous_force && !tried_velocity
                verbose && println("  step ", step, " previous force failed; retrying from the previous velocity")
                used_previous_force = false
                tried_velocity = true
                _velocity_warm_start!(
                    inner, geometry, previous_velocity; picard_stol, picard_maxit,
                )
                force = _inner_interface_force(inner, keys)
                _set_nodal_force!(outer, keys, force)
                empty!(history_g)
                empty!(history_r)
                iter = 0
                continue
            end
            rethrow(err)
        end
        proposed = _inner_interface_force(inner, keys)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
        residual = norm(proposed .- force) / max(norm(force), eps())
        span = _pressure_span(inner)
        if step > 1 && iter == 1 && !used_previous_force && span > 3 * committed_span
            verbose && println(
                "  step ", step, " velocity start span ", span,
                " exceeds three times the committed span; continuing from that start",
            )
        end
        verbose && println(
            "  step ", step, " couple ", iter,
            "  |ΔV|/|V| = ", velocity_error, "  force residual = ", residual,
            "  pressure span = ", span,
        )
        residual < 1.0e-3 && (force = proposed; break)
        force = _anderson(
            history_g, history_r, force, proposed .- force; depth = 8, β = float(ω),
        )
        _set_nodal_force!(outer, keys, force)
    end
    _set_nodal_force!(outer, keys, force)
    _solve_shear_pair!(outer, inner, geometry; picard_stol, picard_maxit)
    velocity_error = _velocity_error(monolithic, outer, inner, geometry)
    update_stress!(outer, outer.uh)
    update_stress!(inner, inner.uh)
    return iterations, velocity_error, used_previous_force, _inner_interface_force(inner, keys)
end

function _couple_shear_step!(
        monolithic, outer, inner, geometry, coordinates, samples;
        maxiter, ω, verbose, step, picard_stol, picard_maxit,
    )
    history_g = Vector{Vector{Float64}}()
    history_r = Vector{Vector{Float64}}()
    velocity_error = Inf
    iterations = 0
    for iter in 1:maxiter
        iterations = iter
        solve_stokes!(
            outer; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        # The outer velocity is already a finite-element field on this mesh.
        # Sampling it a short distance outside the cut is unnecessary here.
        rebind_dirichlet!(
            inner,
            point -> geometry.on_boundary(point) ? outer.uh(point) : VectorValue(0.0, 0.0),
        )
        solve_stokes!(
            inner; commit = false, picard_stol = picard_stol, picard_maxit = picard_maxit,
        )
        applied = _flatten_traction(samples)
        proposed = _consistent_interface_traction(inner, coordinates)
        velocity_error = _velocity_error(monolithic, outer, inner, geometry)
        residual = norm(proposed .- applied) / max(norm(applied), eps())
        verbose && println(
            "  step ", step, " couple ", iter,
            "  |ΔV|/|V| = ", velocity_error, "  traction residual = ", residual,
        )
        # A coarse velocity sample can look settled while the interface traction
        # is still moving. The strain that is committed afterwards follows that
        # traction, so the exchange stops on the traction residual.
        residual < 1.0e-4 && break
        updated = _anderson(
            history_g, history_r, applied, proposed .- applied; depth = 8, β = float(ω),
        )
        _scatter_traction!(samples, updated)
    end
    if outer.markers === nothing
        update_stress!(outer, outer.uh)
        update_stress!(inner, inner.uh)
    end
    return iterations, velocity_error
end

"Cell-mean history stress, sampled as the three independent components."
function _history_sampler(problem)
    n = length(problem.τ)
    xx = Vector{Float64}(undef, n)
    xy = Vector{Float64}(undef, n)
    yy = Vector{Float64}(undef, n)
    for cell in 1:n
        sx = 0.0
        sxy = 0.0
        sy = 0.0
        values = problem.τ[cell]
        for value in values
            sx += value[1, 1]
            sxy += value[1, 2]
            sy += value[2, 2]
        end
        weight = length(values)
        xx[cell] = sx / weight
        xy[cell] = sxy / weight
        yy[cell] = sy / weight
    end
    space = FESpace(problem.model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    return (
        _sampler(FEFunction(space, xx)),
        _sampler(FEFunction(space, xy)),
        _sampler(FEFunction(space, yy)),
    )
end

"Round a point so the same interface node is recognised on the volume and the cut."
function _traction_key(point)
    return (round(Float64(point[1]), digits = 10), round(Float64(point[2]), digits = 10))
end

"""
Consistent traction on the outer side of the cut.

The inner Dirichlet solve leaves a residual on the unconstrained velocity
tests. That residual is the nodal force. Projecting it onto the interface
recovers the traction that the outer Neumann problem has to carry. The sign
is flipped because the outer normal points into the inner block. The pressure
in this residual is the inner pressure, which is the gauge the yield law uses.
"""
function _consistent_interface_traction(inner, coordinates)
    refresh_plastic!(inner)
    reffe = ReferenceFE(lagrangian, VectorValue{2, Float64}, 2)
    volume = TestFESpace(inner.model, reffe; conformity = :H1)
    a, l = stokes_forms(inner)
    zero_pressure = 0 * inner.ph
    residual = assemble_vector(volume) do v
        return a((inner.uh, inner.ph), (v, zero_pressure)) - l((v, zero_pressure))
    end
    volume_coords = Gridap.FESpaces.get_free_dof_coordinates(volume)
    force = Dict{Tuple{Tuple{Float64, Float64}, Int}, Float64}()
    for i in eachindex(residual)
        component = isodd(i) ? 1 : 2
        force[(_traction_key(volume_coords[i]), component)] = -residual[i]
    end
    Γ = Boundary(inner.model, tags = "interface")
    dΓ = Measure(Γ, inner.degree)
    interface = TrialFESpace(FESpace(Γ, reffe; conformity = :H1))
    mass = assemble_matrix(interface, interface) do trial, test
        return ∫(trial ⋅ test) * dΓ
    end
    interface_coords = Gridap.FESpaces.get_free_dof_coordinates(interface)
    rhs = zeros(length(interface_coords))
    for i in eachindex(interface_coords)
        component = isodd(i) ? 1 : 2
        rhs[i] = force[(_traction_key(interface_coords[i]), component)]
    end
    traction = FEFunction(interface, mass \ rhs)
    proposed = Float64[]
    for cell in coordinates, point in cell
        value = traction(point)
        push!(proposed, value[1], value[2])
    end
    return proposed
end

function _inner_interface_traction(inner, geometry, coordinates, τ_history, shift)
    gradient = _sampler(∇(inner.uh))
    pressure = _sampler(inner.ph)
    proposed = Float64[]
    for cell in coordinates
        for point in cell
            inside = _nudge(point, geometry, true)
            grad = gradient(inside)
            strain = SymTensorValue(
                grad[1, 1],
                0.5 * (grad[1, 2] + grad[2, 1]),
                grad[2, 2],
            )
            τ_old = SymTensorValue(τ_history[1](inside), τ_history[2](inside), τ_history[3](inside))
            stress = _step_stress(inner, inside, strain, pressure(inside), τ_old)
            normal = geometry.normal(point)
            # The outer side of the cut faces the opposite way, so the traction flips.
            traction = -((stress - pressure(inside) * one(stress)) ⋅ normal + shift * normal)
            push!(proposed, traction[1], traction[2])
        end
    end
    return proposed
end

"Maxwell stress of the current step, after the plastic return map when the phase yields."
function _step_stress(problem, point, strain, pressure, τ_old)
    phase = _phase(problem, point)
    trial = maxwell_stress(strain, τ_old, phase.η, phase.G, problem.dt)
    problem.plastic || return trial
    correction = drucker_prager_return(trial, pressure, phase, problem.dt)
    return correction.α * trial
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
    if _quad_cacheable(field)
        cache = QuadFieldCache(field)
        return point -> quad_sample(cache, point)
    end
    interpolable = Interpolable(field; searchmethod = KDTreeSearch(; num_nearest_vertices = 24, tol = 1.0e-8))
    return point -> _sample_point(interpolable, field, point)
end

function _sample_point(interpolable, field, point)
    try
        return interpolable(point)
    catch
    end
    try
        return field(point)
    catch
    end
    x, y = Float64(point[1]), Float64(point[2])
    for δ in (1.0e-6, 1.0e-5, 1.0e-4, 5.0e-4, 1.0e-3, 2.0e-3)
        for (dx, dy) in ((δ, 0.0), (-δ, 0.0), (0.0, δ), (0.0, -δ), (δ, δ), (δ, -δ), (-δ, δ), (-δ, -δ))
            # The lid sits above y = 1, so only the side walls are clamped.
            trial = VectorValue(x + dx, y + dy)
            try
                return interpolable(trial)
            catch
            end
            try
                return field(trial)
            catch
            end
        end
    end
    return interpolable(point)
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

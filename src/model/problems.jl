"""
    maxwell_simple_shear(; n = 4, dt = 0.01, η = 1, G = 1, εdot = 1)

Unit square, one Maxwell material, Dirichlet velocity `u_x = 2 εdot (y - 1/2)`,
`u_y = 0`. The tensor shear rate is `εdot`.
"""
function maxwell_simple_shear(; n::Integer = 4, dt = 0.01, η = 1.0, G = 1.0, εdot = 1.0)
    material = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(
            (
                LinearViscous(; η = η),
                ConstantElasticity(; G = G),
            )
        ),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    udiri(x) = VectorValue(2 * εdot * (x[2] - 0.5), 0.0)
    return StokesProblem(model, (material,), _ -> 1, udiri; dt = dt)
end

"""
    sinking_inclusion(; n = 16, dt = 0.25, G = Inf, radius = 0.15)

No-slip unit square. A circle of radius `radius` has density 2 and the
surroundings density 1. Viscosity is 1. `G == Inf` omits elasticity.
"""
function sinking_inclusion(; n::Integer = 16, dt = 0.25, G = Inf, radius = 0.15, markers = nothing)
    materials = (
        _inclusion_material(1, 1.0, G),
        _inclusion_material(2, 2.0, G),
    )
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= radius^2 ? 2 : 1
    udiri(x) = VectorValue(0.0, 0.0)
    # The density jump is discontinuous. A higher quadrature degree than the
    # polynomial degree of the Q2 form keeps the circle from aliasing onto one cell.
    return StokesProblem(model, materials, phase_at, udiri; dt = dt, degree = 6, markers = markers)
end

"""
    rotated_inclusion(; nξ = 8, nη = 4, n_out = 3, angle = 45, free_surface = false)

Unit square with the heavier rotated rectangle in the middle. Viscosity is 1
and the density is 2 inside the rectangle and 1 outside. The walls are no-slip.
`free_surface` opens the top.
"""
function rotated_inclusion(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        angle::Real = 45,
        free_surface::Bool = false,
    )
    split = rotated_split(; nξ = nξ, nη = nη, n_out = n_out, angle = angle)
    free_surface && tag_free_surface!(split.model)
    materials = (
        _inclusion_material(1, 1.0, Inf),
        _inclusion_material(2, 2.0, Inf),
    )
    frame = split.frame
    phase_at(x) = in_slab(frame, x) ? 2 : 1
    return StokesProblem(
        split.model, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = !free_surface,
    )
end

"""
    rotated_surface_inclusion(mesh::SurfaceLayerMesh)
    rotated_surface_inclusion(; nξ = 16, nη = 8, n_out = 6)

The rotated inclusion on one mesh: the box, the rectangle, and the refined lid.
Only the top boundary of the uppermost layer is a free surface. The side walls
and the bottom are no-slip.
"""
function rotated_surface_inclusion(mesh::SurfaceLayerMesh)
    model = _model_from_grid(mesh.grid)
    tag_surface_layers!(model, mesh)
    tag_open_top!(model)
    materials = (
        _inclusion_material(1, 1.0, Inf),
        _inclusion_material(2, 2.0, Inf),
    )
    frame = mesh.frame
    phase_at(x) = begin
        return in_slab(frame, x) && x[2] <= mesh.base_y + 1.0e-8 ? 2 : 1
    end
    return StokesProblem(
        model, materials, phase_at, _ -> VectorValue(0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
end

"""
    prism_surface_inclusion(mesh::PrismSurfaceLayerMesh)
    prism_surface_inclusion(; nξ = 8, nη = 4, n_out = 3, n_strike = 2)

The rotated prism on one mesh: the cube, the inclusion, and the refined lid.
Only the top of the uppermost layer is a free surface. The side walls, the
strike ends, and the bottom are no-slip.
"""
function prism_surface_inclusion(mesh::PrismSurfaceLayerMesh)
    model = _model_from_grid(mesh.grid)
    tag_surface_layers!(model, mesh.region .== 3)
    tag_open_top!(model)
    materials = (
        _inclusion_material(1, 1.0, Inf),
        _inclusion_material(2, 2.0, Inf),
    )
    frame = mesh.frame
    phase_at(x) = begin
        section = _cross_section(x)
        strike = 0.0 < x[2] < 1.0
        return in_slab(frame, section) && strike && x[3] <= mesh.base_z + 1.0e-8 ? 2 : 1
    end
    return StokesProblem(
        model, materials, phase_at, _ -> VectorValue(0.0, 0.0, 0.0);
        dt = 1.0, degree = 4, zero_pressure_mean = false,
    )
end

function prism_surface_inclusion(;
        nξ::Integer = 8,
        nη::Integer = 4,
        n_out::Integer = 3,
        n_strike::Integer = 2,
        angle::Real = 45,
        layers::Integer = 4,
    )
    return prism_surface_inclusion(
        prism_surface_layers(;
            nξ = nξ, nη = nη, n_out = n_out, n_strike = n_strike, angle = angle, layers = layers,
        ),
    )
end

function rotated_surface_inclusion(;
        nξ::Integer = 16,
        nη::Integer = 8,
        n_out::Integer = 6,
        angle::Real = 45,
        layers::Integer = 10,
        band::Real = 0.1,
        growth::Real = 4,
        amplitude::Real = 0.04,
    )
    return rotated_surface_inclusion(
        rotated_surface_layers(;
            nξ = nξ,
            nη = nη,
            n_out = n_out,
            angle = angle,
            layers = layers,
            band = band,
            growth = growth,
            amplitude = amplitude,
        ),
    )
end

"""
    shear_band(; n = 16, dimension = 2, plastic = true, free_slip = true)

Pure shear of a unit box around a soft inclusion of radius 0.1. This is the
JustRelax shear-band test, which is the Kaus / Lemiale / pTatin benchmark.
Both phases use one regularised Drucker–Prager law: friction 30°, dilation 0,
cohesion `1.6 / cos(30°)`, so the yield stress at zero pressure is 1.6, and
`η_vp = 0.01`. The shear modulus is 1 outside the inclusion and 0.5 inside.
`dt = 0.25`. The walls are free slip: the normal velocity is the pure shear
`(x, −y)` in 2D and `(x, 0, −z)` in 3D, and the tangential velocity is free.
`free_slip = false` pins both velocity components. `plastic = false` drops the
yield law and leaves Maxwell.
"""
function shear_band(;
        n::Integer = 16,
        dimension::Integer = 2,
        plastic::Bool = true,
        free_slip::Bool = true,
        markers = nothing,
    )
    ϕ = 30.0
    C = 1.6 / cosd(ϕ)
    materials = (
        _shear_band_material(1.0, C, ϕ, plastic),
        _shear_band_material(0.5, C, ϕ, plastic),
    )
    dimension == 2 || dimension == 3 || throw(ArgumentError("shear_band dimension is 2 or 3"))
    model, phase_at, udiri = _shear_setup(Val(dimension), n)
    free_slip || return StokesProblem(
        model, materials, phase_at, udiri; dt = 0.25, degree = 4, markers = markers,
    )
    tags, masks = tag_box_free_slip!(model)
    return StokesProblem(
        model, materials, phase_at, udiri;
        dt = 0.25, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        markers = markers,
    )
end

function _shear_setup(::Val{2}, n)
    radius2 = 0.1^2
    model = cartesian_box((0.0, 1.0, 0.0, 1.0), (n, n))
    udiri(x) = VectorValue(x[1], -x[2])
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 <= radius2 ? 2 : 1
    return model, phase_at, udiri
end

function _shear_setup(::Val{3}, n)
    radius2 = 0.1^2
    model = cartesian_box((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), (n, n, n))
    udiri(x) = VectorValue(x[1], 0.0, -x[3])
    phase_at(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2 <= radius2 ? 2 : 1
    return model, phase_at, udiri
end

function _shear_band_material(G, C, ϕ, plastic)
    viscous = LinearViscous(; η = 1.0)
    elastic = ConstantElasticity(; G = G, Kb = 5.0)
    rheology = plastic ?
        (viscous, elastic, DruckerPrager_regularised(; C = C, ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0.0)) :
        (viscous, elastic)
    return SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology(rheology),
    )
end

"""
    herrendorfer_simple_shear(; n = 100, inertia = true, dt = 500, degree = 4)

Herrendörfer viscoelastic simple shear with GeoParams rate-and-state friction.
The domain is the JustRelax setup: `x ∈ [-75, 75] km`, `y ∈ [-150, 0] km`,
periodic sides, the bottom held fixed and the top driven at `4e-9 m/s`.
A uniform `n × n` mesh replaces the refined 500 m grid. The fault phase is one
cell, the cell above `y = -75 km` when that plane lies on a grid line. That is
the cell JustRelax copies from its single fault vertex. That cell carries one
rate-and-state, one viscosity, and one `b(x)` from the cell centre; a mesh edge
has no stress unknown of its own.
With `cell_ratio`, the horizontal spacing stays uniform (`n` cells). The
graded mesh places `fault_cells` cells of height `h_fault` on the fault.
`fault_cells = 2` straddles the plane and keeps only the upper cell as the
fault. `fault_cells = 1` puts that single cell on `[y_fault, y_fault + h_fault]`.
Each cell farther away is `cell_ratio` times the one before it. `fault_band`
instead places that many cells of height `h_fault` around the fault and then
grows the outer cells up to `h_max`, with at most `ny_max` cells in `y`.
`Wf` is the law's fault width `D`; the default is the fault cell height.
Both phases share `η = 5e26 Pa·s`,
`G = 30 GPa` and `ν = 0.25`.
The state starts at `Ω = 40` in the host and `Ω = -1` on the fault. Friction
`b(x)` on the fault follows the JustRelax knots.
"""
function herrendorfer_simple_shear(;
        n::Integer = 100,
        inertia::Bool = true,
        dt = 500.0,
        degree::Integer = 4,
        Wf = nothing,
        cell_ratio = nothing,
        h_fault = 1000.0,
        fault_cells::Integer = 2,
        fault_band::Integer = 0,
        h_max = 4000.0,
        ny_max::Integer = 100,
    )
    x0, x1 = -75.0e3, 75.0e3
    y0, y1 = -150.0e3, 0.0
    y_fault = -75.0e3
    fault_cells in (1, 2) || throw(ArgumentError("fault_cells must be 1 or 2"))
    if fault_band > 0
        h = float(h_fault)
        y_vertices = fault_band_vertices(
            y0, y1, y_fault, h; nband = Int(fault_band), h_max = float(h_max), ny_max = Int(ny_max),
        )
        nx = Int(n)
        ny = length(y_vertices) - 1
        model = cartesian_box_y(
            (x0, x1, y0, y1), (nx, ny), y_vertices; isperiodic = (true, false),
        )
        y_lo = y_fault
        y_hi = y_fault + h
        width = Wf === nothing ? h : float(Wf)
    elseif cell_ratio === nothing
        dy = (y1 - y0) / n
        y_lo, y_hi = _fault_cell_interval(y0, y_fault, dy, Int(n))
        model = cartesian_box((x0, x1, y0, y1), (n, n); isperiodic = (true, false))
        width = Wf === nothing ? dy : float(Wf)
    else
        h = float(h_fault)
        y_vertices = fault_cells == 1 ?
            fault_cell_vertices(y0, y1, y_fault, h; ratio = float(cell_ratio)) :
            fault_graded_vertices(y0, y1, y_fault, h; ratio = float(cell_ratio))
        nx = Int(n)
        ny = length(y_vertices) - 1
        model = cartesian_box_y(
            (x0, x1, y0, y1), (nx, ny), y_vertices; isperiodic = (true, false),
        )
        # The vertex at y_fault is the JustRelax fault line. Its cell is above it.
        y_lo = y_fault
        y_hi = y_fault + h
        width = Wf === nothing ? h : float(Wf)
    end
    materials = (
        _herrendorfer_material(0.017, width),
        _herrendorfer_material(0.001, width),
    )
    V_top = 4.0e-9
    udiri(x) = VectorValue(x[2] > -75.0e3 ? V_top : 0.0, 0.0)
    phase_at(x) = y_lo <= x[2] < y_hi ? 2 : 1
    knots = (-47000.0, -43000.0, 33000.0, 37000.0)
    values = (0.001, 0.017, 0.017, 0.001)
    return StokesProblem(
        model, materials, phase_at, udiri;
        dt = dt, degree = degree, inertia = inertia,
        state_init = (40.0, -1.0),
        b_profiles = (nothing, (knots, values)),
        P_confining = 5.0e6,
        viscosity_cutoff = (1.0e6, 5.0e26),
    )
end

"Vertical interval of the single fault cell. A plane on a grid line owns the cell above it."
function _fault_cell_interval(y0, y_fault, dy, n)
    t = (y_fault - y0) / dy
    face = round(Int, t)
    below = abs(t - face) <= 1.0e-8 ? face : clamp(floor(Int, t), 0, n - 1)
    below = clamp(below, 0, n - 1)
    return y0 + below * dy, y0 + (below + 1) * dy
end

function _herrendorfer_material(b, Wf)
    G = 3.0e10
    ν = 0.25
    return SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 2.7e3),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((
            LinearViscous(; η = 5.0e26),
            GeoParams.RateStateFriction(0.0, 0.2, 4.0e-9, 0.011, b, 0.01, 0.0, Wf),
            ConstantElasticity(; G = G, ν = ν),
        )),
        Elasticity = ConstantElasticity(; G = G, ν = ν),
    )
end

function _inclusion_material(phase, ρ, G)
    viscous = LinearViscous(; η = 1.0)
    rheology = isinf(G) ? (viscous,) : (viscous, ConstantElasticity(; G = G))
    return SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = ρ),
        Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology(rheology),
    )
end

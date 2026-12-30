"""
    subduction_linear_viscosities(; trench = 850, εdot = 1e-15)

One linear viscosity per phase, taken as the median dislocation-creep
viscosity of that phase on the initial temperature and lithostatic pressure.
"""
function subduction_linear_viscosities(; trench::Real = 850.0, εdot::Real = 1.0e-15)
    samples = [Float64[] for _ in 1:6]
    for x in 0.0:10.0:1500.0, y in -400.0:5.0:0.0
        phase = subduction_phase(x, y; trench)
        T = subduction_temperature(x, y; trench)
        ρ = subduction_rheology(phase).ρ
        P = ρ * 9.81 * max(-y, 0.0) * 1.0e3
        push!(samples[phase], subduction_viscosity(phase, T, P; εdot))
    end
    return ntuple(6) do phase
        values = samples[phase]
        isempty(values) && return subduction_rheology(phase).η0
        return sort(values)[cld(length(values), 2)]
    end
end

function _subduction_material(phase, η)
    rheology = subduction_rheology(phase)
    return SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = rheology.ρ),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology((LinearViscous(; η = η),)),
    )
end

function _scale_model_to_metres(model)
    grid = get_grid(model)
    nodes = [VectorValue(1.0e3 * p[1], 1.0e3 * p[2]) for p in get_node_coordinates(grid)]
    cells = [Int32.(collect(cell)) for cell in get_cell_node_ids(grid)]
    scaled = UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells)))
    return _model_from_grid(scaled)
end

function _tag_subduction_free_slip!(model)
    topo = get_grid_topology(model)
    labels = get_face_labeling(model)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    xmin = minimum(p -> p[1], coords)
    xmax = maximum(p -> p[1], coords)
    ymin = minimum(p -> p[2], coords)
    span = max(xmax - xmin, maximum(p -> p[2], coords) - ymin)
    tol = 1.0e-8 * max(span, 1.0)
    boundary_tag = get_tag_from_name(labels, "boundary")
    boundary_entities = labels.tag_to_entities[boundary_tag]
    mask_entity = Dict{NTuple{2, Bool}, Int32}()
    next_entity = Int32(maximum(maximum, labels.d_to_dface_to_entity) + 1)
    tagged = 0
    for d in 0:1
        face_vertices = Gridap.Geometry.get_faces(topo, d, 0)
        face_entity = labels.d_to_dface_to_entity[d + 1]
        for face in 1:Gridap.Geometry.num_faces(topo, d)
            face_entity[face] in boundary_entities || continue
            vertices = face_vertices[face]
            on_left = all(v -> abs(coords[v][1] - xmin) <= tol, vertices)
            on_right = all(v -> abs(coords[v][1] - xmax) <= tol, vertices)
            on_bottom = all(v -> abs(coords[v][2] - ymin) <= tol, vertices)
            mask = (on_left || on_right, on_bottom)
            any(mask) || continue
            if !haskey(mask_entity, mask)
                mask_entity[mask] = next_entity
                next_entity += Int32(1)
            end
            face_entity[face] = mask_entity[mask]
            tagged += 1
        end
    end
    tagged > 0 || throw(ArgumentError("the subduction box has no free-slip face"))
    masks = sort!(collect(keys(mask_entity)); by = mask -> Tuple(Int.(mask)))
    tags = String[]
    for mask in masks
        name = "free_slip_" * join(Int.(mask))
        add_tag!(labels, name, Int32[mask_entity[mask]])
        push!(tags, name)
    end
    return tags, masks
end

function _tag_subduction_lid!(model; base_y)
    coords = collect(Gridap.Geometry.get_node_coordinates(model))
    cells = get_cell_node_ids(get_grid(model))
    lid = [all(coords[Int(i)][2] >= base_y - 1.0e-8 for i in cell) for cell in cells]
    tag_surface_layers!(model, lid)
    tag_open_top!(model)
    return model
end

"""
    subduction_marker_vertices(; kwargs...)

Stretched JustPIC vertices for the subduction box, in metres. The JustRelax
halo stays at 2 km, the lithosphere at 2 km, and the free-surface lid at 1 km.
"""
function subduction_marker_vertices(;
        xmin::Real = 0,
        xmax::Real = 1500,
        ymin::Real = -400,
        lid::Real = 30,
        jr_x = (800.0, 1000.0),
        jr_y = nothing,
        halo_layers::Integer = 2,
    )
    lid_base = -float(lid)
    jr_y = jr_y === nothing ? (lid_base - 200.0, lid_base) : (float(jr_y[1]), float(jr_y[2]))
    halo = (float(jr_x[1]) - halo_layers, float(jr_x[2]) + halo_layers)
    xs = 1.0e3 .* stretched_vertices(xmin, xmax, halo[1], halo[2], 2.0, 25.0)
    y_body = stretched_vertices(ymin, lid_base, jr_y[1] - halo_layers, lid_base, 2.0, 20.0)
    y_lid = collect(range(lid_base, 0.0; length = round(Int, lid) + 1))
    ys = 1.0e3 .* vcat(y_body, y_lid[2:end])
    return (xs, ys)
end

"""
    subduction_problem(; kwargs...)

Linear-viscous subduction problem on the current setup mesh. Coordinates are
metres. Each phase uses a constant viscosity close to its initial
dislocation-creep value. The left oceanic lithosphere is driven at 7.5 cm/yr,
the right wall is held, the side walls and bottom are free slip, and the rock
top is a free surface. The top 30 km are a moving rock lid. The left
asthenosphere stays at rest so the inflow does not force a closed-box volume
gain.
"""
function subduction_problem(;
        dt_years::Real = 1000,
        markers = (; enabled = true, history = false, vertices = subduction_marker_vertices()),
        trench::Real = 850.0,
        ocean_lab::Real = -80.0,
        mesh = nothing,
        ale::Bool = true,
        η_cap::Real = 1.0e26,
    )
    setup = mesh === nothing ? subduction_setup_mesh(; trench) : mesh
    model = _scale_model_to_metres(setup.model)
    lid_base = -1.0e3 * setup.lid
    _tag_subduction_lid!(model; base_y = lid_base)
    η = min.(subduction_linear_viscosities(; trench), float(η_cap))
    materials = ntuple(phase -> _subduction_material(phase, η[phase]), 6)
    km(x) = (x[1] / 1.0e3, x[2] / 1.0e3)
    phase_at(x) = subduction_phase(km(x)...; trench)
    v_plate = 0.075 / (365.25 * 24 * 3600)
    xmax = 1.0e3 * setup.box[2]
    lab = 1.0e3 * float(ocean_lab)
    udiri(x) = VectorValue(
        x[1] < 0.5 * xmax && x[2] >= lab ? v_plate : 0.0,
        0.0,
    )
    tags, masks = _tag_subduction_free_slip!(model)
    dt = float(dt_years) * 365.25 * 24 * 3600
    problem = StokesProblem(
        model, materials, phase_at, udiri;
        dt, degree = 4, dirichlet_tags = tags, dirichlet_masks = masks,
        zero_pressure_mean = false, markers = markers,
    )
    ale && enable_ale!(problem; base_y = lid_base)
    return (; problem, setup, viscosity = η, v_plate)
end

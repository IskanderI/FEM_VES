function _quad_phase(problem::StokesProblem, cell, q)
    problem.markers === nothing && return _phase(problem, problem.coords[cell][q])
    return mixed_phase(problem.phases, problem.ratio_q[cell][q])
end

function _allocate_marker_quadrature(coords, nphases)
    ratio_q = Vector{Vector{Vector{Float64}}}(undef, length(coords))
    phase_q = Vector{Vector{Int}}(undef, length(coords))
    ρ_q = Vector{Vector{Float64}}(undef, length(coords))
    for cell in eachindex(coords)
        nq = length(coords[cell])
        ratio_q[cell] = [zeros(nphases) for _ in 1:nq]
        phase_q[cell] = ones(Int, nq)
        ρ_q[cell] = ones(nq)
    end
    return ratio_q, phase_q, ρ_q
end

"""
    refresh_marker_quadrature!(problem)

Project marker phases and write mixed material properties at Gauss points.
"""
function refresh_marker_quadrature!(problem::StokesProblem)
    markers = problem.markers
    markers === nothing && return nothing
    project_phase_ratios!(markers)
    dt = problem.dt
    D = num_cell_dims(problem.model)
    pressures = _pressure_samples(problem.ph, problem.points)
    for cell in owned_cells(length(problem.coords))
        xs = problem.coords[cell]
        for q in eachindex(xs)
            x = ntuple(d -> Float64(xs[q][d]), D)
            ratios = phase_ratios_at(markers, x)
            copyto!(problem.ratio_q[cell][q], ratios)
            problem.phase_q[cell][q] = majority_phase(ratios)
            phase = mixed_phase(problem.phases, ratios)
            T = problem.T_q[cell][q]
            P = _creep_pressure(problem, _quad_pressure(pressures, cell, q))
            problem.ρ_q[cell][q] = problem.thermal === nothing ? phase.ρ :
                _mixed_thermal(problem, ratios, material_density; T, P)
            if problem.η_q !== nothing && !(problem.plastic || problem.rsf || problem.creep)
                problem.η_q[cell][q] = effective_viscosity(phase.η, phase.G, dt)
            end
        end
    end
    sync_owned_cells!(problem.ρ_q)
    problem.phase_q !== nothing && _sync_owned_ints!(problem.phase_q)
    _sync_owned_ratios!(problem.ratio_q)
    problem.ρ_field = CellField(map(QPointField, problem.ρ_q), problem.Ω, PhysicalDomain())
    if problem.η_q !== nothing
        problem.η_field = CellField(map(QPointField, problem.η_q), problem.Ω, PhysicalDomain())
    end
    refresh_rheology!(problem)
    return nothing
end

function _sync_owned_ratios!(ratio_q)
    mpi_nprocs() <= 1 && return ratio_q
    if !isempty(ratio_q) && ratio_q[1] isa RatioCell
        node_barrier!()
        return ratio_q
    end
    nphases = length(ratio_q[1][1])
    for phase in 1:nphases
        packed = [[ratio_q[cell][q][phase] for q in eachindex(ratio_q[cell])] for cell in eachindex(ratio_q)]
        sync_owned_cells!(packed)
        for cell in eachindex(ratio_q), q in eachindex(ratio_q[cell])
            ratio_q[cell][q][phase] = packed[cell][q]
        end
    end
    return ratio_q
end

function _sync_owned_ints!(cells)
    mpi_nprocs() <= 1 && return cells
    if cells_are_shared(cells)
        node_barrier!()
        return cells
    end
    packed = [Float64.(cell) for cell in cells]
    sync_owned_cells!(packed)
    for cell in eachindex(cells)
        cells[cell] .= Int.(packed[cell])
    end
    return cells
end

"""
    enable_markers!(problem; kwargs...)

Attach a JustPIC marker set to `problem` and project the initial phases.
Rate-and-state stays Eulerian: markers on a rate-and-state problem are rejected.
"""
function enable_markers!(
        problem::StokesProblem;
        phase_at = problem.phase_at,
        vertices = nothing,
        nxcell = 4,
        max_xcell = 0,
        min_xcell = 0,
        history::Bool = true,
        rotate::Bool = true,
    )
    problem.rsf && throw(ArgumentError("rate-and-state currently stays on the Eulerian path"))
    if vertices === nothing
        vertices = tensor_marker_mesh(problem.model) ?
            marker_vertices(problem.model) :
            surface_marker_vertices(problem.model)
    end
    surface = nothing
    labels = Gridap.Geometry.get_face_labeling(problem.model)
    if "free_surface" in labels.tag_to_name
        model = problem.model
        surface = mesh_surface_sampler(model)
    end
    markers = MarkerSet(
        vertices, phase_at, length(problem.phases);
        nxcell, max_xcell, min_xcell, history, rotate, surface,
        shared = cells_are_shared(problem.τ),
    )
    problem.markers = markers
    nphases = length(problem.phases)
    problem.ratio_q, problem.phase_q, problem.ρ_q = _allocate_marker_quadrature(problem.coords, nphases)
    if problem.η_q === nothing
        problem.η_q, problem.η_field = _allocate_viscosity(problem.Ω, problem.coords)
    end
    refresh_marker_quadrature!(problem)
    history && project_marker_history!(problem)
    if cells_are_shared(problem.τ)
        share_markers!(markers)
        share_problem_quadrature!(problem)
    end
    return problem
end

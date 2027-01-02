"""
    FEM_VES

Incompressible Maxwell viscoelasticity on a Taylor–Hood finite-element space.
A regularised Drucker–Prager phase adds a return map on top of that Maxwell step.
A geodynamic model (GeoParams materials, a mesh, boundary velocity) builds a
Stokes residual and a Jacobian. `solve_stokes!` assembles that operator with
PETSc's distributed COO format and solves it with one `KSP`: a Schur fieldsplit
whose pressure preconditioner is the viscosity-weighted mass matrix
∫ p q / η dΩ. The velocity block and that mass matrix are factored directly
by default. `velocity_pc = :gamg` solves the velocity block with CG and GAMG.
Plasticity, rate-and-state, and live creep use PETSc's Picard iteration (`SNESSetPicard`) around the same `KSP`.

Stress from the previous time step is stored at Gauss points. The mesh enters
only as a Gridap `DiscreteModel`, so a later body-fitted mesh can replace the
Cartesian box without changing the assembler.

Coupling lives in `src/coupling`. JustRelax-inner coupling is an optional
extension: load `JustRelax` in the same session and the `justrelax` run mode
becomes available. FEM_VES itself does not require JustRelax.
"""
module FEM_VES

using LinearAlgebra: \, norm
using MPI
using Gridap
using Gridap.TensorValues: SymTensorValue
using Gridap.Arrays
using Gridap.CellData
using Gridap.FESpaces
using Gridap.Fields
using Gridap.Geometry
using Gridap.Geometry: add_tag!, get_isboundary_face, get_tag_from_name, restrict
using GeoParams
using JustPIC
using TOML
using Printf
using Statistics
using Gridap.CellData: Interpolable
using Gridap.CellData: KDTreeSearch

include("coupling/mpi.jl")
include("physics/creep.jl")
include("model/materials.jl")
include("mesh/cartesian.jl")
include("mesh/rectangle.jl")
include("mesh/brick.jl")
include("mesh/rotated.jl")
include("mesh/polygon.jl")
include("mesh/prism.jl")
include("mesh/subduction.jl")
include("fe/spaces.jl")
include("physics/maxwell.jl")
include("physics/plasticity.jl")
include("physics/ratestate.jl")
include("physics/stokes.jl")
include("markers/markers.jl")
include("markers/project.jl")
include("markers/advect.jl")
include("markers/history.jl")
include("markers/quadrature.jl")
include("markers/nested.jl")
include("solver/petsc.jl")
include("coupling/shm.jl")
include("physics/energy.jl")
include("solver/solve.jl")
include("solver/ale.jl")
include("solver/quadsample.jl")
include("coupling/nested2d.jl")
include("coupling/nested3d.jl")
include("solver/hexsample.jl")
include("coupling/prism.jl")
include("coupling/surface_prism.jl")
include("coupling/shear3d.jl")
include("model/problems.jl")
include("model/subduction.jl")
include("io/setup.jl")
include("io/output.jl")
include("io/run.jl")

export     cartesian_box,
    fault_graded_vertices,
    fault_cell_vertices,
    fault_band_vertices,
    stretched_vertices,
    subduction_setup_mesh,
    subduction_target_size,
    subduction_phase,
    subduction_temperature,
    subduction_rheology,
    subduction_viscosity,
    subduction_linear_viscosities,
    subduction_problem,
    subduction_live_material,
    tag_box_free_slip!,
    taylor_hood_spaces,
    PhaseProperties,
    StokesProblem,
    StokesTimer,
    solve_stokes!,
    rebind_dirichlet!,
    mean_stress,
    sample_velocity,
    sample_pressure,
    set_initial_velocity!,
    maxwell_shear_stress,
    maxwell_simple_shear,
    sinking_inclusion,
    effective_viscosity,
    rectangle_split,
    solve_rectangle_coupling,
    solve_shear_band_coupling,
    solve_shear_band_coupling_rotated,
    solve_shear_band_coupling_3d,
    brick_split,
    solve_brick_coupling,
    couple_brick_exchange,
    prism_split,
    prism_surface_layers,
    prism_surface_split,
    prism_surface_inclusion,
    solve_prism_surface_coupling,
    solve_prism_coupling,
    couple_prism_exchange,
    rotated_split,
    clip_rectangle_to_unit_square,
    rotated_surface_layers,
    rotated_surface_split,
    rotated_surface_inclusion,
    solve_rotated_surface_coupling,
    in_convex_polygon,
    tag_surface_layers!,
    tag_free_surface!,
    rotated_inclusion,
    shear_band,
    herrendorfer_simple_shear,
    adapt_rate_state_dt!,
    rate_state_creep_viscosity,
    live_creep,
    creep_viscosity,
    strain_invariant,
    material_density,
    enable_temperature!,
    solve_temperature!,
    stress_invariant,
    drucker_prager_return,
    solve_rotated_coupling,
    couple_rotated_exchange,
    read_setup,
    run_setup,
    setup_viscosity_cutoff,
    setup_temperature,
    setup_velocity_pc,
    justrelax_loaded,
    solve_justrelax_shear_band,
    couple_justrelax_rotated,
    couple_justrelax_surface,
    run_justrelax_surface_ball,
    couple_justrelax_brick,
    couple_justrelax_prism,
    MarkerSet,
    marker_vertices,
    surface_marker_vertices,
    stretched_marker_vertices,
    enable_markers!,
    assign_marker_phases!,
    project_phase_ratios!,
    phase_ratios_at,
    advect_markers!,
    marker_centroid,
    marker_count,
    marker_cell_counts,
    marker_phase,
    marker_points,
    foreach_marker,
    foreach_owned_marker,
    sync_markers!,
    commit_markers!,
    commit_nested_markers!,
    marker_history_nodes,
    marker_stress_at,
    marker_plastic_at,
    write_marker_vtk,
    write_pvd,
    fem_vtk_fields,
    enable_ale!,
    move_ale!,
    surface_height,
    mpi_rank,
    mpi_nprocs,
    mpi_root,
    mpi_bcast!,
    ensure_mpi!,
    owned_cells,
    ghost_cells,
    cell_owner,
    shared_enabled,
    shared_window_count,
    node_barrier!,
    cells_are_shared,
    markers_are_shared

# Filled by the optional JustRelax extension.
justrelax_loaded() = false
function solve_justrelax_shear_band(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end
function couple_justrelax_rotated(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end
function couple_justrelax_surface(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end
function run_justrelax_surface_ball(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end
function couple_justrelax_brick(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end
function couple_justrelax_prism(; kwargs...)
    error("JustRelax coupling needs `using JustRelax` in the same session")
end

end

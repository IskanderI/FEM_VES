# Unfinished features

This file is the working plan for features that are still open. Accepted
results and current limits stay in `docs/coupling.md`. The pTatin3D gap and
the implementation order are in `docs/ptatin_plan.md`.

## Skipped pTatin combinations

Creep with rate-and-state, shear heating, and cohesion or friction
softening stay closed until asked.

## Distributed mesh and marker migration

On one node, ranks share the mesh arrays, quadrature, JustPIC markers,
and the gathered PETSc solution. Gridap FE spaces are still built on
every rank. A multi-node lithosphere run still needs:

- a distributed mesh and FE space, with one layer of ghost cells
- marker migration across nodes
- matrix-free geometric multigrid as the later 3D Stokes target
- a PETSc CUDA library on a Grace Hopper node, using the same Mat/Vec/KSP

`ghost_cells` already lists the neighbour cells of the current owned
split. Direct factorisation stays the one-node default. `:gamg` is the
first scalable velocity block. Temperature is already a PETSc solve on
owned-cell assembly.

## Live subduction on the production mesh

`subduction_problem(; live = true)` builds GeoParams dislocation creep,
Drucker–Prager, `PT_Density`, and a Q1 temperature field. The default
problem still freezes one linear viscosity per phase. A first Stokes step
on the production setup mesh is left for a dedicated run. Existing
`output/subduction_free_surface` stays untouched.

## Inclined plastic coupling after yield

The n=50 45° nested plastic comparison finishes. Through step 7
`|ΔV|/|V|` stays near `4e-4`. After yield the force residual still reaches
`1e-3`, and the velocity error grows to `1.9e-2` at step 10. `epsII`
correlation is `0.79`. VTK: `output/inclined_n50_nodal_force/vtk/`.

The coarse `n = 8` test stays close through yield. The fine mesh does not.
This is left for later.

## 3D JustRelax sinking-ball lid

2D JustRelax-inner runs on the uncropped rotated inclusion with a moving
lid. `couple_justrelax_surface(; dimension = 3)` puts JustRelax on the
rotated prism below that lid. FEM_VES lid ALE now moves the 3D prism lid.
A JustRelax-inner 3D sinking-ball lid run is still open.

## Nested cuts through the moving lid

The inner block still stops at the lid base. A nested cut that crosses the
moving layers is left for later.

## JustRelax-only surface cut force

The free-surface JustRelax lid still uses a filled FEM inner residual.
A JustRelax-only cut force did not keep the hybrid free-surface state.

## MPI for viscous JustRelax modes

JustRelax-inner shear-band coupling can run under MPI. The viscous JustRelax
modes still pass a global cell count into `init_global_grid` and stay serial.

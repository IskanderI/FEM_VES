# Unfinished features

This file is the working plan for features that are still open. Accepted
results and current limits stay in `docs/coupling.md`. The pTatin3D gap and
the implementation order are in `docs/ptatin_plan.md`.

## Inclined plastic coupling after yield

The n=50 45° nested plastic comparison finishes. Through step 7
`|ΔV|/|V|` stays near `4e-4`. After yield the force residual still reaches
`1e-3`, and the velocity error grows to `1.9e-2` at step 10. `epsII`
correlation is `0.79`. VTK: `output/inclined_n50_nodal_force/vtk/`.

The coarse `n = 8` test stays close through yield. The fine mesh does not.
This is left for later.

## 3D moving lid and sinking ball

2D JustRelax-inner runs on the uncropped rotated inclusion with a moving
lid. `couple_justrelax_surface(; dimension = 3)` puts JustRelax on the
rotated prism below that lid. ALE free-surface motion is still 2D, so a
3D sinking-ball lid run is still open.

## Nested cuts through the moving lid

The inner block still stops at the lid base. A nested cut that crosses the
moving layers is left for later.

## JustRelax-only surface cut force

The free-surface JustRelax lid still uses a filled FEM inner residual.
A JustRelax-only cut force did not keep the hybrid free-surface state.

## MPI for viscous JustRelax modes

JustRelax-inner shear-band coupling can run under MPI. The viscous JustRelax
modes still pass a global cell count into `init_global_grid` and stay serial.

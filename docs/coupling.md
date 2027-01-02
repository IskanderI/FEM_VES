# Coupling

FEM_VES can run the same model three ways.

1. **Monolithic.** One mesh, one Stokes solve per time step.
2. **Nested FEM–FEM.** The domain is split. The outer frame takes the inner
   traction as a Neumann load. The inner block takes the outer velocity as
   Dirichlet data. Anderson mixing iterates that exchange.
3. **JustRelax-inner.** The frame stays FEM_VES. The inner block is JustRelax
   DYREL. This mode needs `using JustRelax`.

The driver is `bin/fem_ves.jl`. The setup file chooses the problem and the
mode. Library entry points stay available: `solve_stokes!`,
`solve_rectangle_coupling`, `solve_shear_band_coupling`,
`solve_brick_coupling`, `solve_rotated_surface_coupling`,
`solve_prism_surface_coupling`, `couple_rotated_exchange`, and the JustRelax wrappers
`solve_justrelax_shear_band`, `couple_justrelax_rotated`,
`couple_justrelax_surface`, `couple_justrelax_brick`, `couple_justrelax_prism`.

## Exchange

On an axis-aligned cut the plastic interface load is the consistent residual
of the inner solve. Sampled stress is not used for that closed loop. Pressure
is not shifted: Drucker–Prager yield uses absolute pressure.

On a rotated cut that residual is applied as a nodal force on the outer
velocity equations. Converting the residual to a continuous traction and
assembling it on the outer cut does not recover the same nodal force.

Viscous nested coupling may shift pressure onto the outer gauge. Plastic
coupling must not.

Each plastic time step restores the step-start history before every inner
solve and commits history only after the interface load has settled.
JustRelax `solve_DYREL!` commits at the end of a solve, so the driver restores
`τ_o`, accumulated plastic strain, and step-start `P`.

## Hybrid JustRelax load

Sampled JustRelax traction is accurate one-way. The closed n=100 plastic loop
left the yielded branch. The production load is hybrid:

1. JustRelax solves the inner domain and supplies velocity, stress, and
   plastic history.
2. That step-start history is copied onto a FEM inner mesh.
3. The FEM mesh is solved with the same Dirichlet velocity.
4. The consistent residual of the FEM solve is the outer Neumann load.

JustRelax still owns the inner state. The FEM inner solve is the interface
law.

A JustRelax-only surface load was tried on the same free-surface cut. The
sampled JustRelax traction was assembled onto the outer Q2 nodes, with the
same mean cut-pressure shift and flux correction. After the hybrid loop had
converged, that force was within 5% of the FEM residual. The closed loop
did not keep the hybrid state and settled near `|ΔV|/|V| = 0.25` instead of
`0.04`. Taking the cut pressure from the outer solve made the one-way force
match the FEM residual to about 1%, but the closed loop then copied the
current outer pressure and settled on a false equilibrium. The production
surface load therefore remains the hybrid FEM residual.

## Geometry

The inner box is `[0.25, 0.75]` on each axis. 2D `n` must be a multiple of 4
so the cut lies on grid lines. 3D JustRelax needs at least four cells on a
side, so `n ≥ 8`. Coarse 3D phase fill uses cell overlap: at n=8 no
JustRelax cell centre lies inside radius 0.1.

3D interpolation uses global coordinates. The JustRelax geometry origin
already places the inner axes in the unit cube.

## Accepted results

2D n=100 hybrid, 10 steps: same-run FEM `epsII` correlation 0.9588.

3D hybrid n=16: full `epsII` correlation 0.9752. VTK:
`compare_3d/jr_nested_n16/vtk/`.

3D hybrid n=20: full `epsII` correlation 0.9801. VTK:
`compare_3d/jr_nested_n20/vtk/`.

Those 3D files stay in place. New runs write to `output/`.

## Limitations

- Hybrid coupling is not a pure JustRelax interface law. JustRelax cannot
  supply a consistent residual on this closed Dirichlet box.
- Inner 3D `tauII` correlation is weaker than `epsII`.
- 2D n=100 still needs 60 coupling iterations after yield.
- Inclined nested plastic coupling uses nodal-force transfer. After yield the
  step keeps a solved velocity start even if the inner pressure span grows.
  The previous interface force is used only when that start fails to solve.
  The coarse 45° band stays close through yield. The n=50 comparison finishes:
  through step 7 `|ΔV|/|V|` stays near `4e-4`, then it grows to `1.9e-2` at
  step 10. VTK: `output/inclined_n50_nodal_force/vtk/`. This is left open in
  `docs/unfinished.md`.
- Coupling is expensive. JustRelax-inner shear-band runs can use MPI: each
  rank owns a JustRelax subdomain, stitches the inner fields, and exchanges
  the interface with the FEM_VES frame. `ninner - 2` must be divisible by the
  rank count along each split axis. Viscous JustRelax modes stay serial.
- History restore lives in the driver, because DYREL commits at the end of
  each solve.

## Markers

Eulerian `phase_at(x)` remains the default. Markers are opt-in. Rate-and-state
stays Eulerian: markers are not moved during the coseismic phase.

```toml
[markers]
enabled = true
nxcell = 4
```

JustPIC stores the particles on one Cartesian vertex grid. The grid may be
stretched. Each cell keeps the same marker count. Phases are projected to
Gauss points with the pTatin Q1 rule. After a committed step, markers move
with RK4 of the Q2 velocity, then JustPIC rebuckets them. RK2 remains
available. Marker history
carries Maxwell or Drucker–Prager stress and Jaumann rotation.
`commit = false` refreshes quadrature from the current markers and leaves
their positions unchanged.

Nested FEM–FEM uses one marker set on the parent unit box, in 2D and in 3D.
Outer and inner solves share that set. Coupling iterations do not advect.
After the interface has settled, markers move once with the composite Q2
velocity: outer `uh` on the frame, inner `uh` in the block. The outer
Eulerian shortcut `phase_at = _ -> 1` is dropped on a marker run, so the
frame sees an inclusion that crosses the cut.

JustRelax-inner uses that same shared set in 2D and in 3D. The marker grid is
stretched when `ninner` is finer than the FEM spacing: outer cells keep `1/n`,
the inner band uses `ninner` cells, and every cell still holds the same marker
count. JustRelax `PhaseRatios` and step-start stress are rebuilt from the
particles. The hybrid FEM inner solve stays the interface law. After the
interface has settled, markers move once with FEM Q2 velocity on the frame
and JustRelax staggered velocity inside.

## ALE surface layers

The free surface is the top of the `surface_layers` lid. The lid base is a
flat interface at `base_y` and stays fixed. After a committed step, free-surface
nodes move with the fluid, lid wall nodes stay on the side walls, and interior
lid nodes are interpolated between the base and the new surface. The body
below the lid does not move. `commit = false` leaves the mesh unchanged.
`enable_ale!` turns this motion on. The same lid path runs on the 3D prism,
with `z` as the vertical axis. `enable_ale!(; whole_mesh = true)` is opt-in:
every free-surface node moves, side walls stay vertical, the interior is
Laplace-smoothed, and a cartesian mesh is rebuilt with quads when a cell is
too thin. The lid stays the default. The rotated mound is unstructured, so
markers sit on a Cartesian background grid that covers the current top.
Markers above the free surface are removed, and markers that reach the
surface stay on it after the lid moves.

## Cropped inclusions

If a corner of the rotated rectangle leaves the unit square, `rotated_split`
clips the inclusion to the polygon of intersection. Inner cells fill that
polygon. Outer cells fill the complement. Faces of the remaining cut stay
`"interface"`. Inner faces that still lie on the model wall stay `"boundary"`
and take the wall velocity.

`rotated_surface_layers` keeps the rectangle uncropped. The rectangle must
fit strictly inside the body box and stay below the lid base. The body box
defaults to the unit square. `xmin`, `xmax`, and `ymin` can widen and
deepen that box when the rectangle still fits. The inner block stops at
the lid base. The moving layers stay in the outer FEM mesh.
`solve_rotated_surface_coupling` exchanges a nodal force on the cut. The
inner pressure is shifted by the mean cut pressure, and the outer cut
velocity is corrected so the inner Dirichlet data have zero net flux.

`prism_surface_layers` extrudes that mesh along strike. The prism stays
below the lid base. `solve_prism_surface_coupling` uses the same
nodal-force exchange.

`couple_justrelax_surface` puts JustRelax in that 2D inner block on the
rotated slab grid. The outer load is the shifted nodal force of a FEM
inner solve on the same cut. `ninner` sets the JustRelax grid.
`run_justrelax_surface_ball` time-steps a slightly denser marker ball
through that rotated block while the ten lid layers move as a free
surface. The default inclusion is shrunk so the 45° rectangle fits below
the lid. The default box is wider and deeper than the unit square, so FEM
surrounds the inclusion. Each step writes outer and inner VTU with
density, writes markers as `.vtp`, and updates `outer.pvd`, `inner.pvd`,
and `markers.pvd` for ParaView playback.
`dimension = 3` runs the same JustRelax lid exchange on the rotated prism.

## MPI

`mpiexec -n N julia --project=environments/coupled ...` runs the JustRelax
inner shear band on `N` ranks. ImplicitGlobalGrid splits the inner block.
Each rank fills its local Dirichlet data from the FEM velocity, then the
inner velocity, stress, and history are stitched onto the global inner axes.
The serial one-rank path is unchanged.

FEM_VES Stokes assembly already visits owned cells. On one node, MPI ranks
share the mesh arrays, quadrature fields, JustPIC marker arrays, and the
gathered PETSc solution. Each rank writes its owned cells and marker cells,
then a node barrier replaces the old Allgather. Gridap FE spaces are still
built on every rank from that shared mesh. Nested coupling keeps the
replicated mesh until that shared path is proven. Direct factorisation of
the velocity block stays the one-node default. Rank 0 writes VTK.

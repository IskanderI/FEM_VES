# FEM_VES

Incompressible Maxwell viscoelasticity on a Taylor–Hood finite-element space.
A regularised Drucker–Prager phase adds a return map on top of that Maxwell
step. Coupling is part of the same package: one mesh, a nested FEM–FEM split,
or a FEM_VES frame around a JustRelax inner block.

Source lives in `src/`. A run is one TOML file in `setups/`.

## Run

```bash
julia --project=. bin/fem_ves.jl setups/shear_band_2d_monolithic.toml
julia --project=. bin/fem_ves.jl setups/shear_band_2d_nested.toml
```

JustRelax-inner coupling is optional. FEM_VES loads without JustRelax. To run
a `justrelax` setup, use the coupled environment:

```bash
julia --project=environments/coupled -e 'using Pkg; Pkg.instantiate()'
julia --project=environments/coupled bin/fem_ves.jl setups/shear_band_2d_justrelax.toml
```

The coupled environment currently points GeoParams at the local tree that
exports `solve_series_τII`. That pin is machine-local; see
`environments/coupled/Project.toml`.

## Modes

| `mode` | What runs |
| --- | --- |
| `monolithic` | One FEM_VES mesh |
| `nested` | FEM_VES frame and FEM_VES inner block |
| `justrelax` | FEM_VES frame and JustRelax inner block |

`problem` is `shear_band`, `rectangle`, `rotated`, `brick`, `prism`,
`sinking_inclusion`, `simple_shear`, `thermal_convection`, or `subduction`.

## Layout

```
src/mesh        Cartesian, rectangle, rotated, brick, prism splits
src/physics     Maxwell, plasticity, rate-and-state, Stokes forms
src/markers     JustPIC particles, Q1 projection, advection, history
src/solver      PETSc Stokes solve
src/coupling    FEM–FEM nested exchange
src/io          TOML reader, driver, VTK helpers
ext/            optional JustRelax coupling
setups/         TOML run files
bin/fem_ves.jl  driver
examples/       library examples
test/           regression tests
compare_shear_band/   accepted 2D shear-band benchmarks
compare_3d/           accepted 3D shear-band results
```

Live creep reads GeoParams diffusion, dislocation, and composite laws.
Viscosity then depends on temperature, pressure, and strain rate. A live
creep phase may also carry regularised Drucker–Prager: the Maxwell trial
uses the creep viscosity, then the current return map. Temperature is a Q1
field: implicit Euler advection-diffusion with streamline stabilisation,
solved with PETSc on owned cells. Density follows the GeoParams density law
at that temperature. Creep plus rate-and-state, shear heating, and
softening stay closed.

Rate-and-state friction uses one state per cell. On the Herrendörfer fault
that means one state per column, the same idea as one JustRelax vertex on
the fault line. The cell keeps one `Ω`, one slip rate, and one viscosity.
Strain and stress are averaged over the cell before the friction law is
evaluated. Stress is still stored at the Gauss points, so the finite-element
weak form can still vary inside the cell. Markers stay off this path:
rate-and-state remains Eulerian.

Markers are opt-in. Nested FEM–FEM can share one JustPIC set on the unit box
or unit cube. JustRelax-inner uses that same set, with a stretched marker
grid when the inner block is finer. Marker advection, history, and
projection run on owned cells. On one node those arrays live in shared
memory. The free surface
is the top of the `surface_layers` lid: after a committed step those layers
move with the fluid while the lid base stays fixed. The same lid motion
works on the 3D prism, with `z` up. `enable_ale!(; whole_mesh = true)` is
opt-in: every free-surface node moves, the interior is Laplace-smoothed,
and a cartesian mesh is rebuilt with quads when a cell becomes thin. The
lid stays the default. A rotated rectangle that sticks out of
the unit square is cropped to a polygon on the closed `rotated_split` mesh.
The surface lid keeps that rectangle uncropped: it must fit below the lid
base and inside the body box. A wider 2D lid box is allowed when the
rectangle still fits. JustRelax-inner uses the rotated slab of that
inclusion in 2D and the rotated prism in 3D. JustRelax-inner shear-band
coupling can run under MPI. Mesh, physics, solver, coupling, and I/O stay
separate.

## Benchmarks kept with the code

- 2D n=100 FEM–FEM nested shear band: `compare_shear_band/n100/`
- 2D n=100 JustRelax-inner hybrid: `compare_shear_band/n100/jr_nested/`
- 3D JustRelax-inner hybrid n=8, n=16, n=20: `compare_3d/jr_nested_n*`

VTK files are gitignored and stay on disk.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=environments/coupled test/justrelax_surface.jl
julia --project=environments/coupled test/justrelax_surface3d.jl
```

See `docs/coupling.md` for the exchange, the hybrid plastic load, and the
current limitations. Open work is listed in `docs/unfinished.md`. The
pTatin3D feature order is in `docs/ptatin_plan.md`.

# Closing the pTatin3D gap

FEM_VES already solves Taylor–Hood Stokes with Maxwell viscoelasticity,
regularised Drucker–Prager plasticity, GeoParams rate-and-state friction,
markers, a 2D free-surface lid, and nested coupling. A long-term lithosphere
model of the pTatin3D kind still needs live rock rheology, temperature, and a
mesh that is actually split across ranks.

The work below follows that order. Each step keeps the current LinearViscous,
Maxwell, plastic, and rate-and-state tests unchanged.

## 1. Live composite creep

Read GeoParams diffusion, dislocation, Peierls, and composite laws at every
Gauss point. Viscosity depends on strain rate, temperature, and pressure.
Series creep combines harmonically. Elasticity, plasticity, and rate-and-state
stay outside that viscosity; FEM_VES still applies Maxwell and the return map
on top.

A phase with live creep uses Picard iteration, because `η` depends on `εII`
and `T`. LinearViscous phases keep the current linear solve.

Creep plus Drucker–Prager, and creep plus rate-and-state, come after the
stand-alone creep path is proven.

## 2. Temperature

Solve the energy equation on Q1: implicit Euler advection-diffusion with
streamline SUPG, as in pTatin3D. Conductivity, heat capacity, and radioactive
heat come from GeoParams. After a committed Stokes step, temperature advances
with the new velocity.

The first energy solve stays serial Gridap. Shear heating comes later.

## 3. Density from temperature

`ρ(T, P)` follows the GeoParams density law, including `PT_Density`. The
Stokes body force then carries thermal buoyancy. Markers keep their projected
density; a thermal marker phase uses the majority-phase density at the local
temperature.

## 4. Softening

GeoParams already stores cohesion and friction softening. The return map
currently refuses those laws. Softening needs plastic strain on the quadrature
points, or on markers, and a yield stress that weakens with that strain.

## 5. Whole-mesh free surface

The current free surface is a 2D lid. pTatin3D moves the whole mesh with ALE
and remeshing. After the lid path is stable, the same ALE update can move
every surface node, then 3D.

## 6. Parallelism

pTatin3D gives each MPI rank a block of cells, unknowns, markers, and
rheology. FEM_VES currently copies the Gridap mesh on every rank. PETSc
already owns the distributed Stokes matrix.

The first slice loops owned cells for viscosity, stress, density, and marker
projection, then copies those arrays to every rank. Mesh, spaces, and the
temperature solve stay replicated.

A multi-node lithosphere run then needs:

1. a distributed mesh and FE space
2. marker migration across rank boundaries
3. a Stokes and energy solver that is not a direct factorisation of the
   whole velocity block

On one node, owned-cell rheology already removes the repeated serial work.

## What this slice implements

- Live GeoParams creep in `src/physics/creep.jl`
- Q1 temperature and `ρ(T)` in `src/physics/energy.jl`
- Owned-cell rheology, stress, and marker loops, with an MPI copy of those
  cell arrays
- Mantle-scale Stokes scaling: continuity rows and the pressure mass are
  multiplied by the largest viscosity, so the hydrostatic pressure is recovered
- Tests for creep viscosity, diffusion simple shear, a linear temperature
  profile, thermal density, and a high-viscosity hydrostatic column
- Example: `examples/thermal_convection.jl`

## Left for later

The remaining work stays in the same order: finish the rheology combinations,
then temperature physics, then softening and the free surface, then true
parallelism, then the lithosphere setups that need all of those pieces.

Defaults unless a later request changes them: keep LinearViscous, Maxwell,
plastic, and rate-and-state tests unchanged; keep quads and hexes; keep
hybrid coupling as the default until a new path has the same checks; keep
rate-and-state Eulerian and one state per cell; leave nested cuts through
the moving lid until asked.

---

### A. Finish the current rheology and temperature slice

These are gaps in the work already started. Close them before combining
creep with plasticity.

**A1. Stronger checks.** The linear temperature profile and “hot rock is
lighter” tests only check that a solve runs. Add:

- free-slip thermal buoyancy: cold centre sinks, hot sides rise
- dislocation-creep simple shear against `2 η(εII, T) ε`
- two-rank copies of those checks
- a short convection run that keeps the mid-depth temperature near the
  initial value

**A2. Local strain and pressure sampling.** Rheology loops still call
`collect(ε(uh)(problem.points))` and `collect(problem.ph(problem.points))`
on the full mesh of every rank. Sample only owned cells, then copy.

**A3. Marker thermal density and creep.** Marker density currently uses the
majority phase at `P = 0`. Mix density with the phase ratios at the local
`T` and `P`. Marker Maxwell creep already reads `T` from the temperature
field.

**A4. Energy assembly on owned cells.** `_thermal_fields` still walks every
cell on every rank. Fill `ρ`, `Cp`, `k`, and `H` on owned cells and copy.

**A5. TOML and driver.** `read_setup` has no temperature, creep, or
viscosity-cutoff keys. Add them so a thermal run is a setup file, not only
`examples/thermal_convection.jl`.

**A6. Temperature solve.** The energy operator is still a serial Gridap
factorisation on every rank. Keep that until the distributed-mesh step.
After A4, assembly of the thermal fields can already be owned-cell.

---

### B. Creep with Drucker–Prager

pTatin3D lithosphere models use a ductile creep viscosity and a brittle
stress limiter in the same phase. FEM_VES currently refuses that
combination.

**What to change**

1. Allow a composite that contains live creep and
   `DruckerPrager_regularised`.
2. On each Picard refresh: compute `η_creep(εII, T, P)`, form the Maxwell
   viscosity `η_ve(η_creep, G, dt)`, build the trial stress, then apply the
   current return map with that `η_ve`.
3. Store `η_q = α η_ve` and the history stress as the plastic path already
   does.
4. After commit, store the return-mapped stress. Plastic strain stays on
   markers when markers carry history.
5. Keep the viscosity cutoff on the creep viscosity before the return map.

**Checks**

- A hot, weak creep phase under extension yields and a cold, strong phase
  does not, at the same strain rate.
- Simple shear below yield recovers the creep stress `2 η ε`.
- Existing Drucker–Prager tests with `LinearViscous` stay unchanged.

**Out of this step:** softening, rate-and-state, Newton derivatives of
`η(εII)`.

---

### C. Creep with rate-and-state

Herrendörfer and the shear-band setups use a linear dashpot in series with
rate-and-state. A lithosphere fault also needs temperature-dependent creep
in the host rock.

**What to change**

1. Allow live creep on non-fault phases, and keep one rate-and-state state
   per cell on the fault.
2. Host cells use `refresh_creep!`. Fault cells keep
   `rate_state_creep_viscosity` with frozen `Ω` during the Stokes solve.
3. After commit, advance `Ω` as now.
4. Keep markers off the rate-and-state path.

**Checks**

- Host simple shear matches live creep.
- A locked fault still carries the elastic stress.
- The current Herrendörfer tests stay unchanged.

Combining rate-and-state and Drucker–Prager on one phase stays forbidden.

---

### D. Shear heating and a fuller energy equation

The energy equation currently has advection, conduction, and radioactive
heat. pTatin3D lithosphere runs also heat the rock by dissipation.

**What to change**

1. Add `H_s = τ : ε` at quadrature points, using the stored stress and the
   current strain rate.
2. Optionally add adiabatic heating `α T (u · ∇P)` later; start with shear
   heating only.
3. Put `H_s` into the SUPG source, the same way radioactive heat is already
   added.
4. Keep Dirichlet temperature on the tagged boundary.

**Checks**

- Simple shear with insulated sides raises the mean temperature by
  `∫ 2 η ε^2 dt / (ρ Cp)`.
- A zero-velocity conduction test stays unchanged.
- Convection with shear heating stays stable on the current 16×16 example.

---

### E. Softening

`PhaseProperties` already refuses cohesion and friction softening. Localised
shear zones in pTatin3D need that weakening.

**What to change**

1. Store accumulated plastic strain `εpl` at Gauss points, or read it from
   markers when marker history is on.
2. After each committed plastic step, `εpl += λ dt`.
3. Evaluate GeoParams softening: `C(εpl)` and `ϕ(εpl)`, then rebuild the
   yield stress in `drucker_prager_return`.
4. Advect `εpl` with the Eulerian remap after ALE, or leave it on markers.

**Checks**

- A shear band with linear cohesion softening localises more than the
  current constant-`C` band.
- `εpl` stays zero while the stress is below yield.
- Existing constant-`C` plastic tests stay unchanged.

Do this after B, because softening needs the plastic return map on the
creep viscosity.

---

### F. Whole-mesh free surface, then 3D

The current free surface is the top of a `surface_layers` lid. The body
below the lid stays put. pTatin3D moves the whole mesh.

**F1. Finish the 2D lid path that is already open**

- 3D ALE lid motion. `prism_surface_layers` exists; `move_ale!` is still 2D.
- Nested cuts through the moving lid, if that coupling is requested.
- Keep the accepted `fem_freeslip*` and `jr_nested_*` results untouched.

**F2. Whole-mesh ALE**

1. Move every free-surface node with the fluid velocity.
2. Keep side walls vertical and the bottom fixed, or prescribe a bottom
   velocity.
3. Smooth interior nodes, for example Winslow or a Laplace solve on the
   displacement.
4. Remap Eulerian stress, plastic strain, and temperature onto the new
   mesh. Markers already carry history when they are on.
5. Rebuild spaces, quadrature coordinates, and the temperature space, as
   the lid path already does.

**F3. Remeshing.** When a cell becomes too thin, rebuild a conforming
quad mesh and remap. Keep quads. Do not switch to triangles.

**Checks**

- A sinking inclusion under a whole-mesh free surface develops topography
  of the expected sign.
- Volume stays conserved to the Stokes tolerance.
- The current lid tests stay unchanged until the whole-mesh path is the
  default.

---

### G. Parallelism after owned-cell loops

Owned-cell rheology is in place. Every rank still holds the full Gridap
mesh, the full marker set, and a serial temperature factorisation. PETSc
already owns the distributed Stokes matrix. Direct Cholesky or MUMPS of
the velocity block is acceptable on one node and becomes the limit in 3D.

**G1. Finish replicated-mesh parallelism**

- Owned-cell sampling of strain and pressure (A2).
- Owned-cell thermal fields (A4).
- Marker advection and history update on markers that sit in owned cells.
- Marker projection: each rank projects its markers, then MPI sums the
  nodal accumulators.
- ALE node motion can stay serial until the mesh is distributed.
- VTK stays on the root rank until the mesh is distributed.

This is enough for one node with several MPI ranks.

**G2. Distributed mesh and spaces**

1. Partition cells across ranks, with one layer of ghost cells.
2. Build Gridap spaces on that partition, or an equivalent distributed
   mesh. Velocity, pressure, and temperature unknowns live on the owning
   rank.
3. Stop the `sync_owned_cells!` Allgather of full quadrature arrays.
4. Assembly already visits owned cells; keep that.

**G3. Marker migration**

1. Each rank owns the markers in its cells.
2. After advection, send markers that crossed a partition face to the
   neighbour.
3. Projection and phase ratios use local markers plus ghosts.

**G4. Scalable solvers**

1. Replace the direct velocity factorisation with a Krylov method and a
   block preconditioner that can run on many ranks.
2. Keep the viscosity-weighted pressure mass in the Schur block.
3. Solve temperature with PETSc on the same partition, with SUPG as now.
4. Matrix-free geometric multigrid, as in pTatin3D, is the later 3D
   target. A first scalable step can be GAMG or a fieldsplit with
   approximate blocks.

**Checks**

- Two-rank and four-rank Maxwell, creep, hydrostatic, and thermal buoyancy
  match the serial result.
- Marker count is conserved after a translation that crosses a rank
  boundary.
- Weak scaling of assembly plus solve on one node.

---

### H. Lithosphere setups that use the new physics

Do these after B, D, and at least F1.

**H1. Subduction.** The setup already stores dislocation-creep parameters,
friction, density, and an initial temperature. `subduction_problem` still
freezes one linear viscosity per phase and a constant density.

1. Build GeoParams materials with dislocation creep, elasticity, and
   regularised Drucker–Prager from `subduction_rheology`.
2. Initialise Q1 temperature from `subduction_temperature`.
3. Turn on live creep, plasticity, `ρ(T)`, and the energy equation.
4. Keep the current plate velocity, free-slip walls, free-surface lid, and
   viscosity cutoff `1e18`–`1e26`.
5. Compare the first Stokes step with the frozen-viscosity run, then run a
   short thermo-mechanical sequence.

**H2. Thermal convection.** Keep `examples/thermal_convection.jl`. Add a
longer run that develops a steady Nusselt number, once shear heating and
the stronger tests exist.

**H3. Input.** After A5, a lithosphere run should be a TOML setup:
materials, temperature boundary values, creep cutoff, markers, and ALE.

---

### I. Older coupling work, separate from the pTatin order

These stay in `docs/unfinished.md`. They are not on the pTatin3D physics
path:

- inclined plastic coupling after yield on the fine mesh
- JustRelax-only surface cut force
- MPI for viscous JustRelax modes

---

## Suggested implementation order

1. A1–A5, close the current slice
2. B, creep with Drucker–Prager
3. C, creep with rate-and-state
4. D, shear heating
5. E, softening
6. F1, 3D lid; F2–F3, whole-mesh free surface
7. G1, finish replicated-mesh parallelism
8. H1, live subduction
9. G2–G4, distributed mesh, markers, scalable solvers

One node with owned-cell rheology is enough through H1. Distributed mesh
and multigrid are what make a large 3D lithosphere run practical.

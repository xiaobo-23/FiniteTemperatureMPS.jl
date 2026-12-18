# FiniteTemperatureMPS — design and conventions

Finite-temperature properties of quantum lattice models on **1D chains and quasi-1D cylinders**
with matrix product states (ITensors / ITensorMPS), validated against exact diagonalization.
Everything is organized around small interfaces, so lattices, models, ensembles, time-step
algorithms and methods combine freely:

```
 lattice (AbstractLattice) ──> model (AbstractModel)        ensemble (AbstractEnsemble)
   Chain, Cylinder, …            Heisenberg, Hubbard, …       GrandCanonical, Canonical
                                          \                   /
                     simulate(method, model, betas; ensemble, observables) -> ThermalData
                                          /
 method (ThermalMethod): ExactDiag, FTLM, Purification, METTS, XTRG, …
   └─ MPS methods take an evolver (AbstractEvolver) for e^{-τH}: TEBD(), TDVP(), …
```

```julia
model = Heisenberg(Cylinder(4, 3); J = 1.0, J2 = 0.5)       # J1-J2 model, 12 sites, periodic in y
betas = [0.5, 1.0, 2.0, 4.0]
ens   = Canonical(Sz = 0)                                   # or GrandCanonical()
ed    = simulate(ExactDiag(), model, betas; ensemble = ens)
pur   = simulate(Purification(dbeta = 0.05, cutoff = 1e-10, maxdim = 400, evolver = TDVP()),
                 model, betas; ensemble = ens)
met   = simulate(METTS(nsamples = 400, dbeta = 0.05, evolver = TDVP(), seed = 1),
                 model, betas; ensemble = ens)
compare(pur, ed)                                            # ["energy" => 3e-6, …]
write_dat("j1j2_4x3_purif.dat", pur; reference = ed)
```

## 1. Layout

| path | content |
|:-----|:--------|
| `src/FiniteTemperatureMPS.jl` | module, exports of `src/core/`, includes |
| `src/core/terms.jl` | `Term`, `to_opsum`, `to_mpo` |
| `src/core/observables.jl` | `Observable`, helpers, measuring on MPS, `expectation_squared` |
| `src/core/lattices.jl` | `AbstractLattice`, `Chain`, `Cylinder` |
| `src/core/models.jl` | `AbstractModel` interface, `GenericModel` |
| `src/core/ensembles.jl` | `GrandCanonical`, `Canonical` |
| `src/core/hilbert.jl` | local operators, charges, sectors, QN rules, site layouts |
| `src/core/evolution.jl` | Trotter gates, evolvers `TEBD`/`TDVP` (`propagator`, `evolve_step`) |
| `src/core/swaptebd.jl` | evolver `SwapTEBD`: two-site gates and fermionic swaps |
| `src/core/thermal_data.jl` | `ThermalData`, `compare`, `richardson`, `consistency_check`, `write_dat` |
| `src/core/statistics.jl` | `markov_estimate`: Markov-chain error bars, `τ_int`, `R̂` |
| `src/core/methods.jl` | `ThermalMethod` interface |
| `src/core/ed.jl` | `ExactDiag` (the reference ED) |
| `src/models/spin.jl` | `Heisenberg`, `TransverseFieldIsing` on any lattice |
| `src/models/fermion.jl` | `Hubbard`, `SpinlessFermions` on any lattice, free-fermion exact results |
| `src/ed/` (entry `src/ed/ed.jl`) | independent bit-string ED (`BitED`, `BondModel`), Lanczos, `FTLM`, free-fermion references |
| `src/twod/` (entry `src/twod/twod.jl`) | more 2D lattices (triangular, honeycomb, generic), MPS-ordering tools |
| `src/methods/purification.jl` (+ `src/methods/purification/`) | `Purification`, initial MPS, cooling, measurements and convergence |
| `src/methods/metts.jl` (+ `src/methods/metts/`) | `METTS` |
| `src/methods/xtrg.jl`, `src/methods/typicality.jl` | `XTRG` and `Typicality`; shared charge and operator utilities in `mpo_helpers.jl` |
| `test/common.jl`, `test/runtests.jl` | loader and reference models, test runner |
| `test/test_<name>.jl` | tests of one part: `core`, `spin`, `fermion`, `ed`, `twod`, `purification`, `metts`, `other` |
| `examples/*.jl`, `examples/output/` | runnable examples and their local output |
| `data/reference/` | exact reference data of the benchmark cases (§4), from `examples/ed_reference_data.jl` |
| `benchmarks/` | benchmark cases and harness (`cases.jl`, `run.jl`, `collect.jl`, `configs/`) |
| `scripts/` | `load.jl` (active Julia project), TOML runner `run_thermal.jl` (with `build_objects.jl`, `datfiles.jl`; inputs in `scripts/examples/`) |
| `tutorial/` | [Annotated Julia walkthroughs](tutorial/hands_on/README.md), Beamer tutorials and the scripts behind their numbers |
| `docs/2D_ROADMAP.md`, `experiments/2d/` | path from cylinders to 2D |
| `experiments/metts/` | METTS studies (warm-up, low-T tails, coverage) cited in `src/methods/metts.jl` |
| `docs/other_methods.md` | survey of finite-T tensor-network methods; XTRG and Typicality in detail |

`src/FiniteTemperatureMPS.jl` includes `src/core/` first, then the models (spin, fermion),
`src/ed/`, `src/twod/` and the four thermal methods. These files extend the same interfaces
and declare their own exports. The thermal methods depend on the model and lattice interfaces,
not on particular models or on one another. `mpo_helpers.jl` is included before its consumers,
XTRG and typicality.

## 2. Core concepts

### Terms (`src/core/terms.jl`)
`Term(coef, "Op1" => j1, "Op2" => j2, …)` is one product of ITensors local operators on
**physical** sites `1:L`; the rightmost factor acts first (OpSum convention). A Hamiltonian, an
observable, a Trotter window: all are `Vector{Term}`. Fermionic operators (`"C"`, `"Cdag"`,
`"Cup"`, `"Cdagdn"`, …) are written **without** Jordan–Wigner strings: `OpSum` adds them on every
MPS site in between (ancillas included), and ED adds them in `operator_matrix`.

### Lattices (`src/core/lattices.jl`)
A lattice numbers its sites `1:nsites(lat)` **in MPS order** and lists its bonds.

| function | returns |
|:---------|:--------|
| `nsites(lat)` | number of sites |
| `lattice_bonds(lat, kind = :nn)` | `Vector{LatticeBond}` (ITensorMPS type): `s1 < s2`, coordinates `(x1,y1)`, `(x2,y2)`, kind in `type`; sorted, each pair once |
| `bond_kinds(lat)` | accepted kinds, e.g. `(:nn, :nnn)` |
| `site_coordinates(lat)` | real-space `(x, y)` of each site |
| `bond_range(lat, kind)` | largest MPS distance `s2 - s1` of a bond (sets the TEBD gate size) |
| `coordination(lat, kind)` | bonds per site |

- `Chain(L; periodic = false)`: `:nn`, `:nnn`; periodic wrap bonds have range `L-1` (`L-2`).
- `Cylinder(Lx, Ly; periodic_y = true)`: square lattice, open along `x`, periodic around `y`;
  site `(x, y)` is MPS site `j = (x-1)Ly + y` (`site_index`, `site_xy`). Kinds `:nn_x`
  (range `Ly`), `:nn_y` (range 1, wrap `Ly-1`), `:nn = :nn_x ∪ :nn_y`, `:nnn` (diagonals).
  `Ly = 2` is the two-leg ladder (no doubled wrap bond); `periodic_y = false` an open strip.

### Models (`src/core/models.jl`, `src/models/`)
Required: `nsites(m)`, `sitetype(m)` (`"S=1/2"`, `"S=1"`, `"Electron"`, `"Fermion"`, …),
`hamiltonian_terms(m)`. Optional: `lattice(m)` (default `Chain(nsites(m))`),
`conserved_quantities(m)` (independent set of ITensors diagonal operator names whose sums commute
with `H`: `["Sz"]`, `["Nup","Ndn"]`, `["N"]`), `default_observables(m)`, `model_params(m)`
(NamedTuple), `model_name(m)`. `GenericModel(sitetype, L, terms; conserved, observables, name,
params, lattice)` wraps any term list.

Built-in lattice models (parametric in the lattice; `XChain(; L, periodic, …)` is
`X(Chain(L; periodic); …)` and the type alias `X{Chain}`):

| model | site type | Hamiltonian (`⟨ij⟩ = :nn` bonds, `⟨⟨ij⟩⟩ = :nnn` bonds) | conserves |
|:------|:----------|:------------------------------------------------------|:----------|
| `Heisenberg(lat; J=1, Delta=1, h=0, J2=0, S=1//2)` | `S=1/2`, `S=1` | `J Σ_⟨ij⟩ (SˣSˣ + SʸSʸ + Δ SᶻSᶻ) + J2 Σ_⟨⟨ij⟩⟩ (same) - h Σ Sᶻ` | `Sz` |
| `TransverseFieldIsing(lat; J=1, hx=1, hz=0)` | `S=1/2` | `-J Σ_⟨ij⟩ SᶻSᶻ - hx Σ Sˣ - hz Σ Sᶻ` (spin operators, not Pauli) | — |
| `Hubbard(lat; t=1, U=4, mu=0, V=0, t2=0)` | `Electron` | `-t Σ_⟨ij⟩σ (c†c + h.c.) - t2 Σ_⟨⟨ij⟩⟩σ (…) + U Σ (n↑-½)(n↓-½) - μ Σ (n-1) + V Σ_⟨ij⟩ (nᵢ-1)(nⱼ-1)` | `Nup`, `Ndn` |
| `SpinlessFermions(lat; t=1, V=0, mu=0, t2=0)` | `Fermion` | `-t Σ_⟨ij⟩ (c†c + h.c.) - t2 Σ_⟨⟨ij⟩⟩ (…) + V Σ_⟨ij⟩ nᵢnⱼ - μ Σ n` | `N` |

`free_fermion_thermodynamics` gives exact results (both ensembles) for any one-body model, e.g.
`Hubbard(lat; U = 0)` on large cylinders.

### Ensembles (`src/core/ensembles.jl`)
`GrandCanonical()` traces over the full Hilbert space; chemical potentials and fields belong
to the Hamiltonian. `Canonical(Nup = 4, Ndn = 4)` / `Canonical(Sz = 0)` / `Canonical(N = 3)`
traces over a sector; values are **totals**, `Sz` in units of ħ (half-integers allowed).
Internally charges are integers `2 × value`. `check_ensemble` requires the sector keys to be
among the model's `conserved_quantities` and the sector to be non-empty. A sector may fix a
subset of them (e.g. only `Nup`).

### Hilbert-space utilities (`src/core/hilbert.jl`)
- `local_matrix(st, op)`, `local_diagonal`, `local_dim`, `is_fermionic`.
- `local_charges(st, names)`, `configuration_charges(st, names, x)`; a configuration `x` is a
  `Vector{Int}` of local state indices `1:d` (ITensors state order, e.g. Electron: Emp, Up, Dn,
  UpDn).
- `SectorCounter`, `sector_dimension`, `random_sector_state([rng], st, L, sector|ensemble)`
  (uniform in the sector), `sector_states`, `sector_prefix_charges(counter)`.
- `qn_conserve_kwargs(st, names)`: `siteinds` keywords conserving `names` (warns once and returns
  no QNs if the site type cannot conserve that combination).
- Layouts: `PhysicalLayout()` (MPS site `j` = physical site `j`) and `AncillaLayout()`
  (physical `j` at MPS site `2j-1`, its ancilla at `2j`). `make_sites(st, L, layout; conserve)`,
  `nmpssites`, `physical_site`, `ancilla_site`, `sitemap(layout)` (physical → MPS site function).

### Observables (`src/core/observables.jl`)
`Observable(name, terms)`; helpers `site_average`, `bond_average(name, pairs, bonds)` (any bond
list, e.g. `lattice_bonds(lat, :nn)`), `correlator`, `energy_observable` (H/L).
`measurement_list(model, observables)` puts `"energy"` first. On MPS: `ObservableMPOs(observables,
sites; sitemap)` once, then `measure(cache, psi)`; `expectation_squared(psi, H)` = ⟨H²⟩ exactly.
With QN sites every observable term must conserve the QNs.

### Evolution and evolvers (`src/core/evolution.jl`, `src/core/swaptebd.jl`)
An MPS method applies `e^{-τH}` through an **evolver** (keyword `evolver` of every MPS method):

```julia
prop = propagator(evolver, terms, sites; tau = dβ / 2, sitemap)   # once per step size
psi, lognorm, info = evolve_step(prop, psi; cutoff, maxdim)       # one step; info.truncerr
```

| evolver | how | use for |
|:--------|:----|:--------|
| `TEBD()` | 2nd-order Trotter gates on windows of terms (`trotter_gates`) | chains, ladders: gates span `bond_range + 1` MPS sites (`2·range + 1` with ancillas) |
| `SwapTEBD(; carry = true)` | 2nd-order Trotter with two-site gates only; distant sites are brought together by fermionic swap gates (`src/core/swaptebd.jl`) | wide cylinders, `nnn` terms, periodic chains: per step 7–18× cheaper than `TDVP` (ancilla layout, `Ly` = 2–6) and 65–140× cheaper than `TEBD` at `Ly = 4`; also truncates at every swap (3–5× less accurate than `TEBD`/`TDVP` at equal χ) |
| `TDVP(; krylovdim = 2, …)` | 2-site TDVP with the MPO of `H` after a global Krylov basis expansion | long-range terms, highest accuracy per step (`1-F ~ 1e-12`) |

- All three have a second-order step error (`∝ dβ²`); the TDVP projection error is removed by
  the expansion (Krylov vectors compressed to the step's `maxdim`, not ITensorMPS's default
  `χ + 1`, which fails for product states).
- `lognorm = log‖e^{-τH}ψ‖` (natural log) for normalized `ψ`; `ln(Z/D) = 2 Σ_steps lognorm` for
  `|ψ(β)⟩ = e^{-βH/2}|ψ₀⟩`.
- `info.truncerr` = discarded weight of the step (sum over its SVDs). Errors add in amplitude:
  `1 - F ≲ ½(Σ_steps √truncerr)²`.
- Validated against exact evolution (3×3 spin and spinless-fermion cylinders with `t2`/`J2`,
  Hubbard ring and ladder; random and product initial states): `TEBD` `1-F ~ 1e-8`, `ln Z`
  error ratio 4.0 on halving τ; `TDVP` `1-F ~ 1e-12`.
- `trotter_gates`, `trotter_step`, `beta_schedule(betas, dbeta)` (lands exactly on each β) are
  the lower-level tools.
- New evolvers (W^II, higher order): subtype `AbstractEvolver`, define a
  propagator type `<: AbstractPropagator`, implement `propagator` and `evolve_step`.

### Results (`src/core/thermal_data.jl`)
`ThermalData(label, betas; meta)`, `setcolumn!(td, name, values; errors)`, `td[name]`,
`errorbars(td, name)`, `temperatures(td)`, `compare(td, ref)`,
`richardson(coarse, fine; ratio = 2, order = 2)`, `consistency_check(td; points = 7)`,
`write_dat(file, td; reference)`.

**Standard columns, all per site** (`L = nsites(model)`):

| column | definition |
|:-------|:-----------|
| `energy` | ⟨H⟩/L (always present, first) |
| one per observable | ⟨O⟩ (normalization is in the observable) |
| `specific_heat` | β²(⟨H²⟩ − ⟨H⟩²)/L |
| `entropy` | S/L, S = ln Z + β⟨H⟩ |
| `lnZ` | ln Z / L, Z = Tr_ensemble e^{-βH}; at β = 0, ln(D)/L with D = sector dimension |

A method that cannot compute a column omits it (e.g. METTS has no `lnZ`). Stochastic methods
give standard errors via `setcolumn!(…; errors)`.

**Standard `meta` keys**: `standard_meta(…)` (`"model"`, `"ensemble"`, `"method"`, `"L"`,
`"sitetype"`) and `"time_s"`; MPS methods add `"evolver"` (string), `"dbeta"`, `"cutoff"`,
`"maxdim"`, `"maxlinkdim"` (Vector, one per β), `"truncerr"` (Vector, one per β: discarded weight
accumulated up to that β; METTS: mean over samples) and `"nsteps"` (Vector, one per β: evolution
steps from β = 0, used by `richardson` to check the step grid); stochastic methods add `"nsamples"`,
`"nchains"`, `"tau_int"` (Vector per β: the largest over the columns), `"tau_int_columns"` and
`"Rhat"` (`Dict` column → Vector per β, from `markov_estimate`), `"Rhat_max"` (Vector per β: the
largest over the columns) and `"ess"` (Vector per β: METTS `C n/(2τ_int)`, the smallest over the
columns; typicality the weight ESS `(Σw)²/Σw²`). METTS also stores `"converged"` and `"skewness"`
(Vectors per β), `"nwarmup"`, `"seed"`, `"collapse"` and `"evolver_rule"`.

### Methods (`src/core/methods.jl`)
A method is a struct `<: ThermalMethod` of numerical parameters with keyword constructor and
`simulate(method, model, betas; ensemble = GrandCanonical(), observables = default_observables(model))`.
It calls `check_ensemble`, `check_betas`, measures `measurement_list(model, observables)`, and
returns `ThermalData` with label `method_label(method)` (`"ED"`, `"FTLM"`, `"purif"`, `"metts"`, …).

## 3. Rigor requirements

Every method states which errors it has, controls each of them, and demonstrates it in tests.

1. **Validation hierarchy.** Validate every claim at the lowest level that can check it:
   - *exact limits*: β = 0 (`lnZ = ln D / L`, `E = Tr H / D`), atomic and free limits
     (`free_fermion_thermodynamics` at `U = 0`, any size), symmetries (particle–hole: `⟨n⟩ = 1`);
   - *ED*: chains, ladders and cylinders, spin and fermion models, both ensembles, every standard
     column;
   - *cross-method*: beyond ED (benchmarks B8, B9) purification, METTS and the other methods agree
     within their combined error estimates; FTLM covers intermediate sizes;
   - *internal consistency*: `d(lnZ)/dβ = −E`, `C = −β² dE/dβ` (per site), `S ≥ 0`, `E` decreasing
     in β; `consistency_check(td)` evaluates them for any method's output on a fine β grid.
2. **Controlled approximations**, each with a convergence check:
   - *step error* (`∝ dβ²` for second-order steps): halve `dβ`, the change must drop by ≈ 4;
     `richardson(run_dβ, run_dβ/2)` extrapolates and its correction estimates the remaining error.
     Every β must be a multiple of the coarse `dβ` (otherwise `beta_schedule` shortens steps, the
     ratio is not 4 and `richardson` warns), or the fine run uses `beta_schedule(…; substeps = 2)`,
     which halves every step exactly on any grid;
   - *truncation* (`cutoff`, `maxdim`): report `meta["truncerr"]` and `meta["maxlinkdim"]`;
     tighten `cutoff` by 100× or double `maxdim`, the change must be below the quoted error.
     `truncerr` (discarded weight) is a diagnostic, not an error estimate: thermal averages are
     first order in the discarded amplitude, so their error floors at ≈ 1–20 √cutoff (purification:
     use `cutoff ≲ target²`), and TDVP's `truncerr` misses its projection error once χ = `maxdim`;
   - *statistics* (METTS, FTLM, typicality): standard errors with autocorrelation
     (`τ_int = ½ + Σ_{t≥1} ρ(t)` in samples, `≥ ½`, exactly ½ for independent samples, so the error
     of the mean is `σ √(2τ_int/N)`; Markov chains: `markov_estimate` in `src/core/statistics.jl`;
     independent samples: jackknife), several independent chains with Gelman–Rubin `R̂ < 1.05`,
     and an **error-bar coverage** test against ED: about 95% of `|x − x_ED| < 2σ` over ≥ 20
     (β, column) points (fixed seeds; assert ≥ 80%).
   Tolerances in tests follow from these estimates, not from trial and error.
3. **Reporting.** Results carry the standard `meta` keys (§2), and examples write `.dat` files with
   `write_dat` (parameters in the header, reference columns where available).
4. **Reproducibility.** Methods with randomness take a `seed` and use their own RNGs, never the
   global one, with streams keyed by `(seed, β index, chain)` (e.g. `MersenneTwister(UInt32[seed,
   k, chain])`), so that runs with different seeds share no chain.

## 4. Benchmark cases

`β ∈ {0.25, 0.5, 1, 2, 4, 8}` unless stated. Reference data: `data/reference/B<k>.dat`,
`W<k>.dat`; cases and harness: `benchmarks/`.

| id | model | lattice | ensemble | reference |
|:---|:------|:--------|:---------|:----------|
| B1 | `Heisenberg()` | `Chain(12)` | `Sz = 0` | ED |
| B2 | `Heisenberg()` | `Cylinder(4, 3)` | `Sz = 0` | ED |
| B3 | `Heisenberg(J2 = 0.5)` | `Cylinder(4, 4)` | `Sz = 0` | full ED (dim 12870; 8 min, 3.9 GB, `maxblock = 13_000`) / FTLM |
| B4 | `TransverseFieldIsing(hx = 0.5)` | `Chain(12)` | grand canonical | ED + free fermions (Jordan–Wigner) |
| B5 | `Hubbard(U = 4)` | `Chain(8)` | `Nup = Ndn = 4` | ED; E/L = −0.87527533, −1.23757272, −1.43022902, −1.50715391, −1.52606740 at β = 0.5, 1, 2, 4, 8 |
| B6 | `Hubbard(U = 4)` | `Cylinder(4, 2)` | `Nup = Ndn = 4` | ED |
| B7 | `SpinlessFermions(V = 2)` | `Cylinder(4, 3)` | `N = 6` | ED |
| B8 | `Hubbard(U = 0)` | `Cylinder(8, 4)` | grand canonical, `Nup = Ndn = 16` | free fermions |
| B9 | `Heisenberg()` | `Chain(32)` | `Sz = 0` | cross-method |
| W1–W4 | `Heisenberg()` | `Chain(6)`, `Cylinder(6, Ly)`, `Ly` = 2, 3, 4 | `Sz = 0`, β ∈ {0.5, 1, 2, 4} | full ED (W1, W2); FTLM with 1σ errors (W3: 48 620 states, W4: 2 704 156), E/L σ ≤ 2.4e-4 |

The harness splits B8 into B8 (grand canonical) and B8c (`Nup = Ndn = 16`). The width family
W1–W4 measures cost and accuracy against the cylinder width at fixed length.

## 5. Conventions
- Open boundary conditions along the MPS by default; `Chain(L; periodic = true)` and the
  circumference of a `Cylinder` are periodic.
- Spin operators are `S` (not Pauli): `"Sz"`, `"S+"`, `"S-"`, `"Sx"`.
- Hubbard is particle–hole symmetric at `μ = 0`, `t2 = 0` on bipartite lattices (half filling).
- β values are increasing and ≥ 0; output columns are per site; energies in units of the
  model's couplings (`t = 1` or `J = 1`).
- Grand-canonical purification pairs each physical state `s` with ancilla state `s̄ = d + 1 − s`
  (particle–hole / spin-flip partner), so physical + ancilla charges are conserved.
- Canonical purification copies the physical state onto the ancilla and gives the copied charges
  a separate QN name (`"N_A"`, or one packed name such as `"NupNdn_A"`), so the physical sector is
  conserved on its own. ITensors QNs have 4 slots, but comparisons fail when all 4 are filled, so
  at most 3 names per index are used.
- Products of density-matrix-like MPOs: ITensorMPS `apply(A, B; alg = "zipup")` alone is not
  controlled (on a 3 × 3 cylinder at the exact rank, E is off by 1.3e-5). Use it only as the
  initial guess of a two-site variational fit (`_xtrg_fit` in `src/methods/xtrg.jl`, error
  2.6e-12 there); see `docs/other_methods.md` §5.3.

## 6. Extending
- **New lattice**: subtype `AbstractLattice`, implement `nsites`, `lattice_bonds`, `bond_kinds`,
  `site_coordinates`; every lattice model and method works on it. Examples beyond `Chain` and
  `Cylinder`: `TriangularCylinder`, `HoneycombCylinder`, and `GenericLattice(coords; nn = pairs)`
  for any cluster (`src/twod/lattices2d.jl`); `reorder(lat, perm)` changes the MPS order.
- **New model**: subtype `AbstractModel`, implement the three required functions (plus
  `lattice`, `conserved_quantities`), write tests against `ExactDiag`.
- **New evolver**: see §2 Evolution.
- **New method**: subtype `ThermalMethod`, implement `simulate`, return `ThermalData` with the
  standard columns and meta keys, validate per §3.
- **New site type**: works if ITensors defines its operators; add a `qn_conserve_kwargs` method.

## 7. Development and testing rules
- **Dependencies.** Keep `src/core/` free of model- and method-specific code, and the parts
  outside it independent of each other (§1). A change to a core interface must keep every model,
  method, example and test working: run the full test suite (`julia --project=. test/runtests.jl`,
  about 12 min).
- **Loading.** Run `julia --project=.` at the package root. Tests, examples and benchmark
  drivers use `using FiniteTemperatureMPS`, so they exercise the same module as users. Restart
  Julia after editing the package. Declare direct package dependencies in `Project.toml`;
  the optional HDF5 exporter has its own project in `scripts/hdf5/`.
- **Files.** Keep generated output, Julia manifests, local analyses and scratch files out of
  commits. Paths in the results and slide sources describe outputs of the corresponding
  scripts, not prerequisites for running the package or tests.
- **Tests.** `test/test_<name>.jl` starts with `include(joinpath(@__DIR__, "common.jl"))`, wraps
  everything in `@testset "<name>"`, compares against ED or exact formulas, uses fixed seeds, and
  runs in ≤ 5 min (heavier checks go to examples). Run one file with
  `julia --project=. test/test_<name>.jl`, several with
  `julia --project=. test/runtests.jl core <name>`.
  `test/common.jl` provides `ref_xxz`, `ref_tfim`, `ref_hubbard`, `ref_spinless`,
  `free_fermion_G`, `dense_vector(psi)`, `dense_matrix(W)` (ED order, site 1 slowest).
- **Examples and scripts** start with a header comment: what they compute, how to run them
  (`julia --project=. examples/<file>.jl`), the run time, and what they write. They load the
  package with `include(joinpath(@__DIR__, "..", "scripts", "load.jl"))` and write to
  `examples/output/` (examples), `benchmarks/results/` (benchmarks) or a path given on the
  command line (scripts), with `write_dat` / `write_record`.
- **Documentation.** Every exported name has a docstring (signature, meaning, units /
  normalization, example). Each source file starts with a comment explaining what it implements
  and why (equations, conventions, references), written to be read by a newcomer. The docs and
  tutorials cite numbered sections of some of these headers (e.g. `metts.jl` §4, the error-control
  list of `purification.jl`): keep their numbering when editing them.

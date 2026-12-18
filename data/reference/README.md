# Reference data for the benchmarks

Finite-temperature reference data for the benchmark cases B1–B8 of `DESIGN.md` §4 and for the
width family W1–W4 of `benchmarks/cases.jl`. They are exact (exact diagonalization, ED, or free
fermions for the non-interacting case), except for the two cylinders too large for full ED, W3
and W4. Those two come from the finite-temperature Lanczos method (FTLM) and carry statistical
error bars (see *FTLM references* below). `benchmarks/run.jl` reads `data/reference/<id>.dat`
when it covers the requested β values and compares every method against it. Tests and
tutorials can use the files too.

The `.dat` files are generated locally and not committed. `examples/ed_reference_data.jl`
produces them (see *Regenerating* below). Each is
cross-checked there by an independent second calculation, and the result of each check is
stored in the file (`check_*` metadata).

## Files

| file | case | model | lattice (L) | ensemble | states | reference | E₀ |
|:-----|:-----|:------|:------------|:---------|-------:|:----------|---:|
| `B1.dat`  | B1  | Heisenberg, J = 1 | `Chain(12)` open (12) | Sz = 0 | 924 | full ED | −5.142090632841 |
| `B2.dat`  | B2  | Heisenberg, J = 1 | `Cylinder(4, 3)` (12) | Sz = 0 | 924 | full ED | −6.442714877591 |
| `B3.dat`  | B3  | J1–J2 Heisenberg, J2 = 0.5 | `Cylinder(4, 4)` (16) | Sz = 0 | 12 870 | full ED (one dense block) | −8.261232563030 |
| `B4.dat`  | B4  | transverse-field Ising, J = 1, hx = 0.5 | `Chain(12)` open (12) | grand canonical | 4 096 | full ED | −3.731492777477 |
| `B5.dat`  | B5  | Hubbard, t = 1, U = 4 | `Chain(8)` open (8) | Nup = Ndn = 4 | 4 900 | full ED | −12.235806999130 |
| `B6.dat`  | B6  | Hubbard, t = 1, U = 4 | `Cylinder(4, 2)` = 4 × 2 ladder (8) | Nup = Ndn = 4 | 4 900 | full ED | −13.012503152657 |
| `B7.dat`  | B7  | spinless fermions, t = 1, V = 2 | `Cylinder(4, 3)` (12) | N = 6 | 924 | full ED | −1.424088922822 |
| `B8.dat`  | B8  | Hubbard, t = 1, U = 0 | `Cylinder(8, 4)` (32) | grand canonical (μ = 0) | 4³² | free fermions | −51.035081932575 |
| `B8c.dat` | B8c | Hubbard, t = 1, U = 0 | `Cylinder(8, 4)` (32) | Nup = Ndn = 16 | — | free fermions | −51.035081932575 |
| `W1.dat`  | W1  | Heisenberg, J = 1 | `Chain(6)` open (6) | Sz = 0 | 20 | full ED | −2.493577133888 |
| `W2.dat`  | W2  | Heisenberg, J = 1 | `Cylinder(6, 2)` = 6 × 2 ladder (12) | Sz = 0 | 924 | full ED | −6.603472475387 |
| `W3.dat`  | W3  | Heisenberg, J = 1 | `Cylinder(6, 3)` (18) | Sz = 0 | 48 620 | **FTLM**, error bars | −9.854343752942 |
| `W4.dat`  | W4  | Heisenberg, J = 1 | `Cylinder(6, 4)` (24) | Sz = 0 | 2 704 156 | **FTLM**, error bars | −15.728450971524 |

Conventions (`DESIGN.md` §2): spin operators `S = σ/2`; `Cylinder(Lx, Ly)` is open along x and
periodic around y for `Ly ≥ 3` (column-major site order, `j = (x - 1) Ly + y`); the Hubbard model
is `H = -t Σ (c†c + h.c.) + U Σ (n↑ - ½)(n↓ - ½) - μ Σ (n - 1)`, so half filling is at μ = 0;
spinless fermions `H = -t Σ (c†c + h.c.) + V Σ n_i n_j - μ Σ n_j`. E₀ is the lowest energy in the
ensemble (total, not per site). The exact model string is the first line of each file and the
`model` metadata entry.

B3: the Sz = 0 sector of the 16-site cylinder (12 870 states) is diagonalized completely as a
single dense block (no FTLM is needed): see the `wall_s` entry and the timing below.

W1–W4 (the width family of the width-scaling figure): the Heisenberg model (J = Δ = 1, h = 0)
on 6 × Ly lattices, Ly = 1 (`Chain(6)`), 2 (`Cylinder(6, 2)`, the ladder), 3 and 4. Ly = 3 and
4 are periodic around y, so the Ly = 3 cylinder is frustrated (triangles around the
circumference). The ensemble is Sz = 0. A dense ED of W3 would need 48 620² × 8 B = 19 GB, so
W3 and W4 come from FTLM. Their E₀ is nevertheless exact to roundoff: it is the Lanczos ground
state (residual ‖Hψ − E₀ψ‖ ≤ 1e-10 |E₀|) that FTLM computes as its lowest exact state
(`E_exact` metadata).

## β grid and columns

- β = 0.05, 0.10, …, 16.0 (320 values, `betas_grid` metadata; T = 1/β, k_B = 1). It contains
  the benchmark grid 0.25, 0.5, 1, 2, 4, 8 and every β that is a multiple of 0.05.
- Extensive quantities are **per site** (L = number of sites), and bond correlations are
  **per bond**. The columns are thermal averages in the ensemble's sector
  (canonical: `Tr_sector e^{-βH} …`):

| column | meaning |
|:-------|:--------|
| `energy` | ⟨H⟩/L |
| `sz`, `sx` | (1/L) Σⱼ ⟨Sᶻⱼ⟩, (1/L) Σⱼ ⟨Sˣⱼ⟩ (spin models) |
| `ss_nn`, `szsz_nn` | ⟨Sᵢ·Sⱼ⟩, ⟨SᶻᵢSᶻⱼ⟩ averaged over nearest-neighbour bonds |
| `docc` | (1/L) Σⱼ ⟨n↑ⱼ n↓ⱼ⟩ (Hubbard) |
| `density` | (1/L) Σⱼ ⟨nⱼ⟩ |
| `nn_nn` | ⟨nᵢ nⱼ⟩ averaged over nearest-neighbour bonds |
| `kinetic` | ⟨H_hopping⟩/L |
| `specific_heat` | β² (⟨H²⟩ − ⟨H⟩²)/L |
| `entropy` | S/L with S = ln Z + β⟨H⟩ |
| `lnZ` | ln Z / L, Z = Tr_sector e^{−βH} (energies not shifted) |

The observables are the models' `default_observables` (in this order after `energy`):
Heisenberg `sz, ss_nn, szsz_nn`; transverse-field Ising `sx, szsz_nn, sz`; Hubbard
`docc, density, ss_nn, nn_nn, kinetic`; spinless fermions `density, nn_nn, kinetic`.

## Format and reading

Each file is a *record* (`scripts/datfiles.jl`):

1. the human-readable `write_dat` table (`#` title line with the model, ensemble and method;
   header line; one row per β; 8 decimals). In the FTLM records (label `FTLM`), every column
   `X_FTLM` is followed by its 1σ error bar `dX_FTLM`;
2. `# meta key = value` lines (TOML): `model`, `ensemble`, `method`, `L`, `sitetype`, `E0`,
   `nstates`, `nblocks`, `maxblockdim`, `time_s` (computation time), `case`, `case_title`,
   `reference_kind`, `accuracy`, `betas_grid`, `generated_by`, `generated_on`, `julia_version`,
   `wall_s` (time including the checks) and the `check_*` entries below. FTLM records also have
   `nvectors`, `krylovdim`, `nexact`, `seed`, `E_exact` (the exactly computed lowest energies),
   `maxrss_GB` and the relative errors `ftlm_relerr_<column>` at β = `ftlm_relerr_betas`;
3. `# data …` lines (TOML): all columns (and error bars) at full `Float64` precision.

```julia
include("scripts/load.jl")                        # the package, write_record and read_record
ref, _ = read_record("data/reference/B5.dat")    # ThermalData (label "ED", "exact" or "FTLM")
ref.betas, ref["energy"], ref["docc"], ref.meta["E0"]
w3, _ = read_record("data/reference/W3.dat")
w3["energy"], errorbars(w3, "energy")            # FTLM values and their 1σ error bars
```

## Accuracy and checks

B1–B8, W1 and W2 are exact up to floating-point roundoff (≲ 1e-13 per site). The stored checks
compare them with an independent second calculation over all columns and all 320 β values:

| file | check (metadata key) | max deviation |
|:-----|:---------------------|--------------:|
| B1, B2, B5, B6, B7 | `check_bitED_maxdev`: bit-representation ED (`BitED`, `src/ed/`) | 4e-16, 7e-16, 7e-15, 2e-14, 7e-16 |
| W1, W2 | `check_bitED_maxdev` | 8.3e-16, 1.7e-15 |
| B4 | `check_bitED_maxdev`, `check_tfim_free_fermions_maxdev` (Jordan–Wigner solution) | 3.5e-15, 2.9e-14 |
| B5 | `check_DESIGN_values_maxdev`: E/L at β = 0.5…8 quoted (8 decimals) in DESIGN.md | 3.6e-9 |
| B3 | `check_matrices_bitED_maxdev`: H and observables element-wise vs the bit ED; `check_FTLM`: FTLM (50 vectors) at β = 0.25…8 | 1.5e-16; FTLM: 34/36 points within 2σ, max 2.3σ |
| B8, B8c | `check_free_fermion_thermodynamics_maxdev`: energy, C, S, ln Z vs `free_fermion_thermodynamics` (the observables come from Wick's theorem, `free_fermion_reference`) | 6.2e-15, 7.3e-15 |

`BitED` builds the Hamiltonian from the models' parameters and bond lists with its own
operators and explicit fermion signs (no `operator_matrix`, no ITensors), so the agreement
validates the Jordan–Wigner conventions shared by all methods. The free-fermion references are
validated against ED on small systems in `test/test_ed.jl`.

## FTLM references (W3, W4)

FTLM (`FTLM` in `src/ed/ftlm.jl`, Jaklič & Prelovšek) estimates the sector traces from R
random vectors |r⟩. M Lanczos steps from each |r⟩ give the Ritz pairs (εⱼ, |ψⱼ⟩), and

    Z ≈ (D/R) Σ_r Σ_j |⟨ψⱼ|r⟩|² e^{−βεⱼ}        (⟨H⟩, ⟨H²⟩ likewise with εⱼ, εⱼ²)
    Tr e^{−βH} O ≈ (D/R) Σ_r ⟨φ_r|O|φ_r⟩,  |φ_r⟩ = e^{−βH/2}|r⟩ ≈ Σ_j e^{−βεⱼ/2} ⟨ψⱼ|r⟩ |ψⱼ⟩

The `nexact` lowest states are computed exactly by Lanczos, projected out of the random vectors
and added exactly. This removes most of the low-T fluctuations. The error bars are 1σ
statistical errors from a jackknife over the random vectors (columns `dX_FTLM`).

| | W3 = `Cylinder(6, 3)`, 18 sites | W4 = `Cylinder(6, 4)`, 24 sites |
|:--|:--|:--|
| states D (Sz = 0), bonds N_b | 48 620, 33 | 2 704 156, 44 |
| the record (run A) | R = 2000, M = 100, nexact = 8, seed 3001 | R = 200, M = 60, nexact = 4, seed 4001 |
| independent check (run B) | R = 500, M = 100, nexact = 4, seed 3002 | R = 30, M = 60, nexact = 1, seed 4002 |
| Krylov check (nexact = 0, seed 7) | M = 100 vs 150, 6 vectors | M = 60 vs 100, 2 vectors |
| sampled columns | all | energy, szsz_nn (with C, S, ln Z); sz, ss_nn exact (below) |
| `E_exact` | −9.854343752942, −9.306546318098 (×2), −9.192024616655, −9.131110549013 (×2), −8.964753822837, −8.756219127764 | −15.728450971524, −15.255513334049, −14.683179902930, −14.445211042486 |
| wall time, peak memory | 26 min (run A 22 min), 1.4 GB | 51 min (run A 44 min), 5.0 GB |

The relative statistical errors σ/|X| of the records (1σ, metadata `ftlm_relerr_<X>`) are:

| β | 0.25 | 0.5 | 1 | 2 | 4 | 8 | 16 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| W3 energy, ss_nn | 2.1e-4 | 2.2e-4 | 2.5e-4 | 7.7e-5 | 5.2e-5 | 9.0e-7 | 1.2e-10 |
| W3 szsz_nn | 1.1e-4 | 1.8e-4 | 2.8e-4 | 2.1e-4 | 6.2e-5 | 9.0e-7 | 1.0e-10 |
| W3 lnZ | 7.4e-6 | 1.8e-5 | 5.3e-5 | 7.7e-5 | 1.4e-5 | 1.0e-7 | 6.5e-12 |
| W3 entropy | 4.0e-6 | 2.2e-5 | 1.1e-4 | 4.0e-4 | 1.5e-3 | 3.7e-4 | 5.4e-6 |
| W3 specific_heat | 2.5e-4 | 3.8e-4 | 4.8e-4 | 1.5e-3 | 1.8e-3 | 7.1e-4 | 1.1e-5 |
| W4 energy, ss_nn | 1.2e-4 | 2.0e-4 | 6.2e-4 | 2.4e-4 | 3.3e-5 | 1.6e-7 | 3.6e-12 |
| W4 szsz_nn | 7.5e-5 | 1.9e-4 | 7.1e-4 | 1.2e-3 | 1.4e-4 | 7.1e-7 | 1.6e-11 |
| W4 lnZ | 3.5e-6 | 1.2e-5 | 8.3e-5 | 1.3e-4 | 6.2e-6 | 1.5e-8 | 1.7e-13 |
| W4 entropy | 2.6e-6 | 2.4e-5 | 4.2e-4 | 3.4e-3 | 4.4e-3 | 2.1e-4 | 2.2e-7 |
| W4 specific_heat | 1.8e-4 | 5.5e-4 | 1.5e-3 | 3.3e-3 | 9.4e-3 | 6.6e-4 | 6.6e-7 |

In absolute terms, the largest energy error per site over β ≤ 4 is 8.6e-5 for W3 and 2.8e-4
for W4, both near β ≈ 1.2. At β = 4 they are 2.7e-5 and 2.1e-5. At β ≥ 8 the errors are tiny
because the exactly treated low states carry almost all the weight.

The checks (stored as `check_*`) are:

- **β = 0.** Run A also computes β = 0, which is not stored in the file. There ln Z/L = ln(D)/L
  and E/L = Tr H/(D L) = −N_b/(4 (L − 1) L), because ⟨SᶻᵢSᶻⱼ⟩ = −1/(4(L − 1)) for i ≠ j and
  the transverse terms have no diagonal. The deviations (and their 1σ errors) are: W3 ln Z
  1.4e-7 (1.0e-7), E 6.0e-6 (1.6e-5); W4 ln Z 5.4e-9 (2.8e-9), E 5.4e-6 (6.7e-6).
- **Independent run B** (other random vectors, other `nexact`). The z-scores
  (X_A − X_B)/√(σ_A² + σ_B²) are taken over all columns and β = 0, 0.05, …, 16. W3: all 1925
  points are within 2σ, max |z| = 1.67. W4 (its 5 sampled columns): all 1604 points are within
  2σ, max |z| = 1.04. The points are strongly correlated along β, so the max |z| matters more
  than the fraction.
- **Krylov truncation.** The maximal change for M → M′ over all columns and β is 5.3e-15
  for W3 and 4.2e-13 for W4.
- **ss_nn.** For H = J Σ_nn Sᵢ·Sⱼ (J = 1), ss_nn = E·L/N_b exactly, and the FTLM estimator
  satisfies this to roundoff (V†HV = T in the Krylov space). W3 samples ss_nn and checks the
  identity (3.1e-15). W4 uses it instead of sampling ss_nn, which saves the 1 GB ss_nn matrix,
  so its ss_nn has the energy's relative error. W4's `sz` is 0 exactly in Sz = 0.

The systematic errors are far below the statistical ones: the Krylov truncation (above), the
O(1/R) bias of the ratios Tr(e^{−βH}O)/Z (of order σ²/|X|, i.e. below 1 % of σ), and
the exact states (Lanczos residual ≤ 1e-10 |E|). When comparing a method with W3/W4, combine
the error bars: z = (X − X_ref)/√(σ² + σ_ref²).

## Regenerating

```sh
OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --project=. examples/ed_reference_data.jl          # all
OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --project=. examples/ed_reference_data.jl B1 B5     # some
```

Runtimes (2 BLAS threads, shared machine; including compilation and checks): B1 19 s, B2 2 s,
B4 29 s, B5 53 s, B6 94 s, B7 5 s, B8 1 s, B8c 3 s, B3 8 min (489 s, of which 457 s for the
ED; peak memory 3.9 GB: the dense 12 870 × 12 870 block and its eigenvectors, 1.3 GB each),
W1 26 s (with compilation), W2 2 s, W3 26 min (1569 s: run A 1316 s, run B 242 s; 1.4 GB),
W4 51 min (3041 s: run A 2635 s, run B 311 s; peak 5.0 GB in the M′ = 100 Krylov check: H
1.0 GB, Krylov vectors 2.2 GB, scratch 0.5 GB). All but B3 and W4 need < 1.7 GB. (Memory:
`Sys.maxrss()`, 1 GB = 2³⁰ bytes.)
FTLM runs print their progress (`verbose = true`).

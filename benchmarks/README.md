# benchmarks/: the benchmark cases of DESIGN.md §4

The tensor-network methods are run on fixed cases and compared with reference data. Results
in `results/`, tables in `plots/data/` and generated figures are local. A fresh checkout can
run the small cases directly. For file-only references, generate the required case first
with [the reference driver](../data/reference/README.md).

```bash
# From the package root, after instantiating the Julia project:
export OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1

julia --project=. benchmarks/run.jl --list                         # cases, methods, configs
julia --project=. benchmarks/run.jl B5 reference                   # exact data only
julia --project=. benchmarks/run.jl W3 reference                   # FTLM reference with its error bars
julia --project=. benchmarks/run.jl B5 purification                # configs/purification.toml:
                                                                   # convergence check (Richardson)
julia --project=. benchmarks/run.jl B5 purification --plain        # one simulate run, no check
julia --project=. benchmarks/run.jl B5 metts nsamples=100 seed=2   # parameters on the command line
julia --project=. benchmarks/run.jl B1 xtrg --warmup               # time_s without compilation
julia --project=. benchmarks/run.jl B5 purification --scan=dbeta:0.25,0.125,0.0625
julia --project=. benchmarks/run.jl B5 purification --scan=maxdim:25,50,100,200 --tag=chi
julia --project=. benchmarks/run.jl B1 purification --scan=cutoff:1e-8,1e-12,1e-16 --convergence
julia --project=. benchmarks/run.jl B5 purification --import=examples/output/purification_B5.dat
julia --project=. benchmarks/collect.jl                            # results/*.dat → plots/data/*.txt
benchmarks/plots/build.sh                                          # the default figures (below)
benchmarks/plots/build.sh B1 ss_nn '$\langle \mathbf S_i\cdot\mathbf S_j\rangle$'   # another case
BENCHSCAN=grid benchmarks/plots/build.sh B1                        # dbeta plot of the scan tagged "grid"
```

Set the Julia and BLAS thread counts for your machine. The recorded timings used two BLAS threads.

## Cases (`cases.jl`)

| id | system | ensemble | states | exact reference |
|:--|:--|:--|--:|:--|
| B1 | Heisenberg chain L = 12 | Sz = 0 | 924 | ED |
| B2 | Heisenberg 4 × 3 cylinder | Sz = 0 | 924 | ED |
| B3 | J1-J2 Heisenberg (J2 = 0.5) 4 × 4 cylinder | Sz = 0 | 12870 | ED, file only (`data/reference/B3.dat`) |
| B4 | transverse-field Ising chain L = 12, hx = 0.5 | all states | 4096 | ED |
| B5 | Hubbard chain L = 8, U = 4 | Nup = Ndn = 4 | 4900 | ED |
| B6 | Hubbard 4 × 2 ladder, U = 4 | Nup = Ndn = 4 | 4900 | ED |
| B7 | spinless fermions 4 × 3 cylinder, V = 2 | N = 6 | 924 | ED |
| B8 | free Hubbard (U = 0) 8 × 4 cylinder | grand canonical | 1.8e19 | free fermions |
| B8c | free Hubbard (U = 0) 8 × 4 cylinder | Nup = Ndn = 16 | 3.6e17 | free fermions (canonical) |
| B9 | Heisenberg chain L = 32 | Sz = 0 | 6.0e8 | none: purification vs METTS |
| W1–W4 | Heisenberg 6 × Ly, Ly = 1 (chain), 2 (ladder), 3, 4 | Sz = 0 | 20, 924, 48620, 2.7e6 | ED (Ly ≤ 2); FTLM with error bars, file only (Ly = 3, 4) |

The default β grid is 0.25, 0.5, 1, 2, 4, 8 (W1–W4: 0.5, 1, 2, 4). Energies and other
extensive quantities are per site (DESIGN.md §5).

**Reference data.** `run.jl` takes the reference from `data/reference/<id>.dat` if that file
contains all the β values. `examples/ed_reference_data.jl` wrote these files for B1–B8 and B8c (every column at
β = 0.05, 0.10, …, 16, cross-checked by a second code; see `data/reference/README.md`); B3 is a
dense ED of 12 870 states (8 min, 3.9 GB), too large for the harness. Otherwise the harness
computes the reference itself: `ExactDiag` for small cases (W1, W2) and
`free_fermion_thermodynamics` for B8/B8c, on a dense log-spaced β grid from 0.05 to 16 (smooth
curves in the figures), cached in `results/<id>_reference.dat`. Use
`--reference=file|harness|none` to force a source. For B5 the harness also checks the reference
against the energies quoted in DESIGN.md. B9 has no reference (`:cross_method`): the methods are
compared with each other.

**FTLM references (W3, W4).** The 6 × 3 (48 620 states) and 6 × 4 (2.7 million states) cylinders
are too large for full ED. Their files hold FTLM data with 1σ error bars σ_ref (2000 and 200
random vectors; `data/reference/README.md`). E/L ± σ_ref at β = 1: W3 −0.332189 ± 8.4e-5, W4
−0.394337 ± 2.4e-4 (`run.jl W3 reference` prints all columns at the case's β). Hence:

- the records keep σ_ref (table `reference_errors` in the `# data` lines), and `read_record`
  returns it in `ref.errors`;
- for methods with error bars the comparison uses σ = √(σ_method² + σ_ref²);
- a method without error bars (purification, XTRG) whose deviation is below 2σ_ref is "below the
  reference resolution": its error is smaller than about 2σ_ref but not measured. For the energy
  per site, 2σ_ref is 5e-5 … 1.7e-4 (W3) and 4e-5 … 4.8e-4 (W4) at β = 0.5 … 4 (largest at
  β = 1); `run.jl`, `summary.txt` and the figures show this floor. Error bars below 1e-14
  (roundoff, e.g. σ_ref ≈ 1e-31 of `sz` ≡ 0) count as exact.

## Configurations (`configs/<name>.toml`)

```toml
method = "Purification"     # optional; default: the name on the command line (type or label)

[params]                    # keyword arguments of the method, passed through unchanged
dbeta = 0.1
cutoff = 1e-12
maxdim = 500
evolver = "TDVP"            # strings naming package objects are constructed: TDVP()

[convergence]               # optional: convergence_check(method, model, betas; these keywords)
dbeta_levels = 2            # instead of simulate (see below)
maxdim_factor = 0.5
cutoff_factor = 100

[case.B5]                   # overrides for one case
cutoff = 1e-11
betas = [0.5, 1, 2, 4]      # the case's β grid for this method
[case.B5.convergence]       # overrides of [convergence] for one case
```

A new keyword of a method needs no change here: write it in `[params]` or on the command line.
Values are converted as in the TOML runner (see `scripts/README.md`).

| config | method | settings |
|:--|:--|:--|
| `purification.toml` | `Purification` | dβ = 0.1, cutoff 1e-12, maxdim 500, `[convergence]`; per-case settings of the final benchmarks |
| `metts.toml` | `METTS` | 4 chains, dβ = 0.1, cutoff 1e-10, maxdim 300, `evolver = :auto`; per-case samples, seeds and `nwarmup` (B9: 40) of the final runs |
| `xtrg.toml` | `XTRG` | D_ρ = 200, cutoff 1e-24, one fit sweep (no Trotter step: maxdim is the only accuracy knob) |
| `typicality.toml` | `Typicality` | 64 samples in 4 chains (128 for B5, B6: d = 4), dβ = 0.05, maxdim 200 |
| `ed.toml` | `ExactDiag` | none: the exact run itself (relabelled reference, see below) |

**Convergence check.** With a `[convergence]` table (purification), `run.jl` calls
`convergence_check`: runs at dβ and dβ/2 (every step split into two substeps, so the steps halve
exactly on any β grid), the Richardson extrapolation `(4X(dβ/2) − X(dβ))/3`, and one more run at
maxdim/2, cutoff×100. The result is the extrapolation, and its error bars `dX` = step estimate +
truncation estimate are a systematic bound, not a 1σ error: the check is |X − X_ref| ≤ dX at every
point (column `check` = `≤dX` in `summary.txt`). `--plain` makes one `simulate` run instead;
scans are single runs unless `--convergence` is given.

**Imported results.** `--import=FILE` adds a `write_dat` file made elsewhere (e.g. by
`examples/purification_benchmarks.jl`) as a record, with the reference and harness metadata,
without running the method. The purification results of B2, B5, B6, B7 and B9 are imported from
`examples/output/purification_B*.dat` (same settings as `purification.toml`; 5–8 min per case).
B1 and B4 were re-run through the harness and reproduce the imported errors (5.8e-7, 4.2e-7).
The METTS results of B1, B2, B5, B6, B7 and B9 are imported from `examples/output/metts_B*.dat`
(`examples/metts_benchmarks.jl`: one run per β with its own sample count and seed, listed in
`examples/output/metts_benchmarks.txt` and in `metts.toml`; 12–30 min per case). Their reference
columns match `data/reference/` exactly; for B9 the file's reference (purification) is kept.

## Results (`results/<case>_<name>[_<tag>].dat`)

These are the records of `scripts/datfiles.jl`. Each has the `write_dat` table (method columns,
error bars, reference columns, maximal deviations), then `# meta` lines, then the columns at full
precision in `# data` lines (with the reference's error bars, if it has any). If the method has
the reference's label (ED vs an ED reference), the reference is relabelled (`EDref`). The meta
lines hold the method's metadata plus these keys from the harness: `case`, `run_name`, `tag`,
`wall_s`, `reference_source`, `width`, `date`, `julia`, `blas_threads`, and `scan_key` and
`scan_value` for scans. Method metadata, for example:

- purification: `evolver`, `dbeta`, `cutoff`, `maxdim`, `time_s`, `maxlinkdim` and `truncerr`
  (per β);
- METTS: `evolver`, `nsamples` (total), `nchains`, `nwarmup`, `seed`, `collapse`, `time_s`, and
  per β `maxlinkdim`, `truncerr`, `tau_int` (½ for independent samples), `ess`, `Rhat_max`,
  `converged` (R̂ ≤ 1.05 and ess ≥ 50 in every column); `Rhat` and `tau_int_columns` per column.

`run.jl` prints the main keys after a run. `--warmup` runs the smallest β first, so that `time_s`
does not include compilation. `results/summary.txt` (written by `collect.jl`) has one line per
run:

| column | meaning |
|:--|:--|
| `time_s`, `chi`, `truncerr` | the method's time, largest bond dimension, discarded weight at the largest β |
| `err_E`, `err_max` | max over β of \|X − X_ref\| for the energy, for all columns |
| `floor_E` | max over β of 2σ_ref of the energy (W3, W4): a smaller `err_E` is not resolved |
| `check` | how the error bars compare with the actual errors over all (β, column) points. `≤dX` (systematic estimates, purification convergence check): fraction with \|X − X_ref\| ≤ dX (+ 2σ_ref) / points, should be 100 %. `2σ` (standard errors: METTS, typicality, FTLM): fraction with \|X − X_ref\| < 2√(σ² + σ_ref²) / points, about 95 % if the error bars are right; `*`: the method flags its error bars as unreliable at some β (meta `converged`; METTS: R̂ > 1.05 or ess < 50) |
| `unres` | columns without error bars vs a reference with σ_ref > 0: points with \|X − X_ref\| < 2σ_ref / points |

## Figures (`plots/`)

`collect.jl` turns the records into plain tables in `plots/data/` (pgfplots cannot read the
column names of the `.dat` files). The figures are standalone pgfplots files that read these
tables and use the colours of `tutorial/figures/figstyle.tex`. They contain no titles: the
decks add them.

| figure | content | tables |
|:--|:--|:--|
| `observables.tex` | E, C, S and one more observable vs T: reference lines (exact; FTLM for W3, W4), purification and XTRG points, METTS and typicality points with error bars | `<case>_{reference,purification,xtrg,metts,typicality}.txt` |
| `errors.tex` | \|error\| vs β of every method (with σ of METTS and typicality; for W3, W4 also 2σ_ref), and purification's errors of each observable with its error estimate dX | same |
| `dbeta.tex` | maximal error vs dβ (ticks at the scanned values) with a dβ² guide and the Richardson-extrapolated point; error vs dβ at fixed β | `<case>_purification_scan_dbeta.txt` |
| `truncation.tex` | maximal error and discarded weight vs maxdim and vs cutoff (with a √cutoff guide) | `<case>_purification_scan_{maxdim,cutoff}.txt` |
| `zscores.tex` | METTS z = (X − X_ref)/√(σ² + σ_ref²) vs β, with the ±1 and ±2 bands | `<case>_metts.txt` |
| `zscores_all.tex` | z of every (β, column) point of every case for one method with standard errors (METTS; `\def\benchmethod{typicality}` for typicality): one strip per case, β increasing to the right, bands \|z\| < 1 and < 2, rings where the method flags its error bars | `zscores_<method>.txt`, `zscores_<method>_cases.txt` |
| `width.tex` | run time, largest bond dimension and largest energy error vs the circumference Ly (W1–W4), with the FTLM floor 2σ_ref for Ly = 3, 4 | `width_{purification,metts,reference}.txt` |

Columns of a run's table: `beta T`, then for every column X: `X dX X_ref dX_ref err_X z_X`
(dX, dX_ref: error bars, 0 if none; err_X = \|X − X_ref\|; z_X = (X − X_ref)/√(dX² + dX_ref²)),
and the per-β metadata (`maxlinkdim`, `truncerr`, `tau_int`, …). The reference tables
`<case>_reference.txt` come from `data/reference/<case>.dat` (with `dX` columns for W3, W4), or
from the harness cache.

`plots/build.sh` builds them (auxiliary files in `plots/_build/`). Without arguments it builds
the default set: `observables`, `errors`, `zscores` for B5 (all methods), `width`, `dbeta_B1`
(the dβ scan tagged `grid`), `truncation_B1` (the maxdim and cutoff scans of B1), and
`zscores_all` (METTS) and `zscores_all_typicality` (all cases). With a case id as argument, it
builds the per-case figures for that case: `observables_B6.pdf`, …. A figure whose table is
missing is drawn with the curves that exist: `width.pdf` shows only the FTLM floor until W1–W4
method runs exist (none so far; the decks' width figure, `tutorial/figures/width_2d.tex`, draws
the 2D study in `experiments/2d/data`).

Scans: `--scan=dbeta:0.25,0.125,0.0625` writes one result per value; `collect.jl` groups them
by case, run name, scanned key and tag (`--tag=grid` gives the family `grid`, files
`B1_purification_grid_dbeta0.125.dat`, …, table `B1_purification_grid_scan_dbeta.txt`).
`BENCHSCAN=grid plots/build.sh B1` draws the `dbeta` figure of that family. For a clean dβ²
analysis and Richardson extrapolation every β step of the grid must be a whole number of steps
of every scanned dβ: for the default grid (0.25, 0.5, 1, …) dβ = 0.25, 0.125, 0.0625 or 0.05,
0.025; for the W grid (0.5, 1, 2, 4) also 0.1. Otherwise the steps are shortened and do not
halve: β = 0.25 takes 2 steps of 0.125 at dβ = 0.2 but 3 steps of 0.0833 at dβ = 0.1, and the
error falls by 2.25 instead of 4. `run.jl` warns before such a scan, `richardson` (core) when
it extrapolates one.

## Adding a case

Add a `BenchmarkCase(id, title, model, ensemble, reference; betas, known, known_betas)` to
`benchmark_cases()` in `cases.jl`. `reference` is `:ED`, `:file` (too large for the
harness: a file `data/reference/<id>.dat` is needed), `:free_fermions` or `:cross_method`. Then `run.jl --list` shows the case with its
Hilbert-space dimension.

## Adding a method

Nothing to change. Any `ThermalMethod` of the package (DESIGN.md §2) can be run as
`run.jl B5 <TypeName or method_label>`. Give its parameters in `configs/<name>.toml` or on the
command line. `collect.jl` and the figures use the run's `name`: the figures plot
`purification`, `xtrg`, `metts` and `typicality` (styles in `plots/plotstyle.tex`); a new method
needs one `\IfFileExists` line per figure. Checked without changes to the harness:

```bash
julia --project=. benchmarks/run.jl W1 FTLM nvectors=20 --tag=test
julia --project=. benchmarks/run.jl W1 XTRG --tag=test
julia --project=. benchmarks/run.jl W1 Typicality nsamples=16 --tag=test
julia --project=. benchmarks/run.jl W2 purification 'evolver=SwapTEBD()' --tag=test   # any exported evolver
```

## Cost on this machine (2 BLAS threads, shared)

`time_s` of the method (with `--warmup`, or imported: without compilation); from `results/summary.txt`.

| run | max \|ΔE\|/L | time |
|:--|--:|--:|
| `B5 reference` (ED of 4900 states, 67 β values) | exact | 26 s |
| `B1 purification`: convergence check, dβ = 0.1, 0.05, cutoff 1e-13, β ≤ 8 | 5.8e-7 | 40 s |
| `B5 purification`: convergence check, dβ = 0.1, 0.05, cutoff 1e-11, χ ≤ 500 | 2.0e-5 | 444 s |
| `B1 purification --scan=dbeta:0.25,0.125,0.0625 --tag=grid` (cutoff 1e-14) | 5.2e-5 … 3.3e-6 | 4–12 s each |
| `B1 xtrg` (D_ρ = 200) / `B5 xtrg` | 1.3e-9 / 2.4e-4 | 69 s / 215 s |
| `B1 typicality` (64 samples) / `B5 typicality` (128 samples) | 1.3e-2 / 1.5e-2 | 138 s / 728 s |
| `B1 metts` / `B5 metts` (imported; 4 chains, 100–800 samples per β, dβ = 0.1) | 6.8e-3 / 1.3e-2 | 1097 s / 1312 s |
| `B2 metts` / `B7 metts` (imported; cylinders 4 × 3, 100–400 samples per β) | 6.7e-3 / 1.3e-2 | 1316 s / 1812 s |

METTS errors are statistical: σ of E/L is 3e-5–6e-4 at β = 8 (B1, B2, B5, B7) and 1e-2–6e-2 at
the highest T; 88 % of the 138 points of B1–B7 lie within 2σ. Purification reaches 1e-7–1e-3 in
1–7 min, but needs χ = 256–512 on the cylinders where METTS uses χ ≤ 64.

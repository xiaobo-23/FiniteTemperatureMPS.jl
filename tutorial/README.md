# FiniteTemperatureMPS tutorials

**Start with the [hands-on Julia guide](hands_on/README.md).** It compares the same
four-spin problem using ED, purification, METTS, XTRG and random-MPS typicality. Each
chapter explains its runnable example line by line, then walks through the package
implementation. Run `julia --project=. tutorial/hands_on/compare.jl` from the package root.

For a shorter conceptual introduction to the three main methods, see the
[article](../docs/methods_intro/methods_intro.tex). For ideas beyond the implemented
methods, see [three proposed experiments](../docs/next_methods.md).

## Slides

Five standalone 16:9 Beamer decks (metropolis, pdflatex) share the notation of [DESIGN.md](../DESIGN.md)
(spin operators S, per-site columns, Hubbard term U(n↑−½)(n↓−½) − μ(n−1)).

| Deck | Pages | Topic |
|---|---|---|
| `overview_tutorial.pdf` (1/5) | 22 | the finite-T problem, ensembles, method map, errors and their knobs, validation, choosing a method, the package, benchmark results (purification, METTS, XTRG, typicality), toward 2D |
| `ed_tutorial.pdf` (2/5) | 16 | ED in symmetry blocks, Jordan–Wigner signs, FTLM and its error bars, FTLM references for wider cylinders (W3, W4), feasible sizes, ED as the reference |
| `purification_tutorial.pdf` (3/5) | 21 | purification: ancillas, both ensembles, TEBD/SwapTEBD/TDVP, Trotter and truncation errors, convergence protocol, benchmarks on every case |
| `metts_tutorial.pdf` (4/5) | 20 | METTS: Markov chain, collapse bases, TEBD/SwapTEBD/TDVP, τ_int, several chains and R̂, coverage, systematic errors, benchmarks on every case and where the error bars fail |
| `lindblad_tutorial.pdf` (5/5) | 13 | Lindblad dynamics towards the Gibbs state (Davies generators, mixing time; not implemented in the package) |

The decks cite the following sources in the LaTeX comments. The paths to numerical
outputs refer to local runs, not files required to build the slides:

- a script in `scripts/`, with its output saved in `scripts/output/`;
- the benchmark harness, `../benchmarks/results/*.dat` and `../benchmarks/results/summary.txt`;
- the ED reference data `../data/reference/B*.dat`, `W*.dat` (with `../data/reference/README.md`),
  or the header of a package source file;
- the package's other outputs: `../examples/output/` (purification and METTS benchmarks, exact
  METTS chains, XTRG/typicality comparisons, FTLM validation), `../docs/other_methods.md`,
  `../docs/2D_ROADMAP.md` and `../experiments/2d/data/`;
- the [Hubbard ED example](../examples/fermion_hubbard_ed.jl) and formulas derived on the slides.

Each deck starts with a header listing its frames, numerical sources and build command.

## Frames (after the title page)

- **overview**: Thermal equilibrium: what we compute · Models and lattices · Canonical or grand canonical? · How each method fixes the ensemble · The method map · Three ways to get e^{−βH} · Every error has a knob · Step error: halve dβ, expect 1/4 · Truncation error: the bond dimension · Statistical error: several chains and R̂ · Validation hierarchy · How to choose a method · The package · Ten lines: one model, three methods · Benchmark cases · Benchmark results: purification on every case · Benchmark results: METTS on every case · XTRG and typicality against purification · Benchmark results: B5, Hubbard chain L=8 (figure `errors`) · Toward 2D: the width is the hard direction (figure `width_2d`) · Where to go next
- **ed**: ED: every column from the spectrum · Basis states are bit strings · Symmetry blocks · Dense ED: time and memory · Fermions: Jordan–Wigner signs · Worked example: three sites, two fermions · Signs on a cylinder · FTLM: random vectors and Lanczos · FTLM error bars · FTLM beyond dense ED · FTLM references for wider cylinders · Feasible sizes · How ED validates the tensor-network codes · In the code · Summary
- **purification**: Goal: a thermal state as one pure state · Setup: one ancilla per site · Infinite temperature: two ensembles · Cooling: observables, ln Z and S · Lattices: the MPS order · One step dβ: a sweep and back (TEBD) · TEBD, SwapTEBD or TDVP · TDVP needs the global Krylov expansion · Trotter error: second order, ratio 4 · Step error in practice: the β grid matters · Truncation error · Entanglement and bond dimension · Convergence protocol · Checks without a reference · Pitfalls · Benchmarks: step error on B1 (figure `dbeta_B1`) · Benchmarks: truncation on B1 (figure `truncation_B1`) · Benchmarks: every case · In the code · Summary
- **metts**: Goal: thermal averages from typical pure states · Markov chain: collapse and detailed balance · Algorithm: evolve, measure, collapse · The collapse basis sets the autocorrelation · Ensembles: what the collapse conserves · Lattices: gates and pairs along the MPS path · Evolving a product state: TEBD, SwapTEBD or TDVP · Statistical error: τ_int and 1/√N · One chain is not enough: K chains and R̂ · Do the error bars cover? · Systematic errors are not in the error bars · Cost: METTS vs purification · Knobs and defaults · Pitfalls · Validation against exact results · Benchmarks B1–B9: the production runs · Benchmarks: where the error bars fail (figure `zscores_all`) · In the code · Summary
- **lindblad**: Goal: the Gibbs state as a steady state · One qubit: the rates set the temperature · Many-body: Davies generators · Why σ_β is the fixed point · Mixing time: gap and σ_min · Validation against exact results · Pitfall: detailed balance with the wrong energies · Simulating ρ(t): vectorized MPS or trajectories · Physical route: one ancilla as the bath · Knobs and pitfalls · In the code: an outline (not implemented) · Summary

The purification, METTS and Lindblad decks end with the same comparison table (`\comparisontable`
in `preamble.tex`); each deck highlights its own column.

## Files

- `preamble.tex`: the shared style, loaded by every deck with `\input`: theme, colors (pcol for
  physical sites, acol for ancillas, fcol for Jordan–Wigner strings), macros, the comparison table.
- `figures/*.tex`: standalone TikZ schematics (no titles or equations inside), compiled to
  `figures/*.pdf`; shared style in `figures/figstyle.tex`. `figures/methods_overview.tex` shows the
  key idea of purification, METTS and XTRG side by side, for an opening slide (13.9 cm wide; not
  used in the decks). `figures/width_2d.tex` is a pgfplots figure of the 2D width-scaling data
  (`../experiments/2d/data/fig_*.dat`). The
  benchmark plots come from `../benchmarks/plots/` (pgfplots reading the result tables; see
  `../benchmarks/README.md`): `errors.pdf` (B5), `dbeta_B1.pdf`, `truncation_B1.pdf`,
  `zscores_all.pdf` (METTS, all cases).
- `scripts/*.jl`: the numerical illustrations; `scripts/output/*.txt`: their outputs, quoted in the decks.

## Build

Use TeX Live with `latexmk`, `pdflatex`, TikZ, pgfplots, `standalone` and the
`metropolis` theme, plus `pdfinfo` from Poppler. From the package root:

```bash
cd tutorial
./build.sh          # figures, then decks; reports pages and overfull/underfull boxes
./build.sh decks    # decks only, after building the figures
```

The script copies PDFs next to their sources and puts temporary files in `_build/`.
A source-only checkout builds all five decks and the method schematics. If local
benchmark plots or width-scaling data are absent, the corresponding slides show
their numerical summaries without the plots. Rebuild the [benchmark figures](../benchmarks/README.md)
after changing the runs. The `metropolis` warning about fonts under pdfLaTeX is harmless.

To build the short article after the figures (from the package root), use BibTeX
and the `apsrev4-2` bibliography style from REVTeX:

```bash
cd docs/methods_intro
latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=_build methods_intro.tex
cp _build/methods_intro.pdf .
```

## Rerun the numerical illustrations

These longer studies are optional. Each command saves `tutorial/scripts/output/<name>.txt`.
The first four use only the Julia standard library; the last three require the
instantiated package. From the package root:

```bash
mkdir -p tutorial/scripts/output
julia --startup-file=no tutorial/scripts/purification_demo.jl
julia --startup-file=no tutorial/scripts/metts_demo.jl
julia --startup-file=no tutorial/scripts/lindblad_demo.jl
julia --startup-file=no tutorial/scripts/ed_demo.jl
julia --project=. tutorial/scripts/evolver_demo.jl
julia --project=. tutorial/scripts/purification_checks.jl > tutorial/scripts/output/purification_checks.txt
julia --project=. tutorial/scripts/metts_checks.jl > tutorial/scripts/output/metts_checks.txt
```

| Script | System | Sections of the output | Decks |
|---|---|---|---|
| `purification_demo.jl` | Heisenberg L=10, open, dense purified state (2^L × 2^L) | [1] β=0 state; [2] cooling vs ED, canonical minus grand canonical; [3] Trotter error vs dβ (ratio 4); [4] entanglement and χ vs β | overview, purification, lindblad |
| `metts_demo.jl` | Heisenberg L=10, exact-state METTS; collapse z, x/z, pairs, and pair/z (the package's `collapse = :auto` for `Canonical`) | [1] checks; [2] one run of 400 METTS; [3] τ_int vs β; [4] error vs N; [5] warm-up; [6] entanglement; [7] reliability of one error bar; [8] the pair/z chain; [9] single-chain binning error bars (for comparison with the multi-chain estimates of [10]); [10] several chains, R̂ and coverage | overview, metts |
| `lindblad_demo.jl` | one qubit; Heisenberg L=4, h=0.5, open, dense Davies Liouvillian (256 × 256) | [1] qubit; [2] gap, fixed point, t_mix; [3] D(t); [4] naive local bath; [5] quantum trajectories | lindblad |
| `ed_demo.jl` | spin-½ and Hubbard chains, bit-string bases | [1] dimensions and memory; [2] dense diagonalization times; [3] Jordan–Wigner signs (3-site ring, 4×3 cylinder); [4] FTLM vs ED (L=14); [5] FTLM for L=20 | overview, ed |
| `evolver_demo.jl` | Heisenberg 3×3 and 4×3 cylinders (package) | [1] MPS bond ranges, gate sizes; [2] product state under e^{−τH}: TEBD, TDVP with and without the Krylov expansion; [3] purification of B2 with the three evolvers | purification |
| `purification_checks.jl` | B1: Heisenberg L=12, Sz=0 (package vs ExactDiag); B9 ground state | [1] `convergence_check` (dβ = 0.2, 0.1, 0.05; Richardson; truncation run); [2] separate runs on the benchmark β grid (ratio 2.6, 3.4); [2b] `convergence_check` on that grid (substeps: ratio 4.0); [3] `consistency_check`; [4] DMRG E0 of B9 (L=32) and the low-T estimate E0/L + T²/3 | overview, purification |
| `metts_checks.jl` | Heisenberg L=10, Sz=0 (package vs ExactDiag) | [1] `simulate` with 4 chains × 100 vs ED; [2] same seed, dβ = 0.2, 0.1, 0.05; [3] same seed, cutoff 1e-6 … 1e-12 (paired differences ± error, R̂, ess) | metts |

## Package API shown in the decks

The "In the code" frames use these exported names of `FiniteTemperatureMPS` (checked against `../src`):

- overview: `simulate`, `ExactDiag`, `Purification`, `convergence_check` (`maxdim_factor`,
  `cutoff_factor`, field `result`), `METTS`, `Hubbard`, `Chain`, `Canonical`, `compare`,
  `errorbars`; the package listing names `TEBD`, `SwapTEBD`, `TDVP`, `ThermalData`, `XTRG`,
  `Typicality`, `FTLM`;
- ED: `simulate`, `ExactDiag`, `FTLM` (keywords `nvectors`, `seed`), `Heisenberg`, `Chain`,
  `Cylinder`, `Canonical`, `errorbars`, the `meta` keys `"nstates"` and `"E0"`;
- purification: `simulate`, `Purification` (keywords `dbeta`, `cutoff`, `maxdim`, `evolver`;
  evolvers `TEBD`, `SwapTEBD`, `TDVP`), `Heisenberg`, `Hubbard`, `Cylinder`, `Canonical`,
  `GrandCanonical`, `convergence_check` (`dbeta_levels`, `maxdim_factor`, `cutoff_factor`),
  `consistency_check`, `ExactDiag`, `write_dat`, the `meta` keys `"evolver"`, `"maxlinkdim"`,
  `"truncerr"`, `"infidelity_estimate"`;
- METTS: `simulate`, `METTS` (keywords `nsamples` (total over the chains), `nchains`, `nwarmup`,
  `dbeta`, `cutoff`, `maxdim`, `evolver`, `seed`, `collapse`; `METTS(m; kw...)` copies with
  changes), `errorbars`, `metts_report`, `ExactDiag`, the collapse bases `ZBasis`, `PairBasis`,
  `FourierBasis`, `EigenBasis`, `CustomBasis`, `MettsSampler`, `metts_evolve`, `collapse`,
  `metts_chain`, `markov_estimate` (core), `entropy_from_energy`, the `meta` keys `"tau_int"`,
  `"Rhat_max"`, `"converged"`, `"skewness"`;
- Lindblad outline: `ThermalMethod`, `AbstractModel`, `simulate`, `GrandCanonical`, `ThermalData`,
  `setcolumn!`, `check_betas`, `check_ensemble`, `standard_meta`, `method_label`,
  `infinite_temperature_state`, `trotter_step`.

Conventions: the package's `tau_int` is ½ + Σρ(t) (½ for uncorrelated samples), and a mean of N
correlated samples has the error σ√(2τ_int/N). The output of `metts_demo.jl` lists 2τ_int (samples
per independent sample); the METTS deck says which is shown. Lindblad is **not** implemented: its
code frame is an outline of how a `Lindblad <: ThermalMethod` would plug in, and the names it
introduces (`lindblad_gates`, `evolve`, `trace_expect`) are proposals.

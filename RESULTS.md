# Results

All validation and benchmark results of FiniteTemperatureMPS in one place: how accurate and how
costly each method is, and how far its error bars can be trusted. These are **recorded runs**,
not guarantees for other models or parameters. Section 11 lists the scripts and their local
outputs. Generated tables, logs and the consolidated HDF5 archive are not part of the checkout.

**Conventions.** Error: the largest |X − X_exact| per site over the β grid {0.25, 0.5, 1, 2, 4, 8}
unless noted; E is the energy and C the specific heat per site. Within 2σ: the (β, observable)
points with |X − X_ref| < 2√(σ² + σ_ref²), where σ_ref is the error bar of the reference (FTLM,
or purification for B9; zero for exact data). About 95% is expected for well-calibrated
Gaussian errors; columns at the same temperature can be highly correlated. Times: 2
BLAS threads on a shared 12-core machine, varying 2–4× between runs; the METTS times and the
purification times of B2 and B5–B9 include Julia compilation.

## 1. Main findings

1. **Purification is a useful deterministic reference**: E within
   6e-7 on 12-site chains (8–40 s), 2.0e-5 on the Hubbard chain (7 min) and 3e-4–1.4e-3 on 4 × 3
   cylinders (5 min). Its error estimate is never below the actual error, in any column of the
   six cases with exact data.
2. **XTRG gave the smallest energy errors on the spin chains** (Heisenberg L = 12: 1.3e-9 in 1 min, and the most
   accurate ln Z), but on the Hubbard chain purification is 3.6× faster at equal accuracy, and on
   cylinders XTRG's specific heat is off by ≈ 0.2.
3. **METTS used 4–14× smaller peak bond dimensions than purification** (§3); on the Hubbard ladder it
   reaches β = 4, where purification stops at β = 2. Its error bars hold at high temperature (94%
   of the points within 2σ for β ≤ 1), not at low temperature (72% at β = 8), and its
   convergence flags do not detect this.
4. **Typicality** gives ln Z and S with error bars, but is 3–5 orders of magnitude less accurate
   than purification and takes 1.6–6× longer. Its error bars hold on spin chains (97–98% within
   2σ) but cover less on the Hubbard chain (65–79% in three runs).
5. **Cylinders**: the bond dimension for a fixed accuracy grows 2.1–3.5× per unit of
   circumference. At an error of 1e-3, purification reaches β = 3–4 for Ly = 2, 3, β = 1–2 for
   Ly = 4 and β = 0.5 for Ly = 5.
6. **The references are exact to ≤ 3e-14** (two independent EDs, free fermions); FTLM adds
   cylinders of up to 2.7 million states, with E known to 2.8e-4 (1σ, β ≤ 4).

## 2. Benchmark cases and exact references

| case | system | sector | states | reference |
|:--|:--|:--|--:|:--|
| B1 | Heisenberg chain, L = 12 | Sz = 0 | 924 | ED |
| B2 | Heisenberg, 4 × 3 cylinder | Sz = 0 | 924 | ED |
| B3 | J1–J2 Heisenberg (J2 = 0.5), 4 × 4 cylinder | Sz = 0 | 12 870 | dense ED |
| B4 | transverse-field Ising chain, L = 12, hx = 0.5 | grand canonical | 4 096 | ED |
| B5 | Hubbard chain, L = 8, U = 4 | N↑ = N↓ = 4 | 4 900 | ED |
| B6 | Hubbard, 4 × 2 ladder, U = 4 | N↑ = N↓ = 4 | 4 900 | ED |
| B7 | spinless fermions, 4 × 3 cylinder, V = 2 | N = 6 | 924 | ED |
| B8, B8c | Hubbard, U = 0, 8 × 4 cylinder | grand canonical; N↑ = N↓ = 16 | – | free fermions |
| B9 | Heisenberg chain, L = 32 | Sz = 0 | 6 × 10⁸ | none: methods checked against each other |
| W1–W4 | Heisenberg, 6 × Ly, Ly = 1–4 | Sz = 0 | 20 – 2.7 × 10⁶ | ED (Ly ≤ 2), FTLM (Ly = 3, 4) |

Lattices are open along x; cylinders are periodic around y for Ly ≥ 3 (Ly = 2 is a ladder). B3,
B8 and W1–W4 are reference cases in this comparison. `ExactDiag` and the bit-string `BitED`
construct the Hamiltonian and fermionic signs independently but share the thermal summation.
On B1, B2 and B5–B7 they agree to ≤ 2e-14 over all columns and 320 β values. B4 agrees with its
free-fermion solution to 2.9e-14, and the free-fermion references of B8 are checked to 7.3e-15.
Dense ED of B3 takes 7.6 min and 3.9 GB. FTLM (W3: 48 620 states, 26 min; W4: 2.7 million,
51 min, 5 GB) gives E with 1σ ≤ 8.6e-5 (W3) and 2.8e-4 (W4) for β ≤ 4, confirmed by independent
runs (max |z| = 1.7, 1.0). The [test suite](test/runtests.jl) checks the methods on small
systems without reading the generated benchmark data.

## 3. Accuracy and cost

Deterministic methods: error of E, bond dimension, time. Purification runs `convergence_check`
(dβ and dβ/2 with Richardson extrapolation, plus a rerun at dβ/2 with looser truncation); its
time covers all three runs.

| case | purification | χ | time | XTRG | D | time |
|:--|--:|--:|--:|--:|--:|--:|
| B1 Heisenberg chain, L = 12 | 5.8e-7 | 200 | 40 s | 1.3e-9 | 200 | 69 s |
| B4 Ising chain, L = 12 | 4.2e-7 | 10 | 8 s | 2.1e-11 | 42 | 0.6 s |
| B5 Hubbard chain, L = 8 | 2.0e-5 | 500 | 7.4 min | 2.4e-4 / 5.4e-5 | 200 / 300 | 3.6 / 10 min |
| B2 Heisenberg, 4 × 3 | 1.4e-3 | 256 | 4.9 min | 1.0e-3 | 200 | 5.3 min |
| B7 spinless fermions, 4 × 3, β ≤ 4 | 2.9e-4 | 512 | 5.0 min | 3.0e-3 | 200 | 4.3 min |
| B6 Hubbard ladder, 4 × 2, β ≤ 2 | 1.3e-3 | 2048 (cap) | 6.0 min | | | |
| B9 Heisenberg chain, L = 32, β ≤ 4 | ≤ 3.2e-5 (estimate) | 218 | 81 s | | | |

Statistical methods: error of E, its largest error bar σ, points within 2σ, bond dimension, time.
METTS: 4 chains, 100–800 samples per β, dβ = 0.1. Typicality: 4 chains, dβ = 0.05, number of
samples in parentheses.

| case | method | error | largest σ | within 2σ | χ | time |
|:--|:--|--:|--:|--:|--:|--:|
| B1 | METTS | 6.8e-3 | 1.3e-2 | 24/24 | 20 | 18 min |
| | Typicality (64) | 1.3e-2 | 1.9e-2 | 35/36 | 45 | 2.3 min |
| B4 | Typicality (64) | 2.0e-2 | 1.4e-2 | 41/42 | 11 | 50 s |
| B5 | METTS | 1.3e-2 | 5.6e-2 | 29/36 | 84 | 22 min |
| | Typicality (128) | 1.5e-2 | 1.1e-2 | 35/48 | 200 | 12 min |
| B2 | METTS | 6.7e-3 | 3.0e-2 | 21/24 | 64 | 22 min |
| B7 | METTS | 1.3e-2 | 1.5e-2 | 19/24 | 64 | 30 min |
| B6, β ≤ 4 | METTS | 1.0e-1 | 4.2e-2 | 28/30 | 217 | 20 min |
| B9, β ≤ 4 | METTS vs purification | 8.4e-3 | 1.7e-2 | 19/20 | 16 | 12 min |

## 4. Purification

- **Trotter error**: O(dβ²) in every observable. Single runs on B1 at dβ = 0.25, 0.125, 0.0625
  are off by 5.2e-5, 1.3e-5, 3.3e-6. Richardson extrapolation of dβ and dβ/2 removes the dβ²
  term.
- **Truncation error**: thermal averages are first order in the discarded amplitude, so the error
  floors at (1–7)·√cutoff: 6.6e-4, 4.0e-5, 2.4e-6, 1.4e-7, 1.2e-8 for cutoff 1e-8, …, 1e-16 (B1,
  with Richardson). Capping χ instead (single runs, dβ = 0.05, cutoff 1e-12), each doubling from
  χ = 8 to 64 lowers the error 5–21× (2.8e-2 → 1.8e-5); from χ = 128 on, the error is that of the
  uncapped run (χ = 154), 2.8e-6.
- **Hence Richardson with cutoff ≲ (target error)²**: on B1 the dβ = 1/16 run alone is off by
  3e-6; Richardson from dβ = 1/8 and 1/16 gives 1.5e-6, 1.0e-7 and 6.9e-9 at cutoff 1e-12, 1e-14
  and 1e-16, in 15–26 s.
- **The error estimate is reliable**: `convergence_check` adds the Richardson correction and the
  change under a second truncation (here a looser one: χ/2, cutoff × 100). In the 6 cases with
  exact data (33 β points, all columns) it is never below the actual error; for E it is 1.3–67×
  above it (median 14×), tightest on B2 at β = 8.
- **Canonical sectors are kept exactly**: ⟨(Q − Q₀)²⟩ ≤ 2.8e-14 for the conserved charges.
- **The limit is χ**: the Hubbard ladder (B6) runs at the χ = 2048 cap from β = 0.25 on and stops
  at β = 2; on the 4 × 3 cylinders, χ = 256 gives 1.4e-3 (B2) and χ = 512 gives 2.9e-4 (B7)
  (wider cylinders: §8).

## 5. METTS

**Error bars on exact Markov chains** (no time step, no truncation; Heisenberg chain L = 10,
2000 independent runs per setting, 500 for the z-only basis). The default estimator (4 chains ×
100 samples) puts 91.8–95.2% of the energies within 2σ (C: 90–93%), close to the ideal 95%. One
chain with binning is overconfident at high temperature (85% at β = 0.25). With a slowly mixing
collapse basis (z only: τ_int = 19 at β = 1, against 2.6 by default), binning covers 68%, and the
4-chain estimator flags 98% of these runs as unreliable.

**Benchmarks** (B1, B2, B5, B6, B7):

| β | points | within 1σ | within 2σ | outside 2σ (expected by chance) |
|:--|--:|--:|--:|--:|
| ≤ 1 | 72 | 78% | 94% | 4 (3.3) |
| 2–4 | 48 | 73% | 83% | 8 (2.2) |
| 8 | 18 | 50% | 72% | 5 (0.8) |
| all | 138 | 72% | 88% | 17 (6.3) |

The excess at low temperature has two causes:
- **heavy tails**: the sample energies have a long upper tail that a run can miss, leaving E and
  C too low with error bars that are too small: B2 at β = 8 (E and ss_nn 4.4σ, C 4.6σ low;
  σ(E) = 2.9e-5) and B7 at β = 4 (E, C and nn_nn 2.0–2.6σ low);
- **Trotter bias of local observables**: on B5 at β = 8, the double occupancy is 3.7σ and nn_nn
  3.5σ off at dβ = 0.1 (O(dβ²), as in purification); the energy is within 0.3σ.

The other 9 misses (2.1–2.9σ) are about what chance gives (6.3 expected over all points), given
that observables computed from the same samples miss together (B5 at β = 2: E, nn_nn and C). The
flags (R̂ > 1.05 or < 50 effective samples) do not catch the misses: flagged points are within 2σ
in 93% of cases, unflagged ones in 85%. `meta["skewness"] ≳ 2` marks the heavy-tail regime, but
not the runs that missed the tail.

**Cost.** χ = 20, 64, 84, 64, 217 for B1, B2, B5, B7, B6, against 200, 256, 500, 512, 2048 for
purification. With 100–800 samples per β (12–30 min per case), the largest σ(E) is 1.3–5.6e-2,
at β ≤ 1; at β = 8 it is 2.9e-5–5.5e-4 (Hubbard ladder at β = 4: 1.8e-3).

**Long chains.** The warm-up grows ∝ L², and R̂ cannot see a drift shared by all chains: B9
(L = 32) needs 40 warm-up steps (with 10, E at β = 4 was 2.5σ off); then 19 of 20 points agree
with purification within 2σ.

## 6. XTRG

- **Spin chains**: on B1 the error falls ≈ 100× per doubling of D: 6.7e-6, 1.3e-7, 1.3e-9 at
  D = 50, 100, 200 (4 s, 16 s, 1 min); on B4 it is 2.1e-11 at D = 42 (0.6 s). Purification with
  Richardson matches D = 100 (1.0e-7 in 21 s, cutoff 1e-14) and reaches 6.9e-9 in 26 s (cutoff
  1e-16); XTRG at D = 200 is 5× more accurate in E and 7× in ln Z (5.0e-9) in 2.3× the time.
- **Hubbard chain**: on B5 the error is 6.7e-3, 2.4e-4, 5.4e-5 at D = 100, 200, 300 (36 s,
  3.6 min, 10 min). Purification with Richardson gives 1.7e-5 in 2.2 min (χ = 500); at equal error
  (2–3e-4) it is 3.6× faster (χ = 256, 59 s, against D = 200, 214 s).
- **4 × 3 cylinders** (D = 200): E is off by 1.0e-3 on B2 (purification 1.4e-3) and 3.0e-3 on B7
  for β ≤ 4 (purification 2.9e-4). The specific heat is XTRG's weakest column: off by 0.19 (B2)
  and 0.24 (B7, β ≤ 4); on B5, |ΔC|/|ΔE| ≈ 70 at D = 300, against ≈ 16 for purification. On a
  3 × 2 Hubbard ladder at D = 200, E is off by 1.7e-2 (grand canonical) and 2.8e-2 (canonical).
- **The variational fit is required**: the ITensorMPS zip-up product alone leaves an error of
  1.3e-5 in E on a 3 × 3 spinless-fermion cylinder at the exact operator rank; one fitting sweep
  brings it to 2.6e-12.

## 7. Typicality

- **Accuracy**: with 64 samples, σ(E) at β = 1 is 1.3e-2 (B1) and 1.4e-2 (B4); the errors of E
  (1.3–2.0e-2) are 3–5 orders of magnitude above purification's, in 1.6–6× its time. Unlike
  METTS, it gives ln Z and S, with error bars.
- **Error bars**: right on spin chains (B1: 35/36, B4: 41/42 within 2σ). On the Hubbard chain
  (B5) they cover less: 31/48 with 32 samples (max |z| = 4.6), 35/48 and 38/48 with 128 samples
  (two seeds). The misses are correlated: with 128 samples (seed 1), 11 of the 13 lie at β = 2
  and 4, where E, the double occupancy, the correlations and the kinetic energy are all off by
  2.4–2.8σ. This is consistent with one fluctuation of the sample mean, which all observables
  share because they come from the same samples. Few effective samples are not the cause: this
  run keeps 26–87 of its 128 samples ((Σw)²/Σw²), the well-calibrated B1 run 3–16 of 64.

## 8. Cylinders and the road to 2D

Purification on Lx = 4 cylinders with Ly = 2–6 (`docs/2D_ROADMAP.md`); references: exact for the
Heisenberg model up to Ly = 4 and for free fermions up to Ly = 6, FTLM for Ly = 5, 6.

- **Width scaling**: the χ needed for an error of 1e-3 grows as e^{c·Ly}, with c ≈ 0.8, 1.15,
  1.25 at β = 0.5, 1, 2: a factor 2.1–3.5 per unit of width, nearly the same for spins and free
  fermions (area law).
- **Reach** (≤ 6 min per run, χ ≤ 256, or 512 at Ly = 4; ≤ 2 GB): at an error of 1e-3, β = 3–4
  for Ly = 2, 3, β = 1–2 for Ly = 4, β = 0.5 for Ly = 5; at 1e-2, β = 4 for Ly = 4, β = 1 for
  Ly = 5, β = 0.5 for Ly = 6.
- **Evolvers**: `SwapTEBD()` (two-site gates; long-range bonds through fermionic swaps) is 7–18×
  faster per step than `TDVP()` at Ly ≥ 3, and the ancilla-layout `TEBD()` is 65–140× slower
  than SwapTEBD at Ly = 4. At equal accuracy (1e-3, Ly = 3), SwapTEBD is ≈ 2× cheaper than TEBD
  and 4–5× cheaper than TDVP.
- **Error without a reference**: extrapolating E linearly in the accumulated truncation error Σε
  from runs at χ and 2χ improves E 2–26× and gives an error bar good to a factor 2.5, provided
  doubling χ lowers Σε by ≥ 30%.
- The error of C is 1–2× that of E for β ≤ 1, but up to 40× at β = 4.

## 9. Lindblad dynamics (tutorial)

`tutorial/lindblad_tutorial.pdf` covers thermal-state preparation by open-system dynamics, with
dense calculations in `tutorial/scripts/lindblad_demo.jl`:
- the Davies generator (jumps X_j and Z_j split by Bohr frequency; Metropolis or Glauber rates)
  of a Heisenberg chain (L = 4, h = 0.5) has the Gibbs state as its steady state to ≤ 7e-16 for
  β = 0.5–4, with gap 1.08–1.98. From the 1/d, Néel or all-up state, the trace distance falls to
  1e-3 by t = 2.2–6.1, within the gap bound (4.1–12.2);
- a naive local bath (each spin flip sees only the Zeeman energy) relaxes to e^{βhS^z}/Z, which
  ignores J: E is off by 0.07–0.29 per site;
- 4000 quantum trajectories reproduce the Lindblad E(t) within 1.44 standard errors.

## 10. Open items

- No method runs yet on the width family W1–W4 (references ready, FTLM included) or on B3 and
  B8.
- METTS below T ≈ 0.5: check local observables with dβ/2, watch `meta["skewness"]`, and add
  samples; B2 at β = 8 shows that a run can miss the tail without any flag.
- Typicality on the Hubbard chain: three runs cover 65–79%; more seeds would tell whether the
  error bars are too small or the misses are correlated fluctuations. Meanwhile, use ≥ 128
  samples and a second seed.
- Purification on cylinders with Ly ≥ 5 reaches only β ≤ 1 (at an error of 1e-2). Next steps
  (`docs/2D_ROADMAP.md` §8): METTS with SwapTEBD for wide cylinders at low T, a cheaper swap
  network and Trotter extrapolation, XTRG/tanTRG on cylinders, width extrapolation and NLCE,
  SU(2) symmetry, and a PEPO/PEPS prototype.

## 11. Sources

Each item: the results, where they are stored, and the script that produces them.

- One line per benchmark run (§3): `benchmarks/results/summary.txt`, from
  `benchmarks/run.jl <case> <method>` (or `--import=` of an example output), then
  `benchmarks/collect.jl`.
- Z-scores per (case, β, observable) (§5, §7): `benchmarks/plots/data/zscores_metts.txt` and
  `zscores_typicality.txt`, from `benchmarks/collect.jl`.
- Purification per β, with error estimates (§4): `examples/output/purification_benchmarks.txt`,
  from `examples/purification_benchmarks.jl`.
- METTS per β, with z-scores (§5): `examples/output/metts_benchmarks.txt`, from
  `examples/metts_benchmarks.jl`.
- METTS error bars on exact Markov chains (§5): `examples/output/metts_exact_chains.txt`, from
  `examples/metts_exact_chains.jl`.
- XTRG, Typicality and comparisons (§6, §7): `examples/output/other_xtrg.txt`,
  `other_typicality.txt`, `other_compare_B1.txt`, `other_compare_B5.txt` and
  `docs/other_methods.md` §7, from `examples/xtrg.jl`, `examples/typicality.jl` and
  `examples/compare_methods.jl`. The `other_` prefix on output files is retained for the exporter.
- Exact references (§2): `data/reference/` and its `README.md`, from
  `examples/ed_reference_data.jl` or `benchmarks/run.jl <case> reference`.
- Cylinders (§8): `docs/2D_ROADMAP.md` and `experiments/2d/data/`, from `experiments/2d/*.jl`.
- Lindblad demo (§9): `tutorial/scripts/output/lindblad_demo.txt`, from
  `tutorial/scripts/lindblad_demo.jl`.

Run the scripts from this directory as
`OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --project=. <script>`. The runs in
`summary.txt` take ≈ 3 h in total, 2 h of it METTS.

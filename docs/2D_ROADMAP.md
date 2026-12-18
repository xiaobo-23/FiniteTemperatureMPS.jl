# From cylinders to 2D: what works, what it costs, and how to go further

This document accompanies `src/twod/` and `experiments/2d/`. It answers four questions for
finite-temperature MPS calculations (purification and METTS) beyond chains:

1. What can the package do on cylinders today? (§1, §5)
2. Why is the width the hard direction, and how does the MPS ordering enter? (§2, §3)
3. Which evolver should be used on wide cylinders, and what does a step cost? (§4)
4. How fast does the required bond dimension grow with the width? What are the options for wider
   cylinders and for genuinely 2D lattices? (§5–§8)

Every number here was measured on this machine (shared; 2 BLAS threads, 1 Julia thread per
process) with the scripts in `experiments/2d/` (commands in §9). Notation: β = 1/T; N sites;
Lx × Ly cylinder (open along x, periodic around y for Ly ≥ 3; `Ly = 2` is a ladder); d local
dimension; χ the MPS bond dimension; "purification" = the ancilla state |ψ(β)⟩ = e^{−βH/2}|ψ(0)⟩
on 2N MPS sites (`AncillaLayout()`); E, C per site.

-------------------------------------------------------------------------------------------------

## 0. Summary

- **New tools** (`src/twod/`): triangular and honeycomb cylinders and a generic lattice built from
  coordinates and bond lists; tools to count the bonds cut by the MPS ordering and to reorder a
  lattice; and `SwapTEBD()`, a second-order Trotter evolver that uses only two-site gates and
  applies long-range bonds through fermionic swap gates. It is validated against exact evolution
  for spins and fermions, with and without QNs, and in both layouts, and it plugs into
  `Purification` and `METTS`.
- **Evolver choice on cylinders.** For purification at Ly ≥ 3, `SwapTEBD()` is the cheapest
  evolver: 7–18× faster per step than `TDVP()` at the same χ. Core `TEBD()` applies one gate per
  window of 2·range + 1 MPS sites in the ancilla layout: 2.4–4× slower per step than SwapTEBD at
  Ly = 3 (7 sites), 65–140× at Ly = 4 (9 sites; 49–63 s per step at χ = 64–128). For METTS
  (physical layout, Ly + 1 sites) SwapTEBD is 1.3–5× faster than TEBD and 11–13× faster than
  TDVP at Ly = 4–6.
- **Accuracy vs cost.** At equal χ, `TEBD()` and `TDVP()` are 3–5× more accurate than SwapTEBD,
  which also truncates at every swap. At equal accuracy SwapTEBD with a larger χ is still the
  cheapest: for |ΔE|/N = 1e-3 at Ly = 3 it is ≈ 2× faster than TEBD and 4–5× faster than TDVP
  per unit of β (§5.3).
- **Width scaling** (purification, Lx = 4, Ly = 2–6; exact references for the Heisenberg model
  up to Ly = 4 and for free fermions up to Ly = 6, FTLM references for the Heisenberg model at
  Ly = 5, 6). The bond dimension needed for a fixed accuracy grows exponentially with the width,
  χ* ∝ e^{c(β) Ly}. For the 1e-3 target, c ≈ 0.8, 1.15 and 1.25 at β = 0.5, 1 and 2, so χ*
  grows ×2.1–3.5 per unit of width, with nearly the same rates for the Heisenberg model and free
  fermions. This is the area law: S_mid ∝ Ly, and ln χ* grows 4–11× faster than S_mid.
- **Error control without a reference**: the accumulated truncation error Σε is an
  order-of-magnitude estimate of the error of E; extrapolating E linearly in Σε from χ and 2χ
  gives a 2–26× better E and an error bar reliable within a factor 2.5, provided doubling χ
  lowers Σε by ≥ 30 % (§5.2).
- **What runs on this machine** (one run ≤ 6 min at χ = 256, ≤ 2 GB; error of E/N):
  - Ly = 2, 3: down to β = 3–4 at 1e-3;
  - Ly = 4: β = 1–2 at 1e-3 (χ ≤ 512), β = 4 at 1e-2;
  - Ly = 5: β = 0.5 at 1e-3, β = 1 at 1e-2;
  - Ly = 6: β = 0.5 at 1e-2.

  The error of the specific heat is 1–2× that of E at β ≤ 1, but up to 40× at β = 4 (§6).
- **Recommended next steps** (§8):
  1. METTS + SwapTEBD for wide cylinders at low T (χ_METTS ≈ √χ_purif);
  2. a cheaper swap network and Trotter extrapolation;
  3. XTRG/tanTRG benchmarks on cylinders;
  4. width extrapolation and NLCE;
  5. SU(2) symmetry via TensorKit/MPSKit;
  6. a PEPO/PEPS prototype with PEPSKit.jl.

-------------------------------------------------------------------------------------------------

## 1. What is in `src/twod/`

| file | content |
|:--|:--|
| `lattices2d.jl` | `TriangularCylinder(Lx, Ly)`, `HoneycombCylinder(Lx, Ly)` (YC orientation, column-by-column MPS order, ASCII sketches in the docstrings) and `GenericLattice(coords; nn = pairs, …)` for any cluster given by coordinates and bond lists. All lattice models (`Heisenberg`, `TransverseFieldIsing`, `Hubbard`, `SpinlessFermions`) and all methods run on them unchanged. |
| `ordering.jl` | `cut_bonds(lat, kinds)` (bonds crossing each MPS cut), `ordering_cost(lat)` (max/mean cut, max/mean range, swaps), `reorder(lat, perm)` (new MPS ordering of any lattice) and three orderings: `snake_order`, `folded_order` (rings), `rcm_order` (reverse Cuthill–McKee). |
| `swaptebd.jl` (now `src/core/swaptebd.jl`) | `SwapTEBD(; carry = true)`, an `AbstractEvolver`: second-order Trotter with two-site gates only; long-range bonds are made nearest-neighbour by fermionic swap gates and moved back. Works for spins and fermions, QN and non-QN sites, physical and ancilla layouts, and plugs into `Purification(evolver = SwapTEBD())` and `METTS(evolver = SwapTEBD())`. Developed here; moved to core with TEBD and TDVP so that every method can select it. |

Lattice facts (all tested in `test/test_twod.jl`): the periodic triangular cylinder has
(3Lx − 2)Ly nearest-neighbour bonds, coordination 6 in the bulk and bond range Ly + 1; the
honeycomb cylinder (periodic for even Ly ≥ 4) has LxLy + (Lx − 1)Ly/2 bonds and coordination 3.
Models on the new lattices agree with explicitly written `GenericModel`s in ED.

-------------------------------------------------------------------------------------------------

## 2. Why the width is the hard direction

An MPS orders the sites of the lattice along a line. At every MPS bond b the lattice is cut into
A = {1, …, b} and B = {b + 1, …, N}. Two facts fix the cost of a thermal MPS calculation:

**Area law of the thermal state.** For H = Σ h_X with local terms, the mutual information of
the Gibbs state ρ = e^{−βH}/Z between A and B obeys (Wolf, Verstraete, Hastings, Cirac 2008)

    I(A:B) ≤ 2β ‖H_∂‖ ≤ 2β · n_cut · max‖h‖,

where H_∂ is the sum of the terms acting on both sides and n_cut = `cut_bonds(lat)[b]` is the
number of such terms. Kuwahara, Alhambra and Anshu (2021) improved the β-dependence to
I(A:B) = Õ(β^{2/3}) · |∂A| (up to logarithms). Either way, at fixed β the correlations that the
MPS must carry across a cut grow linearly with the number of bonds crossing it.

**From mutual information to bond dimension.** For the purification, the Schmidt rank χ_b of
|ψ(β)⟩ at the cut (physical + ancilla sites on each side) satisfies

    ln χ_b ≥ S_b(ψ(β)) ≥ I(A:B)/2

(monotonicity of the mutual information under tracing out the ancillas; S_b is the entanglement
entropy of the purification, `S_mid` in the tables below). Gibbs states of local Hamiltonians do
have efficient MPO/PEPO approximations at any fixed β (Hastings 2006 in 1D; Molnar, Schuch,
Verstraete, Cirac 2015 in any dimension), but for a cylinder mapped to an MPS the relevant
"boundary" is the cut of the MPS line, which is ≈ Ly bonds long. If the entropy per cut bond is s
(set by β and the model), then S_b ≈ s · Ly, and a fixed truncation error needs χ ≈ e^{κ s Ly}
(κ depends on the shape of the Schmidt spectrum). Hence

    χ needed ∝ e^{c(β) Ly},   cost per step ∝ N · χ³ ∝ Lx Ly e^{3 c(β) Ly}.

§5 measures c(β). Two further remarks:
- At low T the purification approaches |GS⟩_P ⊗ |GS⟩_A, whose entanglement across the cut is
  *twice* the ground-state entanglement (physical and ancilla copies both carry it). A METTS sample
  is a pure state of the physical sites only, with at most about the ground-state entanglement
  (Stoudenmire & White 2010). At low T METTS therefore needs roughly the square root of the
  purification χ, at the price of sampling.
- Fermions with a Fermi surface (free fermions below) violate the ground-state area law by a
  logarithm; at finite T the thermal entropy cuts it off, S_b ~ Ly ln(min(β v_F, Lx)).

-------------------------------------------------------------------------------------------------

## 3. MPS orderings: cuts and ranges

The ordering sets two numbers (`ordering_cost`): the bonds crossing a cut (entanglement, hence
χ) and the range of the bonds along the MPS (gate size for TEBD, swaps for SwapTEBD, MPO bond
dimension D_H for TDVP). Measured for nearest-neighbour bonds, Lx = 8
(`experiments/2d/ordering_table.jl`):

| lattice, ordering | N | bonds | max cut | mean cut | max range | swaps | TEBD window, purif. (MPS sites) | D_H (Heisenberg MPO) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Cylinder(8,2) column-major | 16 | 22 | 3 | 2.40 | 2 | 28 | 5 | 8 |
| Cylinder(8,3) column-major | 24 | 45 | 5 | 4.13 | 3 | 100 | 7 | 11 |
| Cylinder(8,4) column-major | 32 | 60 | 6 | 5.16 | 4 | 200 | 9 | 14 |
| Cylinder(8,4) snake | 32 | 60 | 6 | 5.16 | 7 | 200 | 15 | 14 |
| Cylinder(8,4) row-major (long direction first) | 32 | 60 | 17 | 13.29 | 24 | 704 | 49 | 50 |
| Cylinder(8,4) reverse Cuthill–McKee | 32 | 60 | 8 | 6.00 | 4 | 252 | 9 | 14 |
| Cylinder(8,5) column-major | 40 | 75 | 7 | 6.13 | 5 | 328 | 11 | 17 |
| Cylinder(8,6) column-major | 48 | 90 | 8 | 7.06 | 6 | 484 | 13 | 20 |
| Cylinder(8,8) column-major | 64 | 120 | 10 | 8.89 | 8 | 880 | 17 | 26 |
| TriangularCylinder(8,3) | 24 | 66 | 8 | 6.87 | 4 | 184 | 9 | 11 |
| TriangularCylinder(8,4) | 32 | 88 | 10 | 8.77 | 5 | 368 | 11 | 14 |
| TriangularCylinder(8,6) | 48 | 132 | 14 | 12.43 | 7 | 904 | 15 | 20 |
| HoneycombCylinder(8,4) | 32 | 46 | 5 | 3.35 | 4 | 116 | 9 | 11 |
| HoneycombCylinder(8,6) | 48 | 69 | 6 | 4.38 | 6 | 274 | 13 | 14 |

("swaps" = Σ_bonds 2(range − 1), the swaps of one sweep over all bonds without reuse; a
second-order SwapTEBD step applies each bond twice, and `carry = true` saves about half.)

Lessons:
- **Order along the short direction.** Column-major ordering on a periodic cylinder cuts Ly bonds
  between columns and up to Ly + 2 inside a column; no ordering of a cylinder does better than
  ≈ Ly. Ordering along the long direction (row-major) cuts ≈ 2Lx bonds (17 vs 6 here) and is
  hopeless.
- **Snake ordering** does not reduce the cuts of a periodic cylinder and doubles the longest range;
  it only helps open strips.
- **RCM** (`rcm_order`) minimizes ranges, not cuts. It is useful for irregular clusters given as a
  `GenericLattice` (it finds the short direction by itself), but check `cut_bonds` afterwards.
- **Triangular** cylinders cut ≈ 2Ly bonds (more bonds per column), so they need larger χ than
  square cylinders of the same width; **honeycomb** cylinders cut ≈ Ly.
- The swap count grows ∝ Lx Ly², i.e. per site ∝ Ly.

-------------------------------------------------------------------------------------------------

## 4. Evolvers on wide cylinders: TEBD, SwapTEBD, TDVP

| evolver | how long-range bonds are handled | cost per step | errors |
|:--|:--|:--|:--|
| `TEBD()` (core) | one gate per window of w = range + 1 MPS sites (2·range + 1 with ancillas) | building the gates (QN `exp`, up to C(2w, w) blocks): ≤ 0.4 s for w ≤ 7, < 72 s for w = 9, > 15 min for w = 11, plus a one-time compilation per new w; step: χ² d^{2w} (gate contraction) + χ³ d^{w+1} (re-splitting the window), measured ×2.2–2.5 per extra window site | Trotter O(dβ²) + truncation |
| `SwapTEBD()` (twod) | two-site gates; swap gates bring the sites together and back | ∝ (gates + swaps) · χ³ d³, swaps ∝ Ly per site | Trotter O(dβ²) + truncation at every gate *and swap* |
| `TDVP()` (core) | MPO of H (D_H ≈ 3Ly + 2 for Heisenberg) + global Krylov expansion | ∝ N · χ³ D_H d² · (Krylov iterations) + expansion | projection + truncation; no Trotter error |
| `TDVP(expand = false)` | MPO, no expansion | cheaper, but cannot grow χ from a product state when terms are long-ranged | wrong at small χ (not used for purification) |

### 4.1 SwapTEBD validation (vs exact e^{−TH}|ψ₀⟩, T = 0.4)

Same protocol as the core evolver tests (`test/test_twod.jl`, numbers from the same cases):
ratio = (ln‖·‖ error at τ = 0.05)/(… at τ = 0.025), 4 for a second-order method; 1 − F drops by 16.

| case | 1 − F (τ = 0.05) | 1 − F (τ = 0.025) | ratio | swaps/step carry / no carry |
|:--|--:|--:|--:|--:|
| spinless fermions 3×3 cylinder, t2, QN | 7.2e-7 | 4.5e-8 | 4.01 | 76 / 156 |
| spinless fermions 3×3 cylinder, t2, no QN | 1.1e-6 | 6.8e-8 | 4.00 | 76 / 156 |
| Hubbard triangular ladder, QN | 1.0e-6 | 6.3e-8 | 3.99 | 12 / 16 |
| Heisenberg triangular 3×3, QN | 3.4e-8 | 2.1e-9 | 4.01 | 68 / 108 |
| spinless 2×3 cylinder, ancilla layout, no QN | 7.2e-7 | 4.5e-8 | 4.00 | 98 / 218 |
| Hubbard ring of 3, ancilla layout, QN | 5.3e-7 | 3.3e-8 | 3.99 | 14 / 18 |
| 3-site fermionic term, no QN | 7.8e-10 | 4.9e-11 | 4.00 | 16 / 16 |

The truncation error reported in `info.truncerr` (all SVDs, swaps included) bounds the fidelity
loss: 1 − F = (0.16–0.99) · (Σ√ε)²/2 at χ = 3.

Full purification vs ED (β = 0.5, 1, 2; max errors over β; `experiments/2d/purification_loop.jl`
and `Purification(evolver = SwapTEBD())`, which agree to 1e-15):

| model | evolver | max ΔE, dβ = 0.1 | max ΔE, dβ = 0.05 | time per run |
|:--|:--|--:|--:|--:|
| Heisenberg Cylinder(2,3) | SwapTEBD / TEBD / TDVP | 1.1e-5 / 7.6e-6 / 4e-7 | 3.3e-6 / 2.6e-6 / 3e-7 | 2 s / 7 s / – |
| spinless fermions TriangularCylinder(2,3), V = 1, t2 = 0.3 | SwapTEBD / TDVP / TEBD | 2.4e-4 / 5e-8 / – | 6.0e-5 / 7e-8 / – | 2 s / – / >15 min (QN gate `exp` never finished) |
| Hubbard 2×2, U = 4, μ = 0.5 | SwapTEBD / TEBD / TDVP | 1.8e-4 / 1.2e-4 / 4e-7 | 4.3e-5 / 2.9e-5 / 3e-6 | 5 s / 132 s / 27 s |
| Hubbard 2×2, no QN (explicit fermionic swaps) | SwapTEBD | 1.8e-4 | 4.3e-5 | 52 s |
| free fermions Cylinder(2,4) | SwapTEBD / TDVP | 6.0e-5 / 3.6e-6 | 1.4e-5 / 9e-7 | – |

`METTS(evolver = SwapTEBD())` agrees with ED within its error bars (|z| ≤ 1.7) for Heisenberg
on TriangularCylinder(2,3) and Hubbard 2×2 (grand canonical without QNs, and canonical with QNs).

### 4.2 Cost per step vs width (`experiments/2d/evolver_cost.jl`)

Time per imaginary-time step (τ = 0.05) of the purification of the Heisenberg model on
Cylinder(4, Ly) (2N = 8Ly MPS sites, Sz conserved) at fixed χ: a random QN MPS saturated to χ
is evolved for a few steps, 2 BLAS threads. In parentheses: memory *allocated* per step in GB
(allocation churn, not resident memory); in brackets: swaps per SwapTEBD step (`carry = true`).

| Ly | χ | `SwapTEBD()` | `TDVP()` | `TDVP(expand = false)` | `TEBD()` |
|--:|--:|--:|--:|--:|--:|
| 2 | 64 | 0.07 s (0.1) [74] | 1.20 s (1.0) | 0.56 s (0.5) | 0.11 s (0.1) |
| 2 | 256 | 0.11 s (0.1) | 1.37 s (1.8) | 0.85 s (1.0) | 0.14 s (0.1) |
| 3 | 64 | 0.22 s (0.2) [194] | 2.75 s (3.1) | 0.92 s (1.4) | 0.88 s (0.9) |
| 3 | 128 | 0.58 s (0.3) | 7.69 s (8.4) | 1.74 s (3.2) | 1.51 s (1.3) |
| 3 | 256 | 1.46 s (0.8) | 14.2 s (24) | 3.52 s (8.9) | 3.49 s (2.2) |
| 4 | 64 | 0.34 s (0.3) [362] | 3.98 s (6.2) | 1.95 s (2.4) | 48.7 s (11) |
| 4 | 128 | 0.96 s (0.7) | 17.7 s (19) | 3.55 s (6.6) | 62.8 s (14) |
| 4 | 256 | 4.39 s (1.8) | 29.1 s (63) | 9.90 s (21) | – |
| 5 | 64 | 0.60 s (0.5) [578] | 5.79 s (10) | 2.19 s (3.7) | – |
| 5 | 128 | 1.58 s (1.1) | 26.1 s (33) | 5.54 s (11) | – |
| 5 | 256 | 7.45 s (3.2) | 60.0 s (115) | 16.9 s (36) | – |
| 6 | 64 | 1.06 s (0.7) [842] | 10.2 s (15) | – | – |
| 6 | 128 | 3.22 s (1.6) | 32.0 s (48) | – | – |
| 6 | 256 | 11.6 s (5.0) | – (> 20 min budget) | – | – |

`TDVP()` (core defaults) = a global Krylov expansion (`krylovdim = 2`) followed by one
symmetric two-site TDVP sweep, at every step.

- **SwapTEBD is the cheapest evolver at every width**: 7–18× faster per step than `TDVP()`, and
  2–6× faster (Ly ≥ 3) than TDVP without the Krylov expansion. The latter is not an option for
  purification from β = 0 with long-range bonds (it cannot grow χ), but it shows the price of the
  expansion: 50–80 % of the TDVP time at Ly ≥ 4, and most of its memory churn.
- **Core `TEBD()` is limited by its window gates.** In the ancilla layout its gates act on
  windows of w = 2·range + 1 MPS sites (5, 7, 9, 11, 13 for Ly = 2…6): d^w × d^w QN operators
  with up to C(2w, w) blocks (252, 3432, 48 620 for w = 5, 7, 9), built by a QN `exp` of the
  window Hamiltonian (`tebd_gate_cost.jl`). Building them takes 0.03 s (w = 5) and 0.4 s
  (w = 7) after a one-time compilation of 0.5–2 min per new window size, and < 72 s,
  compilation included, for w = 9; for w = 11 (the triangular spinless-fermion cylinder of
  §4.1) it did not finish in 15 min. The step is the real limit. At Ly = 4 (w = 9) one step at
  χ = 64 (128) takes 49 s (63 s) and allocates 11 GB (14 GB): 140× (65×) the SwapTEBD time and
  12× (3.5×) the TDVP time. Per gate, the time grows ×2.2–2.5 per extra window site (d = 2;
  dense counts: χ² d^{2w} for the gate contraction, χ³ d^{w+1} for re-splitting the window).
  At Ly = 2, 3 TEBD is 1.3–4× slower per step than SwapTEBD (but 3–5× more accurate at fixed χ,
  §5.3). On chains in the physical layout both apply the same nearest-neighbour two-site gates.
- **SwapTEBD cost vs width**: at χ = 256 a step takes 1.5 s (Ly = 3), 4.4 s (4), 7.5 s (5) and
  11.6 s (6) at Lx = 4, while the swaps per step grow ∝ Lx·Ly² (194 → 842). Once χ has to grow
  with Ly (§5), the χ³ factor dominates the width dependence.
- **Memory** is not limiting for SwapTEBD: 5 GB allocated per step at Ly = 6, χ = 256, and a peak
  resident memory of ≈ 2 GB (Julia and ITensors included) for the Ly = 4, χ = 512 runs of §5.
  TDVP allocates 20–40× more per step (Ly ≥ 3; the MPO environments of D_H ≈ 3Ly + 2 and the
  Krylov basis), which also costs time in garbage collection.

**Physical layout (METTS samples).** The same measurement on N = 4Ly MPS sites, where the TEBD
windows have w = Ly + 1 sites (`tebd_gate_cost.jl`; one timed step after a warm-up step):

| Ly | w | χ | `SwapTEBD()` | `TEBD()` | `TDVP()` |
|--:|--:|--:|--:|--:|--:|
| 4 | 5 | 64 | 0.14 s | 0.27 s | 1.84 s |
| 4 | 5 | 128 | 0.18 s | 0.24 s | 2.06 s |
| 5 | 6 | 64 | 0.27 s | 0.77 s | 3.39 s |
| 5 | 6 | 128 | 0.56 s | 1.35 s | 6.31 s |
| 6 | 7 | 64 | 0.45 s | 2.38 s | 5.20 s |
| 6 | 7 | 128 | 1.09 s | 3.99 s | 11.9 s |

SwapTEBD is 1.3–1.9× faster than TEBD at Ly = 4, 2.4–2.9× at Ly = 5 and 3.7–5.3× at Ly = 6,
and 11–13× faster than TDVP at every width. A METTS sample needs a smaller χ than the
purification (§7.1), so χ = 64–128 is the relevant range here.

-------------------------------------------------------------------------------------------------

## 5. Width-scaling study (`experiments/2d/width_scaling.jl`)

**Setup.** Purification on Cylinder(4, Ly) (Ly = 2: ladder; Ly ≥ 3: periodic around y) with
`SwapTEBD()`, dβ = 0.1, cutoff 1e-12, maximal bond dimension χ = 16, 32, 64, 128, 256 (and 512 for
the Heisenberg model at Ly = 4 up to β = 2), U(1) charge conserved. Two models:

- **Heisenberg** (J = 1, Sz conserved); exact references by full ED up to Ly = 4 (65 536 states,
  10 min with `ed_reference.jl`), and finite-temperature Lanczos (FTLM, `FTLM()` from
  `src/ed/`, per Sz block: R random vectors, M Lanczos steps, the K lowest states exactly) for
  Ly = 5 (2^20 states; R = 20, M = 100, K = 4; 2.5 min) and Ly = 6 (2^24 states; R = 6, M = 50,
  K = 2; 13 min, 5.5 GB). The FTLM error bars σ (standard errors over the random vectors) are
  conservative: with the Ly = 5 settings at Ly = 4, FTLM agrees with full ED within
  |ΔE| ≤ 1.5σ and |ΔC| ≤ 0.7σ at all 120 β of the grid (rms 0.4σ and 0.3σ). The cheaper Ly = 6
  settings, checked the same way, agree with full ED at Ly = 4 within 1.2σ (E) and 0.6σ (C),
  and with the Ly = 5 FTLM within 1.4σ and 1.6σ (combined σ);
- **free spinless fermions** (t = 1, μ = 0, V = 0, N conserved): exact references from the
  single-particle spectrum for every width, so errors are exact up to Ly = 6. The MPS calculation
  does not know that V = 0: it carries the same Jordan–Wigner strings around the cylinder and the
  same fermionic swaps as an interacting model, and free fermions are the *harder* case for MPS
  (a Fermi surface: logarithmic violation of the ground-state area law).

Errors are |ΔE|/N and |ΔC|/N against the references (at Ly = 5, 6 for the Heisenberg model they
carry the FTLM σ: σE = 1e-4–7e-4 at Ly = 5, 6); they include the Trotter error of dβ = 0.1, which
sets a floor ≲ 4e-5 for E/N (seen at Ly = 2, where χ = 256 is exact). χ*(ε) is the bond
dimension beyond which the error stays below ε (log–log interpolation between the χ grid points;
`analyze.jl`). Lx = 4 keeps the references affordable (full ED up to 16 spins, FTLM up to 24).
On longer cylinders the middle-cut entanglement keeps growing until Lx/2 exceeds the thermal
correlation length, and Σε grows ∝ Lx, so the χ* below are lower bounds for long cylinders at
low T (representative at high T, where the correlation length is about one lattice spacing).

### 5.1 Bond dimension needed vs width

χ*(|ΔE|/N ≤ 1e-3) [and χ*(|ΔE|/N ≤ 1e-2) in parentheses]; "> 256 (x)" gives the error x at
χ = 256 when the target was not reached (χ ≤ 512 for the Heisenberg model at Ly = 4, β ≤ 2;
Heisenberg Ly = 5, 6 against FTLM, σE ≤ 7e-4):

| model | β | Ly = 2 | Ly = 3 | Ly = 4 | Ly = 5 | Ly = 6 | fit χ*(1e-3) ∝ e^{c Ly} |
|:--|--:|--:|--:|--:|--:|--:|:--|
| Heisenberg | 0.5 | ≤ 16 (≤ 16) | 37 (18) | 85 (34) | 168 (59) | > 256 (2.5e-3) (88) | c = 0.76, ×2.1 (Ly = 3–5) |
| Heisenberg | 1 | 21 (≤ 16) | 69 (37) | 207 (88) | > 256 (6.0e-3) (188) | > 256 (2.1e-2) | c = 1.15, ×3.2 (Ly = 2–4) |
| Heisenberg | 2 | 34 (19) | 152 (67) | 411 (148) | > 256 (2.5e-2) | > 256 (3.4e-2) | c = 1.24, ×3.5 (Ly = 2–4) |
| Heisenberg | 3 | 41 (19) | 235 (86) | > 256 (2.9e-3) (112) | > 256 (2.6e-2) | > 256 (2.1e-2) | c ≈ 1.7 (Ly = 2, 3) |
| Heisenberg | 4 | 41 (18) | > 256 (1.4e-3) (92) | > 256 (2.4e-3) (91) | > 256 (2.3e-2) | > 256 (1.5e-2) | – |
| free fermions | 0.5 | 17 (≤ 16) | 33 (20) | 90 (42) | 202 (82) | > 256 (3.1e-3) (147) | c = 0.84, ×2.3 (Ly = 2–5) |
| free fermions | 1 | 23 (≤ 16) | 74 (36) | 225 (95) | > 256 (7.7e-3) (219) | > 256 (2.1e-2) | c = 1.13, ×3.1 (Ly = 2–4) |
| free fermions | 2 | 40 (23) | 141 (62) | > 256 (4.6e-3) (157) | > 256 (1.9e-2) | > 256 (4.0e-2) | c ≈ 1.3 (Ly = 2, 3) |
| free fermions | 3 | 51 (30) | 171 (70) | > 256 (5.3e-3) (148) | > 256 (1.8e-2) | > 256 (4.3e-2) | c ≈ 1.2 (Ly = 2, 3) |
| free fermions | 4 | 61 (33) | 170 (70) | > 256 (4.2e-3) (115) | > 256 (1.4e-2) | > 256 (4.5e-2) | c ≈ 1.0 (Ly = 2, 3) |

The specific heat needs more: χ*(|ΔC|/N ≤ 1e-2) is 40 (β = 1), 287 (β = 2) and > 256 (β = 4) for
the Heisenberg model at Ly = 4.

Accumulated truncation error Σε (all SVDs from β = 0 to β) and middle-cut entanglement entropy
S_mid of the purification, at χ = 256:

| Ly | Heisenberg β = 0.5 | β = 1 | β = 2 | β = 4 | free fermions β = 0.5 | β = 1 | β = 2 | β = 4 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 1e-10 / 0.16 | 2e-10 / 0.47 | 3e-10 / 0.91 | 4e-10 / 1.11 | 1e-10 / 0.29 | 3e-10 / 0.69 | 5e-10 / 1.29 | 7e-10 / 2.09 |
| 3 | 7e-10 / 0.24 | 3e-7 / 0.68 | 6e-5 / 1.42 | 2e-3 / 1.76 | 7e-10 / 0.42 | 4e-7 / 0.94 | 8e-5 / 1.64 | 1e-3 / 2.38 |
| 4 | 2e-6 / 0.32 | 3e-4 / 0.87 | 4e-3 / 1.44 | 1e-2 / 1.64 | 2e-6 / 0.56 | 4e-4 / 1.26 | 8e-3 / 1.89 | 2e-2 / 1.76 |
| 5 | 6e-5 / 0.39 | 2e-3 / 1.03 | 2e-2 / 1.66 | 6e-2 / 1.96 | 2e-4 / 0.69 | 7e-3 / 1.44 | 3e-2 / 2.01 | 7e-2 / 2.17 |
| 6 | 9e-4 / 0.45 | 1e-2 / 1.07 | 4e-2 / 1.58 | 7e-2 / 1.77 | 8e-4 / 0.81 | 1e-2 / 1.54 | 5e-2 / 1.97 | 1e-1 / 2.31 |

At Ly ≥ 5, S_mid still grows by 3–25 % from χ = 128 to χ = 256: those values are lower bounds.

What the numbers say:

- **χ* grows exponentially with the width**, χ* ∝ e^{c(β) Ly}, with nearly the same rate for the
  two models: for the 1e-3 target c ≈ 0.8 at β = 0.5 (0.76 Heisenberg, 0.84 free fermions),
  ≈ 1.15 at β = 1 and ≈ 1.25 at β = 2, i.e. ×2.1–2.3, ×3.1–3.2 and ×3.5 per unit of width
  (×1.7–2.8 for the 1e-2 target). The cost per step ∝ χ³ therefore grows by ×10–40 per unit of
  width, on top of the ∝ Ly² swaps (§4.2). The fits at β ≥ 2 rest on Ly ≤ 4 (Ly = 2, 3 at
  β = 3, 4): wider cylinders do not reach 1e-3 with χ ≤ 256 there.
- **The entanglement obeys the area law**: at fixed β, S_mid grows linearly with Ly where it is
  converged (free fermions, β = 0.5: 0.29, 0.42, 0.56, 0.69, 0.81 for Ly = 2…6, slope 0.13;
  Heisenberg, β = 0.5: 0.16, 0.24, 0.32, 0.39, 0.45, slope 0.07; Heisenberg, β = 1, Ly ≤ 4:
  slope 0.20). Where Σε ≳ 1e-3 the truncation caps S_mid (e.g. β = 4 at Ly ≥ 4, where S_mid even
  decreases with Ly), so those values are lower bounds.
- **χ* ≫ e^{S_mid}** (e.g. 207 vs e^{0.87} ≈ 2.4 for the Heisenberg model at Ly = 4, β = 1): the
  bond dimension is set by the slowly decaying tail of the Schmidt spectrum. ln χ* grows 4–11
  times faster with Ly than S_mid (the ratio of the slopes c/s), so the exponential growth of χ*
  is the linear growth of S_mid, amplified.
- **Lower T costs more at every width**, and the growth with β is fastest at the largest widths:
  at Ly = 4, χ*(1e-3) doubles from β = 1 to β = 2 (Heisenberg 207 → 411).
- **Σε is an order-of-magnitude proxy for the error.** Over the 216 runs with a reference and
  Σε > 1e-5, |ΔE|/N / Σε has median 1.2 (Heisenberg) and 0.8 (free fermions); 80 % of the runs
  lie within 0.24–4.2, the extremes are 0.08 and 8.2. So χ*(Σε ≤ 1e-3) tracks χ*(|ΔE|/N ≤ 1e-3)
  within a factor of ~2.5 (207 vs 148 and 411 vs 402 for the Heisenberg model at Ly = 4, β = 1
  and 2; but 168 vs 67 at Ly = 5, β = 0.5). The extrapolation in Σε of §5.2 is sharper.

### 5.2 Ly = 5, 6: errors at χ = 256 and truncation-error extrapolation

Heisenberg model against FTLM (σ in parentheses, in units of the last digit), χ = 256:

| Ly | β | E/N (FTLM) | E/N (χ = 256) | error | Σε(256) | Σε(256)/Σε(128) | E_extrap | error of E_extrap |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5 | 0.5 | −0.17687(18) | −0.17668 | 1.9e-4 | 6e-5 | 0.08 | −0.17692 | 5e-5 (< σ) |
| 5 | 1 | −0.3402(7) | −0.3342 | 6.0e-3 | 2e-3 | 0.20 | −0.3375 | 2.7e-3 |
| 5 | 2 | −0.51017(26) | −0.48538 | 2.5e-2 | 2e-2 | 0.53 | −0.50922 | 9.5e-4 |
| 5 | 3 | −0.56005(38) | −0.53454 | 2.6e-2 | 4e-2 | 0.59 | −0.56983 | 9.8e-3 |
| 5 | 4 | −0.57787(24) | −0.55525 | 2.3e-2 | 5e-2 | 0.59 | −0.58953 | 1.2e-2 |
| 6 | 0.5 | −0.17750(9) | −0.17502 | 2.5e-3 | 9e-4 | 0.96 | (−0.273) | (9.5e-2) |
| 6 | 1 | −0.3478(7) | −0.3272 | 2.1e-2 | 1e-2 | 1.44 | – | – |
| 6 | 2 | −0.54766(33) | −0.51325 | 3.4e-2 | 4e-2 | 0.96 | (−1.087) | (5.4e-1) |
| 6 | 3 | −0.60344(63) | −0.58274 | 2.1e-2 | 6e-2 | 0.80 | (−0.662) | (5.9e-2) |
| 6 | 4 | −0.61626(24) | −0.60101 | 1.5e-2 | 7e-2 | 0.73 | (−0.641) | (2.4e-2) |

- **At Ly = 5, χ = 256 reaches 1e-3 only at β = 0.5**; at β ≥ 2 the error is ≈ 2.5e-2 per
  site. The specific heat is much worse: |ΔC|/N = 9e-3 at β = 1, 0.1 at β = 2 and 0.6 at β = 4.
  At Ly = 6, χ = 256 gives 2.5e-3 at β = 0.5 and 1.5–3.4e-2 below.
- **The error is not monotonic in β** (Ly = 6: 3.4e-2 at β = 2, 1.5e-2 at β = 4): imaginary-time
  evolution is partly self-correcting, since e^{−τH} damps the high-energy components introduced
  by earlier truncations. Σε, which only accumulates, overestimates the error at low T.
- **Truncation-error extrapolation.** E/N is close to linear in Σε when the truncation is
  moderate. A straight line through (Σε, E/N) at χ and 2χ gives E_extrap at Σε = 0, and
  |E(2χ) − E_extrap| estimates the error of E(2χ). Tested on all rows with a reference where
  the estimate exceeds 1e-4 (the Trotter floor is ≲ 4e-5) and the true error exceeds 3σ
  (`analyze.jl`, both models, Ly = 3–6):

  | Σε(2χ)/Σε(χ) | rows | true error / estimate | E_extrap better than E(2χ) | gain (min / median / max) |
  |:--|--:|--:|--:|--:|
  | ≤ 0.7 | 25 | 0.66–2.34 | 25 of 25 | 1.7 / 3.5 / 26 (one row 1500) |
  | > 0.7 (Heisenberg Ly = 6) | 4 | 0.03–0.39 | 0 of 4 | 0.03 / 0.06 / 0.6 |

  So when doubling χ reduces Σε by at least 30 %, E_extrap is the better estimate and
  |E(2χ) − E_extrap| is a reliable error bar within a factor 2.5 (best used with a safety factor
  of 2–3). When Σε does not decrease (ratio > 0.7: all Heisenberg rows at Ly = 6), the two χ are
  too far from convergence: the extrapolation then overestimates the error up to 40× and makes E
  worse. Remedy: larger χ, or METTS (§7.1).

### 5.3 Evolver accuracy at fixed χ: SwapTEBD vs TEBD vs TDVP

The Heisenberg model on Cylinder(4, 3) (24 MPS sites) is the widest case where core `TEBD()` is
practical in the ancilla layout (at Ly = 4 a step takes 49–63 s at χ = 64–128, §4.2). We ran
the same purification with each evolver
(`width_scaling.jl heisenberg 3 32,64,128,256 tdvp|tebd 0.1 2`). Each cell gives |ΔE|/N against
ED / Σε / time per step:

| χ | β | `SwapTEBD()` | `TEBD()` | `TDVP()` |
|--:|--:|--:|--:|--:|
| 32 | 1 | 1.6e-2 / 5e-3 / 0.11 s | 5.2e-3 / 3e-4 / 0.57 s | 5.1e-3 / 3e-4 / 1.04 s |
| 32 | 2 | 5.2e-2 / 5e-2 / 0.11 s | 2.1e-2 / 2e-3 / 0.59 s | 2.1e-2 / 2e-3 / 1.24 s |
| 64 | 1 | 1.4e-3 / 4e-4 / 0.23 s | 3.4e-4 / 1e-5 / 0.88 s | 2.7e-4 / 1e-5 / 1.61 s |
| 64 | 2 | 1.1e-2 / 9e-3 / 0.27 s | 3.3e-3 / 2e-4 / 0.81 s | 2.5e-3 / 2e-4 / 1.61 s |
| 128 | 1 | 7.9e-5 / 2e-5 / 0.43 s | 7.3e-6 / 3e-7 / 1.40 s | 2.3e-5 / 5e-7 / 3.58 s |
| 128 | 2 | 1.8e-3 / 1e-3 / 0.43 s | 5.0e-4 / 2e-5 / 1.49 s | 5.2e-4 / 3e-5 / 3.68 s |
| 256 | 0.5 | 1.6e-5 / 7e-10 / 0.58 s | 1.3e-5 / 4e-10 / 1.57 s | 3.6e-7 / 9e-11 / 5.15 s |
| 256 | 1 | 1.2e-5 / 3e-7 / 1.17 s | 1.0e-5 / 6e-9 / 3.04 s | 1.8e-6 / 9e-9 / 10.0 s |
| 256 | 2 | 1.8e-4 / 6e-5 / 1.25 s | 4.9e-5 / 1e-6 / 3.30 s | 4.5e-5 / 2e-6 / 10.4 s |

- **At fixed χ, TEBD and TDVP are equally accurate.** Once truncation dominates, both are 3–5×
  more accurate than SwapTEBD, and their Σε is 20–50× smaller.
- **SwapTEBD loses its accuracy in the swaps.** TEBD has a Trotter error of the same size as
  SwapTEBD: at β = 0.5, χ = 256 the error floors are 1.3e-5 and 1.6e-5, while TDVP, which has
  no Trotter error, gets 4e-7. So the extra error of SwapTEBD comes from its swaps. Every swap
  is an SVD truncated to χ, and a step makes ≈ 4–5 swaps per gate. A site moved through its
  neighbours makes the intermediate bonds carry correlations that the original order does not
  need.
- **At equal cost SwapTEBD still wins.** To reach |ΔE|/N = 1e-3 at β = 2:

  | evolver | χ needed | time per step |
  |:--|--:|--:|
  | SwapTEBD | ≈ 150 | ≈ 0.5 s |
  | TEBD | ≈ 100 | ≈ 1.1 s |
  | TDVP | ≈ 100 | ≈ 2.5 s |

  SwapTEBD is therefore ≈ 2× cheaper than TEBD and 4–5× cheaper than TDVP per unit of β. It
  also has no window gates, the part that stops TEBD at Ly ≥ 4.
- **Cheapest improvement: truncate the swaps less.** For example, keep 2χ inside a swap
  sequence and truncate to χ only after the gate and the swaps back. This should bring Σε close
  to the TEBD values at a moderate cost per swap (plan item 2, §8).
- **Specific heat.** The error in C (not shown) follows the error in E. At β = 2 it is 1–5×
  larger, for all three evolvers.

The figure `experiments/2d/width_scaling.pdf` (source `width_scaling.tex`, data `data/fig_*.dat`;
two `pdflatex` passes for the shared legend) shows (a, b) the error of E/N vs χ at β = 2 for each
width (a: Heisenberg model against full ED up to Ly = 4 and FTLM at Ly = 5, 6; b: free fermions,
exact references; one legend for both, above them), (c) χ*(1e-3) vs Ly, (d) S_mid vs Ly at
β = 0.5 and 1, (e) the time per step at χ = 128 for the four evolvers, (f) Σε at χ = 128 vs Ly
(solid: Heisenberg, dashed/open: free fermions).

-------------------------------------------------------------------------------------------------

## 6. What works now

**Reach of purification + `SwapTEBD()`** on Cylinder(4, Ly) (dβ = 0.1; χ ≤ 256, and χ ≤ 512 for
the Heisenberg model at Ly = 4): the lowest temperature, on the grid β = 0.5, 1, 2, 3, 4, at which
E/N is within ε of the reference (χ* in parentheses; `analyze.jl`, "reach"), and the wall time
of one run from β = 0 to 4 at χ = 256 (2 BLAS threads):

| Ly | Heisenberg, ε = 1e-3 | ε = 1e-2 | free fermions, ε = 1e-3 | ε = 1e-2 | run β = 0 → 4, χ = 256 |
|--:|:--|:--|:--|:--|--:|
| 2 | β = 4 (41) | β = 4 (18) | β = 4 (61) | β = 4 (33) | 4 s |
| 3 | β = 3 (235) | β = 4 (92) | β = 4 (170) | β = 4 (70) | 45–55 s |
| 4 | β = 2 (411) | β = 4 (91) | β = 1 (225) | β = 4 (115) | 2 min (χ = 512 to β = 2: 5 min) |
| 5 | β = 0.5 (168) | β = 1 (188) | β = 0.5 (202) | β = 1 (219) | 3–3.5 min |
| 6 | not at β = 0.5 (2.5e-3) | β = 0.5 (88) | not at β = 0.5 (3.1e-3) | β = 0.5 (147) | 5.5–6 min |

- **Lattices.** `Chain` and `Cylinder` (core), `TriangularCylinder`, `HoneycombCylinder` and
  `GenericLattice` (`src/twod/`); all lattice models and all methods (purification, METTS,
  ED, XTRG) run on them unchanged, checked against ED.
- **Evolver choice.**
  - Purification (ancilla layout) at Ly ≥ 3: `SwapTEBD()`, the cheapest per unit of β at a given
    accuracy (§5.3; 7–18× cheaper per step than `TDVP()`, §4.2). Core `TEBD()` is ≈ 2× more
    expensive at equal accuracy at Ly = 3 and 65–140× slower per step at Ly = 4 (§4.2).
  - METTS (physical layout, windows of Ly + 1 sites): `SwapTEBD()` is 1.3–5× faster per step
    than `TEBD()` and 11–13× faster than `TDVP()` at Ly = 4–6, χ = 64–128 (§4.2), but `TEBD()`
    truncates less; both are fine up to Ly = 6.
  - `TDVP()` where there is no Trotter error to spare, or for long-range terms (where swaps
    become many), and to check the Trotter error of the other two.
- **Error control without a reference** (validated in §5.1–§5.2):
  1. run χ and 2χ and look at Σε (`info.truncerr` accumulated): an order-of-magnitude estimate
     of |ΔE|/N (median ratio ≈ 1, 80 % within 0.24–4.2);
  2. if Σε(2χ)/Σε(χ) ≤ 0.7, extrapolate E linearly in Σε to Σε = 0 and quote
     2–3 × |E(2χ) − E_extrap| as the error bar; otherwise increase χ (or switch to METTS);
  3. halve dβ once: the Trotter error is second order (÷ 4) and is ≲ 4e-5 per site at dβ = 0.1;
  4. where affordable (≤ 24 spins), compare with FTLM (`FTLM()`, `src/ed/ftlm.jl`).
- **Resources.** SwapTEBD runs need ≤ 2 GB of resident memory up to χ = 512 at Ly = 4 (§4.2), so
  several can run side by side; the time is the limit: ∝ χ³ per step, i.e. ×10–40 per unit of
  width at fixed accuracy (§5.1).
- **Caveats.**
  - All widths were measured at Lx = 4. Longer cylinders need larger χ at low T (the middle-cut
    entanglement grows until Lx/2 exceeds the thermal correlation length) and accumulate Σε ∝ Lx.
  - The specific heat is harder than the energy: |ΔC|/|ΔE| ≈ 1–2 at β ≤ 1, 4–8 at β = 2 and
    20–40 at β = 4 (both per site, same runs).
  - The ED references stop at 16 spins (full ED) and 24 spins (FTLM, σE ≲ 7e-4); the
    free-fermion references are exact at any size, but free fermions are not representative of
    interacting fermions in every respect (no interaction-driven correlations).
- **Low T on wide cylinders** (Ly ≥ 4 at β ≥ 2, Ly ≥ 5 at β ≥ 1) is out of reach for the
  purification at χ ≤ 512: use METTS (χ of a sample ≈ √χ_purif) or XTRG/tanTRG (§7, §8).

-------------------------------------------------------------------------------------------------

## 7. Options to go further

Ordered from "small change to this package" to "different software". Gains are estimates unless
they are measured above.

### 7.1 Stay with MPS on cylinders, but cheaper

- **METTS instead of purification at low T.** A METTS sample lives on N sites (not 2N) and has at
  most about the ground-state entanglement, while the purification carries twice that at low T
  (§2). So χ_METTS ≈ √χ_purif, i.e. a step that is ~χ³ = (√χ_purif)³ cheaper, paid for by
  sampling (hundreds of samples, trivially parallel). `METTS(evolver = SwapTEBD())` already works.
  This is the standard route to width-4–6 cylinders (Stoudenmire & White 2010; Bruognolo et al.
  2017; Wietek et al. 2021 for the doped Hubbard model on width-4 cylinders).
- **Purification at high T, METTS at low T.** Purification gives ln Z and S directly and is
  cheapest at high T; METTS is cheapest at low T. Bruognolo et al. (2017) combine purification at
  high T with METTS (and NLCE) at low T.
- **Fewer swaps.** SwapTEBD moves one site per bond. Better swap networks apply a whole column of
  x-bonds with one pass of a column past the next (≈ Ly² swaps per column pair instead of
  ≈ 2Ly² with moving back), or reorder the Trotter sequence so that every swap is reused
  ("carry" already does part of this: it halves the swaps on cylinders). Expected gain: ~2×.
- **Higher-order Trotter or Richardson extrapolation in dβ.** The Trotter error of SwapTEBD at
  dβ = 0.1 is 1e-5–2e-4 per site in E (§4.1). A fourth-order splitting or an extrapolation from
  dβ and dβ/2 removes it at 2–3× the cost, allowing larger steps (fewer truncations).
- **Symmetries.** U(1) charges are already used (Sz, N; `Electron` conserves N↑ and N↓, i.e.
  U(1)×U(1)). Non-abelian SU(2) spin symmetry keeps multiplets instead of states, which reduces
  the effective bond dimension by a factor of a few for spin-1/2 models; it needs a different
  tensor backend: QSpace (Weichselbaum 2012) or TensorKit.jl / MPSKit.jl (Julia; abelian,
  non-abelian and fermionic symmetries). Expected gain: one to two more units of width at fixed
  cost for SU(2)-symmetric models (Heisenberg, Hubbard at μ = 0 field-free). Cost: porting the
  evolvers to another backend.
- **TDVP vs SwapTEBD.** TDVP has no Trotter error and truncates only once per bond per sweep,
  but its step is 7–18× more expensive at the same χ (§4.2) because of the MPO (D_H ≈ 3Ly + 2)
  and the global Krylov expansion. Use TDVP for long-range terms (where swaps become many) and to
  check Trotter errors; SwapTEBD for nearest-neighbour cylinders (§5.3 compares the accuracy at
  fixed χ). A cheaper subspace expansion (e.g. only every few steps, or local 3S expansion) would
  narrow the gap.

### 7.2 Thermal MPO methods: fewer steps, better low-T scaling

- **XTRG** (Chen et al. 2018): ρ(2β) = ρ(β)·ρ(β) with MPOs, so β grows exponentially, with
  log(β) steps and no Trotter error; the MPO is compressed after every product. Very efficient
  at low T on cylinders up to width ~6 for spin models. `XTRG()`
  (`src/methods/xtrg.jl`, `docs/other_methods.md`) runs on these lattices
  unchanged (checked against ED: Heisenberg and spinless fermions on TriangularCylinder(2, 3),
  errors of E and C ~1e-14; Heisenberg on HoneycombCylinder(2, 4) at `maxdim = 200`, ~1e-7).
- **tanTRG** (Li et al. 2023): TDVP for the MPO e^{−βH} in the tangent space. Reported for the
  Hubbard model on cylinders up to width 8 and on a 10×10 lattice; currently the most competitive
  MPO thermal method for wide cylinders. Natural next step after `TDVP()`, since the same
  machinery (TDVP on a vectorized MPO) is used.
- **LTRG** (Li et al. 2011), the Trotter–Suzuki transfer-matrix route for 1D, does not carry over
  to cylinders efficiently (a cylinder is a 1D system with a huge local dimension).

### 7.3 Genuinely 2D tensor networks

- **PEPO / PEPS with ancillas by imaginary-time evolution.** The 2D analogue of purification:
  a PEPS with one ancilla per site, evolved with Trotter gates and truncated by simple or full
  update (Czarnik, Cincio, Dziarmaga 2012; Czarnik & Dziarmaga 2015, two papers;
  Kshetrimayum, Rizzi, Eisert, Orús 2019 for an infinite PEPO annealing algorithm). Area law
  built in: the cost does not grow exponentially with the width, but contracting the network
  (CTMRG/boundary MPS) is approximate and expensive (∝ D^10–D^12). Fermions need fermionic swap
  gates in the network (Corboz, Orús, Bauer, Vidal 2010), the 2D version of what SwapTEBD does.
- **PEPS-METTS** (Sinha, Rams, Dziarmaga 2024): METTS with PEPS samples; samples need small PEPS
  bond dimension at low T.
- **Software.** PEPSKit.jl (QuantumKitHub; infinite PEPS and PEPO, CTMRG, simple/full update,
  imaginary-time evolution including finite temperature, abelian/non-abelian/fermionic
  symmetries; arXiv:2605.19960) on TensorKit.jl. A prototype should live under `experiments/2d/`
  with its own Julia environment (it is a different backend from ITensors).
  [Unverified, recent: StoPEPS.jl (GitHub ThermoTN), stochastic PEPS combining purification at
  high T with Born sampling at low T.]
- **Tensor renormalization group** (TRG, Levin & Nave 2007, and descendants): the partition
  function of a 2D quantum model is a 3D classical network (Trotter direction); TRG-type
  coarse-graining handles 2D quantum thermodynamics directly in the thermodynamic limit, with no
  ancillas and no sampling, but with limited access to correlation functions and to fermions.
- **Tree tensor networks** (Tagliacozzo, Evenbly, Vidal 2009): a tree cuts a 2D lattice of linear
  size L along cuts of length ~L at the top but shorter ones below; for finite clusters (L ≲ 8)
  they can beat MPS, and the purification/METTS machinery carries over unchanged.
- **Neural quantum states** (Carleo & Troyer 2017): variational wavefunctions without an area-law
  restriction; for finite T, purified deep Boltzmann machines (Nomura, Yoshioka, Nori 2021).
  Promising for frustrated 2D models, but the error control is statistical/variational and much
  less systematic than χ-convergence.

### 7.4 Use what the cylinders give

- **Width extrapolation.** Combine Ly = 2, 3, 4 (5, 6) with periodic and open widths; at high T
  the bulk E and C converge exponentially in Ly (correlation length ξ(T) ≪ Ly), so the
  cylinders already give 2D thermodynamics down to T ~ J/2 (Heisenberg) without wider systems.
- **NLCE**: numerical linked-cluster expansions use ED (or MPS) on small clusters, built from
  `GenericLattice` + ED in this package, and converge in the thermodynamic limit down to the
  temperature where ξ(T) exceeds the cluster size (Bruognolo et al. 2017 combine NLCE with
  purification and METTS).

-------------------------------------------------------------------------------------------------

## 8. Prioritized plan

Ordered by (expected gain) / (effort), given the measurements above. Effort in person-days of
development; compute on this machine (2 BLAS threads per process).

| # | item | what it buys | effort | compute to validate |
|--:|:--|:--|:--|:--|
| 1 | **METTS + SwapTEBD on wide cylinders.** Width-scaling study of METTS samples like §5 (χ* of a sample vs Ly at β = 2, 4; samples needed for 1e-3). The evolver choice exists: `evolver = :auto` takes `SwapTEBD()` once the largest Trotter gate exceeds d^w = 64 (METTS) or 128 (purification). | χ ≈ √χ_purif at low T (§2): Ly = 5–6 at β ≥ 2, where purification needs χ ≳ 1000. | 2–3 | ~1 day (sampling is embarrassingly parallel) |
| 2 | **Cheaper SwapTEBD.** Column-sweep swap network (≈ 2× fewer swaps), looser truncation of the swaps (e.g. a larger maxdim inside a swap sequence, final truncation after the gate), fourth-order splitting or Richardson extrapolation in dβ (2–3× larger steps at equal Trotter error). | 2–4× per β-unit; fewer truncations also lower Σtrunc at fixed χ (§5.3). | 3–5 | hours (tests of §4.1 + one width run) |
| 3 | **XTRG / tanTRG benchmark on cylinders.** Run `XTRG()` (exists) on the §5 cases with the same references; add tanTRG (TDVP of the MPO e^{−βH/2}, reusing the core TDVP machinery). | log(β) steps, no Trotter error; tanTRG is the published route to width 6–8 Hubbard cylinders. | 1 (XTRG) + 5–10 (tanTRG) | 1 day |
| 4 | **Width extrapolation and NLCE.** Fit E(Ly), C(Ly) for Ly = 2…6 (periodic and open widths) and build NLCE clusters from `GenericLattice` + ED/MPS. | 2D thermodynamic limit at T ≳ J/2 from what already runs. | 3–5 | hours |
| 5 | **SU(2) symmetry** via TensorKit.jl/MPSKit.jl (port the purification/METTS loops; fermionic and non-abelian symmetries are native there). | ~1 more unit of width at fixed cost for SU(2)-symmetric models. | 10–20 | days |
| 6 | **PEPO/PEPS prototype** with PEPSKit.jl in its own environment under `experiments/2d/peps/` (purified PEPS by imaginary-time evolution, simple then full update, CTMRG), compared with the width-extrapolated cylinders of item 4 for the square-lattice Heisenberg model. | infinite 2D lattices without the e^{c Ly} wall; fermions need fermionic PEPS. | 10–20 | days |

Not recommended: wider TEBD windows (the time per gate grows ×2.2–2.5 per extra window site: a
step takes 49–63 s at Ly = 4 in the ancilla layout, and the gates of w ≥ 11 cannot even be built,
§4.2); row-major or snake orderings of periodic cylinders (§3); TDVP without expansion for
purification (cannot grow χ).

-------------------------------------------------------------------------------------------------

## 9. Reproducing the measurements

All commands from the package root, with `export OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1`;
each run takes ≤ 20 min, results are appended to `experiments/2d/data/` (delete a `.dat` file to
start it afresh).

```sh
julia --project=. experiments/2d/ordering_table.jl                       # §3 table (seconds)
julia --project=. experiments/2d/evolver_cost.jl heisenberg ancilla 2,3,4,5,6 64,128,256 1200
FTMPS_TEBD_MAXWINDOW=9 \
  julia --project=. experiments/2d/evolver_cost.jl heisenberg ancilla 4 64,128 1100 TEBD  # 9-site gates
julia --project=. experiments/2d/tebd_gate_cost.jl > experiments/2d/data/tebd_gate_cost.out  # §4.2
julia --project=. experiments/2d/ed_reference.jl heisenberg 2,3,4             # Ly = 4: ≈ 10 min
julia --project=. experiments/2d/ed_reference.jl freefermion 2,3,4,5,6
julia --project=. experiments/2d/ed_reference.jl heisenberg 4,5 ftlm 20 100 4   # FTLM, 3 min
julia --project=. experiments/2d/ed_reference.jl heisenberg 6 ftlm 6 50 2       # 13 min, 5.5 GB
julia --project=. experiments/2d/width_scaling.jl heisenberg 2,3,4 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl heisenberg 4 512 swaptebd 0.1 2
julia --project=. experiments/2d/width_scaling.jl heisenberg 5 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl heisenberg 6 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl freefermion 2,3,4 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl freefermion 5 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl freefermion 6 16,32,64,128,256
julia --project=. experiments/2d/width_scaling.jl heisenberg 3 32,64,128,256 tdvp 0.1 2
julia --project=. experiments/2d/width_scaling.jl heisenberg 3 32,64,128,256 tebd 0.1 2
julia --project=. experiments/2d/analyze.jl          # tables of §4–§6, fig_*.dat (no package load)
cd experiments/2d && pdflatex width_scaling.tex && pdflatex width_scaling.tex   # the figure
```

The FTLM runs write `ref_heisenberg_ftlm_Lx4_Ly<Ly>.dat` (the Ly = 4 file is used only to
validate FTLM against full ED, §5). The figure needs two pdflatex passes (shared legend).

`purification_loop.jl` is the minimal purification loop shared by the experiments (β = 0 state,
`propagator`/`evolve_step`, E, C, the middle-cut entropy, χ and the time per step); it agrees
with `Purification(evolver = …)` of the package to 1e-15.

-------------------------------------------------------------------------------------------------

## 10. References

All verified by a web search (journal, volume, page, year) unless marked otherwise.

Area laws and existence of efficient thermal tensor networks
- M. M. Wolf, F. Verstraete, M. B. Hastings, J. I. Cirac, *Area laws in quantum systems: mutual
  information and correlations*, Phys. Rev. Lett. 100, 070502 (2008).
- T. Kuwahara, Á. M. Alhambra, A. Anshu, *Improved thermal area law and quasilinear time
  algorithm for quantum Gibbs states*, Phys. Rev. X 11, 011047 (2021).
- M. B. Hastings, *Solving gapped Hamiltonians locally*, Phys. Rev. B 73, 085115 (2006).
- A. Molnar, N. Schuch, F. Verstraete, J. I. Cirac, *Approximating Gibbs states of local
  Hamiltonians efficiently with projected entangled pair states*, Phys. Rev. B 91, 045138 (2015).

MPS methods (purification, METTS, time evolution)
- F. Verstraete, J. J. García-Ripoll, J. I. Cirac, *Matrix product density operators: simulation of
  finite-temperature and dissipative systems*, Phys. Rev. Lett. 93, 207204 (2004).
- M. Zwolak, G. Vidal, *Mixed-state dynamics in one-dimensional quantum lattice systems*, Phys.
  Rev. Lett. 93, 207205 (2004).
- A. E. Feiguin, S. R. White, *Finite-temperature density matrix renormalization using an
  enlarged Hilbert space*, Phys. Rev. B 72, 220401(R) (2005).
- E. M. Stoudenmire, S. R. White, *Minimally entangled typical thermal state algorithms*, New J.
  Phys. 12, 055026 (2010).
- E. M. Stoudenmire, S. R. White, *Studying two-dimensional systems with the density matrix
  renormalization group*, Annu. Rev. Condens. Matter Phys. 3, 111 (2012).
- S. Paeckel, T. Köhler, A. Swoboda, S. R. Manmana, U. Schollwöck, C. Hubig, *Time-evolution
  methods for matrix-product states*, Ann. Phys. 411, 167998 (2019).
- M. Yang, S. R. White, *Time-dependent variational principle with ancillary Krylov subspace*,
  Phys. Rev. B 102, 094315 (2020).
- B. Bruognolo, Z. Zhu, S. R. White, E. M. Stoudenmire, *Matrix product state techniques for
  two-dimensional systems at finite temperature*, arXiv:1705.05578 (2017).
- A. Wietek, Y.-Y. He, S. R. White, A. Georges, E. M. Stoudenmire, *Stripes, antiferromagnetism,
  and the pseudogap in the doped Hubbard model at finite temperature*, Phys. Rev. X 11, 031007
  (2021).

Thermal MPO / renormalization-group methods
- B.-B. Chen, L. Chen, Z. Chen, W. Li, A. Weichselbaum, *Exponential thermal tensor network
  approach for quantum lattice models*, Phys. Rev. X 8, 031082 (2018) (XTRG).
- Q. Li, Y. Gao, Y.-Y. He, Y. Qi, B.-B. Chen, W. Li, *Tangent space approach for thermal tensor
  network simulations of the 2D Hubbard model*, Phys. Rev. Lett. 130, 226502 (2023) (tanTRG).
- W. Li, S.-J. Ran, S.-S. Gong, Y. Zhao, B. Xi, F. Ye, G. Su, *Linearized tensor renormalization
  group algorithm for the calculation of thermodynamic properties of quantum lattice models*,
  Phys. Rev. Lett. 106, 127202 (2011) (LTRG).
- M. Levin, C. P. Nave, *Tensor renormalization group approach to two-dimensional classical
  lattice models*, Phys. Rev. Lett. 99, 120601 (2007) (TRG).

PEPS / PEPO at finite temperature, fermionic PEPS, symmetric tensors
- P. Czarnik, L. Cincio, J. Dziarmaga, *Projected entangled pair states at finite temperature:
  imaginary time evolution with ancillas*, Phys. Rev. B 86, 245101 (2012).
- P. Czarnik, J. Dziarmaga, *Projected entangled pair states at finite temperature: Iterative
  self-consistent bond renormalization for exact imaginary time evolution*, Phys. Rev. B 92,
  035120 (2015).
- P. Czarnik, J. Dziarmaga, *Variational approach to projected entangled pair states at finite
  temperature*, Phys. Rev. B 92, 035152 (2015).
- A. Kshetrimayum, M. Rizzi, J. Eisert, R. Orús, *Tensor network annealing algorithm for
  two-dimensional thermal states*, Phys. Rev. Lett. 122, 070502 (2019).
- A. Sinha, M. M. Rams, J. Dziarmaga, *Efficient representation of minimally entangled typical
  thermal states in two dimensions via projected entangled pair states*, Phys. Rev. B 109, 045136
  (2024).
- P. Corboz, R. Orús, B. Bauer, G. Vidal, *Simulation of strongly correlated fermions in two
  spatial dimensions with fermionic projected entangled-pair states*, Phys. Rev. B 81, 165104
  (2010).
- A. Weichselbaum, *Non-abelian symmetries in tensor networks: A quantum symmetry space
  approach*, Ann. Phys. 327, 2972 (2012).
- PEPSKit.jl: *A Julia package for projected entangled-pair state simulations*, arXiv:2605.19960;
  TensorKit.jl and MPSKit.jl (github.com/QuantumKitHub).
- StoPEPS.jl (github.com/ThermoTN/StoPEPS.jl): README only; the accompanying paper was not checked
  (unverified).

Other 2D ansätze
- L. Tagliacozzo, G. Evenbly, G. Vidal, *Simulation of two-dimensional quantum systems using a
  tree tensor network that exploits the entropic area law*, Phys. Rev. B 80, 235127 (2009).
- G. Carleo, M. Troyer, *Solving the quantum many-body problem with artificial neural networks*,
  Science 355, 602 (2017).
- Y. Nomura, N. Yoshioka, F. Nori, *Purifying deep Boltzmann machines for thermal quantum states*,
  Phys. Rev. Lett. 127, 060601 (2021).

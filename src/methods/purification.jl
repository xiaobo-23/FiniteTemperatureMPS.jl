# Purification: finite-temperature MPS by imaginary-time evolution of a thermofield double.
#
# ── What it computes ─────────────────────────────────────────────────────────────────────────
# For a model H on L sites (chain, ladder, cylinder; spins or fermions) and an ensemble with
# projector Π (Π = 1 grand-canonically, Π = projector onto a symmetry sector canonically):
#
#     Z(β) = Tr(Π e^{-βH}),     ⟨O⟩_β = Tr(Π O e^{-βH}) / Z(β),
#
# hence the energy, any observable, the specific heat, the entropy and ln Z, at every requested
# β, with one deterministic MPS calculation (no sampling).
#
# ── Idea: a mixed state is part of a pure state ──────────────────────────────────────────────
# Double the system: every physical site P_j gets an ancilla A_j with the same local states.
# Start from a pure state |ψ₀⟩ of P ⊗ A whose reduced state on P is maximally mixed in the
# ensemble, and evolve it in imaginary time with H acting on P only:
#
#     Tr_A |ψ₀⟩⟨ψ₀| = Π / D,     D = Tr Π  (number of states in the ensemble),              (1)
#     |ψ(β)⟩ = e^{-βH/2} |ψ₀⟩    (e^{-βH/2} means e^{-βH/2} ⊗ 1_A).                        (2)
#
# Why this gives the thermal state: e^{-βH/2} does not act on A, so it can be pulled out of the
# partial trace, and H commutes with Π (it conserves the particle numbers), so
#
#     Tr_A |ψ(β)⟩⟨ψ(β)| = e^{-βH/2} (Tr_A |ψ₀⟩⟨ψ₀|) e^{-βH/2} = e^{-βH/2} Π e^{-βH/2} / D
#                       = Π e^{-βH} / D.
#
# Hence, for any operator O on P (taking the trace over P of the line above times O),
#
#     ⟨ψ(β)|O|ψ(β)⟩ = Tr(Π O e^{-βH}) / D,     ⟨ψ(β)|ψ(β)⟩ = Z(β) / D,
#     ⟨O⟩_β = ⟨ψ(β)|O|ψ(β)⟩ / ⟨ψ(β)|ψ(β)⟩:                                                    (3)
#
# a thermal average is an ordinary MPS expectation value. |ψ(β)⟩ is the thermofield double state
# (up to a unitary on A); it is a pure state of 2L sites, stored as an MPS in the core
# `AncillaLayout()` P₁ A₁ P₂ A₂ … (physical site j is MPS site 2j-1, its ancilla 2j). All
# `Term`s (Hamiltonian, gates, observables) are mapped with `sitemap(AncillaLayout())`, so they
# act on the P sites; ancillas carry identities, or Jordan–Wigner strings inside fermionic terms.
#
# ── ln Z from the norms, and the other columns ────────────────────────────────────────────────
# β grows in steps Δβ. Each step applies e^{-ΔβH/2} and normalizes:
#
#     |ψ_{n+1}⟩ = e^{-ΔβH/2}|ψ_n⟩ / ‖e^{-ΔβH/2}|ψ_n⟩‖,     ‖ψ₀‖ = 1.
#
# With (3), ⟨ψ(β)|ψ(β)⟩ = Z/D is the product of the squared norms, so
#
#     ln Z(β) = ln D + 2 Σ_{steps} ln‖e^{-ΔβH/2}|ψ_n⟩‖.                                        (4)
#
# On the normalized state: E = ⟨H⟩, the observables ⟨O⟩, the specific heat
# C = β²(⟨H²⟩ - ⟨H⟩²) with ⟨H²⟩ = ‖H|ψ⟩‖² contracted exactly (core `expectation_squared`), and the
# entropy S = ln Z + βE. All columns are reported per site.
#
# ── The β = 0 state ───────────────────────────────────────────────────────────────────────────
# Every ensemble uses a "copy state". Let S be the set of product configurations x = (x₁ … x_L)
# of the ensemble (all d^L of them, or those of one sector), and f a permutation of the d local
# states, applied site by site:
#
#     |ψ₀⟩ = D^{-1/2} Σ_{x∈S} |x⟩_P ⊗ |f(x)⟩_A.                                                  (5)
#
# For an ancilla basis state a, ⟨a|_A|ψ₀⟩ = D^{-1/2}|f⁻¹(a)⟩_P if f⁻¹(a) ∈ S, else 0. Hence
# Tr_A |ψ₀⟩⟨ψ₀| = Σ_a ⟨a|ψ₀⟩⟨ψ₀|a⟩ = D^{-1} Σ_{x∈S} |x⟩⟨x| = Π/D, which is (1), for any f.
# f is chosen so that |ψ₀⟩ has definite quantum numbers (QNs):
# * Grand canonical (S = all states): f(s) = s̄ = d+1-s, the particle–hole or spin-flip partner
#   for "S=1/2", "S=1", "Electron" and "Fermion". q(s) + q(s̄) is the same for every s and every
#   charge q, so P + A has a definite total charge (one QN name per charge, shared by P and A).
#   |ψ₀⟩ = ⊗_j d^{-1/2} Σ_s |s⟩_{P_j}|s̄⟩_{A_j} is a product of pairs: bond dimension d inside a
#   pair, 1 between pairs.
# * Canonical (S = one sector): f = identity, the ancilla copies the configuration:
#   |ψ₀⟩ ∝ Π_sector ⊗_j Σ_s |s⟩_{P_j}|s⟩_{A_j}. The ancillas carry the copied charges under their
#   own QN name ("N_A" for "N"; several are packed into one, e.g. "NupNdn_A"), so the physical
#   and the ancilla totals are both definite.
# * Partial sector (e.g. only Nup fixed for the Hubbard model): f copies the fixed charges (own
#   names on A) and flips the free ones (shared names): Electron with Nup fixed: Emp↔Dn, Up↔UpDn.
# f is found generically from `local_charges`. If no such f exists for a site type, only the
# fixed charges are used as QNs, with a warning. QN values are charges in units of 1/2.
#
# Why the copied charges need their own QN names (sector protection): H acts on P and conserves
# the physical charges, so the exact |ψ(β)⟩ stays in the sector. With one shared name only P + A
# would be conserved, and a truncation (or round-off) could move weight to other physical sectors
# with compensating ancilla charges. (For real H, |ψ(β)⟩ is symmetric under P ↔ A, so a bond's
# blocks (N_P, N_A) = (a, b) and (b, a) have equal Schmidt values; an SVD may rotate within such a
# degenerate pair and then cut it.) Relative to the sector, that weight grows as e^{β(E_in-E_out)}:
# harmless if the sector holds the global ground state (Heisenberg at Sz = 0, Hubbard at half
# filling and μ = 0), fatal otherwise. Example: spinless fermions with V = 2 on a 4×3 cylinder at
# N = 6 (benchmark B7) with a shared name: the density drifted from 1/2 to 0.33 by β = 8, and E/L
# fell below the sector's ground-state energy. With separate names the block structure forbids
# any leak, for every evolver. Runs without QNs (`conserve_qns = false`, or terms that do not
# conserve the charges) have no such protection: there, check that the charge columns of a
# canonical run (e.g. "density") stay exact.
#
# The MPS (5) is built exactly from the charge-counting automaton of S (core
# `sector_prefix_charges`): the bond after A_j carries the charge c_j of x₁ … x_j, the bond
# after P_j carries the pair (c_{j-1}, x_j); the transitions are c → (c, s) on P_j if c + q(s)
# is allowed, and (c, s) → c + q(s) on A_j with ancilla state f(s). All nonzero elements are 1
# and the norm² is the number of paths, D (checked against `sector_dimension`). With QN sites the
# QN of a bond state is the accumulated QN of the sites along any path to it (as in ITensorMPS
# `productMPS`); checking that it does not depend on the path verifies that |ψ₀⟩ is definite.
# The bond dimension is at most d × (number of partial charges): small. Nothing in (5) depends
# on the lattice: chains, periodic chains, ladders and cylinders only differ through H.
#
# An equivalent construction of the canonical state is Π_σ(Σ_j c†_{P_jσ} c†_{A_jσ})^{N_σ}|0⟩ (or
# with S⁺_{P_j}S⁺_{A_j} pairs for spins): it is the copy state with f = identity up to a sign ε(x)
# from reordering the fermion operators, a diagonal unitary on A that leaves Tr_A unchanged
# (cross-checked in test/test_purification.jl).
#
# Fermions: OpSum puts Jordan–Wigner strings on every MPS site between two fermionic operators,
# ancillas included, also for long-range terms (cylinder wraps, periodic chains). An even
# physical operator O then acts as V†(O_P ⊗ 1_A)V, where V is the diagonal sign ε(x,a) = ±1 of
# reordering P₁A₁P₂A₂… into P₁…P_L A₁…A_L. Since ψ₀(x,a) ≠ 0 only for a = f(x), and H never
# changes the ancilla configuration, V acts on every |ψ(β)⟩ as a diagonal sign W on P alone:
# the reduced state becomes W Π e^{-βH} W†/D with W commuting with every diagonal operator; all
# averages of even operators are unchanged. Validated against ED with and without QNs in the tests.
#
# ── Evolvers: how e^{-ΔβH/2} is applied ──────────────────────────────────────────────────────
# Through the core evolver interface (`propagator`, `evolve_step`, keyword `evolver`):
# * `TEBD()`: second-order Trotter gates, one per window of terms with the same leftmost site.
#   A gate spans the term's full range of MPS sites, ancillas included: w = 2·range + 1 sites, a
#   d^w × d^w matrix (spin chain 2³, Hubbard chain 4³, spin ladder 2⁵, Hubbard ladder 4⁵, spin
#   Ly = 3 cylinder 2⁷, Ly = 4: 2⁹; periodic chain: w = 2L - 1).
# * `SwapTEBD()`: the same second-order Trotter splitting with one two-site gate per bond;
#   distant sites are brought next to each other by swap gates (with the fermionic sign) and
#   moved back. Gates stay d² × d² whatever the range, but every swap is an SVD that truncates.
# * `TDVP()`: two-site TDVP with the MPO of H (identity on the ancillas), after a global Krylov
#   basis expansion. Any range, no Trotter error (step error ≈ 20–100× smaller than TEBD at the
#   same Δβ), but 5–20× slower per step; once χ reaches maxdim its projection error is not part
#   of the reported discarded weight (Hubbard 3 × 2 ladder at χ = 256: Σε 1e-3, |ΔE| 1e-2).
# * `:auto` (default): TEBD if the largest gate has d^w ≤ 128 = 2⁷, else SwapTEBD. Measured on
#   this machine (seconds per step after compilation, QN sites, load ≈ 8; errors vs ED):
#   - d^w ≤ 128: TEBD is 2–20× faster than TDVP at χ = 128 (spin chain 0.04 s vs 0.78 s;
#     Hubbard chain 0.45 vs 7.0; spin ladder 0.10 vs 0.74; spinless chain with t2 0.18 vs 1.6)
#     and, at d^w = 128, 2× slower than SwapTEBD but with ~70× less discarded weight: Heisenberg
#     4 × 3 cylinder, Sz = 0, χ = 256, dβ = 0.1, β ≤ 1: TEBD 3.1 s, Σε 1e-6, |ΔE| 4e-5;
#     SwapTEBD 1.7 s, Σε 9e-5, |ΔE| 2e-4 (truncation-limited: 3e-4 at dβ = 0.05); TDVP 9.5 s,
#     |ΔE| 5e-5. (7-site TEBD windows compile once for ≈ 2–3 min.)
#   - d^w > 128: TEBD gates become impractical (Ly = 4 spin cylinder, 2⁹: 63 s per step at
#     χ = 128 vs 0.96 s for SwapTEBD, docs/2D_ROADMAP.md §4), and SwapTEBD is 6–17× faster per
#     step than TDVP: Hubbard 3 × 2 ladder (χ = 256) 0.9 vs 15 s; periodic Heisenberg L = 10
#     (χ = 256) 0.26 vs 3.3 s, |ΔE| 7e-6 for both; spinless 3 × 3 cylinder with t2 (χ ≈ 370)
#     0.6 vs 3.6 s, |ΔE| 8e-5 vs 1e-6 at dβ = 0.1, 1e-5 after Richardson extrapolation.
#   So: chains, spin and spinless ladders, Ly = 3 spin/spinless cylinders without diagonal bonds
#   → TEBD; Hubbard ladders, Ly ≥ 4, periodic chains, diagonal or longer-range terms → SwapTEBD.
#   Choose `TDVP()` explicitly for the smallest step error per Δβ. `meta["evolver"]` records the
#   evolver and `meta["evolver_rule"]` why it was chosen.
#
# ── Errors and their control ─────────────────────────────────────────────────────────────────
# The method has exactly two approximations (the β = 0 state and (3)–(4) are exact):
# 1. Step error: every evolver is second order, error ∝ Δβ² in every column at fixed β.
#    TEBD, SwapTEBD: the symmetric Trotter step is G = e^{-Δβ H_eff/2} with H_eff = H + O(Δβ²)
#    (G is Hermitian and positive), so the run is exactly a thermal state of H_eff. TDVP
#    (symmetric sweep) has a much smaller coefficient in our tests (≈ 20–100× at the same Δβ;
#    SwapTEBD's equals TEBD's on open chains, same splitting, and is ≈ 1.5× larger on the
#    Hubbard 2 × 2 ladder, where H is split into more factors). Check: run with Δβ and
#    Δβ/2; the change drops by ≈ 4 when Δβ halves again (if the truncation error is
#    smaller); `richardson(run_Δβ, run_Δβ/2)` removes the leading term and its correction
#    estimates the remaining error of the Δβ/2 run. This needs every step halved exactly: true
#    when every β is a multiple of Δβ, else use `cool_to!(…; substeps = 2)`.
#    [`convergence_check`](@ref) does all this.
# 2. Truncation (cutoff, maxdim): each SVD (SwapTEBD: swaps included) discards a weight ε, a part
#    of the state of norm √ε orthogonal to what is kept. `meta["truncerr"]` reports Σε
#    accumulated up to each β (TDVP: without the projection error once χ = maxdim), and
#    `meta["infidelity_estimate"]` the estimate 1 - F ≲ ½(Σ_steps √ε_step)² for the normalized
#    state. ln Z drops by ε at once (the norm), but averages, and through the later norms ln Z,
#    change by O(√ε) per truncation: |ψ(β)⟩ is not an eigenstate, so there is no variational
#    protection, and Σε is a diagnostic, not an error bar. The errors are far below the bound
#    ‖O‖ Σ√ε but far above Σε: while χ < maxdim, every column has an accuracy floor of
#    ≈ 1–4 √cutoff (E) to ≈ 2–20 √cutoff (C, S, ln Z) that dβ → 0 or Richardson cannot remove
#    (Heisenberg and spinless-fermion chains, L = 12, β ≤ 8: Richardson |ΔE/L| ≈ 3e-5, 2e-6,
#    1.3e-7, 1.3e-8 for cutoff 1e-10, 1e-12, 1e-14, 1e-16; numbers in the `Purification`
#    docstring). Hence cutoff ≲ (target accuracy)². Check: repeat with maxdim doubled and cutoff
#    100× smaller (or, cheaper and conservative, maxdim halved and cutoff 100× larger);
#    [`convergence_check`](@ref) does it (for S = ln Z/L + βE, whose two parts can cancel in such
#    a change, it adds their estimates).
# In a canonical run, approximations could also leak weight out of the sector (see "The β = 0
# state"); QNs forbid it, and `meta["sector_leak"]` reports ⟨(Q - Q₀)²⟩, a bound on the leaked
# weight, at every β (needed only for runs without QNs).
# Independent internal checks ([`consistency_check`](@ref) on a fine β grid): ln Z from the norms
# and E from the state satisfy E = -d(ln Z)/dβ; C from ⟨H²⟩ satisfies C = -β² dE/dβ; S ≥ 0; and
# exactly at β = 0: ln Z = ln D, E = Tr(ΠH)/D.
#
# ── Cost ─────────────────────────────────────────────────────────────────────────────────────
# The MPS has 2L sites. A TEBD gate costs ~χ³ d^{w+1} (plus χ² d^{2w} to apply it), a SwapTEBD
# gate or swap ~χ³ d³ (≈ 2(r - 1) swaps for a bond of MPS range r, fewer with `carry`), a TDVP
# bond update ~χ³ d² w_H (w_H: MPO bond dimension of H, which grows ∝ Ly); memory ~χ² d^w
# (TEBD), χ² d² (SwapTEBD) or χ² d² w_H (TDVP).
# χ grows with β from 1 at β = 0: at low T, |ψ(β)⟩ → |GS⟩_P ⊗ |GS'⟩_A, so χ → χ_GS², the square
# of the ground-state bond dimension (two copies interleaved). At fixed accuracy, χ_GS grows
# exponentially with the cylinder circumference Ly (area law); hence purification is cheap on
# chains and ladders and becomes expensive for Ly ≥ 4 at low T (METTS needs only χ_GS).
# Intermediate temperatures are cheap: the thermal state has area-law mutual information.
#
# ── Reuse by other methods ───────────────────────────────────────────────────────────────────
# * `infinite_temperature_mps(sitetype, L, ensemble)` returns D^{-1/2} Σ_x |x⟩|f(x)⟩. Storing a
#   density matrix as |ρ⟩⟩ = Σ ρ_{xy} |x⟩_P |f(y)⟩_A, this state is |Π⟩⟩/√D, the normalized
#   maximally mixed state of the ensemble: the initial state of a Lindblad evolution, and its
#   trace vector, Tr(Πρ) = √D ⟨ψ₀|ρ⟩⟩. `ancilla_map` gives f, needed to act on the bra side:
#   ρ ↦ ρB is 1 ⊗ P_f Bᵀ P_fᵀ, with the permutation P_f|y⟩ = |f(y)⟩ (bosonic sites).
# * `PurifiedState` with `cool_to!` is the evolution template: any `AbstractEvolver` on the same
#   sites with `sitemap(AncillaLayout())`. A propagator with tau = im*dt gives real-time steps,
#   e.g. for dynamical correlations at finite β (start from `copy(ps)`).

export Purification, PurifiedState, infinite_temperature_mps, infinite_temperature_state,
    cool!, cool_to!, thermodynamics, convergence_check

# Physical site j ↦ MPS site 2j-1.
const _PURIF_SITEMAP = sitemap(AncillaLayout())

# The `:auto` evolver rule: TEBD if every Trotter gate is at most a 128 × 128 matrix (d^w ≤ 2⁷
# for a gate on w MPS sites, ancillas included), SwapTEBD otherwise. See the header for the
# timings.
const _PURIF_TEBD_MAX_GATE = 128

# ---------------------------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------------------------

"""
    Purification(; dbeta = 0.05, cutoff = 1e-12, maxdim = 500, evolver = :auto,
                 specific_heat = true, conserve_qns = true, verbose = false) <: ThermalMethod
    Purification(dbeta, cutoff, maxdim; kwargs...)

Finite-temperature MPS by purification (thermofield double). Each site gets an ancilla; the
β = 0 state satisfies `Tr_A |ψ₀⟩⟨ψ₀| = Π/D` (`Π`: ensemble projector, `D = Tr Π`); it is evolved
in imaginary time, `|ψ(β)⟩ = e^{-βH/2}|ψ₀⟩`, so that `⟨ψ(β)|O|ψ(β)⟩/⟨ψ(β)|ψ(β)⟩ = ⟨O⟩_β`, and
`ln Z` follows from the accumulated norms. The header of `src/methods/purification.jl` explains
the method, its errors and its cost.

# Parameters
- `dbeta`: largest β step (steps are shortened to land exactly on every requested β). The step
  error of every column is `∝ dbeta²`: halving every step divides it by ≈ 4 (see
  [`convergence_check`](@ref)).
- `cutoff`, `maxdim`: SVD truncation (discarded weight per SVD; largest bond dimension). The
  discarded weight is reported in `meta["truncerr"]`. **Accuracy floor ≈ √cutoff:** averages
  are first order in the discarded amplitude √ε (a thermal purification is not an eigenstate:
  no variational protection), so while χ < maxdim the error levels off at ≈ 1–4 √cutoff in E
  and ≈ 2–20 √cutoff in C, S, ln Z, whatever dβ or Richardson extrapolation do. Heisenberg
  chain L = 12, Sz = 0, β ≤ 8, Richardson of dβ = 0.1/0.05: max |ΔE/L| = 3.7e-5, 2.0e-6,
  1.3e-7, 1.2e-8 and max |ΔC/L| = 1.9e-4, 1.1e-5, 7.8e-7, 5.8e-8 for cutoff = 1e-10, 1e-12,
  1e-14, 1e-16 (χ at β = 8: 84, 154, 264, 408; spinless fermions alike). Choose
  `cutoff ≲ target²` (1e-14 for 1e-7). The default 1e-12 is balanced with the step error of the
  default `dbeta = 0.05`: one run on the same chain has |ΔE/L| = 2.8e-6, vs 2.1e-6 (the step
  error alone) at cutoff 1e-14 or 1e-16 (spinless fermions: 1.2e-5 vs 1.3e-5; Hubbard: larger
  step errors), while every factor 100 in cutoff costs a factor ≈ 1.7 in χ (time ∝ χ³ in large
  systems). Lower it when the step error is removed, e.g. with [`convergence_check`](@ref).
- `evolver`: how `e^{-dbeta H/2}` is applied: `TEBD()` (Trotter gates spanning each term),
  `SwapTEBD()` (two-site Trotter gates and swaps), `TDVP(...)` (Hamiltonian MPO, no Trotter
  error), or `:auto`: `TEBD()` if the largest Trotter gate, `d^w × d^w` for a term spanning `w`
  MPS sites including ancillas, has `d^w ≤ 128` (chains, spin ladders, Ly = 3 spin cylinders
  without diagonal bonds), else `SwapTEBD()` (Hubbard ladders, wider cylinders, periodic
  chains). Evidence (seconds per step, errors vs ED at dβ = 0.1; details in the source header):
  Heisenberg 4 × 3 cylinder at χ = 256 (`d^w = 128`): TEBD 3.1 s, |ΔE| 4e-5; SwapTEBD 1.7 s,
  2e-4 (more truncations); TDVP 9.5 s, 5e-5. Above 128, TEBD gates become impractical and
  SwapTEBD is 6–17× faster per step than TDVP (Hubbard 3 × 2 ladder 0.9 vs 15 s; periodic
  Heisenberg L = 10: 0.26 vs 3.3 s at equal error). `TDVP()` has the smallest step error per
  `dbeta`.
- `specific_heat`: compute `β²(⟨H²⟩-⟨H⟩²)/L` with `⟨H²⟩` contracted exactly (costs about one MPO
  application per β); `false` omits the column.
- `conserve_qns`: use the model's `conserved_quantities` as quantum numbers (faster). A
  Hamiltonian or observable term that changes them switches this off, with a warning.
- `verbose`: print one line per β.

Works for every model, lattice, site type and ensemble: `GrandCanonical()`, `Canonical(...)`,
and partial sectors such as `Canonical(Nup = 4)` of the Hubbard model.
[`simulate`](@ref simulate(::Purification, ::AbstractModel, ::Any)) returns the columns
`energy`, the observables, `specific_heat`, `entropy` and `lnZ` (all per site). Lower-level
building blocks: [`infinite_temperature_state`](@ref), [`cool_to!`](@ref),
[`thermodynamics`](@ref).

# Example
```julia
model = Hubbard(Chain(8); U = 4.0)
pur = simulate(Purification(dbeta = 0.05, maxdim = 500), model, [0.5, 1.0, 2.0, 4.0];
               ensemble = Canonical(Nup = 4, Ndn = 4))
pur["energy"], pur["lnZ"], pur.meta["evolver"], pur.meta["maxlinkdim"], pur.meta["truncerr"]
```
"""
struct Purification <: ThermalMethod
    dbeta::Float64
    cutoff::Float64
    maxdim::Int
    evolver::Union{Symbol, AbstractEvolver}
    specific_heat::Bool
    conserve_qns::Bool
    verbose::Bool
end

function Purification(;
        dbeta::Real = 0.05, cutoff::Real = 1.0e-12, maxdim::Integer = 500,
        evolver::Union{Symbol, AbstractEvolver} = :auto, specific_heat::Bool = true,
        conserve_qns::Bool = true, verbose::Bool = false
    )
    dbeta > 0 || throw(ArgumentError("dbeta must be positive, got $dbeta"))
    cutoff ≥ 0 || throw(ArgumentError("cutoff must be ≥ 0, got $cutoff"))
    maxdim ≥ 1 || throw(ArgumentError("maxdim must be ≥ 1, got $maxdim"))
    _purif_check_evolver(evolver)
    return Purification(Float64(dbeta), Float64(cutoff), Int(maxdim), evolver, specific_heat,
        conserve_qns, verbose)
end

Purification(dbeta::Real, cutoff::Real, maxdim::Integer; kwargs...) =
    Purification(; dbeta, cutoff, maxdim, kwargs...)

method_label(::Purification) = "purif"

# A copy of `m` with some parameters replaced.
function _purif_with(m::Purification; kwargs...)
    p = (; dbeta = m.dbeta, cutoff = m.cutoff, maxdim = m.maxdim, evolver = m.evolver,
        specific_heat = m.specific_heat, conserve_qns = m.conserve_qns, verbose = m.verbose)
    return Purification(; merge(p, values(kwargs))...)
end

# Largest Trotter gate of `model` in the ancilla layout: (w MPS sites, d^w as a Float64).
function _purif_max_gate(model::AbstractModel)
    wins = term_windows(hamiltonian_terms(model); sitemap = _PURIF_SITEMAP)
    w = maximum(length(first(x)) for x in wins)
    return w, Float64(local_dim(sitetype(model)))^w
end

_purif_check_evolver(evolver) = evolver isa AbstractEvolver || evolver === :auto ||
    throw(ArgumentError("evolver must be :auto or an AbstractEvolver (TEBD(), SwapTEBD(), " *
        "TDVP(...)), got $(repr(evolver))"))

# The evolver that `evolver` (`:auto` or an `AbstractEvolver`) stands for, for `model`.
function _purif_evolver(evolver, model::AbstractModel)
    _purif_check_evolver(evolver)
    evolver isa AbstractEvolver && return evolver
    _, gate = _purif_max_gate(model)
    return gate ≤ _PURIF_TEBD_MAX_GATE ? TEBD() : SwapTEBD()
end

# ---------------------------------------------------------------------------------------------
# β = 0 state
# ---------------------------------------------------------------------------------------------

# The ancilla map f: a permutation of the local states, with q(f(s)) = q(s) for the `keep`
# charges and q(s) + q(f(s)) = constant for the `flip` charges. States are grouped by their
# charges, and each group is matched with its partner group in order. `nothing` if impossible.
function _purif_ancilla_map(st::AbstractString, keep::Vector{String}, flip::Vector{String})
    d = local_dim(st)
    isempty(flip) && return collect(1:d)
    Qk = local_charges(st, keep)
    Qf = local_charges(st, flip)
    c = [minimum(Qf[:, k]) + maximum(Qf[:, k]) for k in axes(Qf, 2)]
    groups = Dict{Tuple{Vector{Int}, Vector{Int}}, Vector{Int}}()
    for s in 1:d
        push!(get!(groups, (Qk[s, :], Qf[s, :]), Int[]), s)
    end
    f = zeros(Int, d)
    for ((qk, qf), g) in groups
        partner = get(groups, (qk, c .- qf), nothing)
        (partner === nothing || length(partner) != length(g)) && return nothing
        f[g] .= partner
    end
    return f
end

# Transitions (left label, local state, right label) of the charge-counting automaton of the
# copy state, for the 2L MPS sites P₁ A₁ P₂ A₂ … (see the header).
function _purif_copy_transitions(st::AbstractString, L::Integer, sec::NamedTuple, f::Vector{Int})
    counter = SectorCounter(st, L, sec)
    P = sector_prefix_charges(counter)
    Q = counter.charges
    trans = Vector{Vector{Tuple{Any, Int, Any}}}(undef, 2L)
    for j in 1:L
        allowed = Set(P[j + 1])
        tp, ta = Tuple{Any, Int, Any}[], Tuple{Any, Int, Any}[]
        for c in P[j], s in axes(Q, 1)
            c2 = c .+ Q[s, :]
            c2 in allowed || continue
            push!(tp, (c, s, (c, s)))
            push!(ta, ((c, s), f[s], c2))
        end
        trans[2j - 1], trans[2j] = tp, ta
    end
    return trans
end

# MPS Σ_paths |s₁ s₂ … s_N⟩ of an automaton: `trans[k]` lists the transitions
# (left label, state s_k, right label), and all nonzero elements are 1. The labels are arbitrary
# hashable, sortable objects; site 1 has a single left label, and site N a single right label.
# With QN sites, the QN of a bond state is the sum of the site QNs along any path that reaches it
# (`productMPS` convention: link k = dag(Index(accumulated QN of sites 1:k))). Returns `nothing`
# if that sum depends on the path, i.e. if the state has no definite QN.
function _purif_automaton_mps(sites::AbstractVector{<:Index}, trans)
    N = length(sites)
    useqn = ITensors.hasqns(sites[1])
    qleft = Dict{Any, ITensors.QN}(first(trans[1])[1] => ITensors.QN())
    posleft = Dict{Any, Int}(first(trans[1])[1] => 1)
    linkleft = nothing
    tensors = ITensor[]
    for k in 1:N
        qright = Dict{Any, ITensors.QN}()
        for (a, s, b) in trans[k]
            q = qleft[a] + (useqn ? ITensors.qn(sites[k] => s) : ITensors.QN())
            old = get(qright, b, nothing)
            if old === nothing
                qright[b] = q
            elseif old != q
                return nothing
            end
        end
        if k < N
            labels = sort!(collect(keys(qright)); by = b -> (qright[b], b))
            posright = Dict{Any, Int}(b => i for (i, b) in enumerate(labels))
            if useqn
                blocks = Pair{ITensors.QN, Int}[]
                for b in labels
                    if !isempty(blocks) && first(blocks[end]) == qright[b]
                        blocks[end] = qright[b] => last(blocks[end]) + 1
                    else
                        push!(blocks, qright[b] => 1)
                    end
                end
                linkright = dag(Index(blocks; tags = "Link,l=$k"))
            else
                linkright = Index(length(labels); tags = "Link,l=$k")
            end
        else
            length(qright) == 1 || error("automaton has $(length(qright)) final states")
            linkright, posright = nothing, nothing
        end
        left = linkleft === nothing ? nothing : dag(linkleft)
        T = ITensor(Float64, filter(!isnothing, [left, sites[k], linkright])...)
        for (a, s, b) in trans[k]
            iv = Pair{<:Index, Int}[sites[k] => s]
            linkleft === nothing || push!(iv, dag(linkleft) => posleft[a])
            linkright === nothing || push!(iv, linkright => posright[b])
            T[iv...] = 1.0
        end
        push!(tensors, T)
        qleft, posleft, linkleft = qright, posright, linkright
    end
    return MPS(tensors)
end

_purif_log_dimension(st::AbstractString, L::Integer, sec::NamedTuple) =
    isempty(sec) ? L * log(local_dim(st)) : log(sector_dimension(st, L, sec))

# Site indices P₁ A₁ P₂ A₂ … with the charges `cons` (local diagonal operators) as quantum numbers
# (values: charges in units of 1/2, `local_charges`). P sites carry them under their own names. On
# A sites, the free (flipped) charges share these names, so their conserved total is P + A, and
# the charges fixed by the sector (`keep`, copied by f) get a separate name, so that the physical
# sector is conserved on its own and no truncation or round-off can leak out of it (see the
# header). One copied charge c is called "c_A"; several are packed into one name (e.g.
# "NupNdn_A" = q↑ + (2L+1) q↓ in half units, a mixed-radix code that fixes each total, also on
# every part of the chain) because ITensors QNs hold at most 4 names, and comparing a QN with all
# 4 slots filled to a shorter one throws (ITensors 0.9), which OpSum → MPO does. Returns
# `nothing` if the names do not fit in 3 slots.
function _purif_sites(st::AbstractString, L::Integer, cons::Vector{String}, keep::Vector{String})
    layout = AncillaLayout()
    sites = make_sites(st, L, layout)       # dense indices with the site-type tags
    isempty(cons) && return sites
    length(cons) + !isempty(keep) ≤ _PURIF_MAX_QN_NAMES || return nothing
    Q = local_charges(st, cons)
    shared = filter(!in(keep), cons)
    pnames, pvals = cons, Q
    anames, avals = shared, Q[:, indexin(shared, cons)]
    if !isempty(keep)
        K = Q[:, indexin(keep, cons)]
        # mixed radix: the total of charge k takes at most L (max - min) + 1 values
        radices = [L * (maximum(K[:, k]) - minimum(K[:, k])) + 1 for k in 1:(size(K, 2) - 1)]
        weights = cumprod([1; radices])
        anames = [anames; join(keep) * "_A"]
        avals = hcat(avals, K * weights)
    end
    # one block of dimension 1 per local state a
    stateqn(names, vals, a) = ITensors.QN([(n, vals[a, k]) for (k, n) in enumerate(names)]...)
    qnindex(s, names, vals) =
        Index([stateqn(names, vals, a) => 1 for a in axes(vals, 1)]; tags = ITensors.tags(s))
    isphys = falses(length(sites))
    isphys[[physical_site(layout, j) for j in 1:L]] .= true
    return [
        isphys[k] ? qnindex(s, pnames, pvals) : qnindex(s, anames, avals)
            for (k, s) in enumerate(sites)
    ]
end

# Distinct QN names per site index: ITensors QNs have 4 slots, but QN comparisons fail when one
# side has all 4 filled (see `_purif_sites`), so at most 3.
const _PURIF_MAX_QN_NAMES = 3

"""
    infinite_temperature_mps(sitetype, L, ensemble = GrandCanonical(); conserve = String[])
        -> (; psi, sites, lnD, conserve, ancilla_map)

The β = 0 purification

    |ψ₀⟩ = D^{-1/2} Σ_{x∈S} |x⟩_P ⊗ |f(x)⟩_A

on `2L` MPS sites in the [`AncillaLayout`](@ref) (P₁ A₁ P₂ A₂ …). Here:
- `S` is the set of configurations of `ensemble`: all `d^L` of them for `GrandCanonical()`, or
  the sector for `Canonical(...)`, and `D = |S|`;
- `f` is a permutation of the `d` local states, applied site by site.

Then `Tr_A |ψ₀⟩⟨ψ₀| = Π/D` for every `f`, where `Π` is the projector onto the ensemble. The
state depends only on the site type, `L` and the ensemble, not on the lattice.

`conserve` lists the charges to use as quantum numbers (local diagonal operator names, e.g.
`["Nup", "Ndn"]`; QN values are the charges in units of 1/2). `f` is chosen so that they are
definite in `|ψ₀⟩`:
- charges fixed by the sector are copied: `f(s)` has the charge of `s` (canonical: `f = id`,
  `|ψ₀⟩ ∝ Π_sector ⊗_j Σ_s |s⟩_P|s⟩_A`). On the ancillas they have their own QN name (`"N_A"`;
  several copied charges are packed into one name such as `"NupNdn_A"`), so the physical sector
  is conserved exactly by every later step, truncations included;
- free charges are flipped: `q(s) + q(f(s))` is constant, and P and A share the QN name. In the
  grand-canonical ensemble of the standard site types this gives `f(s) = d+1-s`, the
  particle–hole or spin-flip partner (`|ψ₀⟩ = ⊗_j d^{-1/2} Σ_s |s⟩_P|s̄⟩_A`).
If no such `f` exists for the site type, only the fixed charges are conserved, with a warning.
If the names do not fit in an ITensors QN (at most 3 here), P and A share all names, with a
warning: the sector is then protected only as P + A (see the file header).

The MPS is exact, built from the charge-counting automaton of the sector, with minimal bond
dimensions (`d` and `1` alternating in the grand-canonical case). It is checked against
`D = sector_dimension(sitetype, L, ensemble)`, then normalized.

Returns a NamedTuple:
- `psi::MPS`: the normalized state;
- `sites`: its site indices, tagged `"P"` and `"A"`, with the QNs described above;
- `lnD`: `ln D`;
- `conserve`: the charges actually used as quantum numbers (empty if none);
- `ancilla_map`: `f` as a vector; `f[s]` is the ancilla state paired with physical state `s`.

# Example
```julia
b = infinite_temperature_mps("Electron", 4, Canonical(Nup = 2, Ndn = 2); conserve = ["Nup", "Ndn"])
exp(b.lnD), b.ancilla_map      # (36.0, [1, 2, 3, 4]): binomial(4, 2)², copy
g = infinite_temperature_mps("S=1/2", 6; conserve = ["Sz"])
g.ancilla_map, linkdims(g.psi) # ([2, 1], [2, 1, 2, 1, …]): spin flip, product of pairs
```
"""
function infinite_temperature_mps(
        st::AbstractString, L::Integer, ensemble::AbstractEnsemble = GrandCanonical();
        conserve = String[]
    )
    st = String(st)
    L ≥ 1 || throw(ArgumentError("need L ≥ 1, got $L"))
    sec = sector(ensemble)
    D = sector_dimension(st, L, ensemble)
    D > 0 || throw(ArgumentError("empty sector $(describe(ensemble)) for L = $L $st sites"))
    fixed = String[string(k) for k in keys(sec)]
    req = unique(String[string(n) for n in conserve])
    keep = filter(in(fixed), req)
    flip = filter(!in(fixed), req)
    f = _purif_ancilla_map(st, keep, flip)
    cons = req
    if f === nothing
        @warn "Purification: no ancilla map makes $(flip) definite for site type $st; " *
            "conserving only $(keep)"
        f, cons = collect(1:local_dim(st)), keep
    end
    trans = _purif_copy_transitions(st, L, sec, f)
    sites = _purif_sites(st, L, cons, keep)
    if sites === nothing
        @warn "Purification: $(cons) and the ancilla copy of $(keep) need more than " *
            "$_PURIF_MAX_QN_NAMES QN names; the sector is protected only as P + A"
        sites = make_sites(st, L, AncillaLayout(); conserve = cons)
    end
    psi = _purif_automaton_mps(sites, trans)
    if psi === nothing
        @warn "Purification: the β = 0 state of $st has no definite quantum numbers; " *
            "running without them"
        sites = make_sites(st, L, AncillaLayout())
        psi = _purif_automaton_mps(sites, trans)
    end
    lnD = _purif_log_dimension(st, L, sec)
    isapprox(2 * lognorm(psi), lnD; atol = 1.0e-8) ||
        error("β = 0 state has norm² = exp($(2 * lognorm(psi))), expected D = exp($lnD)")
    normalize!(psi)
    used = ITensors.hasqns(sites[1]) ? cons : String[]
    return (psi = psi, sites = sites, lnD = lnD, conserve = used, ancilla_map = f)
end

# ---------------------------------------------------------------------------------------------
# The purified state and its evolution
# ---------------------------------------------------------------------------------------------

"""
    PurifiedState

The normalized purified thermal state `|ψ(β)⟩ ∝ e^{-βH/2}|ψ₀⟩` of a model, with its
bookkeeping. Make it with [`infinite_temperature_state`](@ref), and advance it with
[`cool_to!`](@ref) or [`cool!`](@ref).

Fields (read only, except `evolver`):
- `model`, `ensemble`;
- `psi::MPS`: normalized, on `2L` sites in the [`AncillaLayout`](@ref) (P₁ A₁ P₂ A₂ …);
- `sites`: the MPS site indices;
- `beta`: the current β;
- `lnZ`: `ln Z(β)`, total (not per site), with `Z = Tr_ensemble e^{-βH}`;
- `lnD`: `ln D`, where `D` is the dimension of the traced space; `lnZ = lnD` at β = 0;
- `nsteps`: number of imaginary-time steps done so far;
- `conserve`: charges used as quantum numbers (empty: none);
- `ancilla_map`: `f[s]`, the ancilla state paired with physical state `s` in `|ψ₀⟩`;
- `evolver`: the default evolver of [`cool_to!`](@ref) (`:auto`, `TEBD()`, `SwapTEBD()` or
  `TDVP(...)`);
- `truncerr`: discarded weight Σε summed over all SVDs of all steps so far (a diagnostic: the
  state changes by `O(√ε)` per truncation; see the header);
- `sqrt_truncerr`: `Σ_steps √ε_step`; `½ sqrt_truncerr²` estimates the infidelity `1 - F` of
  `psi` caused by truncation.

Thermal averages are `⟨ψ|O|ψ⟩`, with `O` on the P sites. Use:
- `measure(ps, observables)`, or `ObservableMPOs(observables, ps)` once and then
  `measure(cache, ps)`;
- `hamiltonian(ps)`, `expectation(ps, mpo)`;
- [`thermodynamics`](@ref)`(ps)`;
- `maxlinkdim(ps)` (with `using ITensorMPS`) and `copy(ps)`.

    PurifiedState(model, ensemble, psi::MPS; lnD = ln(sector dimension), beta = 0.0, lnZ = lnD,
                  conserve = String[], ancilla_map = Int[], evolver = :auto)

wraps a user-made `psi`, e.g. another β = 0 construction. `psi` must use the
`AncillaLayout` and is normalized on entry. The bookkeeping is meaningful only if
`Tr_A |ψ⟩⟨ψ| = Π e^{-βH}/Z`.

# Example
```julia
model = Heisenberg(Chain(10))
ps = infinite_temperature_state(model, Canonical(Sz = 0))
cache = ObservableMPOs([correlator("szsz_1_10", "Sz", 1, "Sz", 10)], ps)
for β in 0.5:0.5:2.0
    cool_to!(ps, β)
    println(ps.beta, "  ", thermodynamics(ps).energy, "  ", measure(cache, ps)["szsz_1_10"])
end
```
"""
mutable struct PurifiedState{M <: AbstractModel, E <: AbstractEnsemble}
    model::M
    ensemble::E
    psi::MPS
    sites::Vector{<:Index}
    beta::Float64
    lnZ::Float64
    lnD::Float64
    nsteps::Int
    conserve::Vector{String}
    ancilla_map::Vector{Int}
    evolver::AbstractEvolver
    truncerr::Float64
    sqrt_truncerr::Float64
    # propagators e^{-Δβ H/2}, keyed by (evolver, Δβ); built once, reused by `cool_to!`
    propagators::Dict{Tuple{AbstractEvolver, Float64}, AbstractPropagator}
end

function PurifiedState(
        model::AbstractModel, ensemble::AbstractEnsemble, psi::MPS;
        lnD::Real = _purif_log_dimension(sitetype(model), nsites(model), sector(ensemble)),
        beta::Real = 0.0, lnZ::Real = lnD, conserve = String[], ancilla_map = Int[],
        evolver::Union{Symbol, AbstractEvolver} = :auto
    )
    L = nsites(model)
    length(psi) == nmpssites(AncillaLayout(), L) || throw(ArgumentError(
        "psi has $(length(psi)) sites; the AncillaLayout of L = $L needs $(2L)"))
    psi = normalize(copy(psi))
    return _purif_state(
        model, ensemble, psi, Float64(lnD); beta = Float64(beta), lnZ = Float64(lnZ),
        conserve = String[string(c) for c in conserve], ancilla_map = collect(Int, ancilla_map),
        evolver = _purif_evolver(evolver, model)
    )
end

_purif_state(model, ensemble, psi, lnD; beta = 0.0, lnZ = lnD, conserve, ancilla_map, evolver) =
    PurifiedState(model, ensemble, psi, siteinds(psi), beta, lnZ, lnD, 0, conserve, ancilla_map,
    evolver, 0.0, 0.0, Dict{Tuple{AbstractEvolver, Float64}, AbstractPropagator}())

"""
    infinite_temperature_state(model, ensemble = GrandCanonical(); conserve_qns = true,
                               evolver = :auto) -> PurifiedState

The β = 0 [`PurifiedState`](@ref) of `model` in `ensemble`, with `lnZ = ln D`. It is
[`infinite_temperature_mps`](@ref) for `sitetype(model)` and `nsites(model)`, with quantum
numbers for `conserved_quantities(model)` (none if `conserve_qns = false`). `evolver` (`:auto`,
`TEBD()`, `SwapTEBD()` or `TDVP(...)`; see [`Purification`](@ref)) becomes the default of
[`cool_to!`](@ref).

# Example
```julia
ps = infinite_temperature_state(Hubbard(Chain(4)), Canonical(Nup = 2, Ndn = 2))
thermodynamics(ps)   # lnZ = entropy = log(36)/4, specific_heat = 0
cool_to!(ps, 1.0)
```
"""
function infinite_temperature_state(
        model::AbstractModel, ensemble::AbstractEnsemble = GrandCanonical();
        conserve_qns::Bool = true, evolver::Union{Symbol, AbstractEvolver} = :auto
    )
    check_ensemble(model, ensemble)
    cons = conserve_qns ? conserved_quantities(model) : String[]
    b = infinite_temperature_mps(sitetype(model), nsites(model), ensemble; conserve = cons)
    return _purif_state(model, ensemble, b.psi, b.lnD; conserve = b.conserve,
        ancilla_map = b.ancilla_map, evolver = _purif_evolver(evolver, model))
end

function Base.show(io::IO, ps::PurifiedState)
    lnz = round(ps.lnZ / nsites(ps.model); digits = 8)
    return print(io, "PurifiedState(", describe(ps.model), ", ", describe(ps.ensemble),
        ", β = ", ps.beta, ", lnZ/L = ", lnz, ", maxlinkdim = ", maxlinkdim(ps.psi),
        ", truncerr = ", @sprintf("%.1e", ps.truncerr), ", ", ps.evolver, ")")
end

"""
    copy(ps::PurifiedState) -> PurifiedState

Independent copy (the MPS is copied; the propagators are shared, read only), e.g. to branch off
a real-time evolution at the current β.
"""
Base.copy(ps::PurifiedState) = PurifiedState(
    ps.model, ps.ensemble, copy(ps.psi), ps.sites, ps.beta, ps.lnZ, ps.lnD, ps.nsteps,
    copy(ps.conserve), copy(ps.ancilla_map), ps.evolver, ps.truncerr, ps.sqrt_truncerr,
    copy(ps.propagators)
)

"""
    maxlinkdim(ps::PurifiedState) -> Int

Largest bond dimension of `ps.psi`. A method of `ITensorMPS.maxlinkdim`, which is not re-exported:
call it after `using ITensorMPS`, or as `ITensorMPS.maxlinkdim(ps)`.
"""
ITensorMPS.maxlinkdim(ps::PurifiedState) = maxlinkdim(ps.psi)

"""
    hamiltonian(ps::PurifiedState) -> MPO

The model Hamiltonian as an MPO on the P sites of `ps.sites` (identity on the ancillas).
"""
hamiltonian(ps::PurifiedState) = hamiltonian(ps.model, ps.sites; sitemap = _PURIF_SITEMAP)

"""
    ObservableMPOs(observables, ps::PurifiedState)

Observables as MPOs on the P sites of `ps`, for [`measure`](@ref)`(cache, ps)`.
"""
ObservableMPOs(observables::AbstractVector{Observable}, ps::PurifiedState) =
    ObservableMPOs(observables, ps.sites; sitemap = _PURIF_SITEMAP)

"""
    measure(cache::ObservableMPOs, ps::PurifiedState) -> Dict{String,Float64}
    measure(ps::PurifiedState, observables) -> Dict{String,Float64}

Thermal averages `⟨O⟩_β` at `β = ps.beta`. With a cache from `ObservableMPOs(observables, ps)`,
the MPOs are built only once.
"""
measure(cache::ObservableMPOs, ps::PurifiedState) = measure(cache, ps.psi)
measure(ps::PurifiedState, observables::AbstractVector{Observable}) =
    measure(ObservableMPOs(observables, ps), ps)

"""
    expectation(ps::PurifiedState, W::MPO) -> Float64

`⟨ψ|W|ψ⟩` for an MPO `W` on `ps.sites`, e.g. `hamiltonian(ps)`.
"""
expectation(ps::PurifiedState, W::MPO) = expectation(ps.psi, W)

# The propagator e^{-step·H/2} of `evolver` on the sites of `ps`, built once and cached.
function _purif_propagator!(ps::PurifiedState, evolver::AbstractEvolver, step::Float64)
    return get!(ps.propagators, (evolver, step)) do
        length(ps.propagators) ≥ 8 && empty!(ps.propagators)
        propagator(
            evolver, hamiltonian_terms(ps.model), ps.sites;
            tau = step / 2, sitemap = _PURIF_SITEMAP
        )
    end
end

"""
    cool_to!(ps::PurifiedState, beta; dbeta = 0.05, cutoff = 1e-12, maxdim = 500,
             evolver = ps.evolver, substeps = 1) -> ps

Evolve `ps` in imaginary time from `ps.beta` to `beta ≥ ps.beta`.
- Steps: `n = ⌈(beta - ps.beta)/dbeta⌉` equal steps `Δβ = (beta - ps.beta)/n ≤ dbeta`
  (core `beta_schedule`), so `ps.beta` lands exactly on `beta`. `substeps = k` splits each of
  them into `k` equal steps (`k n` steps of `Δβ/k`). This differs from `dbeta/k` where
  `beta - ps.beta` is not a multiple of `dbeta` (e.g. `0.25` with `dbeta = 0.1`: 3 steps of
  `0.0833`; `dbeta = 0.05`: 5 steps of `0.05`; `substeps = 2`: 6 steps of `0.0417`). Richardson
  extrapolation needs every step divided by exactly `k`, so [`convergence_check`](@ref) uses
  `substeps`.
- Each step is `ψ ← e^{-ΔβH/2}ψ / ‖e^{-ΔβH/2}ψ‖` with `evolver` (`TEBD()`, `SwapTEBD()`,
  `TDVP(...)` or `:auto`; core [`evolve_step`](@ref)), truncated with `cutoff` and `maxdim`. The
  propagator is built once per `(evolver, Δβ)` and cached in `ps`.
- Updates `ps.lnZ += 2 ln‖e^{-ΔβH/2}ψ‖`, `ps.beta`, `ps.nsteps`, and the discarded weight
  `ps.truncerr`, `ps.sqrt_truncerr`.
`beta == ps.beta` does nothing. The step error of thermal averages and of `ln Z/L` is
`O(Δβ²)`.

# Example
```julia
ps = infinite_temperature_state(model)
cool_to!(ps, 1.0; dbeta = 0.05)     # 20 steps
thermodynamics(ps).energy, ps.nsteps, ps.truncerr
```
"""
function cool_to!(
        ps::PurifiedState, beta::Real; dbeta::Real = 0.05, cutoff::Real = 1.0e-12,
        maxdim::Integer = 500, evolver::Union{Symbol, AbstractEvolver} = ps.evolver,
        substeps::Integer = 1
    )
    beta ≥ ps.beta || throw(ArgumentError("cannot heat: target β = $beta < current β = $(ps.beta)"))
    substeps ≥ 1 || throw(ArgumentError("substeps must be ≥ 1, got $substeps"))
    (n, step), = beta_schedule([Float64(beta)], dbeta; start = ps.beta, substeps)
    if n > 0
        prop = _purif_propagator!(ps, _purif_evolver(evolver, ps.model), step)
        for _ in 1:n
            ps.psi, ln, info = evolve_step(prop, ps.psi; cutoff, maxdim)
            ps.lnZ += 2ln
            ps.truncerr += info.truncerr
            ps.sqrt_truncerr += sqrt(info.truncerr)
        end
        ps.nsteps += n
    end
    ps.beta = Float64(beta)
    return ps
end

"""
    cool!(ps::PurifiedState, delta; kwargs...) -> ps

Advance `ps` by `delta ≥ 0` in β: same as [`cool_to!`](@ref)`(ps, ps.beta + delta; kwargs...)`,
i.e. steps of at most `dbeta`. Repeated small increments accumulate floating-point error in
`ps.beta`, so prefer `cool_to!` for a list of target temperatures.

# Example
```julia
ps = infinite_temperature_state(model)
for _ in 1:10
    cool!(ps, 0.2)                  # β = 0.2, 0.4, …, 2.0
    @show ps.beta thermodynamics(ps)
end
```
"""
function cool!(ps::PurifiedState, delta::Real; kwargs...)
    delta ≥ 0 || throw(ArgumentError("cool! needs delta ≥ 0, got $delta"))
    return cool_to!(ps, ps.beta + delta; kwargs...)
end

"""
    thermodynamics(ps::PurifiedState; H = hamiltonian(ps), specific_heat = true)
        -> (; energy, specific_heat, entropy, lnZ)

Thermodynamics at `β = ps.beta`, all **per site** (`L = nsites(ps.model)`), as in the standard
[`ThermalData`](@ref) columns:
- `energy = ⟨H⟩/L`;
- `specific_heat = β²(⟨H²⟩ - ⟨H⟩²)/L`, with `⟨H²⟩ = ‖H|ψ⟩‖²` contracted exactly (core
  [`expectation_squared`](@ref), no truncation). It is `0` at β = 0, and `NaN` if
  `specific_heat = false`, which skips the cost;
- `entropy = (ln Z + β⟨H⟩)/L`;
- `lnZ = ln Z/L`.
Pass `H` to reuse the Hamiltonian MPO across calls.

# Example
```julia
ps = cool_to!(infinite_temperature_state(model, Canonical(Sz = 0)), 2.0)
th = thermodynamics(ps)
th.energy, th.specific_heat, th.entropy, th.lnZ
```
"""
function thermodynamics(ps::PurifiedState; H::MPO = hamiltonian(ps), specific_heat::Bool = true)
    L = nsites(ps.model)
    β = ps.beta
    E = expectation(ps.psi, H)
    C = !specific_heat ? NaN : β == 0 ? 0.0 : β^2 * (expectation_squared(ps.psi, H) - E^2) / L
    return (energy = E / L, specific_heat = C, entropy = (ps.lnZ + β * E) / L, lnZ = ps.lnZ / L)
end

# ---------------------------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------------------------

# Charge change (units of 1/2) of the local operator `op`, or `nothing` if it is not definite.
function _purif_op_charge(st::AbstractString, names::Vector{String}, op::AbstractString)
    M, Q = try
        local_matrix(st, op), local_charges(st, names)
    catch
        return nothing
    end
    Δ = nothing
    for a in axes(M, 1), b in axes(M, 2)
        abs(M[a, b]) > 1.0e-12 || continue
        δ = Q[a, :] .- Q[b, :]
        Δ === nothing ? (Δ = δ) : (Δ == δ || return nothing)
    end
    return something(Δ, zeros(Int, length(names)))
end

# First term (of the Hamiltonian or of an observable) that does not conserve `names`, or `nothing`.
function _purif_nonconserving_term(st::AbstractString, names::Vector{String}, terms)
    isempty(names) && return nothing
    for t in terms
        total = zeros(Int, length(names))
        for (op, _) in operators(t)
            δ = _purif_op_charge(st, names, op)
            δ === nothing && return t
            total .+= δ
        end
        all(iszero, total) || return t
    end
    return nothing
end

# Whether the Hamiltonian and all observables conserve the model's quantum numbers (warns if not).
function _purif_qns_usable(model::AbstractModel, obs)
    st, names = sitetype(model), conserved_quantities(model)
    bad = _purif_nonconserving_term(st, names, hamiltonian_terms(model))
    if bad !== nothing
        @warn "Purification: Hamiltonian term $bad does not conserve $names term by term; " *
            "running without quantum numbers"
        return false
    end
    for o in obs
        bad = _purif_nonconserving_term(st, names, o.terms)
        if bad !== nothing
            @warn "Purification: observable \"$(o.name)\" (term $bad) does not conserve $names; " *
                "running without quantum numbers"
            return false
        end
    end
    return true
end

# For each charge fixed by the ensemble: the MPO of its total Σ_j q(P_j) and its sector value.
function _purif_charge_mpos(ps::PurifiedState)
    out = Tuple{MPO, Float64}[]
    for (name, q0) in pairs(sector(ps.ensemble))
        os = OpSum()
        for j in 1:nsites(ps.model)
            os += 1.0, String(name), physical_site(AncillaLayout(), j)
        end
        push!(out, (MPO(os, ps.sites), Float64(q0)))
    end
    return out
end

# max over the fixed charges of ⟨(Q - Q₀)²⟩ ≥ the weight of the state outside the sector.
_purif_sector_leak(psi::MPS, mpos) = isempty(mpos) ? 0.0 : maximum(mpos) do (W, q0)
    return abs(expectation_squared(psi, W) - 2q0 * expectation(psi, W) + q0^2)
end

"""
    simulate(method::Purification, model, betas; ensemble = GrandCanonical(),
             observables = default_observables(model)) -> ThermalData

Purification results at the increasing inverse temperatures `betas`; β = 0 is allowed and gives
the exact infinite-temperature values. One state is cooled through all `betas` with
[`cool_to!`](@ref), landing exactly on each β. Label `"purif"`.

Columns, all per site: `energy`, one per observable, `specific_heat` (unless
`method.specific_heat == false`), `entropy`, `lnZ`.

`meta` holds the [`standard_meta`](@ref) entries (with the evolver actually used in
`"method"`) plus:
- `"evolver"`: the evolver used, e.g. `"TEBD()"`; `"evolver_rule"`: why (`:auto` or user);
- `"dbeta"`, `"cutoff"`, `"maxdim"`: the method parameters;
- per β (vectors): `"maxlinkdim"`; `"truncerr"`, the discarded weight Σε accumulated up to that
  β (a diagnostic; the error it causes is checked by [`convergence_check`](@ref));
  `"infidelity_estimate"`, `½(Σ_steps √ε_step)²`; `"sector_leak"`, the largest
  `⟨(Q - Q₀)²⟩` over the charges `Q` fixed by a canonical ensemble (value `Q₀`), an upper bound
  on the weight outside the sector (round-off with QNs, which forbid any leak; see the file
  header; 0 for `GrandCanonical()`); `"nsteps"`, the cumulative number of steps;
  `"elapsed_s"`, the cumulative wall time;
- `"time_s"`: total wall time in seconds;
- `"D"`, `"lnD"`: the dimension of the traced space (`d^L`, or the sector dimension) and its log;
- `"conserve"`: the charges used as quantum numbers;
- `"ancilla_map"`: the map `f` of the β = 0 state (see [`infinite_temperature_mps`](@ref)).

To establish accuracy, use [`convergence_check`](@ref) (step size and truncation) and
[`consistency_check`](@ref) (thermodynamic identities on a fine β grid).

# Example
```julia
model = Heisenberg(Chain(12))
ens = Canonical(Sz = 0)
pur = simulate(Purification(dbeta = 0.05), model, [0.0, 0.5, 1.0, 2.0, 4.0]; ensemble = ens)
ed  = simulate(ExactDiag(), model, pur.betas; ensemble = ens)
compare(pur, ed)        # ["energy" => 3e-6, …]
pur.meta["evolver"], pur.meta["maxlinkdim"], pur.meta["truncerr"]
```
"""
function simulate(
        method::Purification, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    return _purif_simulate(method, model, betas, 1; ensemble, observables)
end

# `simulate` with every step of the `method.dbeta` schedule split into `substeps` equal steps
# (see `cool_to!`); the result describes itself with `dbeta = method.dbeta / substeps`.
function _purif_simulate(
        method::Purification, model::AbstractModel, betas, substeps::Integer;
        ensemble::AbstractEnsemble, observables
    )
    t0 = time()
    check_ensemble(model, ensemble)
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    conserve_qns = method.conserve_qns && _purif_qns_usable(model, obs)
    ev = _purif_evolver(method.evolver, model)
    ps = infinite_temperature_state(model, ensemble; conserve_qns, evolver = ev)
    cache = ObservableMPOs(obs, ps)
    H = hamiltonian(ps)
    L = nsites(model)
    order = ["energy"; [o.name for o in obs if o.name != "energy"]]
    cols = Dict(n => Float64[] for n in [order; "specific_heat"; "entropy"; "lnZ"])
    charges = _purif_charge_mpos(ps)
    maxlink, steps = Int[], Int[]
    terr, infid, leak, elapsed = Float64[], Float64[], Float64[], Float64[]
    for β in bs
        cool_to!(ps, β; method.dbeta, method.cutoff, method.maxdim, substeps)
        vals = measure(cache, ps)
        th = thermodynamics(ps; H, method.specific_heat)
        foreach(n -> push!(cols[n], vals[n]), order)
        push!(cols["specific_heat"], th.specific_heat)
        push!(cols["entropy"], th.entropy)
        push!(cols["lnZ"], th.lnZ)
        push!(maxlink, maxlinkdim(ps.psi))
        push!(steps, ps.nsteps)
        push!(terr, ps.truncerr)
        push!(infid, ps.sqrt_truncerr^2 / 2)
        push!(leak, _purif_sector_leak(ps.psi, charges))
        push!(elapsed, time() - t0)
        if method.verbose
            @printf("purif  β = %8.4f  E/L = %+.10f  lnZ/L = %.10f  ", β, vals["energy"], th.lnZ)
            @printf("χ = %5d  Σε = %.1e  steps = %5d  %8.1f s\n",
                maxlink[end], terr[end], ps.nsteps, elapsed[end])
            flush(stdout)
        end
    end
    td = ThermalData(method_label(method), bs)
    for n in [order; method.specific_heat ? ["specific_heat"] : String[]; "entropy"; "lnZ"]
        setcolumn!(td, n, cols[n])
    end
    described = _purif_with(method; evolver = ev, dbeta = method.dbeta / substeps)
    merge!(td.meta, standard_meta(described, model, ensemble))
    w, gate = _purif_max_gate(model)
    td.meta["evolver"] = string(ev)
    td.meta["evolver_rule"] = method.evolver === :auto ?
        "auto: largest Trotter gate d^w = $(round(Int, min(gate, 1e18))) (w = $w MPS sites) " *
        (gate ≤ _PURIF_TEBD_MAX_GATE ? "≤" : ">") * " $(_PURIF_TEBD_MAX_GATE)" : "user"
    td.meta["dbeta"] = method.dbeta / substeps
    td.meta["cutoff"] = method.cutoff
    td.meta["maxdim"] = method.maxdim
    td.meta["maxlinkdim"] = maxlink
    td.meta["truncerr"] = terr
    td.meta["infidelity_estimate"] = infid
    td.meta["sector_leak"] = leak
    td.meta["nsteps"] = steps
    td.meta["elapsed_s"] = elapsed
    td.meta["D"] = exp(ps.lnD)
    td.meta["lnD"] = ps.lnD
    td.meta["conserve"] = ps.conserve
    td.meta["ancilla_map"] = ps.ancilla_map
    td.meta["time_s"] = time() - t0
    return td
end

# ---------------------------------------------------------------------------------------------
# Error control: convergence in dbeta and truncation, thermodynamic consistency
# ---------------------------------------------------------------------------------------------

"""
    convergence_check(method::Purification, model, betas; ensemble = GrandCanonical(),
                      observables = default_observables(model), dbeta_levels = 2,
                      maxdim_factor = 2, cutoff_factor = 0.01)
        -> (; result, runs, truncation_run, step_error, truncation_error, ratio)

Establish the accuracy of a purification run by varying its two control parameters:

1. **Step size.** `runs[k]` for `k = 1 … dbeta_levels` (≥ 2) runs with steps `dbeta/2^(k-1)`:
   the steps of `runs[1]` (= `simulate(method, …)`, steps ≤ `dbeta` landing on every β), each
   split into `2^(k-1)` equal steps ([`cool_to!`](@ref) `substeps`; identical to a run with
   `dbeta/2^(k-1)` when every β is a multiple of `dbeta`, and halving every step exactly
   otherwise). The step error is `∝ Δβ²`, so the two finest runs give the Richardson
   extrapolation `result = richardson(runs[end-1], runs[end])` and
   `step_error[col] = |X_fine - X_coarse|/3`, the estimated step error of the finest run (the
   size of the Richardson correction). With `dbeta_levels ≥ 3`,
   `ratio[col] = (X₁ - X₂)/(X₂ - X₃)` for the three finest runs must be ≈ 4 (asymptotic regime,
   step error larger than the truncation error); otherwise `ratio === nothing`.
2. **Truncation.** `truncation_run` is the finest run repeated with `maxdim * maxdim_factor` and
   `cutoff * cutoff_factor`, and `truncation_error[col] = |X_truncation_run - X_fine|`.
   - Tightening (`maxdim_factor ≥ 1`, `cutoff_factor ≤ 1`, the default `2` and `0.01`): the
     change estimates the truncation error of the finest run directly.
   - Loosening (`maxdim_factor ≤ 1`, `cutoff_factor ≥ 1`, e.g. `0.5` and `100`): much cheaper
     (the cost grows as maxdim³); the change is about the truncation error of the looser run,
     a conservative estimate when the error decreases with the bond dimension.
   Both factors equal to 1 skip the run (`truncation_run === nothing`, zero estimates).
   The entropy `S = lnZ + βE` (per site, exactly so in every run) is the exception: the
   truncation errors of `lnZ` and `βE` can partly cancel in the change of `S` between two runs
   but not in the error of either (seen in benchmark B2 at low T), so
   `truncation_error["entropy"] = truncation_error["lnZ"] + β truncation_error["energy"]`,
   which bounds that change.

`result` carries `errors = step_error + truncation_error` for every column (a systematic error
estimate, conservative for the extrapolated values; written by `write_dat` as `d<col>` columns);
`result.meta["errors"]` says so, and `result.meta["dbetas"]` lists the step sizes. All
dictionaries map column name → vector over `betas`.

Richardson removes the step error only. The truncation error stays: while χ < maxdim it is set
by `cutoff`, ≈ 1–4 √cutoff in E (≈ 2e-6 at the default 1e-12; see [`Purification`](@ref)). It
is part of `truncation_error`, so the error bars remain valid, but for a target accuracy δ use
`cutoff ≲ δ²` in `method` (1e-14 for 1e-7).

Cost: `1 + 2 + … + 2^(dbeta_levels-1)` times the base run, plus the truncation run.

# Example
```julia
model = Heisenberg(Chain(12)); ens = Canonical(Sz = 0)
cc = convergence_check(Purification(dbeta = 0.1, cutoff = 1e-14), model, [0.5, 1.0, 2.0, 4.0];
                       ensemble = ens, dbeta_levels = 3)     # cutoff 1e-14: floor ≈ 1e-7
cc.ratio["energy"]              # ≈ 4 where the step error dominates
cc.result["energy"], errorbars(cc.result, "energy")
ed = simulate(ExactDiag(), model, cc.result.betas; ensemble = ens)
write_dat("conv.dat", cc.result; reference = ed)
```
"""
function convergence_check(
        method::Purification, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model),
        dbeta_levels::Integer = 2, maxdim_factor::Real = 2, cutoff_factor::Real = 0.01
    )
    dbeta_levels ≥ 2 ||
        throw(ArgumentError("convergence_check needs dbeta_levels ≥ 2, got $dbeta_levels"))
    maxdim_factor > 0 || throw(ArgumentError("maxdim_factor must be positive, got $maxdim_factor"))
    cutoff_factor ≥ 0 || throw(ArgumentError("cutoff_factor must be ≥ 0, got $cutoff_factor"))
    tighten = maxdim_factor ≥ 1 && cutoff_factor ≤ 1
    loosen = maxdim_factor ≤ 1 && cutoff_factor ≥ 1
    tighten || loosen || throw(ArgumentError(
        "maxdim_factor and cutoff_factor must both tighten the truncation (maxdim_factor ≥ 1, " *
            "cutoff_factor ≤ 1) or both loosen it (≤ 1, ≥ 1), got $maxdim_factor, $cutoff_factor"))
    substeps = [2^(k - 1) for k in 1:dbeta_levels]
    dbetas = method.dbeta ./ substeps
    runs = ThermalData[
        _purif_simulate(method, model, betas, k; ensemble, observables) for k in substeps
    ]
    coarse, fine = runs[end - 1], runs[end]
    truncation_run = nothing
    if maxdim_factor != 1 || cutoff_factor != 1
        m = _purif_with(method; maxdim = max(1, round(Int, method.maxdim * maxdim_factor)),
            cutoff = method.cutoff * cutoff_factor)
        truncation_run = _purif_simulate(m, model, betas, substeps[end]; ensemble, observables)
    end
    result = richardson(coarse, fine)
    step_error = Dict(n => abs.(result.meta["richardson_correction"][n]) for n in result.names)
    truncation_error = Dict(n => truncation_run === nothing ? zeros(length(result.betas)) :
                                 abs.(truncation_run[n] .- fine[n]) for n in result.names)
    if all(in(result.names), ("entropy", "lnZ", "energy"))
        truncation_error["entropy"] =
            truncation_error["lnZ"] .+ result.betas .* truncation_error["energy"]
    end
    for n in result.names
        setcolumn!(result, n, result[n]; errors = step_error[n] .+ truncation_error[n])
    end
    result.meta["dbetas"] = dbetas
    result.meta["errors"] = "systematic error estimate: |Richardson correction| (dbeta) + " *
        "|change with maxdim×$(maxdim_factor), cutoff×$(cutoff_factor)| (truncation)"
    ratio = nothing
    if dbeta_levels ≥ 3
        r1, r2, r3 = runs[end - 2], runs[end - 1], runs[end]
        ratio = Dict(n => (r1[n] .- r2[n]) ./ (r2[n] .- r3[n]) for n in result.names)
    end
    return (; result, runs, truncation_run, step_error, truncation_error, ratio)
end

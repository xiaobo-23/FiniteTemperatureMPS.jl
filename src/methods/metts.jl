export METTS, metts_evolver, metts_rng, metts_report
export CollapseBasis, ZBasis, FourierBasis, PairBasis, EigenBasis, CustomBasis
export basis_matrix, collapse_blocks
export collapse_cycle, product_state, collapse
export MettsSampler, metts_evolve, MettsChain, metts_chain, chain_estimates
export entropy_from_energy

# =============================================================================================
# Minimally entangled typical thermal states (METTS)
# S. R. White, PRL 102, 190601 (2009); E. M. Stoudenmire and S. R. White, NJP 12, 055026 (2010).
# =============================================================================================
#
# Files: this file (overview, `METTS`, `simulate`); metts/bases.jl (collapse bases and the
# collapse); metts/chain.jl (one Markov chain); metts/statistics.jl (specific heat; the error
# bars of all columns come from `markov_estimate` in src/core/statistics.jl);
# metts/entropy.jl (entropy from the energy).
#
# 1. IDEA. Insert a complete orthonormal basis of product states |i⟩ into the thermal trace:
#
#     ⟨O⟩_β = Tr(e^{-βH} O)/Z = Σ_i ⟨i|e^{-βH/2} O e^{-βH/2}|i⟩/Z = Σ_i P(i) ⟨φ_i|O|φ_i⟩,
#
#     P(i) = ⟨i|e^{-βH}|i⟩/Z,        |φ_i⟩ = e^{-βH/2}|i⟩ / ⟨i|e^{-βH}|i⟩^{1/2}.
#
# P(i) ≥ 0 and Σ_i P(i) = 1, so ⟨O⟩_β is the average of ⟨φ_i|O|φ_i⟩ over i drawn from P. The
# METTS |φ_i⟩ are pure states, evolved in imaginary time from products of sites or small blocks.
# At low temperature, states with appreciable ground-state overlap approach the ground state.
# Representing it once can cost much less than representing the two copies in a low-temperature
# purification; the price of sampling is a statistical error.
#
# 2. MARKOV CHAIN AND DETAILED BALANCE. Z, hence P, is unknown, so i is sampled with a Markov
# chain. From |φ_i⟩, "collapse" onto a state |j⟩ of an orthonormal product basis B (possibly
# different from the basis A of |i⟩) with the Born probability
#
#     p(i → j) = |⟨j|φ_i⟩|² = |⟨j|e^{-βH/2}|i⟩|² / ⟨i|e^{-βH}|i⟩.
#
# If i ~ P_A, then j ~ P_B, by completeness Σ_i |i⟩⟨i| = 1 of basis A:
#
#     Σ_i P_A(i) p(i → j) = Σ_i ⟨j|e^{-βH/2}|i⟩⟨i|e^{-βH/2}|j⟩/Z = ⟨j|e^{-βH}|j⟩/Z = P_B(j).
#
# Hermiticity gives P_A(i) p_{A→B}(i → j) = |⟨j|e^{-βH/2}|i⟩|²/Z = P_B(j) p_{B→A}(j → i).
# This is detailed balance for B = A. A cycle of bases need not itself be reversible: each
# transition carries the right distribution to the next basis, which is enough for section 1.
# Measure on |φ_i⟩ before collapsing. The collapse needs only this normalized state, not Z: draw
# j from left to right using the conditional probabilities of the MPS, as in ITensorMPS `sample`.
#
# 3. UNBIASED AVERAGES, AND WHAT IS LEFT. At stationarity the sample mean of ⟨φ|O|φ⟩ is unbiased
# for any number of samples, despite correlations. Ergodicity (section 4) lets the chain approach
# this distribution from a different start. Each chain draws a uniform random z string in the
# ensemble (the exact distribution at β = 0) and discards `nwarmup` samples; at β = 0 the samples
# are independent and exact. What is left:
#   (a) warm-up: the memory of the start decays like the autocorrelation (section 5). Exact
#       chains (section 6 setup, L = 10, 4 × 100 samples, β = 1): the bias of the energy in
#       units of its spread over runs is 0.26, 0.01 and 0.00 for nwarmup = 0, 10 and 40; the
#       coverage of the error bars does not change from 10 to 40 (experiments/metts/lab_warmup).
#       The default nwarmup = 10 suffices for the tests, the examples and the benchmarks B1-B7
#       (MPS paths of ≤ 16 sites). Long canonical chains need more: a random start has charge
#       fluctuations at all wavelengths, and pair collapses relax the longest ones diffusively,
#       in a number of samples ∝ L² (section 5). Benchmark B9 (Heisenberg chain L = 32, Sz = 0,
#       β = 4; 8 chains recorded from their first sample): the energy per site, averaged over
#       the chains, lies above the purification value by +0.096 (sample 1), +0.035 (3-5),
#       +0.022 (11-20), +0.0075 (21-35), +0.0023 (36-50) and +0.0004 (51-75), with error
#       ≈ 0.002; one chain wandered +0.1 above between samples 6 and 25. With nwarmup = 10 the
#       benchmark's mean was +0.0053 too high (2.5σ). All chains drift together, so R̂ does not
#       see a drift unless the chains drift differently; a split R̂ (halves of each chain as
#       separate chains, Vehtari et al. 2021) flags B9 but doubles the false alarms at high
#       temperature on exact chains, with runs flagged only by it covering 97% within 2σ
#       (experiments/metts/lab_splitrhat), so it is not used. Check the warm-up of a new, long
#       system directly: run a few chains with `metts_chain(sampler, rng; nwarmup = 0)` and
#       average their energies sample by sample; nwarmup must lie beyond the point where the
#       average levels off (experiments/metts/check_b9.jl). B9 uses nwarmup = 40: Δ/σ of the
#       energy against purification is then +0.89, +0.19, -0.24, +0.76, -0.57 at β = 0.25, 0.5,
#       1, 2, 4 (examples/metts_benchmarks.jl).
#   (b) the evolution e^{-βH/2} (time step, truncation): the chain samples a slightly different
#       distribution and measures slightly different states. Systematic, see section 7.
#   (c) nonlinear functions of averages: C = β²(⟨H²⟩ - ⟨H⟩²)/L. The squared mean of ⟨φ|H|φ⟩
#       overestimates ⟨H⟩² by the variance of the mean, which is added back (statistics.jl).
#
# 4. COLLAPSE BASES AND ERGODICITY (bases.jl, `collapse_cycle`). The chain must be able to reach
# every product state of the ensemble.
#   * z (computational) basis only [White 2009]: for any conserved charge diagonal in z (e.g.
#     Sz, N, Nup, Ndn), both evolution and z collapse preserve the total. A z-only
#     chain never leaves the charge sector of its initial state. Even when the sector is fixed
#     and the chain connects it, mixing is slow at high temperature: for small β, |φ_i⟩ ≈ |i⟩, it
#     stays at |i⟩ with probability ≈ 1 - (β²/4) Var_i(H), and τ_int ∝ 1/β² (table below).
#   * GrandCanonical (`collapse = :auto`): FourierBasis() and ZBasis() in turn. Fourier states
#     superpose all local states (the Sx eigenbasis for S = 1/2), so the charges fluctuate
#     [Stoudenmire & White 2010].
#   * Canonical, full or partial sector (`:auto`): PairBasis(within = fixed charges) with offsets
#     0 and 1, in turn with z: P0, z, P1, z, P0, … [symmetric collapse of Binder & Barthel, PRB
#     95, 195148 (2017)]. A pair state superposes the states of two sites with the same pair
#     charges, e.g. |↑↑⟩, (|↑↓⟩ ± |↓↑⟩)/√2, |↓↓⟩. It keeps every pair's charge, hence the
#     sector, and moves the chain even at β = 0. The pairings (1,2)(3,4)… and (2,3)(4,5)…
#     together contain every pair of MPS neighbours, so their swaps connect all configurations
#     of the sector: the cycle is ergodic. A charge that the sector leaves free (Ndn in
#     Canonical(Nup = 2) for Hubbard) is mixed inside the pairs, so partial sectors are sampled
#     correctly; QN sites conserve the fixed charges only (`make_sites`).
#   * Ladders and cylinders: the pairs are MPS neighbours along the snake path, j = (x-1)Ly + y,
#     not lattice bonds. Any pairing gives a valid orthonormal basis; MPS neighbours are sampled
#     from two adjacent MPS tensors and connect all sites (justification in `PairBasis`).
#   `collapse_cycle` throws for a cycle that leaves the sector or never changes a free charge.
#   Symmetries not declared in `conserved_quantities(model)` are not checked (e.g. x-only
#   collapses keep the spin-flip parity of the transverse-field Ising chain).
#   FERMIONS. MPS, MPO and gates live in the Jordan–Wigner qudit space, where H is a qudit
#   operator unitarily equivalent to the fermionic one; section 2 holds for any orthonormal
#   product basis of that space, so parity-mixing collapse states (e.g. (|Emp⟩ + |Up⟩)/√2) are
#   legitimate. test/test_metts.jl checks this against ED.
#
# 5. AUTOCORRELATION. Successive samples are correlated. The error of the mean of N samples is
# σ√(2τ_int/N), with σ² the variance of ⟨φ|O|φ⟩ over P and τ_int = 1/2 + Σ_{t≥1} ρ(t) (1/2 for
# independent samples; ρ: autocorrelation function). The cost of an error bar is ∝ σ²·2τ_int.
# Exact METTS chains (examples/metts_exact_chains.jl, part 1: Heisenberg L = 10, open, Sz = 0, all
# 252 product states, dense e^{-βH/2}; τ_int / σ√(2τ_int) of the energy per site; lower is better):
#                        β = 0.25       1             2             4              8
#     :auto (P0 z P1 z)  3.52/0.243    2.57/0.185    1.89/0.087    0.99/0.0193    0.60/0.0043
#     :pairs (P0 P1)     1.48/0.173    1.13/0.127    1.01/0.065    0.80/0.0199    0.61/0.0057
#     :z                 333 /2.12     18.6/0.478    5.23/0.141    1.56/0.0201    0.63/0.0022
# `:pairs` needs about 2× fewer samples than `:auto` at β ≲ 2, `:z` 3.8× fewer at β = 8 (low
# temperature: z METTS fluctuate least); `:auto` is within ~2× of the best everywhere.
# ρ(t) has a long tail of small amplitude: pair collapses move charges like a symmetric exclusion
# process, so charge patterns relax diffusively (∝ L² collapses). :auto at β = 0.25 (same
# example): ρ(1) = 0.44, ρ(16) = 0.058, ρ(32) = 0.020, ρ(64) = 0.003. One chain of a few hundred
# samples cannot see this tail, which is why error bars from a binning analysis of one chain come
# out too small (section 6). The pair collapses follow the MPS path; on a cylinder the
# high-temperature mode is slower and the low-temperature decorrelation faster: τ_int of the energy
# for :auto on Cylinder(4, 3) vs the chain L = 12 (both Sz = 0, exact) is 6.7 vs 4.4 at β = 0.25,
# 2.1 vs 3.2 at β = 1 and 0.70 vs 1.2 at β = 4 (experiments/metts/lab_cylinder_tail).
#
# 6. ERROR BARS (`markov_estimate`, src/core/statistics.jl). `simulate` runs `nchains`
# independent chains per β (independent random starts and random numbers, `metts_rng`) and combines
#   * error_within = σ̂√(2τ̂_int/N): τ̂_int from the autocorrelation of all chains, summed with
#     Geyer's initial monotone sequence, as in Stan [Vehtari et al., Bayesian Anal. 16, 667 (2021)];
#   * error_between = std(chain means)/√nchains: contains all correlations within a chain, the
#     slow tail included, but has only nchains - 1 degrees of freedom;
# the error bar is the larger of the two. R̂ = √(var_all/var_within) (Gelman–Rubin) compares the
# chains: R̂ ≈ 1 + (2τ_int - 1)/(2n) for chains of n samples that sample the same distribution;
# R̂ > 1.05 means that the chains are short compared with their autocorrelation time. `simulate`
# warns at a β where a column has R̂ > 1.05 or an effective sample size N/(2τ_int) < 50, and sets
# meta["converged"] to false there: the error bars are then less reliable; increase nsamples.
# Coverage, measured on exact METTS chains (examples/metts_exact_chains.jl, part 2: 2000 runs per
# case, Heisenberg L = 10, open, Sz = 0, collapse = :auto; fraction of runs with |mean - exact| <
# 2 error bars; 95.4% for exact Gaussian error bars; m² = staggered magnetization squared per site):
#                                     energy                  m²              specific heat
#                          β =    0.25      1      4    0.25      1      4    0.25      1      4
#     1 chain × 400, binning     85.1%  89.1%  93.4%       –      –      –       –      –      –
#     4 chains × 100 (default)   91.8%  92.1%  95.2%   95.0%  95.5%  95.6%   93.3%  90.2%  93.3%
#     4 chains × 400             93.8%      –      –   94.2%      –      –   94.8%      –      –
# Other cycles with 4 × 100: :pairs 94.0% (β = 0.25) and 93.5% (β = 1); x and z alternating
# (grand canonical) 96.3%; :z at β = 1 92.4%, but 98% of its runs are flagged (τ_int ≈ 15).
# The warning flags 22%, 12% and 0.1% of the :auto runs at β = 0.25, 1 and 4. The residual
# undercoverage at high temperature comes from chains that are short compared with the slow tail;
# it disappears with longer chains. Binning analyses within the chains (instead of τ̂) gave 1-3%
# lower coverage. Error bars of individual runs scatter: their median is 0.90-1.0 of the true
# error for the energy, 0.73-0.89 for the specific heat, whose per-sample terms u have heavy
# tails at high temperature (and in grand-canonical chains); trust C error bars only with a
# few hundred samples or more. τ̂_int is never below 1/2 (independent samples): a collapse in one
# basis is a positive semidefinite Markov operator (Schur product theorem), so ρ(t) ≥ 0 for it.
# `metts_report(td, reference)` prints every column with its error bar, the deviation from a
# reference (e.g. ED) in units of the error bar, R̂ and τ_int, and the fractions within 1σ, 2σ.
#
# LOW TEMPERATURE: HEAVY TAILS (not flagged). When β·gap ≫ 1 (finite systems), almost every
# METTS is close to the ground state, but product states with a tiny ground-state overlap give
# METTS dominated by excited states, with a small probability q (∝ e^{-β gap}). The samples of the
# energy then have a long upper tail; N samples contain about N·q rare ones. When they contain
# (almost) none, E and C come out too low and their error bars too small, and no statistic of the
# run can tell: the data do not show a tail they do not contain. Exact chains, Heisenberg
# Cylinder(4, 3), Sz = 0, :auto, 4 chains, 2000 runs (time-step bias +7e-7 per site, negligible):
#     β = 4: energies with skewness 2.3-3.0; 2σ coverage 92-96% for 100-1600 samples;
#     β = 8: skewness 14-30, excess kurtosis 365-1300; coverage 74-84% for 100-1600 samples
#            (energy and specific heat), median deviation -0.9σ with 100 samples, |Δ| > 4σ in
#            2.5-4% of the runs.
# Neither the sample skewness nor a Pareto-tail fit (k̂, Vehtari et al., JMLR 25, 72 (2024)) of a
# run picks out the bad runs: runs that contain a rare sample have a large skewness and good
# coverage, the others look well behaved. meta["skewness"] (sample skewness of the energies, per
# β) marks the regime: ≲ 1 at high temperature, ≳ 2 where the tail matters. There, increase
# nsamples until E and C stop drifting upwards, or use Purification, which has no sampling error.
# Benchmark B2 at β = 8 (100 samples): E and C 4.4σ and 4.6σ below ED.
#
# 7. SYSTEMATIC ERRORS: separate from the statistics, and not in the error bars. Check them.
#   * Time step: each sample is evolved by ⌈β/dbeta⌉ steps of the evolver. A TEBD or SwapTEBD
#     step is a palindromic product of Hermitian gates (swaps are exact permutations), so (without
#     truncation) the evolution Ũ ≈ e^{-βH/2} is Hermitian; section 2 then holds with Ũ² in place
#     of e^{-βH}: the chain samples P(i) ∝ ⟨i|Ũ²|i⟩ and averages to Tr(ŨOŨ)/Tr(Ũ²), whose bias
#     is a series in dbeta². Halving dbeta divides the bias by ≈ 4 (exact enumeration in
#     test/test_metts.jl, XXZ chain at β = 2, dbeta = 0.5 → 0.25: 3.97 for E, 4.01 for ln Z with
#     TEBD; 3.92 and 4.00 with SwapTEBD on a ring), so the bias of a run is ≈ 4/3 of its change
#     when dbeta is halved. To measure that change, run again with dbeta/2 and the same seed:
#     chain c then uses the same random numbers (`metts_rng`), so it makes the same collapse
#     choices as long as the METTS of the two runs are close, and the per-sample differences
#     (paired differences, combined with `markov_estimate`) estimate the change with a much
#     smaller statistical error than either run. Once a collapse outcome differs, the two chains
#     decorrelate: the paired estimate stays unbiased but gets noisier.
#     examples/metts_heisenberg.jl (part 2) and examples/metts_benchmarks.jl print the fraction
#     of identical collapse outcomes and the paired differences. `richardson(run, run_half)` of
#     the core extrapolates two runs.
#     The step bias depends on the observable; check every column of interest, not only the
#     energy. Ũ² = e^{-βH_eff} with H_eff = H + dbeta² K + O(dbeta⁴) for some operator K (BCH
#     formula of the symmetric Trotter step), so the chain samples the thermal state of H_eff. To
#     first order the bias of ⟨H⟩ is -β dbeta² Cov_β(H, K), which vanishes as T → 0 (the energy is
#     variational: the ground state is an eigenstate of H), while other observables keep a bias of
#     order dbeta² down to T = 0. Exact enumeration, Hubbard chain L = 4, U = 4, Nup = Ndn = 2,
#     dbeta = 0.1, bias per site:
#                    energy     docc       nn_nn      kinetic
#         β = 2     -7.5e-5    +1.8e-4    -2.4e-4    -7.8e-4
#         β = 8     -4.0e-6    +1.9e-4    -2.7e-4    -7.8e-4      (all ÷ 4.0-5.1 at dbeta = 0.05)
#     In benchmark B5 (L = 8, 100 samples at β = 8, dbeta = 0.1) this bias is 3.5σ of docc and
#     nn_nn (measured +2.2(6)e-4, -2.6(8)e-4), while the energy agrees with ED to 0.3σ.
#   * Truncation (cutoff, maxdim): meta["truncerr"] is the discarded weight of a sample's
#     evolution, averaged over the samples; meta["maxlinkdim"] the largest bond dimension (it
#     must stay below maxdim). Rerun with cutoff/100 (same seed).
#   Measured at β = 2, dbeta = 0.1, cutoff = 1e-10 (examples/metts_benchmarks.jl, paired
#   differences; error of E/L of the run): Heisenberg chain L = 12, step -7.7e-6, truncation
#   +3.1e-6; Hubbard chain L = 8, step -5.1e-5, truncation +2.8e-6. Statistical errors of a few
#   hundred samples are 1e-3 to 1e-2 there.
#
# 8. EVOLVERS AND COST. A sample costs one evolution e^{-βH/2} from a product state (`nsteps`
# steps of `evolver`) plus measurements (the MPO energy, the exact ⟨H²⟩, the observables) and a
# collapse; the evolution dominates. The initial bond dimension is 1 between blocks, but can
# already exceed 1 inside a pair. `evolver = :auto` (`metts_evolver`):
# TEBD() if every Trotter gate acts on d^w ≤ 64 states (w consecutive MPS sites), SwapTEBD()
# otherwise (periodic chains, next-nearest-neighbour terms, wide cylinders); TDVP() only on
# request. Measured (β = 2, dβ = 0.1, cutoff 1e-10, maxdim 300, canonical sectors, one evolution
# from a random product state, after compilation; time, and 1-F against the exact e^{-βH/2}|i⟩;
# experiments/metts/evolver_rule_check.jl):
#                                          d^w    TEBD           SwapTEBD       TDVP
#     Heisenberg cylinder 4×3 (B2)          16    0.78 s  4e-7   0.79 s  5e-7   6.4 s  5e-8
#     spinless V = 2 cylinder 4×3 (B7)      16    1.5 s   8e-6   0.99 s  2e-5   6.8 s  1e-8
#     Hubbard ladder 4×2 (B6)               64    1.9 s   5e-6   1.0 s   5e-6   29 s   2e-8
#     Heisenberg cylinder 4×5               64    13.7 s  4e-6*  9.9 s   7e-6*  122 s  1e-6*
#     Heisenberg cylinder 3×6              128    21.5 s  5e-6*  6.4 s   6e-6*  82 s   1e-6*
#     Hubbard cylinder 3×3, U = 4          256    13.4 s  4e-6   2.6 s   1e-5   58 s   1e-8
#     J1-J2 cylinder 4×4 (B3)              256    (8-site gates)  2.8 s  9e-7   21 s   1e-7
#     Heisenberg periodic chain L = 10    1024    15.5 s  5e-7   0.25 s  5e-7   3.0 s  2e-7
#     (* χ reached maxdim = 300: truncation-limited.)
# At β = 8 (B2): TEBD 3.7 s (1-F 5e-8), SwapTEBD 2.6 s (1e-7), TDVP 27 s (3e-9). Chains (TEBD vs
# TDVP): Heisenberg L = 12 0.32 s vs 4.2 s, Hubbard L = 8 0.75 s vs 9.0 s. Hence:
#   * d^w ≤ 64: TEBD and SwapTEBD cost about the same and TEBD is up to 2× more accurate; TEBD
#     is also what the tests, examples and benchmarks of this file validated.
#   * d^w > 64: SwapTEBD (two-site gates; distant sites are brought together by fermionic swap
#     gates, each a truncated SVD) is 3-60× faster than TEBD, whose gates grow as d^w, and 8-20×
#     faster than TDVP, with an error per step within 1-3× of TEBD's.
#   * TDVP has the smallest error per step (10-300× smaller 1-F at dβ = 0.1, when not limited by
#     truncation) at 7-30× the cost: choose it explicitly (`evolver = TDVP()`) when the step
#     error matters more than time.
# TEBD and SwapTEBD steps are palindromic (Strang), so their METTS averages are unbiased for
# H_eff and the step bias scales as dbeta² (section 7); use dbeta ≤ 0.05 with them (spinless
# cylinder at dβ = 0.05, TEBD: 1-F = 6e-7). The TDVP of the core expands the bond basis with
# global Krylov vectors at every step. Without the expansion, TDVP from a product state fails
# (1-F up to 7e-3); expanding only while χ < 16 or χ < 64 gave the same accuracy and saved only
# 10-40% of the time, so the expansion is always on.
#
# 9. NO lnZ; ENTROPY (entropy.jl). The chain uses only ratios of P (each collapse probability is
# normalized locally), so Z never appears. Integrate the energy from β = 0, where ln Z = ln D:
#     S(β) = ln D + βE(β) - ∫_0^β E(β') dβ'       (`entropy_from_energy`, on a fine β grid).
#
# 10. EXTENDING.
#   * New collapse basis: subtype CollapseBasis and implement `basis_matrix(b, s::Index)` (a d × d
#     unitary whose columns are the local basis states), or `collapse_blocks(b, L)` and
#     `basis_matrix(b, sites::AbstractVector{<:Index})` for blocks of sites. It then works with
#     `collapse`, `product_state` and the `collapse` keyword. Ideas: Haar-random pair unitaries
#     (Binder & Barthel), larger blocks, pairs along rungs of a cylinder.
#   * New evolver: any `AbstractEvolver` of the core (keyword `evolver`).
#   * Custom loops and measurements: `MettsSampler`, `metts_evolve`, `collapse`,
#     `metts_chain(…; callback)`, `chain_estimates`, `markov_estimate`, and
#     `measure(sampler, phi)` (a method of the core's `measure`).
#
# 11. WHERE THE NUMBERS COME FROM. examples/metts_exact_chains.jl: exact chains (τ_int, ρ(t),
# coverage; sections 5, 6). examples/metts_benchmarks.jl: benchmarks against ED or purification
# and the paired systematic checks (section 7). test/test_metts.jl: dbeta² ratios by exact
# enumeration, coverage against ED. Studies in experiments/metts/: lab_warmup, check_b9, analyze_b9
# (warm-up, section 3); lab_cylinder_tail (τ_int on chains and cylinders, section 5);
# lab_errorbars, lab_variants (error estimators compared), lab_splitrhat, lab_drift (drift
# diagnostics); lab_lowT, lab_lowT_skew, lab_lowT_pareto (heavy tails, section 6); check_beta1
# (the flagged β = 1 of examples/metts_heisenberg.jl, continued); check_tau2, check_swaptebd
# (exact METTS averages: dbeta² ratios of TEBD and SwapTEBD), check_b5_bias (step bias of local
# observables), check_cylinder_bias (step bias in examples/metts_cylinder.jl) (section 7);
# evolver_rule_check, evolver_bench (section 8); check_reference.py (ED columns of the
# benchmarks = data/reference/B<k>.dat).
# =============================================================================================

include("metts/bases.jl")
include("metts/statistics.jl")

# Warning thresholds of `simulate` (section 6 of the header).
const _METTS_RHAT_MAX = 1.05
const _METTS_ESS_MIN = 50

# The `:auto` evolver rule: TEBD if every Trotter gate is at most a 64 × 64 matrix, SwapTEBD
# otherwise (section 8 of the header).
const _METTS_TEBD_MAX_GATE = 64

# ---------------------------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------------------------

"""
    METTS(; nsamples = 400, nchains = 4, nwarmup = 10, dbeta = 0.05, cutoff = 1e-10,
          maxdim = 300, evolver = :auto, seed = 1, collapse = :auto, verbose = false)

Minimally entangled typical thermal states (White, PRL 102, 190601 (2009); Stoudenmire & White,
NJP 12, 055026 (2010)). Thermal averages are averages over Markov chains of states
`|φᵢ⟩ = e^{-βH/2}|i⟩/‖⋅‖`, evolved from product states `|i⟩` that are drawn by collapsing the
previous `|φ⟩`. Every β gets its own independent chains. The theory, with the measured
autocorrelation times and error-bar coverage, is in the header of `src/methods/metts.jl`.

# Parameters
- `nsamples`: requested total per β. Each chain keeps `cld(nsamples, nchains)` samples (at
  least 4), so the actual total is rounded up to a multiple of `nchains`.
- `nchains`: independent chains per β (≥ 2 for `R̂` and the between-chain error; 4 by default).
- `nwarmup`: samples discarded at the start of every chain. 10 suffices for paths of up to ~16
  sites; long canonical chains relax from their random start in ∝ L² samples (Heisenberg chain
  L = 32 at β = 4: ≈ 30 samples, so use `nwarmup = 40`). Check with `metts_chain(…; nwarmup = 0)`
  (header of `src/methods/metts.jl`, section 3).
- `dbeta`: largest β step. For β > 0, each sample is evolved by `n = ⌈β/dbeta⌉` steps of
  `τ = β/(2n)` to reach time `β/2`. The evolution has a step-size error of order `dbeta²`.
- `cutoff`, `maxdim`: MPS truncation during the evolution.
- `evolver`: `TEBD()`, `SwapTEBD()`, `TDVP(…)` (core evolvers), or `:auto`: `TEBD()` if every
  Trotter gate acts on at most 64 states (`d^w ≤ 64`, gates on `w` consecutive MPS sites of
  dimension `d`), else `SwapTEBD()`. So chains, ladders and spin cylinders up to `Ly = 5` get
  TEBD; periodic chains, Hubbard cylinders with `Ly ≥ 3` and long-range terms get SwapTEBD.
  `TDVP()` has the smallest step error but costs 7-30× more: pass it explicitly. See
  [`metts_evolver`](@ref).
- `seed`: chain `c` of the `k`-th β uses [`metts_rng`](@ref)`(seed, k, c)`; results are
  reproducible, and all chains are independent.
- `collapse`: the collapse bases, used in turn (see [`collapse_cycle`](@ref)): `:auto`, `:pairs`,
  `:z`, a [`CollapseBasis`](@ref), or a vector of them.
- `verbose`: print one line per β.

# Ensembles (`collapse = :auto`)

| ensemble           | sites                     | collapses, in turn               |
|:------------------ |:------------------------- |:-------------------------------- |
| `GrandCanonical()` | no QNs                    | `FourierBasis()` (x), `ZBasis()` |
| `Canonical(…)`     | QNs of the fixed charges¹ | P0, `ZBasis()`, P1, `ZBasis()`²  |

¹ If the site type has a QN rule for them (`"Electron"` has none for `Nup` alone).
² Pk = `PairBasis(within = fixed, offset = k)`, `fixed` = the charges of the sector.

z collapses keep every charge that is diagonal in z, so the grand-canonical chain needs basis
states that mix the local charges. In a canonical sector, z collapses alone (`collapse = :z`) need
the evolution to connect the whole sector and are slow at high temperature (`τ_int ∝ 1/β²`).
Symmetric pair collapses keep the sector and decorrelate the chain at any β; they also mix the
charges that a partial sector (`Canonical(Nup = 2)` for Hubbard) leaves free. `collapse = :pairs`
is about 2× more efficient than `:auto` at high temperature and worse at low temperature.

# Result of `simulate`
Columns, each with standard errors (`errorbars(td, name)`): `"energy"`, the observables, and
`"specific_heat"` = `β²(⟨H²⟩ - ⟨H⟩²)/L` (⟨H²⟩ averaged as `⟨φ|H²|φ⟩`). There are no `"lnZ"` and
`"entropy"` columns: METTS samples with ratios of probabilities, `Z` never appears. Integrate the
energy from β = 0 instead, on a fine β grid ([`entropy_from_energy`](@ref)).

`meta` holds [`standard_meta`](@ref) plus
- `"evolver"` (the evolver used, e.g. `"TEBD()"`), `"evolver_rule"`, `"dbeta"`, `"cutoff"`,
  `"maxdim"`, `"nsamples"` (samples kept per β, all chains), `"nsamples_per_chain"`,
  `"nchains"`, `"nwarmup"`, `"seed"`, `"collapse"` (the bases), `"conserve_qns"`, `"time_s"`;
- per β (vectors): `"maxlinkdim"` (largest bond dimension of the samples), `"truncerr"`
  (discarded weight of a sample's evolution, mean over the samples), `"nsteps"` (evolution
  steps per sample), `"time_s_beta"`;
- per β, statistics: `"tau_int"` (integrated autocorrelation time in samples, the largest over the
  columns; 1/2 for independent samples), `"ess"` (effective number of independent samples, the
  smallest over the columns), `"Rhat_max"` (largest R̂ over the columns), `"converged"` (all
  columns have `R̂ ≤ 1.05` and `ess ≥ 50`), `"skewness"` (sample skewness of the energies of
  all samples: ≳ 2 at low temperature, where the error bars are less reliable, see below);
- per column and β (`Dict` column → vector): `"Rhat"` (Gelman–Rubin R̂), `"tau_int_columns"`.
Constant columns (e.g. the density in a canonical ensemble) have zero error and `NaN` statistics.

# Error bars
Every column gets [`markov_estimate`](@ref) over the chains: the larger of the error from the
autocorrelation time and the error from the spread of the chain means. If any column at some β
has `R̂ > 1.05` or fewer than 50 effective samples, `simulate` warns and sets
`meta["converged"]` to false at that β: increase `nsamples` (or try `collapse = :pairs` at high
temperature). Error bars cover only the statistical error. Check the time step (rerun with
`dbeta/2`, same seed: paired chains, so the difference is much less noisy than either run) and
the truncation (`meta["truncerr"]`; rerun with `cutoff/100`) separately. β = 0 is sampled
exactly, with independent uniform product states. [`metts_report`](@ref) compares a result with
a reference (e.g. ED) in units of the error bars.

At low temperature (β·gap ≫ 1 in a finite system) the energies of the samples have a long upper
tail: a few rare samples are dominated by excited states. Runs that miss them give energies and
specific heats that are too low, with error bars that are too small, and nothing in the run
flags it (exact chains on a 4×3 cylinder at β = 8: 74-84% of the runs within 2σ for 100-1600
samples, instead of 95%). `meta["skewness"] ≳ 2` marks this regime: increase `nsamples` until
the estimates stop drifting upwards, or use `Purification` (header of `src/methods/metts.jl`,
section 6).

# Example
```julia
model = HeisenbergChain(L = 16)
method = METTS(nsamples = 400, dbeta = 0.05)
met = simulate(method, model, [1.0, 2.0, 4.0]; ensemble = Canonical(Sz = 0))
met["energy"], errorbars(met, "energy"), met.meta["Rhat"]["energy"], met.meta["tau_int"]
metts_report(met, nothing)        # values, error bars, R̂ and τ_int of every column and β
```
`METTS(m; kwargs...)` copies `m` with some fields changed, e.g. `METTS(m; dbeta = m.dbeta / 2)`.
For custom analyses, see [`metts_chain`](@ref) and [`MettsSampler`](@ref).
"""
struct METTS <: ThermalMethod
    nsamples::Int
    nchains::Int
    nwarmup::Int
    dbeta::Float64
    cutoff::Float64
    maxdim::Int
    evolver::Union{Symbol, AbstractEvolver}
    seed::Int
    collapse::Union{Symbol, Vector{CollapseBasis}}
    verbose::Bool
end
function METTS(;
        nsamples::Integer = 400, nchains::Integer = 4, nwarmup::Integer = 10,
        dbeta::Real = 0.05, cutoff::Real = 1.0e-10, maxdim::Integer = 300, evolver = :auto,
        seed::Integer = 1, collapse = :auto, verbose::Bool = false
    )
    nchains ≥ 1 || throw(ArgumentError("nchains must be ≥ 1, got $nchains"))
    cld(nsamples, nchains) ≥ 4 || throw(ArgumentError(
        "nsamples = $nsamples gives fewer than 4 samples per chain with nchains = $nchains; " *
        "increase nsamples or decrease nchains"))
    nwarmup ≥ 0 || throw(ArgumentError("nwarmup must be ≥ 0, got $nwarmup"))
    dbeta > 0 || throw(ArgumentError("dbeta must be positive, got $dbeta"))
    cutoff ≥ 0 || throw(ArgumentError("cutoff must be ≥ 0, got $cutoff"))
    maxdim ≥ 1 || throw(ArgumentError("maxdim must be ≥ 1, got $maxdim"))
    evolver isa AbstractEvolver || evolver === :auto || throw(ArgumentError(
        "evolver must be :auto or an AbstractEvolver (TEBD(), SwapTEBD(), TDVP(...)), " *
        "got $(repr(evolver))"))
    bases = _collapse_spec(collapse)
    return METTS(
        Int(nsamples), Int(nchains), Int(nwarmup), Float64(dbeta), Float64(cutoff), Int(maxdim),
        evolver, Int(seed), bases, verbose
    )
end

"""
    METTS(m::METTS; kwargs...) -> METTS

A copy of `m` with the parameters in `kwargs` changed, e.g. `METTS(m; dbeta = m.dbeta / 2)` or
`METTS(m; cutoff = m.cutoff / 100)` for the checks of the systematic errors (same seed).
"""
METTS(m::METTS; kwargs...) = METTS(; (f => getfield(m, f) for f in fieldnames(METTS))..., kwargs...)

"""
    method_label(::METTS) = "metts"

Label of METTS results in column names (`energy_metts`, `denergy_metts`).
"""
method_label(::METTS) = "metts"

collapse_cycle(m::METTS, model::AbstractModel, ensemble::AbstractEnsemble) =
    collapse_cycle(m.collapse, model, ensemble)

"""
    metts_rng(seed, k = 1, c = 1) -> MersenneTwister

The random number generator of chain `c` at the `k`-th β of `simulate(METTS(seed = seed), …)`.
It is seeded with the tuple `(seed, k, c)`, so every chain has its own stream: chains at different
β are independent (their errors are uncorrelated, as [`entropy_from_energy`](@ref) assumes), and
runs with different seeds share no chain. (`MersenneTwister(seed + c - 1)` would give the same
streams at every β, and seeds 1 and 2 would share all but one chain.)

```julia
td = simulate(METTS(seed = 7), model, [1.0, 2.0])
s = MettsSampler(model, 2.0; method = METTS(seed = 7))
chain3 = metts_chain(s, metts_rng(7, 2, 3))          # chain 3 of β = 2 above
```
"""
metts_rng(seed::Integer, k::Integer = 1, c::Integer = 1) =
    MersenneTwister(UInt32[seed % UInt32, (seed >> 32) % UInt32, k % UInt32, c % UInt32])

"""
    metts_evolver(method::METTS, model) -> AbstractEvolver

The evolver of `method` for `model`: `method.evolver` if it is an `AbstractEvolver`; for
`evolver = :auto`, `TEBD()` if every Trotter gate is at most a 64 × 64 matrix, `SwapTEBD()`
otherwise. A TEBD gate acts on the `w` consecutive MPS sites spanned by the terms with the same
leftmost site (`term_windows`), a `d^w × d^w` matrix for local dimension `d`; SwapTEBD uses
two-site gates and brings distant sites together with (fermionic) swap gates.

Examples: Heisenberg chain `2²`, Hubbard chain `4²`, spin ladder `2³`, Hubbard ladder `4³`, spin
cylinder `Ly = 5` (`2⁶`) → TEBD; Hubbard cylinder `Ly = 3` (`4⁴`), spin cylinder `Ly = 6`
(`2⁷`), periodic chain `L ≥ 7` (`w = L`) → SwapTEBD.

Evidence (one METTS evolution to β = 2, dβ = 0.1, against the exact one; header of
`src/methods/metts.jl`, section 8): up to `d^w = 64` TEBD and SwapTEBD take about the same time
(TEBD up to 2× more accurate); above, SwapTEBD is 3-60× faster than TEBD (Hubbard cylinder
3×3: 2.6 s vs 13.4 s; periodic chain L = 10: 0.25 s vs 15.5 s) and 8-20× faster than TDVP, with
an error within 1-3× of TEBD's. `TDVP()` has the smallest error per step (1-F 10-300× smaller)
at 7-30× the cost of TEBD: choose it explicitly when that matters.

```julia
metts_evolver(METTS(), Hubbard(Cylinder(4, 3)))                     # SwapTEBD()
metts_evolver(METTS(evolver = TDVP()), Hubbard(Cylinder(4, 3)))     # TDVP(…)
```
"""
function metts_evolver(method::METTS, model::AbstractModel)
    method.evolver isa AbstractEvolver && return method.evolver
    _, gate = _metts_max_gate(model)
    return gate ≤ _METTS_TEBD_MAX_GATE ? TEBD() : SwapTEBD()
end

# (w, d^w) of the largest Trotter gate of `model`.
function _metts_max_gate(model::AbstractModel)
    w = maximum((length(first(win)) for win in term_windows(hamiltonian_terms(model))); init = 1)
    return w, Float64(local_dim(sitetype(model)))^w
end

# ---------------------------------------------------------------------------------------------
# One β: sampler and chains
# ---------------------------------------------------------------------------------------------

include("metts/chain.jl")

# ---------------------------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------------------------

"""
    simulate(method::METTS, model, betas; ensemble = GrandCanonical(),
             observables = default_observables(model)) -> ThermalData

METTS estimates with standard errors at every β. Each β runs `method.nchains` independent chains
(chain `c` of the `k`-th β uses [`metts_rng`](@ref)`(method.seed, k, c)`), combined by
[`chain_estimates`](@ref). Columns: `"energy"`, the observables, `"specific_heat"`. Warns at a β
whose error bars are unreliable (`R̂ > 1.05` or fewer than 50 effective samples in some column).
See [`METTS`](@ref) for the parameters, the ensembles and `meta`.
"""
function simulate(
        method::METTS, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t0 = time()
    bs = check_betas(betas)
    setup = _metts_setup(model, ensemble, method, observables)
    cols = [setup.names; "specific_heat"]
    rows = [_metts_at_beta(setup, k, β, cols) for (k, β) in enumerate(bs)]

    # Each β produces a row of estimates. ThermalData stores one vector per column.
    td = ThermalData(method_label(method), bs; meta = standard_meta(method, model, ensemble))
    rhat = Dict{String, Vector{Float64}}()
    taus = Dict{String, Vector{Float64}}()
    for col in cols
        estimates = [r.estimates[col] for r in rows]
        setcolumn!(td, col, [e.value for e in estimates]; errors = [e.error for e in estimates])
        rhat[col] = [e.rhat for e in estimates]
        taus[col] = [e.tau_int for e in estimates]
    end
    C, n = method.nchains, _per_chain(method)
    w, gate = _metts_max_gate(model)
    rule = if method.evolver === :auto
        "auto: largest Trotter gate d^w = $(round(Int, min(gate, 1.0e18))) (w = $w MPS sites) " *
            (gate ≤ _METTS_TEBD_MAX_GATE ? "≤" : ">") * " $(_METTS_TEBD_MAX_GATE)"
    else
        "user"
    end
    merge!(td.meta, Dict{String, Any}(
        "evolver" => string(setup.evolver), "evolver_rule" => rule,
        "dbeta" => method.dbeta, "cutoff" => method.cutoff, "maxdim" => method.maxdim,
        "nsamples" => C * n, "nsamples_per_chain" => n, "nchains" => C,
        "nwarmup" => method.nwarmup, "seed" => method.seed,
        "collapse" => join(string.(setup.cycle), ", "),
        "conserve_qns" => hasqns(first(setup.sites)),
        "time_s" => time() - t0, "time_s_beta" => [r.time_s for r in rows],
        "maxlinkdim" => [r.maxlinkdim for r in rows], "truncerr" => [r.truncerr for r in rows],
        "nsteps" => [r.nsteps for r in rows], "tau_int" => [r.tau_int for r in rows],
        "ess" => [r.ess for r in rows], "Rhat_max" => [r.rhat_max for r in rows],
        "converged" => BitVector([r.converged for r in rows]),
        "skewness" => [r.skewness for r in rows], "Rhat" => rhat, "tau_int_columns" => taus,
    ))
    return td
end

# Only the summaries survive this call, not the sampler or its chains of individual samples.
function _metts_at_beta(setup, k, β, cols)
    t0 = time()
    method = setup.method
    sampler = _sampler(setup, β)
    chains = [metts_chain(sampler, metts_rng(method.seed, k, c)) for c in 1:method.nchains]
    estimates = chain_estimates(chains)

    # Worst mixing across columns, excluding undefined diagnostics (e.g. a fixed charge).
    tau_int = _nanmax(estimates[col].tau_int for col in cols)
    ess = _nanmin(estimates[col].ess for col in cols)
    rhat_max = _nanmax(estimates[col].rhat for col in cols)
    skewness = _skewness(reduce(vcat, [ch["energy"] for ch in chains]))
    maxlinkdim = round(Int, maximum(maximum(ch["maxlinkdim"]) for ch in chains))
    truncerr = mean(mean(ch["truncerr"]) for ch in chains)

    bad = _unreliable_columns(estimates, cols)
    converged = isempty(bad)
    if !converged
        @warn string(
            "METTS at β = $β: unreliable error bars for ", join(bad, ", "), " (",
            method.nchains, " chains × ", _per_chain(method), " samples). Fewer than ",
            "$(_METTS_ESS_MIN) effective samples, or chains that disagree (R̂ > $(_METTS_RHAT_MAX)): ",
            "the chains are too short for their autocorrelation time (or still relax from ",
            "their random start). Increase nsamples (or try collapse = :pairs at high ",
            "temperature; for long canonical chains also nwarmup).")
    end
    time_s = time() - t0
    if method.verbose
        energy, heat = estimates["energy"], estimates["specific_heat"]
        @printf("METTS β = %-8.4g E/L = %.6f ± %.6f   C/L = %.5f ± %.5f   ", β,
            energy.value, energy.error, heat.value, heat.error)
        @printf("tau_int = %5.2f  R̂ ≤ %.3f%s   maxlinkdim = %3d   (%.1f s)\n", tau_int,
            rhat_max, converged ? "" : " (unreliable)", maxlinkdim, time_s)
    end
    return (; estimates, tau_int, ess, rhat_max, converged, skewness, maxlinkdim, truncerr,
        nsteps = sampler.nsteps, time_s)
end

# Sample skewness E[(x - x̄)³]/σ³ (NaN for constant samples).
function _skewness(x::AbstractVector{<:Real})
    m = mean(x)
    s = sqrt(mean(abs2, x .- m))
    return s > 1.0e-12 * max(1.0, abs(m)) ? mean(((x .- m) ./ s) .^ 3) : NaN
end

# Columns of `est` whose error bar is unreliable, with the reason.
function _unreliable_columns(est, cols)
    bad = String[]
    for col in cols
        e = est[col]
        reasons = String[]
        if e.rhat > _METTS_RHAT_MAX
            push!(reasons, @sprintf("R̂ = %.3f", e.rhat))
        end
        if e.ess < _METTS_ESS_MIN
            push!(reasons, @sprintf("%.0f effective samples, tau_int = %.1f", e.ess, e.tau_int))
        end
        isempty(reasons) || push!(bad, col * " (" * join(reasons, ", ") * ")")
    end
    return bad
end

# ---------------------------------------------------------------------------------------------
# Comparison with a reference
# ---------------------------------------------------------------------------------------------

"""
    metts_report([io::IO = stdout,] td::ThermalData, reference::ThermalData; names)
        -> Vector{Float64}

Print a METTS result `td` (from `simulate(::METTS, …)`) next to a reference at the same β values,
e.g. `simulate(ExactDiag(), …)`. For every common β and column: value ± error bar, the reference
value, the deviation in units of the error bar `Δ/σ = (td - reference)/σ`, and the Gelman–Rubin
`R̂` and autocorrelation time `τ_int` of the column (in samples); with `reference = nothing`, only
the values and their diagnostics, at every β of `td`. Per β: the smallest effective
number of samples, the largest `R̂`, the largest bond dimension `χ` of the METTS, the mean
truncation error per METTS (discarded weight summed over its steps), the number of steps per
METTS and the time. At the end: how many deviations lie within 1σ and 2σ (≈ 68% and 95% for
correct Gaussian error bars). Points with error bar 0 (columns fixed by the sector, e.g. `sz`
at `Sz = 0`) are skipped. Returns the deviations `Δ/σ` of the printed points. If the reference
has error bars itself (a cross-method reference such as purification, where ED is out of reach),
they are added in quadrature: `σ = √(σ_METTS² + σ_ref²)`.

The error bars are statistical. A systematic error (time step, truncation) shows up as
deviations that grow like √nsamples; `|Δ/σ| > 3` at several points (marked `!`) means either
such a bias or unreliable error bars (check `R̂`, `τ_int` and `td.meta["converged"]`).

```julia
model, ens, betas = Heisenberg(Chain(10)), Canonical(Sz = 0), [0.5, 1.0, 2.0]
z = metts_report(simulate(METTS(), model, betas; ensemble = ens),
                 simulate(ExactDiag(), model, betas; ensemble = ens))
count(x -> abs(x) < 2, z) / length(z)            # ≈ 0.95
```
"""
metts_report(td::ThermalData, ref::Union{Nothing, ThermalData}; kwargs...) =
    metts_report(stdout, td, ref; kwargs...)

function metts_report(
        io::IO, td::ThermalData, ref::Union{Nothing, ThermalData};
        names = filter(
            n -> (ref === nothing || haskey(ref, n)) && errorbars(td, n) !== nothing, td.names
        )
    )
    idx = ref === nothing ? [(i, 0) for i in eachindex(td.betas)] : _match_betas(td, ref)
    isempty(idx) && throw(ArgumentError("no common β values"))
    m = td.meta
    percol(key, col, i) = haskey(m, key) && haskey(m[key], col) ? m[key][col][i] : NaN
    perβ(key, i) = haskey(m, key) ? m[key][i] : NaN
    z = Float64[]
    @printf(io, "  %6s  %-14s %25s%s %6s %6s\n", "β", "column", "METTS",
        ref === nothing ? "" : @sprintf(" %14s %7s", "reference", "Δ/σ"), "R̂", "τ_int")
    for (i, k) in idx
        β = td.betas[i]
        for col in names
            v, σ = td[col][i], errorbars(td, col)[i]
            σ > 0 || continue
            comparison, flag = "", ""
            if ref !== nothing
                σref = errorbars(ref, col) === nothing ? 0.0 : errorbars(ref, col)[k]
                push!(z, (v - ref[col][k]) / hypot(σ, σref))
                comparison = @sprintf(" %14.6f %+7.2f", ref[col][k], z[end])
                flag = abs(z[end]) > 3 ? "  !" : ""
            end
            @printf(io, "  %6.4g  %-14s %12.6f ± %-10.6f%s %6.3f %6.2f%s\n", β, col, v, σ,
                comparison, percol("Rhat", col, i), percol("tau_int_columns", col, i), flag)
        end
        @printf(io, "  %6.4g  effective samples ≥ %.0f, R̂ ≤ %.3f, χ ≤ %.0f, truncation %.1e, ",
            β, perβ("ess", i), perβ("Rhat_max", i), perβ("maxlinkdim", i), perβ("truncerr", i))
        @printf(io, "%.0f steps/METTS, %.1f s%s\n", perβ("nsteps", i), perβ("time_s_beta", i),
            perβ("converged", i) == false ? "  (unreliable error bars)" : "")
    end
    ref === nothing && return z
    npoints = length(z)
    n1, n2 = count(x -> abs(x) < 1, z), count(x -> abs(x) < 2, z)
    @printf(io, "  within 1σ: %d of %d (%.0f%%, 68%% expected), ", n1, npoints,
        100n1 / max(npoints, 1))
    @printf(io, "within 2σ: %d (%.0f%%, 95%% expected), largest |Δ/σ| = %.2f\n",
        n2, 100n2 / max(npoints, 1), maximum(abs, z; init = 0.0))
    return z
end

# ---------------------------------------------------------------------------------------------
# Entropy by thermodynamic integration
# ---------------------------------------------------------------------------------------------

include("metts/entropy.jl")

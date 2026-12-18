# Finite-temperature tensor networks: survey, XTRG and typicality

For runnable examples with the source explained line by line, start with the
[hands-on tutorial](../tutorial/hands_on/README.md). For proposed extensions, see
[next methods](next_methods.md).

This document has three parts:

1. **Survey** (§1–§3): the main tensor-network routes to finite-temperature properties. For each:
   the key idea, what it computes, its cost, how it compares with purification and METTS, and
   when to use it. A comparison table closes the survey.
2. **Two implementations** in `src/methods/` (§4–§7): `XTRG` (exponential thermal tensor
   renormalization group) and `Typicality` (thermal pure quantum states built from random MPS).
   Both are complete `ThermalMethod`s that work with every model, lattice and ensemble of the
   package. This part explains why these two were chosen, how they work, and how they were
   validated against exact diagonalization. It ends with an accuracy-versus-cost comparison
   with `Purification`.
3. **Recommendations** (§8) for chains and cylinders, spins and fermions. Then caveats and next
   steps (§9) and references (§10).

Notation: H is the Hamiltonian, β = 1/T, ρ(β) = e^{−βH}, Z = Tr ρ. L is the number of sites,
d the local dimension and D = d^L (or the sector dimension in a canonical ensemble). χ is an MPS
bond dimension, D_ρ an MPO bond dimension. "Canonical" means a fixed sector of conserved charges
(N, S^z) and "grand canonical" means the full Hilbert space. All quantities are per site, as
everywhere in the package.

---------------------------------------------------------------------------------------------

## 1. What a finite-temperature method has to deliver

| quantity | how it is obtained | which methods give it directly |
|:--|:--|:--|
| ⟨O⟩_β = Tr(ρO)/Z | a trace with ρ, or an average over states | all |
| energy E, specific heat C = β²(⟨H²⟩ − ⟨H⟩²)/L | ⟨H⟩, ⟨H²⟩ | all |
| ln Z, free energy F = −T ln Z | the normalization of ρ(β) | density-matrix methods (purification, XTRG, SETTN, tanTRG), typicality, transfer matrices |
| entropy S = ln Z + βE | needs ln Z | the same; METTS only through ∫ E dβ |
| real-time dynamics ⟨A(t)B⟩_β | time evolution of a thermal state | purification (+ ancilla tricks), METTS, typicality |

ln Z and S are the hard quantities. A method that only samples states, such as METTS, gets them
only through thermodynamic integration, S(β) = S(0) + β E(β) − ∫₀^β E dβ'. That integral needs a
dense β grid down to β = 0, and it accumulates the statistical errors.

---------------------------------------------------------------------------------------------

## 2. Survey

### 2.1 Purification / ancilla / matrix product density operators

**Idea.** Write ρ(β) as the partial trace of a pure state on a doubled system (one ancilla per
site): ρ(β) ∝ Tr_anc |ψ(β)⟩⟨ψ(β)|, with |ψ(β)⟩ = e^{−βH/2} |ψ(0)⟩. In the full space
|ψ(0)⟩ is a product of maximally entangled physical–ancilla pairs. In a fixed sector it is a
sum over allowed configurations, so the initial reduced state is Π/Tr Π, not a product.
The state is then evolved in imaginary time with any MPS time stepper: TEBD, TDVP, or the
W^{I,II} MPO. Equivalently, |ψ(β)⟩ is the vectorized MPO of ρ(β/2), and it is the thermofield
double state (§2.8) up to a unitary on the ancillas. Verstraete, García-Ripoll and Cirac (2004)
and Zwolak and Vidal (2004) introduced matrix product density operators (MPDO). Feiguin and
White (2005) formulated the ancilla method for DMRG.

**Computes.** Everything: ⟨O⟩, E, C (from ⟨H²⟩), ln Z (from the norm of |ψ(β)⟩), S, and
real-time correlation functions. For the dynamics, evolving the ancillas backwards in time
(Karrasch, Bardarson, Moore 2012) slows down the growth of entanglement.

**Cost.** β/dβ steps. Each step costs O(L χ³ d^{O(1)}) on 2L sites, and χ grows as T falls
(roughly like the exponential of the operator entanglement of ρ(β/2)). The errors are the
Trotter step error, O(dβ²) for second-order steps, and the truncation error. Both are
systematically controlled.

**Strengths.** Deterministic, with no statistical error. It gives the whole β curve in one run,
with no restriction on observables. Canonical ensembles come from sector-restricted initial
states, and quantum numbers can be used. It is the standard reference method for chains.
**Weaknesses.** χ must describe the mixed state, which is larger than a pure state at low T. The
cost is linear in β/dβ. Ancilla gauge freedom wastes bond dimension unless it is fixed: Hauschild
et al. (2018) choose disentanglers on the ancillas to fix it.

**Use.** The default for chains and narrow cylinders at all temperatures. In this package:
`Purification`.

### 2.2 METTS: minimally entangled typical thermal states

**Idea** (White 2009; Stoudenmire and White 2010). Write ρ/Z = Σᵢ P(i) |φᵢ⟩⟨φᵢ| in a product
basis. Set wᵢ = ⟨i|e^{−βH}|i⟩, |φᵢ⟩ = e^{−βH/2} |i⟩/√wᵢ and P(i) = wᵢ/Z. A Markov chain
samples P(i): evolve |i⟩ to |φᵢ⟩, measure, collapse |φᵢ⟩ onto a new product state |j⟩ with
probability |⟨j|φᵢ⟩|², and repeat. In exact evolution the forward and reverse flows between
the two bases agree. Alternating collapse bases
reduces the autocorrelation (Binder and Barthel 2015).

**Computes.** ⟨O⟩, E, and C (from ⟨H²⟩ in each METTS). ln Z and S are not available directly:
P(i) is only known up to Z.

**Cost.** One pure-state evolution 0 → β per sample. The bond dimension χ is that of a pure state
("minimally entangled"), much smaller than a purification at low T. The number of samples needed
is set by the variance and the autocorrelation time. Errors: statistics (binning, R̂), the Trotter
step and truncation. Samples are correlated; burn-in is needed; one chain works at one β.

**Strengths.** The cheapest route to low temperatures on wide systems. Wietek et al. (2021)
used it for the doped 2D Hubbard model on width-four cylinders. Its samples also give "snapshots"
of the thermal state. **Weaknesses.** Statistical errors; slow mixing at high T in a canonical
sector (the product states change little); no ln Z or S.

**Use.** Low-T observables on cylinders, when purification's χ is too large. In this package:
`METTS`.

### 2.3 SETTN: series-expansion thermal tensor network

**Idea** (Chen, Liu, Chen, Li 2017). Expand ρ(β) = Σ_n (−β)ⁿ Hⁿ/n! with the powers Hⁿ computed
as MPOs (variational products H·Hⁿ⁻¹). The moments Tr Hⁿ then give Z(β) and E(β) on a continuous
β range, from a single set of MPOs.

**Computes.** ln Z, E, C, S and observables (Tr(Hⁿ O)), with no Trotter error.

**Cost.** The order needed grows like β‖H‖ ∝ βL, and the powers Hⁿ need a growing D_ρ. The
alternating series loses precision at large β (cancellations). In practice it is a high-T method
and the starting point of XTRG.

**In this package.** The Taylor series that `XTRG` uses for ρ(τ₀) at tiny τ₀ is SETTN; see §5.

### 2.4 XTRG: exponential thermal tensor renormalization group

**Idea** (Chen, Chen, Chen, Li, Weichselbaum 2018). Start from an accurate MPO ρ(τ₀) at tiny τ₀
(SETTN), then square it: ρ(2b) = ρ(b)ρ(b). n MPO products reach β = 2ⁿτ₀, so the temperature
falls exponentially with the number of steps. Each product is compressed back to bond dimension
D_ρ (variationally or by SVD). Measurements use the bilayer form Tr(ρ(β/2) O ρ(β/2)†). The same
group applied XTRG to the Fermi–Hubbard model (Chen et al. 2021).

**Computes.** ln Z (accumulated exactly from the normalizations), E, C, S and observables. There
is no Trotter error.

**Cost.** log₂(β/τ₀) MPO products, each O(L D_ρ⁴ d^{O(1)}), against O(D_ρ³) per Trotter step for
purification. ρ(β/2) has the same bond dimension as the purification at β: the two represent the
same object. XTRG gains at low T, where purification needs many steps; on a logarithmic β grid;
and whenever ln Z must be very accurate. Here it was on par with purification for d = 2 chains
(and the most accurate at the highest accuracy), and slower for the d = 4 Hubbard chain and the
4×3 cylinders (§7.3). The natural β grid is geometric: β = 2ᵏτ₀. Other β values need extra runs,
interleaved τ₀ values, or extra products.

**Strengths.** Very few steps; the truncation happens at "renormalized" energy scales, which the
XTRG paper relates to the exponential speed-up. ln Z and S are directly accurate. **Weaknesses.**
Each step costs D_ρ⁴; the β grid is not arbitrary; truncation errors made at high T must be tiny,
because they are amplified by the later squarings (see §5.3).

**Use.** Thermodynamics (C, S, ln Z, susceptibilities) of chains and cylinders down to low T. For
cylinders the XTRG paper exploits SU(2) symmetry (QSpace) and keeps several hundred multiplets,
up to ≈ 2400 U(1) states; with U(1) symmetry only, the D_ρ ≤ 300 used here is not enough for
4×3 cylinders at low T (§7.1). In this package: `XTRG` (§5).

### 2.5 tanTRG: tangent-space thermal tensor renormalization group

**Idea** (Li, Gao, He, Qi, Chen, Li 2023). Evolve the MPO ρ(β) in imaginary time with the
time-dependent variational principle (TDVP), i.e. project dρ/dβ onto the tangent space of MPOs of
fixed bond dimension. A TDVP step costs O(D_ρ³), instead of O(D_ρ⁴) for an XTRG product, so much
larger D_ρ fit. The authors simulated the 2D Hubbard model on wide cylinders this way.

**Computes.** The same as XTRG.

**In this package.** `Purification(evolver = TDVP())` evolves a related vectorized state.
It is not a tanTRG implementation: the operator representation, initialization, basis
expansion and projection scheme matter for cost and accuracy.

### 2.6 Transfer-matrix methods: TMRG, LTRG

**Idea.** The Trotter–Suzuki decomposition maps a 1D quantum chain to a 2D classical network.
For an infinite, translation-invariant chain, the free energy per site is f = −T ln λ_max of
the quantum transfer matrix, which runs along the spatial direction, in the thermodynamic limit.
TMRG builds the transfer matrix with DMRG along the Trotter direction (Bursill, Xiang, Gehring
1996; Wang and Xiang 1997; Shibata 1997). LTRG instead contracts the 2D network with a linearized
tensor RG / iTEBD-like scheme for an infinite MPO (Li et al. 2011). LTRG++ adds a symmetric
second-order version (Dong et al. 2017).

**Computes.** f, E, C, S and susceptibilities, directly in the thermodynamic limit (no
finite-size effects); dynamics with extra work.

**Strengths.** No finite-size extrapolation for translation-invariant chains. **Weaknesses.**
Infinite and homogeneous systems only: no open clusters, no impurities, no fixed particle number.
The transfer matrix is non-Hermitian. Ladders and cylinders become expensive quickly.

**Use.** Thermodynamic-limit chains. Not a fit for this package, which works with finite chains
and cylinders and with canonical ensembles. Finite-size effects here are controlled by L.

### 2.7 Typicality: TPQ states, random-state trace estimators, random MPS

**Idea.** Tr A = E⟨r|A|r⟩ for random vectors with E[|r⟩⟨r|] = 1 (Hutchinson 1989). Hence

    Z = E⟨r|e^{−βH}|r⟩,    ⟨O⟩ = E⟨r|e^{−βH/2} O e^{−βH/2}|r⟩ / E⟨r|e^{−βH}|r⟩.

For Haar-random |r⟩ in a large Hilbert space, a single sample already gives ⟨O⟩ with an error
exponentially small in L (self-averaging, "canonical thermal pure quantum states"; Sugiura and
Shimizu 2012, 2013). With Lanczos instead of e^{−βH/2}, this is the finite-temperature Lanczos
method (Jaklič and Prelovšek 1994; the package's `FTLM`). With MPS, |r⟩ must have low
entanglement:
- random MPS (Garnerone, de Oliveira, Zanardi 2010);
- TPQ-MPS, which build in the volume-law entanglement of high-T TPQ states (Iwaki, Shimizu,
  Hotta 2021);
- random phase product states (Iitaka 2020; Goto, Kaneko, Danshita 2021).

**Computes.** Everything, including ln Z and S (from the average norm), and dynamics, all with
statistical errors.

**Cost.** One pure-state evolution 0 → β_max per sample, which gives every β at once. The samples
are independent (no Markov chain, no burn-in) and trivially parallel. The variance depends on
the initial-state ensemble. For product states it grows like D·IPR(ground state), exponentially
in L at low T. Random MPS with bond dimension χ₀ interpolate towards the Haar limit. Low T is
the hard regime: the norm weights ⟨ψᵢ|ψᵢ⟩ become broadly distributed, and few samples dominate.

**Strengths.** Unbiased (up to the O(1/n) bias of the ratio) estimates of ln Z and S with honest
error bars; independent samples; any β grid. **Weaknesses.** Statistical errors that grow at
low T and with L; pure states of moderate entanglement.

**Use.** High and intermediate T, error bars on ln Z and S, and independent cross-checks of
deterministic methods. In this package: `Typicality` (§6).

### 2.8 Thermofield double

**Idea** (Takahashi and Umezawa 1975). |TFD(β)⟩ = Z^{−1/2} Σₙ e^{−βEₙ/2} |n⟩|ñ⟩ purifies ρ(β).
It equals the ancilla purification of §2.1 up to a unitary on the ancillas. TN algorithms for
the TFD are therefore purification. The TFD language matters for quantum algorithms, e.g.
variational TFD preparation on quantum hardware (Wu and Hsieh 2019), and for real-time evolution
with H ⊗ 1 − 1 ⊗ H̃, which reduces entanglement growth (the ancilla backward evolution of
Karrasch et al. 2012).

### 2.9 Thermalization- and Lindblad-based preparation

**Idea.** Prepare ρ(β) as the fixed point of a dissipative process that satisfies detailed
balance: a Davies/KMS Lindbladian, or a quantum Metropolis walk. Examples are quantum Metropolis
sampling (Temme et al. 2011) and efficient quantum Gibbs samplers (Chen, Kastoryano, Brandão,
Gilyén 2023). Classically, Lindblad evolution of an MPO is the same machinery as purification
(Verstraete et al. 2004; Zwolak and Vidal 2004). Weimer, Kshetrimayum and Orús (2021) review the
simulation of open quantum many-body systems.

**Assessment.** On classical computers, imaginary-time methods reach ρ(β) directly, while a
Lindbladian must be run for its mixing time, which grows at low T. These schemes matter for
thermal-state preparation on quantum hardware, and their MPO simulation could reuse the XTRG
machinery of this package (MPO products, sector projectors). They are not a competitive classical
route to equilibrium properties.

### 2.10 Two dimensions (briefly)

- **PEPO/PEPS** for ρ(β), with ancillas or variationally (Czarnik, Cincio, Dziarmaga 2012;
  Czarnik and Dziarmaga 2015), or with "tensor network annealing" (Kshetrimayum, Rizzi, Eisert,
  Orús 2019). These are true 2D methods without a cylinder bias, but expensive, and their
  accuracy is limited by the environment approximations.
- **Tensor renormalization group** contractions of 2D (classical, or Trotterized quantum)
  partition functions (Levin and Nave 2007; HOTRG, Xie et al. 2012).
- **Cylinders with MPS/MPO methods.** XTRG, tanTRG, METTS and purification on cylinders of
  width 4–8 are today's workhorses for 2D quantum lattice models at finite T (Chen et al. 2018;
  Wietek et al. 2021; Li et al. 2023). This is the route this package takes; see `src/twod/`
  and `docs/2D_ROADMAP.md` for lattice orderings and wider cylinders.

---------------------------------------------------------------------------------------------

## 3. Comparison

| method | object | steps to reach β | cost per step | statistical? | ln Z, S | best regime |
|:--|:--|:--|:--|:--|:--|:--|
| purification | MPS on 2L sites (≅ MPO ρ(β/2)) | β/dβ | χ³ | no | yes | all T, chains/cylinders |
| METTS | pure MPS | β/dβ per sample | χ³ (pure-state χ) | yes (Markov chain) | no | low T, wide systems |
| SETTN | MPOs Hⁿ | order ∝ βL | D_ρ³–D_ρ⁴ | no | yes | high T |
| XTRG | MPO ρ(β/2) | log₂(β/τ₀) | D_ρ⁴ | no | yes, very accurate | thermodynamics of d = 2 chains down to low T, geometric β grid |
| tanTRG | MPO ρ(β) via TDVP | β/dβ (large dβ) | D_ρ³ | no | yes | large D_ρ: d = 4 models, wide cylinders |
| TMRG/LTRG | transfer matrix / infinite MPO | Trotter steps | χ³ | no | yes | infinite homogeneous chains |
| typicality | pure MPS from random states | β/dβ per sample, all β | χ³ | yes (independent) | yes, with error bars | high/intermediate T, cross-checks |
| TFD | = purification | | | | | quantum algorithms |
| Lindblad/Gibbs samplers | MPO or quantum device | mixing time | | | | state preparation |
| PEPO/TRG | 2D tensor networks | | high powers of D | no | yes | true 2D |

---------------------------------------------------------------------------------------------

## 4. What XTRG and typicality add

Compare these methods with `Purification` (deterministic, ancillas, TEBD/TDVP) and `METTS`
(sampling, pure states).

- **XTRG** adds a different way of reaching low temperature: logarithmically many MPO products,
  no Trotter error, and very accurate ln Z and S. It reuses only core pieces: `to_mpo`, the
  sector automaton and the observables. Its building blocks are also new to the package: the
  sector projector as an MPO, MPO products, and bilayer traces. They are useful elsewhere, e.g.
  for canonical MPO ensembles or Lindblad simulations.
- **Second method: Typicality**, rather than tanTRG or SETTN:
  - **tanTRG** would need to demonstrate an advantage over the existing TDVP purification
    baseline (§2.5), particularly at fixed cost on cylinders.
  - **SETTN** is the Taylor series that XTRG already uses for ρ(τ₀). On its own it is only good
    at high T.
  - **Typicality** fills the gaps of METTS. Its samples are independent, with no burn-in and no
    autocorrelation, and trivially parallel. One evolution per sample gives the whole β grid. It
    estimates ln Z and entropy with error bars, subject to finite-sample bias (§6.1). Canonical sectors
    come from sector-adapted random states. It reuses the core evolvers (`TEBD()`/`TDVP()`)
    unchanged, so it also tests them independently. Its weakness, the variance at low T, is
    quantified below and is exactly where METTS and the deterministic methods are strong.


---------------------------------------------------------------------------------------------

## 5. XTRG in this package (`src/methods/xtrg.jl`)

```julia
model = Heisenberg(Chain(12))
xt = simulate(XTRG(maxdim = 200), model, [0.25, 0.5, 1, 2, 4, 8]; ensemble = Canonical(Sz = 0))
xt["energy"], xt["specific_heat"], xt["entropy"], xt["lnZ"]     # per site
xt.meta["maxlinkdim"], xt.meta["truncerr"], xt.meta["series_error_bound"]
```

### 5.1 Algorithm

1. **Shift.** Rigorous spectral bounds E_min ≤ spec(H) ≤ E_max come from exact diagonalization
   of the term windows and Weyl's inequality. XTRG then works with H_s = H − c,
   c = (E_min + E_max)/2, so that ‖τH_s‖ ≤ τR with R = (E_max − E_min)/2.
2. **Start (SETTN).** ρ(τ) ≈ Π T_N(−τH_s), where T_N is the Taylor polynomial of order N,
   evaluated by Horner's rule with exact MPO products followed by SVD compression. Π is the
   sector projector (1 in the grand-canonical ensemble). N is the smallest order whose rigorous
   bound on the error of every log Boltzmann weight, (β/τ)(τR)^{N+1}e^{2τR}/(N+1)!, is below
   `series_tol` = 1e-12 at the largest β of the run (`meta["series_error_bound"]`). Typically
   N = 6–8 at τ ≈ 2⁻⁸.
3. **Doubling.** A_{k+1} ∝ compress(A_k† A_k). The product is first formed with the ITensorMPS
   zip-up (`apply(...; alg = "zipup")`, keeping `zipup_factor·maxdim` states) and then improved
   by a variational two-site fit of A_k†A_k (`fit_sweeps` = 1 sweep), whose SVD truncations to
   `maxdim`/`cutoff` are made in mixed-canonical form, i.e. optimally (§5.3 explains why the
   zip-up alone is not enough). Every MPO is kept at unit Frobenius norm and the log-norms
   are accumulated exactly, ln ρ = t + ln A. This gives ln Z without overflow at any β.
4. **Measurement** at β = 2b with A = ρ(b)/e^t:
   Z = e^{2t−βc} Tr(AA†), ⟨O⟩ = Tr(A O A†)/Tr(AA†), ⟨H²⟩ = Tr(A H H A†)/Tr(AA†). These are exact
   traces of MPO products (`_oth_trace_product`). The effective ρ = A†A is positive by
   construction, even after truncation.
5. **β grid.** One doubling run gives β = 2^{k+1}τ, k = 0, 1, …. Each requested β is reached
   exactly with τ(β) = (β/2)/2ⁿ ≤ τ₀, and betas with equal τ(β) share a run. The benchmark grid
   0.25·2ᵏ is one run; a grid with ratio 2^{1/m} takes m interleaved runs (as in the XTRG paper);
   unrelated positive targets can require a run each (`meta["nruns"]`). Not implemented, but possible: binary
   products of stored ρ(2ᵏτ) for arbitrary β/τ, or linear steps ρ(b + δ) = ρ(δ)ρ(b).
6. **Canonical ensembles.** Π is an exact MPO. Its bond dimension is the number of partial
   charges, from the core's charge-counting automaton (`sector_prefix_charges`); each tensor is
   diagonal in the site index. Π multiplies T_N from the start, so all MPOs live in the sector,
   and truncation never trades sector weight for weight elsewhere. With quantum numbers (the
   default when H and the observables conserve them) the MPOs are block sparse.
7. **Fermions** need nothing special: H and the observables are Jordan–Wigner MPOs (core
   `to_mpo`), and Π is diagonal in the occupation basis.

### 5.2 Parameters and defaults

| parameter | default | meaning |
|:--|:--|:--|
| `tau0` | 2⁻⁸ | largest initial τ; results do not depend on it (series bound 1e-12) |
| `order`, `series_tol` | auto, 1e-12 | Taylor order (auto: from the rigorous bound) |
| `maxdim` | 200 | MPO bond dimension D_ρ, **the control parameter** |
| `cutoff` | 1e-24 | relative discarded Frobenius weight per SVD; keep tiny (§5.3) |
| `zipup_factor` | 2 | the zip-up (initial guess of each product) keeps `2·maxdim` states |
| `fit_sweeps` | 1 | two-site variational sweeps per product; `0` = bare zip-up (not recommended, §5.3) |
| `conserve_qns` | true | block-sparse MPOs when H and the observables conserve the charges |

### 5.3 Error sources and how they are controlled

- **Series:** rigorous bound, 1e-12 on ln Z (`meta["series_error_bound"]`). Varying τ₀ from 2⁻⁴
  to 2⁻¹⁰ changed no result; τ₀ = 2⁻¹² adds two doublings, whose truncations raise the ln Z
  error from 2.5e-9 to 1.6e-8 (§7.1).
- **Compression:** `meta["truncerr"]` (accumulated discarded weight) and `meta["maxlinkdim"]`.
  Truncations at small β act like an O(√ε/β) perturbation of H that the later squarings amplify.
  So `cutoff` must be tiny and `maxdim` is the convergence parameter, as in the XTRG papers.
  Cutoff scan on spinless fermions (L = 8, grand canonical, maxdim = 100): max |Δ ln Z| = 4.0e-6
  (cutoff 1e-16), 3.4e-8 (1e-20), 2.5e-9 (1e-24, now limited by maxdim). Hence the default 1e-24.
- **The MPO product must be compressed variationally.** The first version formed each product
  with the ITensorMPS zip-up alone (`apply(A, B; alg = "zipup")`, then an SVD sweep). The
  zip-up contracts and truncates site by site in one sweep, but in a gauge where the rest of the
  product is not orthonormal, so its truncations are not controlled by `cutoff`. For nearly
  unitary MPOs (real-time evolution) this is harmless; ρ(b) is far from unitary. On a 3×3
  spinless-fermion cylinder (N = 4) at maxdim = 256, which is the exact operator rank (no
  truncation needed at all), the relative error of a single squaring, measured against dense
  matrices, grew ∝ b⁴: 1.8e-10 at b = 2⁻⁷ up to 2e-4 at b = 1/4. That gave errors of 1e-5–1e-3
  in E, ln Z and C at β ≥ 1. Letting the zip-up keep d²·maxdim states only reduced the error
  (6.5e-7 at b = 1/4); without any zip-up limit it was exact, but its intermediate bond
  dimensions explode (726 for the Heisenberg chain at D = 200). A one-site variational fit
  started from the zip-up result got stuck (7e-6), because one-site updates cannot redistribute
  bond dimensions. The fix is a **two-site variational fit** of C ≈ A†A started from the zip-up
  result (`_xtrg_fit`, `fit_sweeps = 1`): its truncations are made in mixed-canonical form and
  are therefore optimal. The error per squaring dropped to ~1e-15, and a second sweep changed
  nothing (1e-16). The whole run is now exact to ~1e-11 (§7.1). This agrees with the XTRG paper,
  which compresses the product variationally (Chen et al. 2018, App. D1). For chains the
  zip-up alone is fine: as accurate as the fit (within a factor of 2) and 1.4–1.6× faster
  (§7.1).
- **No Trotter error.** At fixed D_ρ, XTRG is therefore often more accurate than purification,
  whose O(dβ²) error must be extrapolated (§7).

### 5.4 Cost

Per doubling: the zip-up product, O(L D_ρ⁴ d⁴) in the worst case, plus one fit sweep with
three-layer environments, O(L D_ρ⁴ d³–d⁴) and memory O(D_ρ³ d²). In practice the fit sweep
adds 15–60% to the cost of the zip-up (§7.1). ⟨H²⟩ costs O(L D_ρ³ w² d²), with w the bond
dimension of the H MPO, and is the most expensive measurement; switch it off with
`specific_heat = false`. One run for β = 0.25…8 with τ ≈ 2⁻⁸ takes 10 doublings.

---------------------------------------------------------------------------------------------

## 6. Typicality in this package (`src/methods/typicality.jl`)

```julia
model = Heisenberg(Chain(12))
typ = simulate(Typicality(nsamples = 64), model, [0.0, 0.5, 1, 2, 4]; ensemble = Canonical(Sz = 0))
typ["lnZ"], errorbars(typ, "lnZ"), typ.meta["ess"], typ.meta["Rhat"]["energy"]
```

### 6.1 Estimators

Each sample i draws |rᵢ⟩ with E[|r⟩⟨r|] ∝ Π. It evolves ψᵢ(β) = e^{−βH/2}|rᵢ⟩ through all β with
the core evolver (TEBD by default, step dβ). It records the weight wᵢ(β) = ⟨ψᵢ|ψᵢ⟩, accumulated
exactly from the step norms, together with oᵢ(β) = ⟨ψᵢ|O|ψᵢ⟩/⟨ψᵢ|ψᵢ⟩ and ⟨H²⟩ᵢ. Then

    Z(β)/D ≈ Σᵢ wᵢ(β)/Σᵢ wᵢ(0),   ⟨O⟩ ≈ Σᵢ wᵢ oᵢ / Σᵢ wᵢ,   C = β²(⟨H²⟩ − ⟨H⟩²)/L,   S = ln Z + βE.

These are ratio estimators: consistent, with a bias of O(1/n). The error bars come from a
leave-one-out jackknife over samples, so they include the correlation between numerator and
denominator. The samples are split over `nchains` independent random streams, keyed by
(seed, chain) so that runs with different seeds share no chain (DESIGN.md §3.4); they give the
Gelman–Rubin R̂. `meta["tau_int"]` = ½ + Σ_{t≥1} ρ(t) of the jackknife pseudo-values along the
chains (the METTS convention of DESIGN.md §3.2: multi-chain autocorrelation, Geyer's initial
monotone sequence, at least ½) checks the independence of the samples: it should be ≈ ½.
`meta["ess"]` = (Σw)²/Σw² is the effective number of samples at each β.

### 6.2 Initial states

- `initial = :random` (default): a Gaussian random MPS on the charge-counting automaton of the
  sector. The bonds carry (partial charge, multiplicity α = 1…χ₀) and the entries are i.i.d.
  N(0, 1). Every configuration x of the sector is reached by χ₀^{L−1} paths. Distinct path
  products can share entries but are uncorrelated, since at least one zero-mean entry is unpaired. Thus
  E[r_x r_y] = δ_xy χ₀^{L−1}, i.e. E[|r⟩⟨r|] ∝ Π exactly, for full and partial sectors. With
  quantum numbers a state has definite charges. In a grand-canonical run (or a partial sector)
  the sector Q is therefore drawn with probability D_Q/D and the sample weighted by 1/D_Q
  (importance sampling, E = Σ_Q Π_Q).
- `initial = :basis`: uniformly random product states of the sector, E[|x⟩⟨x|] = Π/D.

The samplers were verified by batch z-scores of every matrix element of E[w|r⟩⟨r|] against
c·Π (mean z² = 1.00–1.31 for spins, electrons and spinless fermions, full and partial sectors,
with and without quantum numbers; also part of `test/test_other.jl`).

### 6.3 Variance: what limits typicality

- **Product states (`:basis`).** Var(w)/E(w)² = D Σ_x ⟨x|e^{−βH}|x⟩²/Z² − 1. At low T this grows
  like D·IPR(ground state), exponentially in L.
- **Gaussian random MPS** add a second source: the norm ‖r‖² fluctuates. For one charge,
  E‖r‖⁴/(E‖r‖²)² ≈ λ^{L−1} with λ ≈ 1 + 1/(χ₀²(1 − 1/d)), so χ₀ must grow like √L. With
  χ₀ = 1 the weights are so broad that the jackknife error bars become unreliable (max |z| = 7.9
  below).
- Normalized Haar-isometric random MPS have no norm fluctuation, and for grand-canonical runs
  without quantum numbers they are exactly unbiased (invariance under local unitaries). Inside a
  sector there is no such symmetry, so the Gaussian automaton is used everywhere.

Measured variance (development study, script not kept; 48 samples in 4 chains, dβ = 0.05,
maxdim 128, β grid 0, 0.5, 1, 2, 4, 8). σ is the jackknife error bar of the per-site quantity;
"2σ" is the fraction of all (column, β) estimates within 2σ of ED; ess = (Σw)²/Σw² at
β = 0 / 4 / 8.

| model | initial | σE (β = 1 / 4 / 8) | σ ln Z (β = 4 / 8) | ess (β = 0 / 4 / 8) | 2σ | max \|z\| | time |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Heisenberg Chain(12), S^z = 0 (D = 924) | `:basis` | .0152 / .0048 / .0013 | .027 / .030 | 48 / 8.7 / 7.6 | 82% | 2.3 | 132 s |
| | χ₀ = 1 | .053 / .0067 / .0028 | .078 / .064 | 4.7 / 2.1 / 2.6 | 93% | **7.9** | 93 s |
| | χ₀ = 2 | .020 / .0049 / .0009 | .055 / .058 | 6.8 / 4.9 / 4.3 | 100% | 1.8 | 87 s |
| | χ₀ = 4 (default) | .0109 / .0030 / .0011 | .021 / .025 | 15.3 / 14.7 / 12.5 | 90% | 3.0 | 121 s |
| | χ₀ = 8 | .0080 / .0035 / .0004 | .016 / .019 | 19.2 / 9.8 / 8.9 | 85% | 2.5 | 114 s |
| | χ₀ = 16 | .0047 / .0025 / .0008 | .016 / .019 | 35.2 / 15.7 / 13.3 | 100% | 1.5 | 104 s |
| Hubbard Chain(6), U = 4, N↑ = N↓ = 3 (D = 400) | `:basis` | .051 / .0032 / .0012 | .128 / .126 | 48 / 3.0 / 3.0 | 98% | 2.5 | 115 s |
| | χ₀ = 1 | .038 / .0067 / .0011 | .074 / .082 | 9.7 / 7.1 / 6.0 | 83% | 4.5 | 142 s |
| | χ₀ = 2 | .026 / .0057 / .0010 | .058 / .058 | 22.3 / 8.5 / 8.2 | 98% | 4.2 | 211 s |
| | χ₀ = 4 (default) | .047 / .0161 / .0030 | .124 / .154 | 33.7 / 3.3 / 2.6 | 98% | 3.8 | 159 s |

Reading the table:

- χ₀ = 1 is unusable: the norm weights are so heavy tailed that ess(β = 0) = 4.7 of 48, and an
  error bar was off by 7.9σ.
- For the Heisenberg chain, random MPS with χ₀ ≥ 4 halve the error bars of basis states at
  intermediate T. At low T, all choices keep only 10–30% of the samples (ess).
- For the Hubbard chain, every choice has ess ≈ 3–8 of 48 at β ≥ 4. The low-lying states are
  concentrated on few configurations, and the ground state carries most of the weight. With so
  few effective samples, the error bars are themselves uncertain by factors of 2–3 (compare
  χ₀ = 2 and χ₀ = 4). `simulate` therefore warns when ess < 10.
- The cost is the same for all choices (timings ±30% on the shared machine). It is dominated by
  β ≲ 1, where the states are most entangled.
- The default χ₀ = 4 avoids the χ₀ = 1 pathology and keeps the bond dimension at β = 0
  (χ₀ × number of partial charges: 64 for this Hubbard sector) well below `maxdim`.

### 6.4 Error sources

Statistics (jackknife error bars, R̂, ess). The Trotter step: O(dβ²) for TEBD, ≈ 1e-3 in E at
dβ = 0.1 for the models here, below the statistical errors for n ≲ 100. Truncation (`cutoff`,
`maxdim`; `meta["truncerr"]`): truncating a random state at small β, where its spectrum is flat,
changes the ensemble, so `maxdim` must accommodate χ₀ × (number of partial charges) at β ≈ 0.

---------------------------------------------------------------------------------------------

## 7. Validation against exact diagonalization, and comparison with purification

The numbers come from three sources: the tests (`test/test_other.jl`), the examples
(`examples/xtrg.jl`, `examples/typicality.jl`, `examples/compare_methods.jl`, with their
local output in `examples/output/other_*`), and development runs
(scripts not kept). An error is the largest |method − ED| over the β grid, per site; "obs" are
the default observables of the model (nearest-neighbour correlations, densities, double
occupancy). Unless stated otherwise the β grid is the benchmark grid β = 0.25, 0.5, 1, 2, 4, 8
(DESIGN.md §4). Wall times are for 2 BLAS threads on the shared machine, without compilation;
they vary by 2–4× with the load.

### 7.1 XTRG

**Correctness (tests).** In the test cases `maxdim` is at or near the exact operator rank, so
these errors measure the series bound, the MPO arithmetic and the rounding. β = 0, 0.25, …, 8
(one doubling run) unless stated otherwise; D_ρ is the largest bond dimension reached.

| test case | ensemble | D_ρ | E, S, ln Z, obs | C |
|:--|:--|:--|:--|:--|
| Heisenberg chain L = 8 | S^z = 0 | 128 | 2.7e-9 | 1.9e-8 |
| XXZ chain L = 6, h = 0.3; β = 0.3, 1, 2.5, 6 (four runs) | grand canonical | 64 | 7.2e-10 | 4.1e-10 |
| transverse-field Ising chain L = 8 (no quantum numbers) | grand canonical | 48 | 8.5e-10 | 4.7e-10 |
| spinless fermions L = 6, t′ = 0.5, V = 1 | N = 3 | 64 | 2.7e-10 | 7.6e-11 |
| Hubbard chain L = 4, U = 4 | N↑ = N↓ = 2 | 256 | 4.8e-10 | 1.8e-10 |
| Hubbard chain L = 3, μ = 0.3, with / without quantum numbers; β ≤ 4 | N↑ = 1 (partial sector) | 16 | 1.0e-13 / 2.3e-13 | 2.7e-13 / 3.9e-13 |
| Heisenberg ladder 3×2 | S^z = 0 | 64 | 1.4e-10 | 6.6e-11 |
| spinless fermions, cylinder 3×3, V = 1, μ = 0.3; β = 0, 0.5, 1 | N = 4 | 256 | 1.3e-11 | 2.8e-12 |
| Hubbard cylinder 2×2, U = 4 | grand canonical | 256 | 7.9e-10 | 6.1e-10 |
| Heisenberg chain L = 6, τ₀ = 1/16, Taylor order 12 | S^z = 0 | 64 | 2.9e-12 | 2.3e-12 |

**Convergence in the bond dimension** (benchmarks; examples `xtrg.jl`, `compare_methods.jl`,
and a development run for the Hubbard chain L = 6):

| case | ensemble | `maxdim` (D_ρ reached) | E | C | S | ln Z | obs | time |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| B1: Heisenberg chain L = 12 | S^z = 0 | 50 | 6.7e-6 | 3.5e-4 | 1.4e-5 | 5.8e-5 | 7.3e-6 | 8 s |
| | | 100 | 1.3e-7 | 3.4e-6 | 3.8e-7 | 6.3e-7 | 1.4e-7 | 29 s |
| | | 200 | 1.3e-9 | 1.7e-8 | 5.4e-9 | 5.0e-9 | 1.4e-9 | 133 s |
| B1 on a √2 grid (11 β from 0.25 to 8, two runs) | S^z = 0 | 100 | 1.3e-7 | 3.4e-6 | 3.8e-7 | 6.3e-7 | 1.4e-7 | 51 s |
| B4: transverse-field Ising chain L = 12, h_x = 0.5 (dense MPOs) | grand canonical | 16 | 2.1e-11 | 6.5e-9 | 2.1e-10 | 3.1e-10 | 1.1e-10 | 0.4 s |
| | | 32 | 2.1e-11 | 1.9e-10 | 2.2e-10 | 3.1e-10 | 1.1e-10 | 0.6 s |
| | | 64 (42) | 2.1e-11 | 1.9e-10 | 2.2e-10 | 3.1e-10 | 1.1e-10 | 0.8 s |
| B2: Heisenberg cylinder 4×3 | S^z = 0 | 100 | 3.7e-3 | 0.71 | 3.6e-3 | 3.1e-2 | 2.1e-3 | 49 s |
| | | 200 | 1.0e-3 | 0.19 | 2.0e-3 | 6.6e-3 | 5.9e-4 | 319 s |
| B7: spinless fermions, cylinder 4×3, V = 2 | N = 6 | 100 | 2.1e-2 | 4.9 | 6.0e-2 | 0.11 | 1.7e-2 | 40 s |
| | | 200 | 4.1e-3 | 1.5 | 1.7e-2 | 1.5e-2 | 3.5e-3 | 258 s |
| Hubbard ladder 3×2, U = 4 | grand canonical | 100 | 5.5e-2 | 15 | 0.24 | 0.20 | 0.12 | 39 s |
| | | 200 | 1.7e-2 | 5.5 | 9.1e-2 | 4.4e-2 | 4.1e-2 | 124 s |
| | N↑ = N↓ = 3 | 100 | 6.4e-2 | 9.8 | 2.7e-2 | 0.50 | 0.12 | 24 s |
| | | 200 | 2.8e-2 | 6.3 | 3.0e-2 | 0.23 | 6.5e-2 | 93 s |
| Hubbard chain L = 6, U = 4 (development run) | N↑ = N↓ = 3 | 150 | 1.4e-4 | 4.8e-2 | 3.7e-4 | 1.3e-3 | 5.2e-4 | 42 s |
| | | 300 | 1.4e-5 | 9.3e-4 | 1.1e-4 | 1.3e-4 | 4.5e-5 | 186 s |

The B5 Hubbard chain L = 8 is in §7.3. Timings are from one run of `xtrg.jl` on the loaded
machine (B1 took 3.5 / 12 / 57 s for D_ρ = 50 / 100 / 200 in a quieter development run).

Reading the table:

- **Chains with d = 2 converge fast**: every factor of 2 in D_ρ gains 1.5–2 orders of
  magnitude on B1, and the gapped transverse-field Ising chain B4 is accurate to 1e-8 (E: 2e-11)
  already at D_ρ = 16. The √2 grid costs two runs and is as accurate as the single run.
- **4×3 cylinders (B2, B7) are not converged at D_ρ = 200**: E and ln Z to 1e-3–1e-2 (1e-4 up
  to β = 1 for B2, β = 0.5 for B7), and the specific heat is off by 15% (B2) to 400% (B7) at
  β = 4 and useless at β = 8 (B7: C = 1.58 instead of 0.060). The truncated A carries a small
  weight of high-energy states, which E barely notices but the variance ⟨H²⟩ − ⟨H⟩², multiplied
  by β², does. The accumulated discarded weight (`meta["truncerr"]`, here 0.6–1.5%) signals it.
- **The Hubbard ladder 3×2 is far from converged** even though it has only 6 sites. At low T,
  ρ(β/2) → |GS⟩⟨GS| needs D_ρ ≈ χ_GS², the square of the ground state's bond dimension; a
  two-leg cut of d = 4 sites makes χ_GS large. (Purification needs the same; METTS works with
  χ_GS itself.) The canonical run is worse at high T too: at β = 0.25 its energy is off by 9e-4,
  the grand-canonical one by 8e-8, because the sector projector multiplies the bond dimension by
  the number of partial charges (16 here), see §9.
- **The Hubbard chain** (d = 4, one bond per cut) converges, at higher cost than d = 2 chains.

**The MPO product: zip-up alone or variational fit** (development runs, §5.3):

| case | D_ρ | `fit_sweeps = 0` (zip-up): E / C / ln Z, time | `fit_sweeps = 1` (default): E / C / ln Z, time |
|:--|:--|:--|:--|
| B1, Heisenberg chain L = 12 | 100 | 8.0e-8 / 2.7e-6 / 3.1e-7, 17 s | 1.3e-7 / 3.4e-6 / 6.3e-7, 24 s |
| B1 | 200 | 7.8e-10 / 3.7e-8 / 2.9e-9, 80 s | 1.3e-9 / 1.7e-8 / 5.0e-9, 130 s |
| spinless fermions, cylinder 3×3, N = 4 | 256 (exact rank) | 1.3e-5 / 1.1e-3 / 7.2e-5, 98 s | 2.6e-12 / 6.7e-12 / 3.5e-11, 113 s |

On the chain the zip-up alone is as accurate and 1.4–1.6× faster. On the cylinder it is wrong
by seven orders of magnitude even though no truncation is needed at all. The fit is the default;
`fit_sweeps = 0` is an option for chains only.

**τ₀ and cutoff** (spinless fermions L = 8, t = 1, V = 1, μ = 0.3, grand canonical, D_ρ = 100):

| τ₀ | 2⁻⁴ | 2⁻⁶ | 2⁻⁸ (default) | 2⁻¹⁰ | 2⁻¹² |
|:--|:--|:--|:--|:--|:--|
| max \|ΔE\| | 1.1e-9 | 1.1e-9 | 1.1e-9 | 1.1e-9 | 1.4e-9 |
| max \|Δ ln Z\| | 2.5e-9 | 2.5e-9 | 2.5e-9 | 5.0e-9 | 1.6e-8 |

The series error is negligible for every τ₀ (the Taylor order is chosen for the bound 1e-12).
A smaller τ₀ only adds doublings, i.e. truncations, hence the slow growth of the ln Z error. The
specific heat (2.8e-7) is set by D_ρ. With the default τ₀ the cutoff gives max |Δ ln Z| =
4.0e-6 (cutoff 1e-16), 3.4e-8 (1e-20), 2.5e-9 (1e-24, the default).

### 7.2 Typicality

**Tests** (32 samples in 4 chains, dβ = 0.1, maxdim 64, β = 0, 0.5, 1, 2, 4). z = (typ − ED)/σ
over all columns and β with a nonzero error bar:

| test case | initial states | within 2σ | max \|z\| | ess(β = 4) of 32 |
|:--|:--|:--|:--|:--|
| Heisenberg chain L = 8, S^z = 0 | random MPS | 17/22 | 3.01 | 8.3 |
| transverse-field Ising chain L = 8, grand canonical | random MPS | 24/27 | 2.78 | 5.1 |
| spinless fermions L = 6, V = 1, N = 3 | basis states | 21/21 | 1.29 | 14.2 |
| Heisenberg ladder 3×2, S^z = 0 | random MPS | 22/22 | 1.12 | 5.1 |
| all | | 84/92 = 91% | 3.01 | |

For Gaussian errors 95% would lie within 2σ. With 32 samples and 5–15 effective samples at low
T, the jackknife error bars are themselves uncertain by tens of percent, so 91% is consistent.
At β = 0, ln Z = ln D exactly (zero error bar), and all τ_int are ≥ ½ with mean < 1, as for
independent samples.

**Benchmarks** (`typicality.jl`: 4 streams, dβ = 0.05, maxdim 200, χ₀ = 4, benchmark β grid).
z = (typ − ED)/σ over all columns and β; R̂ is the largest over columns and β, τ_int the mean:

| case | samples | σE (β = 1 / 8) | σC (β = 1) | σ ln Z (β = 8) | within 1σ / 2σ | max \|z\| | R̂ | τ_int | ess (β = 0.25 / 8) | time |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| B1: Heisenberg chain L = 12, S^z = 0 | 64 | .013 / .0010 | .013 | .063 | 56% / 97% of 36 | 2.1 | 1.03 | 0.53 | 14.4 / 3.2 | 113 s |
| B4: transverse-field Ising chain L = 12, grand canonical | 64 | .011 / .0077 | .0053 | .083 | 79% / 100% of 42 | 1.9 | 1.04 | 0.51 | 23.0 / 2.3 | 50 s |
| B5: Hubbard chain L = 8, N↑ = N↓ = 4 | 32 | .020 / .0016 | .031 | .051 | 33% / 65% of 48 | 4.6 | 1.06 | 0.51 | 17.6 / 6.2 | 172 s |
| the same, seed 4 (development run) | 128 | .011 / .0013 | .018 | .026 | 52% / 79% of 48 | 2.3 | 1.03 | 0.51 | 77.9 / 22.5 | 650 s |

B1 and B4 are well calibrated. B5 with 32 samples is not: 65% within 2σ and max |z| = 4.6, with
deviations of the same sign in all observables at β = 1–2, and ess = 6–18. An independent run
with 128 samples (last row) is better calibrated: 79% within 2σ, max |z| = 2.3, ess ≥ 22, and
errors 2–3× smaller (max |ΔE| ≈ 1.4e-2). The benchmark-harness run with 128 samples (seed 1,
`benchmarks/results/B5_typicality.dat`) gives 73% (35/48), max |z| = 2.8, ess 26–87. In both
runs the deviations are correlated: E, the double occupancy, the nearest-neighbour correlations
and the kinetic energy are all off by ≈ 2σ (seed 4) and 2.4–2.8σ (seed 1) at β = 2–4, where 11
of the 13 misses of seed 1 lie. That is consistent with one fluctuation of the sample mean, seen
in every observable because all are computed from the same samples. The (β, column) points are
therefore not independent trials, and 73–79% of 48 alone does not show that the error bars are
too small; more seeds would tell. For Hubbard chains, use ≥ 128 samples and check with a second
seed.

### 7.3 Accuracy versus cost: XTRG, purification and typicality

`examples/compare_methods.jl` runs the methods with several settings on B1 and B5 (β = 0.25, …, 8)
and lists the largest error over β against ED and the wall time without compilation
(`examples/output/other_compare_B1.txt`, `…_B5.txt`). `Purification` (TEBD) uses dβ = 1/8, 1/16,
1/32, which divide every β of the grid, as `richardson` requires (with dβ = 0.1 the step to
β = 0.25 would be shortened and the extrapolation biased). A "Richardson" row combines the runs
with dβ and dβ/2, and its time is the sum of both. D is the largest bond dimension reached: of
the MPO for XTRG, of the MPS on 2L sites for purification, of the pure states for typicality.

**B1: Heisenberg chain L = 12, S^z = 0 (d = 2)**

`Purification` runs at `maxdim` 600, which it never reaches, for three cutoffs (1e-12 is its
default); then `maxdim` at fixed dβ. Typicality uses 4 chains and seed 7; each chain draws from
its own random stream, so the 32 samples are a subset of the 128.

| method | settings | E | C | S | ln Z | obs | D | time |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| XTRG | `maxdim` 50 | 6.7e-6 | 3.5e-4 | 1.4e-5 | 5.8e-5 | 7.3e-6 | 50 | 4.4 s |
| | 100 | 1.3e-7 | 3.4e-6 | 3.8e-7 | 6.3e-7 | 1.4e-7 | 100 | 16 s |
| | 200 | **1.3e-9** | **1.7e-8** | **5.4e-9** | **5.0e-9** | **1.4e-9** | 200 | 58 s |
| purification, cutoff 1e-12 | dβ = 1/16 | 3.0e-6 | 2.2e-5 | 3.3e-5 | 2.4e-5 | 3.3e-6 | 164 | 9.1 s |
| | dβ = 1/32 | 3.2e-6 | 2.0e-5 | 8.2e-6 | 8.5e-6 | 3.5e-6 | 146 | 17 s |
| | Richardson 1/8, 1/16 | 1.5e-6 | 8.2e-6 | 4.3e-6 | 8.3e-6 | 1.6e-6 | 164 | 15 s |
| purification, cutoff 1e-14 | dβ = 1/32 | 7.8e-7 | 4.9e-6 | 8.6e-6 | 6.8e-6 | 8.5e-7 | 236 | 23 s |
| | Richardson 1/8, 1/16 | 1.0e-7 | 6.3e-7 | 2.3e-7 | 5.1e-7 | 1.1e-7 | 274 | 21 s |
| | Richardson 1/16, 1/32 | 2.4e-7 | 1.3e-6 | 6.1e-7 | 1.2e-6 | 2.6e-7 | 236 | 36 s |
| purification, cutoff 1e-16 | dβ = 1/16 | 3.3e-6 | 1.5e-5 | 3.6e-5 | 3.1e-5 | 3.6e-6 | 425 | 16 s |
| | dβ = 1/32 | 8.2e-7 | 3.9e-6 | 9.1e-6 | 7.7e-6 | 9.0e-7 | 376 | 29 s |
| | Richardson 1/8, 1/16 | 6.9e-9 | 4.2e-8 | 1.4e-8 | 3.4e-8 | 7.6e-9 | 425 | 26 s |
| | Richardson 1/16, 1/32 | 2.0e-8 | 1.1e-7 | 4.6e-8 | 9.5e-8 | 2.2e-8 | 376 | 45 s |
| purification, cutoff 1e-16, dβ = 1/16 | `maxdim` 50 | 3.6e-5 | 1.2e-3 | 1.5e-4 | 1.4e-4 | 4.0e-5 | 50 | 7.0 s |
| | `maxdim` 100 | 3.3e-6 | 2.7e-5 | 4.0e-5 | 2.7e-5 | 3.6e-6 | 100 | 8.7 s |
| Typicality | 32 samples | 4.7e-3 | 1.8e-2 | 1.0e-2 | 5.0e-3 | 5.1e-3 | 45 | 61 s |
| | 128 samples | 1.2e-2 | 3.0e-2 | 3.4e-2 | 3.4e-2 | 1.3e-2 | 52 | 244 s |

For Richardson rows D is that of the finer run. Typicality's largest error bars of E are 1.1e-2
(32 samples) and 6.8e-3 (128); 36/36 and 32/36 of its (β, column) points lie within 2σ of ED.

- **Purification is limited by its cutoff, not by `maxdim`.** A truncation of relative weight ε
  changes expectation values by O(√ε), so the errors floor at roughly √cutoff: ~3e-6 at the
  default 1e-12, where neither dβ = 1/32 nor Richardson helps; ~1e-7 at 1e-14; ~1e-8 at 1e-16.
  Richardson pays off only with a cutoff ≈ (target error)². With twice as many steps, hence
  truncations, Richardson over (1/16, 1/32) is 2–3× worse than over (1/8, 1/16).
- **At ~1e-7** XTRG (D_ρ = 100, 16 s) and purification with Richardson (cutoff 1e-14, 21 s) cost
  the same; purification is 5× better in C.
- **At ~1e-8–1e-9** purification with Richardson at cutoff 1e-16 reaches E 6.9e-9 and ln Z 3.4e-8
  in 26 s; XTRG at D_ρ = 200 reaches E 1.3e-9 and ln Z 5.0e-9 in 58 s: 5× and 7× more accurate in
  2.3× the time. XTRG's error drops ≈ 100× per doubling of D_ρ (at ≈ 4× the cost).
- **Typicality** is 3–6 orders of magnitude less accurate at equal time on this small chain; its
  error bars are honest. The run with 128 samples is not better than the one with 32 here: its E
  and ln Z are off by 1.6–2.3σ at every β ≤ 2 (ln Z at every β). That is consistent with one
  fluctuation of the sample mean, correlated over β because every sample gives all β; the error
  falls as 1/√n only on average.
- For context: METTS (`examples/output/metts_benchmarks.txt`) has the B1 energy within 6.8e-3 in
  1097 s; it gives no S or ln Z directly.

**B5: Hubbard chain L = 8, U = 4, N↑ = N↓ = 4 (d = 4)**; purification at the default cutoff 1e-12:

| method | settings | E | C | S | ln Z | obs | D | time |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| XTRG | `maxdim` 100 | 6.7e-3 | 0.24 | 5.9e-2 | 6.5e-2 | 7.5e-3 | 100 | 36 s |
| | 200 | 2.4e-4 | 3.3e-2 | 2.9e-3 | 4.0e-3 | 7.5e-4 | 200 | 214 s |
| | 300 | 5.4e-5 | 3.8e-3 | 4.4e-4 | 6.3e-4 | 2.2e-4 | 300 | 599 s |
| purification, `maxdim` 500 | dβ = 1/8 | 1.6e-4 | 1.6e-3 | 4.5e-3 | 4.4e-3 | 1.3e-3 | 500 | 46 s |
| | dβ = 1/16 | 4.0e-5 | 6.2e-4 | 1.1e-3 | 1.0e-3 | 3.0e-4 | 500 | 86 s |
| | Richardson 1/8, 1/16 | **1.7e-5** | **2.8e-4** | **2.5e-5** | **1.0e-4** | 2.9e-5 | 500 | 132 s |
| purification, dβ = 1/16 | `maxdim` 128 | 2.5e-3 | 5.5e-2 | 4.1e-3 | 8.2e-3 | 2.3e-3 | 128 | 39 s |
| | `maxdim` 256 | 2.9e-4 | 4.8e-3 | 5.4e-4 | 2.7e-4 | 2.6e-4 | 256 | 59 s |
| Typicality (`typicality.jl`, §7.2) | 32 samples | 4.1e-2 | 0.17 | 0.14 | 0.15 | 6.2e-2 | 200 | 172 s |

- **Purification wins for the Hubbard chain.** With Richardson at χ = 500 it beats XTRG at
  D_ρ = 300 by 3× in E, 14× in C and 6× in ln Z, in a quarter of the time. At equal energy error
  (2–3e-4), purification (χ = 256, 59 s) is 4× faster than XTRG (D_ρ = 200, 214 s) and 7–15×
  better in C and ln Z. For d = 4 the O(D_ρ⁴) products outweigh the logarithmic number of steps.
- XTRG's specific heat is again its weakest column: |ΔC|/|ΔE| ≈ 70 at D_ρ = 300, against ≈ 16
  for purification with Richardson.
- Typicality is 2–3 orders of magnitude less accurate than purification at a similar cost; with
  128 samples (650 s, §7.2) its energy is within 1.4e-2.
- For context: the purification benchmark run (`examples/output/purification_benchmarks.txt`;
  dβ = 0.1/0.05, χ = 500, cutoff 1e-11) reached 2.0e-5 / 5.4e-4 / 1.3e-4 in E / C / ln Z, and
  METTS (`examples/output/metts_benchmarks.txt`, 100–400 samples per β, 1312 s) the energy
  within 1.3e-2.

**Cylinders.** XTRG from §7.1 (D_ρ = 200, one run to β = 8) against purification with Richardson
from the purification benchmarks (`examples/output/purification_benchmarks.txt`; its time is that
of the two runs, without its truncation check):

| case | XTRG: E / C / ln Z, time | purification: settings, E / C / ln Z, time |
|:--|:--|:--|
| B2: Heisenberg 4×3, β ≤ 8 | 1.0e-3 / 0.19 / 6.6e-3, 319 s | χ = 256, dβ = 0.2/0.1: 1.4e-3 / 7.6e-2 / 6.2e-3, 188 s |
| B7: spinless fermions 4×3, β ≤ 4 | 3.0e-3 / 0.24 / 5.1e-3, 258 s | χ = 512, dβ = 0.2/0.1: 2.9e-4 / 1.6e-2 / 7.0e-4, 233 s |

On B2 the two are similar in E and ln Z, and purification is 2.5× better in C in 0.6× the time.
On B7 purification at χ = 512 is 7–15× more accurate in about the same time (XTRG's time includes
the last doubling to β = 8). Neither has a converged C at β ≥ 2 with these bond dimensions.

**Summary.**

- **d = 2 chains:** XTRG and purification with Richardson (at a cutoff ≈ the target error
  squared) are on par: the same cost at 1e-7; at 1e-8–1e-9 purification is 2.3× faster and XTRG
  5–7× more accurate (1e-9 in one minute). XTRG needs no extrapolation, has one control parameter
  (`maxdim`), and its ln Z is the most accurate of all methods.
- **d = 4 (Hubbard) and 4×3 cylinders:** purification with Richardson is more efficient: on B2
  similar in E and ln Z in 0.6× the time, 4× faster at equal accuracy on B5, 7–15× more
  accurate in about the same time on B7.
  XTRG remains a useful independent check there: no Trotter error, a different truncation.
- **Purification needs a tight cutoff** (≤ 1e-14) for errors below ~1e-6, and steps dβ that
  divide the β grid for Richardson.
- **Typicality** is 10³–10⁶× less accurate than the deterministic methods on these small
  systems, but its error bars are honest (when ess is not too small, §7.2), ln Z and S included.

---------------------------------------------------------------------------------------------

## 8. Recommendations for this package

Based on the survey (§2–§3) and the measurements of §7 (system sizes up to 12 sites, where ED
is available):

| system | goal | first choice | cross-check | reason |
|:--|:--|:--|:--|:--|
| spin chains, spinless-fermion chains (d = 2) | E, C, S, ln Z at a few β, down to low T | **XTRG**, `maxdim` 100–200 | purification with Richardson | no Trotter error, one control parameter; B1: the same cost as purification with Richardson at 1e-7 (15–20 s), 1e-9 in 1 min, 5–7× more accurate than purification's best (26 s); the most accurate ln Z (§7.3) |
| the same | dense β grids (curves C(T), χ(T)) | **purification**, dβ = 1/16 with Richardson, `cutoff` ≤ 1e-14 | XTRG at a few β | one run gives every multiple of dβ; XTRG needs one run per geometric grid; errors floor at ≈ √cutoff, e.g. E ≈ 3e-6 at the default 1e-12 (§7.3) |
| Hubbard and other d = 4 models, chains and ladders | thermodynamics and observables | **purification** with Richardson, `maxdim` ≥ 500 | XTRG at a few β (D_ρ ≥ 300); METTS at low T | B5: purification is 4× faster at equal accuracy and better in C and ln Z; XTRG's products cost O(D_ρ⁴ d⁴) (§7.3) |
| cylinders of width 3–4 | thermodynamics | **purification** (TEBD, large `maxdim`) | XTRG (D_ρ ≥ 200, default fit) | B2: XTRG at D_ρ = 200 and purification at χ = 256 are similar in E and ln Z (1e-3), purification 2.5× better in C and 1.7× faster; B7: purification at χ = 512 7–15× more accurate in about the same time (§7.3); wider: tanTRG or METTS |
| any, low T (β ≳ 4), larger systems | local observables, correlations | **METTS** | purification | pure-state bond dimension; importance sampling at each β |
| any, high and intermediate T | independent check with error bars, including ln Z and S | **Typicality** (64–128 samples; ≥ 128 for d = 4) | XTRG or purification | independent samples, exact ln Z at β = 0, all β from one evolution per sample; the variance grows at low T (§6.3); B5: 65% of the points within 2σ with 32 samples, 73–79% with 128 (§7.2) |
| any | entropy, free energy | XTRG, purification (ln Z directly) | Typicality | METTS only through ∫E dβ |
| any | real-time correlations at finite T | purification (with backward ancilla evolution), METTS | | XTRG and Typicality here give static quantities only |
| beyond ED sizes | any | two methods with independent error sources: XTRG + purification (d = 2), purification + METTS (d = 4) | Typicality at high T | DESIGN.md §3 (cross-method checks) |

**What to invest in next** (details in §9):

1. **tanTRG ingredients for `Purification(evolver = TDVP())`** (Li et al. 2023): an XTRG start
   (the series and a few cheap, exact doublings up to β₀ ≈ 0.25, then the vectorized ρ(β₀/2) as
   the initial purified state) and bond-dimension expansion. TDVP steps cost O(D_ρ³) instead of
   O(D_ρ⁴) for an XTRG product, which is what the Hubbard chains and the 4×3 cylinders of §7
   need; it is the route the XTRG authors took for the 2D Hubbard model.
2. **XTRG at arbitrary β** (binary products of stored ρ(2ᵏτ)), and a variational MPO product
   (`_xtrg_fit`) in the core, since the ITensorMPS zip-up is not controlled for products of
   density-matrix-like MPOs (§5.3).
3. **Typicality**: parallel sampling, and importance sampling of the initial states at low T.
4. **2D lattices** beyond width-4 cylinders need either much larger D (tanTRG with symmetries)
   or genuinely 2D networks (PEPO/PEPS, §2.10).

---------------------------------------------------------------------------------------------

## 9. Caveats and next steps

**XTRG**

- **Cost and memory.** Each product costs O(L D_ρ⁴ d⁴) in the worst case (zip-up guess plus one
  fit sweep). For the Hubbard model (d = 4) the bond dimension needed for a given accuracy is
  also larger than for spins (Hubbard L = 6, N↑ = N↓ = 3: D_ρ = 150 → |ΔE| = 1.4e-4,
  D_ρ = 300 → 1.4e-5 in 186 s). Quantum numbers are essential; non-abelian symmetries (SU(2),
  as in the XTRG papers) would reduce D_ρ several-fold but are not available in ITensors.
- **The specific heat is the weakest column** when D_ρ truncates: ⟨H²⟩ = Tr(A H H A†)/Tr(AA†)
  is evaluated with an effective ρ = A†A that no longer commutes exactly with H, so |ΔC| is
  10–100× |ΔE| (e.g. 3.5e-4 vs 6.7e-6 for B1 at D_ρ = 50). A finite-difference C = −β² dE/dβ
  needs a dense β grid, which XTRG does not give cheaply (next point).
- **β grid.** One doubling run gives a geometric grid; an arbitrary grid can cost one run per positive β
  (`meta["nruns"]`). Binary products of the stored ρ(2ᵏτ) (or linear steps ρ(b + δ) = ρ(δ)ρ(b))
  would give any β at the cost of a few extra products; not implemented.
- **The MPO product must be fitted variationally.** The bare ITensorMPS zip-up is not controlled
  for non-unitary products (§5.3); `fit_sweeps = 1` is the default and should stay. This also
  concerns other code that multiplies density-matrix-like MPOs with `apply(…; alg = "zipup")`.
- **Tiny cutoff.** The default cutoff 1e-24 relies on the relative Frobenius truncation of
  normalized MPOs; truncating at 1e-16 already costs two orders of magnitude in ln Z (§5.3).
- **Canonical ensembles** multiply the bond dimension needed at high T by up to the number of
  partial charges D_Π (the projector MPO: 7 for B1, 25 for B5, 16 for N↑ = N↓ = 3 on 6 sites).
  Quantum numbers keep the cost per D_ρ low, but `maxdim` counts all blocks: on the 3×2 Hubbard
  ladder at D_ρ = 200 the canonical energy was off by 9e-4 already at β = 0.25, the
  grand-canonical one by 8e-8 (§7.1). Canonical purification has the same factor (its β = 0
  state has the same bond dimension). If the target sector holds the grand-canonical ground
  state (e.g. half filling at the particle-hole symmetric μ), grand-canonical products with Π
  only in the final traces would avoid it at high T; not implemented.

**Typicality**

- **Variance at low T.** The relative variance of the weights grows like D·IPR(ground state);
  at β ≳ 4 the effective number of samples drops to a few (Hubbard chains, §6.3). Then the
  jackknife error bars are themselves uncertain and `simulate` warns (ess < 10). On B5, 32
  samples gave error bars that under-cover (65% within 2σ, max |z| = 4.6); two runs with 128
  samples give 73% and 79% (max |z| = 2.8, 2.3; §7.2). Typicality is a high- and
  intermediate-T method and a cross-check; at low T use XTRG, purification or METTS.
- **Grand-canonical runs with quantum numbers** draw the charge sector with probability D_Q/D and
  weight 1/D_Q; at low T few sectors matter and most samples are wasted. `conserve_qns = false`
  (random states without definite charges) is the alternative; not studied here.
- **Trotter error** of TEBD, O(dβ²), is not extrapolated; it is below the statistical errors for
  dβ = 0.05. Two runs with the same seed draw the same initial states, so they differ only by
  the step error and could be combined with `richardson` (`meta["nsteps"]` is provided); not
  tested.
- **Serial sampling.** The samples are independent and could run in parallel (threads or
  processes); the current loop is serial.

**Both**

- Validated up to L = 12 (chains, 4×3 cylinders) against ED. Beyond ED, they should be checked
  against each other and against purification and METTS (DESIGN.md §3, cross-method).
- Development runs (§5.3, §6.3, §7) were made on a shared machine; timings vary by 2–4×.

**Next steps**, in order of expected value:

1. tanTRG (TDVP on the MPO ρ(β/2), Li et al. 2023): O(D_ρ³) per step instead of O(D_ρ⁴), for
   d = 4 models and cylinders of width 4–6 where D_ρ must reach 10³. The vectorized MPO is the
   purification MPS and the core has a TDVP evolver, so this means adding the missing pieces to
   `Purification(evolver = TDVP())`: an XTRG start at small β and bond-dimension expansion (§8).
2. XTRG: arbitrary β by binary products of stored MPOs; a two-site-fit `apply` for MPO products
   shared with the core (the fit in `xtrg.jl` is self-contained and ~40 lines).
3. Typicality: parallel sampling; conserve_qns = false for grand-canonical low-T runs; METTS-like
   importance sampling of the initial states at low T.
4. Move the sector projector MPO (`_oth_projector_mpo`) and the trace of MPO products
   (`_oth_trace_product`) into the core: canonical MPO ensembles are useful for other methods
   (e.g. a canonical purification without the ancilla automaton, Lindblad-type preparation).

---------------------------------------------------------------------------------------------

## 10. References

Marks: ✓ = journal reference verified by web search (APS/arXiv/publisher pages) for this
document; (m) = from memory, not verified.

Purification, MPDO, thermofield double
- ✓ F. Verstraete, J. J. García-Ripoll, J. I. Cirac, *Matrix product density operators: simulation
  of finite-temperature and dissipative systems*, Phys. Rev. Lett. **93**, 207204 (2004);
  doi:10.1103/PhysRevLett.93.207204; arXiv:cond-mat/0406426.
- ✓ M. Zwolak, G. Vidal, *Mixed-state dynamics in one-dimensional quantum lattice systems: a
  time-dependent superoperator renormalization algorithm*, Phys. Rev. Lett. **93**, 207205 (2004);
  doi:10.1103/PhysRevLett.93.207205.
- ✓ A. E. Feiguin, S. R. White, *Finite-temperature density matrix renormalization using an
  enlarged Hilbert space*, Phys. Rev. B **72**, 220401(R) (2005); doi:10.1103/PhysRevB.72.220401;
  arXiv:cond-mat/0510124.
- ✓ C. Karrasch, J. H. Bardarson, J. E. Moore, *Finite-temperature dynamical density matrix
  renormalization group and the Drude weight of spin-1/2 chains*, Phys. Rev. Lett. **108**, 227206
  (2012); doi:10.1103/PhysRevLett.108.227206.
- ✓ J. Hauschild, E. Leviatan, J. H. Bardarson, E. Altman, M. P. Zaletel, F. Pollmann, *Finding
  purifications with minimal entanglement*, Phys. Rev. B **98**, 235163 (2018);
  doi:10.1103/PhysRevB.98.235163.
- ✓ Y. Takahashi, H. Umezawa, *Thermo field dynamics*, Collective Phenomena **2**, 55–80 (1975).
- ✓ J. Wu, T. H. Hsieh, *Variational thermal quantum simulation via thermofield double states*,
  Phys. Rev. Lett. **123**, 220502 (2019); doi:10.1103/PhysRevLett.123.220502.

METTS
- ✓ S. R. White, *Minimally entangled typical quantum states at finite temperature*, Phys. Rev.
  Lett. **102**, 190601 (2009); doi:10.1103/PhysRevLett.102.190601; arXiv:0902.4475.
- ✓ E. M. Stoudenmire, S. R. White, *Minimally entangled typical thermal state algorithms*, New J.
  Phys. **12**, 055026 (2010); doi:10.1088/1367-2630/12/5/055026.
- ✓ M. Binder, T. Barthel, *Minimally entangled typical thermal states versus matrix product
  purifications for the simulation of equilibrium states and time evolution*, Phys. Rev. B **92**,
  125119 (2015); doi:10.1103/PhysRevB.92.125119.
- ✓ A. Wietek, Y.-Y. He, S. R. White, A. Georges, E. M. Stoudenmire, *Stripes, antiferromagnetism,
  and the pseudogap in the doped Hubbard model at finite temperature*, Phys. Rev. X **11**, 031007
  (2021); doi:10.1103/PhysRevX.11.031007; arXiv:2009.10736.

SETTN, XTRG, tanTRG
- ✓ B.-B. Chen, Y.-J. Liu, Z. Chen, W. Li, *Series-expansion thermal tensor network approach for
  quantum lattice models*, Phys. Rev. B **95**, 161104(R) (2017); doi:10.1103/PhysRevB.95.161104;
  arXiv:1609.01263.
- ✓ B.-B. Chen, L. Chen, Z. Chen, W. Li, A. Weichselbaum, *Exponential thermal tensor network
  approach for quantum lattice models*, Phys. Rev. X **8**, 031082 (2018);
  doi:10.1103/PhysRevX.8.031082; arXiv:1801.00142. (The author list was checked on arXiv; J. von
  Delft is a co-author of the Hubbard application below, not of this paper.)
- ✓ B.-B. Chen, C. Chen, Z. Chen, J. Cui, Y. Zhai, A. Weichselbaum, J. von Delft, Z. Y. Meng, W. Li,
  *Quantum many-body simulations of the two-dimensional Fermi-Hubbard model in ultracold optical
  lattices*, Phys. Rev. B **103**, L041107 (2021); doi:10.1103/PhysRevB.103.L041107. (Author list
  (m); journal reference ✓.)
- ✓ Q. Li, Y. Gao, Y.-Y. He, Y. Qi, B.-B. Chen, W. Li, *Tangent space approach for thermal tensor
  network simulations of the 2D Hubbard model*, Phys. Rev. Lett. **130**, 226502 (2023);
  doi:10.1103/PhysRevLett.130.226502; arXiv:2212.11973.

Transfer matrices
- ✓ R. J. Bursill, T. Xiang, G. A. Gehring, *The density matrix renormalization group for a
  quantum spin chain at non-zero temperature*, J. Phys.: Condens. Matter **8**, L583 (1996);
  doi:10.1088/0953-8984/8/40/003; arXiv:cond-mat/9609001. (Page number (m).)
- ✓ X. Wang, T. Xiang, *Transfer-matrix density-matrix renormalization-group theory for
  thermodynamics of one-dimensional quantum systems*, Phys. Rev. B **56**, 5061 (1997);
  doi:10.1103/PhysRevB.56.5061.
- ✓ N. Shibata, *Thermodynamics of the anisotropic Heisenberg chain calculated by the density
  matrix renormalization group method*, J. Phys. Soc. Jpn. **66**, 2221 (1997);
  doi:10.1143/JPSJ.66.2221; arXiv:cond-mat/9706152.
- ✓ W. Li, S.-J. Ran, S.-S. Gong, Y. Zhao, B. Xi, F. Ye, G. Su, *Linearized tensor renormalization
  group algorithm for the calculation of thermodynamic properties of quantum lattice models*,
  Phys. Rev. Lett. **106**, 127202 (2011); doi:10.1103/PhysRevLett.106.127202.
- ✓ Y.-L. Dong, L. Chen, Y.-J. Liu, W. Li, *Bilayer linearized tensor renormalization group
  approach for thermal tensor networks*, Phys. Rev. B **95**, 144428 (2017);
  doi:10.1103/PhysRevB.95.144428; arXiv:1612.01896. (Author list (m).)

Typicality, TPQ, random states
- ✓ M. F. Hutchinson, *A stochastic estimator of the trace of the influence matrix for Laplacian
  smoothing splines*, Commun. Stat. Simul. Comput. **18**, 1059 (1989);
  doi:10.1080/03610918908812806.
- ✓ J. Jaklič, P. Prelovšek, *Lanczos method for the calculation of finite-temperature quantities
  in correlated systems*, Phys. Rev. B **49**, 5065 (1994); doi:10.1103/PhysRevB.49.5065.
- ✓ S. Sugiura, A. Shimizu, *Thermal pure quantum states at finite temperature*, Phys. Rev. Lett.
  **108**, 240401 (2012); doi:10.1103/PhysRevLett.108.240401.
- ✓ S. Sugiura, A. Shimizu, *Canonical thermal pure quantum state*, Phys. Rev. Lett. **111**,
  010401 (2013); doi:10.1103/PhysRevLett.111.010401.
- ✓ S. Garnerone, T. R. de Oliveira, P. Zanardi, *Typicality in random matrix product states*,
  Phys. Rev. A **81**, 032336 (2010); doi:10.1103/PhysRevA.81.032336.
- ✓ A. Iwaki, A. Shimizu, C. Hotta, *Thermal pure quantum matrix product states recovering a
  volume law entanglement*, Phys. Rev. Research **3**, L022015 (2021);
  doi:10.1103/PhysRevResearch.3.L022015.
- ✓ T. Iitaka, *Random phase product state for canonical ensemble*, arXiv:2006.14459 (2020).
- ✓ S. Goto, R. Kaneko, I. Danshita, *Matrix product state approach for a quantum system at finite
  temperatures using random phases and Trotter gates*, Phys. Rev. B **104**, 045133 (2021);
  doi:10.1103/PhysRevB.104.045133; arXiv:2103.04515.

Thermalization, Lindblad, Gibbs samplers
- ✓ K. Temme, T. J. Osborne, K. G. Vollbrecht, D. Poulin, F. Verstraete, *Quantum Metropolis
  sampling*, Nature **471**, 87 (2011); doi:10.1038/nature09770.
- ✓ C.-F. Chen, M. J. Kastoryano, F. G. S. L. Brandão, A. Gilyén, *Quantum thermal state
  preparation*, arXiv:2303.18224 (2023).
- ✓ H. Weimer, A. Kshetrimayum, R. Orús, *Simulation methods for open quantum many-body
  systems*, Rev. Mod. Phys. **93**, 015008 (2021); doi:10.1103/RevModPhys.93.015008.

Two dimensions
- ✓ P. Czarnik, L. Cincio, J. Dziarmaga, *Projected entangled pair states at finite temperature:
  imaginary time evolution with ancillas*, Phys. Rev. B **86**, 245101 (2012);
  doi:10.1103/PhysRevB.86.245101; arXiv:1209.0454.
- ✓ P. Czarnik, J. Dziarmaga, *Variational approach to projected entangled pair states at finite
  temperature*, Phys. Rev. B **92**, 035152 (2015); doi:10.1103/PhysRevB.92.035152.
- ✓ A. Kshetrimayum, M. Rizzi, J. Eisert, R. Orús, *Tensor network annealing algorithm for
  two-dimensional thermal states*, Phys. Rev. Lett. **122**, 070502 (2019);
  doi:10.1103/PhysRevLett.122.070502.
- ✓ M. Levin, C. P. Nave, *Tensor renormalization group approach to two-dimensional classical
  lattice models*, Phys. Rev. Lett. **99**, 120601 (2007); doi:10.1103/PhysRevLett.99.120601.
- ✓ Z. Y. Xie, J. Chen, M. P. Qin, J. W. Zhu, L. P. Yang, T. Xiang, *Coarse-graining
  renormalization by higher-order singular value decomposition*, Phys. Rev. B **86**, 045139
  (2012); doi:10.1103/PhysRevB.86.045139.

Reviews
- ✓ U. Schollwöck, *The density-matrix renormalization group in the age of matrix product
  states*, Ann. Phys. **326**, 96 (2011); doi:10.1016/j.aop.2010.09.012.
- ✓ S. Paeckel, T. Köhler, A. Swoboda, S. R. Manmana, U. Schollwöck, C. Hubig, *Time-evolution
  methods for matrix-product states*, Ann. Phys. **411**, 167998 (2019);
  doi:10.1016/j.aop.2019.167998.

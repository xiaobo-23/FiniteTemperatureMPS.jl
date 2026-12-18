# Three finite-temperature experiments worth trying next

Start with the [hands-on guides](../tutorial/hands_on/README.md) to run `Purification`,
`METTS`, `XTRG` or `Typicality`. **All four are implemented. The three workflows
below are proposals, not new package options.**
The blocks are pseudocode, and the numerical targets are proposed tests, not results.
For the broader landscape see the [survey](other_methods.md); for measured costs versus
cylinder width see the [2D roadmap](2D_ROADMAP.md).

I'd try these in order, **unless the requested observable rules one out**:

| Rank | What went wrong? | Experiment | Main risk |
|:--|:--|:--|:--|
| 1 | A few `Typicality` samples carry almost all the weight. METTS mixes slowly and I also need `lnZ`. | [Draw independent states after some cooling](#1-sample-after-some-cooling). | The weights can spread out again. |
| 2 | I need deterministic thermodynamics on a Hubbard ladder or cylinder, but MPO squaring or repeated basis expansion costs too much. | [Stage the TDVP sweeps](#2-stage-the-tdvp-sweeps), inspired by tanTRG. | The cheaper sweeps can miss important states. |
| 3 | I only want the cold end of a finite chain. Why evolve all the way from infinite temperature? | [Build a small Gibbs problem from the ground state](#3-start-from-the-ground-state). | The subspace can miss whole families of excitations. |

The first changes **how we sample** the trace. The second changes **how we evolve** a
purification, not the thermal estimator. The third needs **no imaginary-time evolution**.
For a small spin chain where XTRG already converges, first ask whether any of these buys
something you need.

## A two-spin check for all three

Use `Heisenberg(Chain(2))`, with spin operators, not Pauli matrices, and set $k_B=J=1$.
There is one singlet at energy −3/4 and a triplet at +1/4. `GrandCanonical()` includes
all three triplet states; `Canonical(Sz = 0)` includes only the one with zero magnetization.
Let $m$ be 3 or 1 accordingly. For inverse temperature $\beta=1/T$,

```text
Z = exp(−β/4) (exp(β) + m)      p = exp(β) / (exp(β) + m)    # singlet probability
e = (1/4 − p) / 2               c = β² p(1 − p) / 2          # per spin
```

At β = 0 the energy per spin is **0 versus −1/8**. Getting one when you expected the
other is a sector error, not a time-step error. At β = 2 ln 3 the full-trace energy
per spin is **−1/4**. We'll recover that number two different ways.

Throughout, $L$ counts **physical** sites and $\Pi$ projects onto the chosen ensemble.
Assume $[H,\Pi]=0$. Then $D=\mathrm{Tr}\,\Pi$ counts allowed states and
$Z=\mathrm{Tr}(\Pi e^{-\beta H})$. Use the [ThermalData](../src/core/thermal_data.jl) conventions:
`energy` $e=\langle H\rangle/L$, `lnZ` $g=\ln Z/L$, `entropy` $s=g+\beta e$ and
`specific_heat` $c=\beta^2(\langle H^2\rangle-\langle H\rangle^2)/L$.
Use **total** $H$ for both moments, and divide only at the end.

For [Hubbard](../src/models/fermion.jl), the on-site term is
$U(n_\uparrow-1/2)(n_\downarrow-1/2)-\mu(n-1)$.
Compared with $Un_\uparrow n_\downarrow-\mu_{\rm paper}n$, use
$\mu_{\rm paper}=\mu+U/2$ and **add** $U/4+\mu$ per site to the latter Hamiltonian.
Adding a constant $a$ per site raises $e$ by $a$ and shifts $g$ by $-\beta a$.
Fix **totals** with
`Canonical(Nup = 4, Ndn = 4)`; setting `mu = 0` does not do that.

## 1. Sample after some cooling

**First test: a Hubbard chain at β = 2 and 4.** The survey's §7.2 shows the difficulty
with random starting states at low temperature. Instead of drawing at β = 0, pay for
one accurate purification to an affordable inverse temperature $b$, then remove
the ancillas and cool independent matrix product states (MPS) further. This is the
basic Born sampling scheme of [Gao et al., Eqs. 3–8](https://arxiv.org/html/2609.35754v2#S2.SS1)
(2026 **preprint**). Start without their non-Abelian machinery or annealed resampling.

### What to average

Write the normalized purification in physical-then-ancilla order as
$|\Psi_b\rangle=\sum_a |v_a\rangle|a\rangle$.
Draw the whole ancilla configuration $a$ with probability $p_a=\lVert v_a\rVert^2$ and keep
$|\phi_a\rangle=|v_a\rangle/\sqrt{p_a}$. Tracing out the ancillas means exactly that
$\sum_a p_a|\phi_a\rangle\langle\phi_a|=\Pi e^{-bH}/Z(b)$. Thus

```text
u_a = exp(−(β−b)H/2) φ_a            w_a = ‖u_a‖²
o_a = ⟨u_a|O|u_a⟩ / w_a
E_b[|u_a⟩⟨u_a|] = Π exp(−βH) / Z(b)                 # expectation over the draws
⟨O⟩_β = E_b[w_a o_a] / E_b[w_a]    ln Z(β) = ln Z(b) + ln E_b[w_a]
```

The half-step matters: the bra supplies the other half. At β = b all weights are one.
At b = 0, sampling in the occupation or spin-z basis gives `Typicality(initial = :basis)`.
Between those limits there is **no Markov chain**, but the extra cooling requires
weights. Do not multiply by $p_a$ again: the draw already included it.

**Check by hand.** In the full dimer at b = ln 3, the two parallel configurations each
have probability 1/6 and the two antiparallel ones each have probability 1/3. A parallel
state is purely triplet; an antiparallel one starts as equal singlet and triplet parts.
At β = 2 ln 3 the latter branches have $w_{\rm anti}/w_{\rm parallel}=(1+9)/(1+3)=5/2$.
Their combined probability rises from 2/3 to 5/6. The conditional energies per spin are
1/8 (parallel) and −13/40 (antiparallel). Weighting gives **−1/4**; a plain average over
the original draws gives **−7/40**, even with infinitely many samples.

### A prototype

```text
parent ← infinite_temperature_state(model, ensemble); cool_to! to b
save parent.psi and parent.lnZ                         # normalized MPS; TOTAL log Z
repeat n times, always from the unchanged parent:
    draw a₁,…,a_L sequentially, conditioning on earlier ancillas
    project only the ancillas; restore physical order; normalize φ; logw ← 0
    for each step Δβ from b through all colder targets:
        prop ← propagator(evolver, terms, physical_sites; tau = Δβ/2)
        φ, ℓ, info ← evolve_step(prop, φ)              # ℓ = log norm before normalization
        logw ← logw + 2ℓ
        at a target store logw, measure(cache, φ), expectation_squared(φ, H)
at each target use log-sum-exp for ln(mean(w)) and normalized weights for all moments
```

* **Drawing isn't measuring the physical state.** For a simple check, sample the joint
  basis of a copy of the MPS, discard the physical outcomes, then project the **original**
  MPS onto those ancilla outcomes. For production, cache right norm contractions and
  sum over physical legs as you sample ancillas. Independent one-site marginals are wrong.
* **Fermions:** the [parent](../src/methods/purification/state.jl) is interleaved
  $P_1 A_1 P_2 A_2\ldots$. Moving the fixed ancillas to the right multiplies the
  amplitude of physical configuration $x$ by
  $(-1)^{\sum_{i<j} \eta(a_i)\eta(x_j)}$, where $\eta$ is occupation parity. This is a
  local sign on each physical site given the earlier ancillas. Apply it once, or use
  fermionic swaps, **not both**. This change of basis is separate from Jordan–Wigner
  strings, which `to_mpo` already supplies. Rebuild the physical MPOs on the surviving
  indices. Respect `parent.ancilla_map` (not always a copy), remove fixed ancilla charge
  offsets from the bonds and check each fixed physical charge. Reuse `prop`, `H`
  and the [observable cache](../src/core/observables.jl) across draws with identical
  physical indices; `prop` also needs the same step size.
* **Cost and trust:** for fixed local dimension, a draw costs roughly $O(L\chi_b^3)$
  for parent bond dimension $\chi_b$, followed by one physical MPS evolution per draw.
  Increasing b can make preparation and drawing more expensive but shortens the weighted interval.
  Use the ratio jackknife pattern in [typicality.jl](../src/methods/typicality.jl),
  deleting an entire trajectory at once. Ratios and log means have finite-sample bias.
  Monitor effective sample size $\mathrm{ESS}=(\sum w)^2/\sum w^2$; it cannot detect
  a missing rare sector or a biased parent. Refine the parent separately.

**Not the spatial hybrid.** For just one central bond, [Chen and Stoudenmire](https://doi.org/10.1103/PhysRevB.101.195119)
instead keep a central cluster purified, collapse only its environment and reset the
cluster every METTS step. That can suppress local noise, but keeps Markov correlations
and gives no direct `lnZ`. At fixed total charge $Q$, the cluster would need the
conditional sector $Q-Q_{\rm environment}$, not unconstrained Bell pairs.

## 2. Stage the TDVP sweeps

**First test: deterministic energy, `lnZ` and specific heat on a ladder.** XTRG takes
few steps, but each squaring multiplies two large matrix product operators (MPOs).
Tangent-space thermal tensor renormalization (tanTRG) uses the time-dependent
variational principle (TDVP) to apply the usually much smaller Hamiltonian MPO
instead. Evolve to **half the inverse temperature**: let $A=e^{-\beta H/2}\Pi$.
Then $Z=\lVert A\rVert_F^2$, with $\lVert A\rVert_F^2=\mathrm{Tr}(A^\dagger A)$, and

```text
exact change:       dA/dβ = −H A / 2
fixed-rank change:  choose Y minimizing ‖Y + H A / 2‖_F among tangent vectors at A
measure:            ⟨O⟩ = Tr(A† O A) / Tr(A† A)
```

A tangent vector is a change obtainable by infinitesimally varying the tensors at
their current bond dimensions. The best such change may still omit physics. In
particular, one-site sweeps alone cannot grow a missing bond sector.

**What is actually new here?** [TDVP()](../src/core/evolution.jl) already expands the
basis with global Krylov vectors and does a two-site sweep **each step**, by default.
`Purification(evolver = TDVP())` already targets the same object on $2L$ interleaved
sites. [Li et al., Supplement II](https://arxiv.org/html/2212.11973v2#S2) group each
input/output pair into a single site, grow bonds early with two-site TDVP and use
one-site evolution at fixed rank. Their small-time Taylor start and geometric
temperature grid do **not** require repeated XTRG products.

Test two changes separately so a speedup can be attributed:

```text
1. Prepare to β = 1/4 with expanded two-site TDVP; retain the accumulated log Z.
2. While growing bonds use two-site sweeps. At the cap try one-site, no expansion.
   Every fourth step try an expanded two-site refresh instead.   # proposed schedule
3. Repeat with each physical–ancilla pair fused into one site; change nothing else.
4. At every step normalize and add twice the log norm to total log Z, as in §1.
```

For step 2, call `cool_to!` one step at a time. Switch from `TDVP()` to
`TDVP(nsite = 1, expand = false)` when `maxlinkdim(ps.psi)` reaches `maxdim`,
except on refresh steps. Compare against refreshing **every** step.
For step 3, contract adjacent tensors and use an ITensors
`combiner` on each pair. Transform `hamiltonian(ps)` and the observable MPOs with the
same map on their input and output legs, preserving the existing fermion strings and
separate canonical charges. Check norms and kinetic energy before and after fusion.
The fused MPS has $L$ sites of dimension $d^2$ (16 for Hubbard); it needs its own
`ITensorMPS.tdvp` loop, not a $2L$-site `PurifiedState`.

For fixed local dimension $d$, Hamiltonian MPO width $W$ and $k$ Krylov iterations,
a sweep at bond dimension $\chi$ costs roughly $O(Lk(W\chi^3+W^2\chi^2))$, versus a
dense $O(L\chi^4)$ [XTRG product](../src/methods/xtrg.jl). **Existing TDVP is already
cubic.** Fusing can make a two-site singular value decomposition (SVD) as expensive as
$O((d^2\chi)^3)$; count sweeps and actual memory, not just powers of $\chi$. The paper's non-Abelian
multiplet counts are not ITensors `maxdim` values. There is no Hamiltonian gate
splitting, but there are projector-splitting, solver, truncation and projection errors.
Zero discarded weight during a one-site sweep says nothing about the last one.

## 3. Start from the ground state

**First test: the cold part of a near-critical spin chain.** [Cocchiarella and
Bañuls, §II](https://arxiv.org/html/2501.08300v4#S2) use the ground state to choose
a basis for a small thermal problem. Low temperatures favor a few levels near the
ground state. Can we represent those levels without optimizing each excited state?
Their numerical examples use tree networks; the same construction applies at an MPS bond.

Cut a ground-state MPS in half. Its Schmidt decomposition pairs orthonormal left and
right states, $\sum_i \lambda_i |l_i\rangle|r_i\rangle$. Keep $r$ vectors on each
side, then allow **all** products $|l_i\rangle|r_j\rangle$, not just $i=j$.
Let $V$ have those products as columns, with $V^\dagger V=I$. For the dimer the
singlet has rank two, so all four products recover the complete spectrum; selecting
total $S^z=0$ leaves two. Both reproduce the appropriate dimer formula.

```text
H ← to_mpo on physical sites; optimize the ground MPS with ITensorMPS.dmrg
orthogonalize at the central bond; SVD to expose the two Schmidt bases
keep charge-compatible pairs; call their number M ≤ r²
contract left/right MPO environments to get K = V† H V and O_small = V† O V
diagonalize K once: eigenpairs (ε_i, u_i); tabulate u_i† O_small u_i
for each β: z = Σ_i exp(−β(ε_i−ε_min)); ln Z_small = ln z − β ε_min
            average the tabulated diagonals with probabilities exp(−β(ε_i−ε_min))/z
```

Never form $V$ as a dense physical matrix. Use quantum-number blocks with
$q_{\rm left}+q_{\rm right}=Q$ for **each** fixed charge. For a grand-canonical trace
include all represented sectors; if relevant ones are absent, a ground state in one
sector is insufficient. Start with spins. For Hubbard retain the full physical
Jordan–Wigner MPO across the cut, including hopping between halves.

**Three ways this can fail:**

* Dense diagonalization after the density matrix renormalization group (DMRG) calculation
  costs $O(M^3)$ time and $O(M^2)$ memory, up to $O(r^6)$ and $O(r^4)$. At $r=64$
  a single full real Float64 matrix is already 128 MiB. Once the diagonals are cached,
  each extra temperature costs only $O(M)$ per observable.
* The entropy per site cannot exceed $\ln M/L$. At β = 0 this gives the wrong
  `lnZ` whenever $M<D$. Even a very accurate, weakly entangled ground state may
  span too few excitations. The variational free energy is an **upper** bound
  ($\ln Z_{\rm small}\le\ln Z$), not an error bar for observables.
* $K^2\ne V^\dagger H^2 V$ in general. For the package's `specific_heat`, project
  $H^2$ or use `expectation_squared` on the lifted states $Vu_i$. Also compute
  $c_K=\beta^2\mathrm{Var}(K)/L$ from the small spectrum. With $p_i$ the small
  problem's Boltzmann probabilities, the difference is
  $c-c_K=\beta^2\sum_i p_i\lVert(I-VV^\dagger)HVu_i\rVert^2/L\ge 0$.
  A large difference rejects the subspace; a small one cannot rule out missing eigenstates.

## Decide with matched benchmarks

Use the [benchmark cases](../benchmarks/cases.jl) and exact diagonalization (ED) via
`simulate(ExactDiag(), …)` with the identical model, ensemble, β grid and observables.
B1/B2 are spin-½ Heisenberg on
12 sites / a 4×3 cylinder, `Sz = 0`. B5/B6 are $t=1,U=4$ Hubbard on eight sites /
a 4×2 ladder, `Nup = Ndn = 4`. A check on units: at β = 1,
[B5](../data/reference/README.md) has $e=-1.23757272$, double occupancy `docc` = 0.08632131 and
$g=1.84691993$. B4 is the full-trace 12-site Ising chain at `hx = 0.5`.

| Test | Proposed pass condition | Competing runs |
|:--|:--|:--|
| 1. B5 → B6, b = 0.5 or 1, β = 2, 4 | Across independent seeds, root-mean-square error ≤ 0.01 for e and g, ≤ 0.005 for `docc` at **each** β. Try 128 draws then double; require ESS ≥ 50 and ≥ 20% of draws. | `Typicality` (random and basis), full purification; METTS for e and `docc` only. |
| 2. B1, B5 → B2, B6, β = 0.25, 0.5, 1, 2 | Maximum absolute error ≤ 0.001 in e and g, ≤ 0.01 in c. Compare interleaved versus fused and every-step versus periodic expansion. | Default TDVP purification, `:auto` purification including `SwapTEBD` where chosen, fitted XTRG. |
| 3. B4, B1 → B5, β = 4, 8, 16, 32 | Try r = 8, 16, 32. With $M<D/4$, find the warmest point from which **all** colder points also pass: test 2 limits plus ≤ 0.005 in s and in $c-c_K$. Require at least two passing points. | Converged purification and fitted XTRG on the same cold grid. Include DMRG in the time. |

1. **Check the estimator first.** On a four-site Hubbard chain enumerate the 36 branches
   at `Nup = Ndn = 2`, then all 256 at `GrandCanonical()` with `mu = 0.5`. With exact
   evolution require the Born mixture, including `kinetic`, to match ED to $10^{-10}$.
   With sampling, use at least 20 independent seeds at β = 2; require at least 16/20
   estimates within two jackknife standard errors of ED for each tested column.
   Different temperatures on one trajectory are not independent trials.
2. **Separate biases.** For stepwise evolution try Δβ = 1/8 then 1/16; for XTRG
   halve `tau0` and vary `fit_sweeps`. Separately double `maxdim` and tighten
   `cutoff` by 100×. Check both stages of test 1. For test 3
   refine the ground state and move the cut by one site. Reject unstable answers even
   if the energy alone passes. Beyond ED, use `free_fermion_thermodynamics` on B8/B8c
   (8×4, U = 0) or independent converged methods on B9 (32 spins).
3. **Compare time to target**, not equal bond dimensions or seconds per sweep. For
   example, allow each method 20 minutes and 6 GB peak resident memory per complete
   curve, one Julia thread and one BLAS thread, after compilation. Give equal tuning
   budgets; freeze settings before the held-out cases after the arrows. Count preparation,
   warm-up samples, measurements, all β runs and both grids of any extrapolation.
   Report repeated-run times, peak memory and failures. Advance only if the method
   passes and beats a relevant baseline on a held-out case or reaches a previously
   inaccessible target. Otherwise keep the established method.

## Primary reading

* Jianxin Gao, Qiaoyi Li, Yuan Gao, Chuanshu Xu, Guoliang Wu, Su Yi, Bin-Bin Chen and
  Wei Li, [*Perfect Born Sampling of Symmetric Thermal Tensor Network States*](https://arxiv.org/abs/2609.35754v2)
  (2026 preprint), §II and Appendix A.
* Jing Chen and E. M. Stoudenmire, [*Hybrid purification and sampling approach for thermal quantum systems*](https://doi.org/10.1103/PhysRevB.101.195119),
  Phys. Rev. B **101**, 195119 (2020), §I.C.
* Qiaoyi Li, Yuan Gao, Yuan-Yao He, Yang Qi, Bin-Bin Chen and Wei Li,
  [*Tangent Space Approach for Thermal Tensor Network Simulations of the 2D Hubbard Model*](https://doi.org/10.1103/PhysRevLett.130.226502),
  Phys. Rev. Lett. **130**, 226502 (2023), especially Supplemental Material §§I.5 and II.6–8.
* Jutho Haegeman, Christian Lubich, Ivan Oseledets, Bart Vandereycken and Frank Verstraete,
  [*Unifying time evolution and optimization with matrix product states*](https://doi.org/10.1103/PhysRevB.94.165116),
  Phys. Rev. B **94**, 165116 (2016). Mingru Yang and Steven R. White,
  [*Time-dependent variational principle with ancillary Krylov subspace*](https://doi.org/10.1103/PhysRevB.102.094315),
  Phys. Rev. B **102**, 094315 (2020).
* Bin-Bin Chen, Lei Chen, Ziyu Chen, Wei Li and Andreas Weichselbaum,
  [*Exponential Thermal Tensor Network Approach for Quantum Lattice Models*](https://doi.org/10.1103/PhysRevX.8.031082),
  Phys. Rev. X **8**, 031082 (2018).
* Denise Cocchiarella and Mari Carmen Bañuls,
  [*Low-temperature Gibbs states with tensor networks*](https://doi.org/10.1103/x2gx-wsp1),
  Phys. Rev. Research **7**, 033184 (2025), §§II–IV.

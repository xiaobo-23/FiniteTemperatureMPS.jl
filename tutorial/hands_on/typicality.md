# Typicality: estimate a thermal trace with random pure states

[Hands-on index](README.md) · [Compare with deterministic MPO squaring](xtrg.md)

If the code normalizes a state after **every** imaginary-time step, how can it still
measure the partition function? `Typicality` keeps the discarded scale as a log weight.
That weight also tells us how much each state's measurement should count. We will
follow one state through the temperature grid, then combine all states and estimate
the sampling error.

## Run once, then read the lines

Start `julia --project=.` at the repository root. This is a small, seeded comparison
against exact diagonalization (ED), not a precision run.

```julia
using FiniteTemperatureMPS
model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]
method = Typicality(nsamples = 32, nchains = 4, seed = 11,
                    initial = :random, chi0 = 4,
                    evolver = TEBD(), dbeta = 0.125, maxdim = 16)
typ = simulate(method, model, betas; ensemble = ens)
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
delta = typ["energy"] .- ed["energy"]
@show delta errorbars(typ, "energy")
@show typ.meta["nsteps"] typ.meta["ess"]
@assert typ["lnZ"][1] ≈ ed["lnZ"][1]
```

**A low-ESS warning is expected here.** In one run the smallest effective sample
size was 4.9 out of 32: a few states carried most of the weight. The check at
zero still passes because the same weights cancel in the partition-function
ratio. They don't cancel in the energy, so the warning matters.

1. `using` brings the package's exported names into scope, including `simulate` and
   the evolver `TEBD`.
2. `=` binds `model` to a [Heisenberg model](../../src/models/spin.jl#L172-L184)
   on an open four-site chain. With the defaults,
   $H=\sum_{j=1}^3\mathbf S_j\cdot\mathbf S_{j+1}$ for spin $1/2$ in units $J=1$.
   The model describes the Hamiltonian; it isn't a state.
3. `Sz = 0` fixes **total** spin along $z$. The projector $\Pi$ selects two up spins
   and two down spins, so $D=\operatorname{Tr}\Pi=\binom{4}{2}=6$.
4. `betas` is a `Vector{Float64}` of inverse temperatures in increasing order.
   The first point is infinite temperature. Each random state visits **all three**.
5. The [keyword constructor](../../src/methods/typicality.jl#L100-L135) spans three
   lines inside parentheses. `nsamples` counts 32 states **in total**, not per chain.
   `nchains` splits them into four independent random streams of eight each.
   `seed` makes the draws reproducible. Validation requires at least two draws per
   stream. No Markov chain, burn-in or collapse is involved.
6. `:random` is a Julia `Symbol`, a label selecting Gaussian matrix product states
   (MPS). `chi0` gives four virtual states **per allowed partial charge**, not a
   limit of four on the full link.
7. `evolver = TEBD()` selects time-evolving block decimation with symmetric Trotter
   gates. `dbeta` caps the increment in $\beta$, not the time applied to a ket.
   `maxdim` limits the retained MPS bond dimension during evolution, not during
   initial sampling. The default SVD `cutoff` is $10^{-10}$.
8. `simulate` dispatches on the method and model types. After the semicolon,
   `ensemble = ens` restricts the trace; omitting `observables` selects the model
   defaults. `typ` is a `ThermalData` containing estimates and errors, not a state.
9. The same call with `ExactDiag()` [diagonalizes the sector and sums over eigenstates](../../src/core/ed.jl#L364-L404).
   Changing the ensemble here would compare different physical problems.
10. String indexing fetches energy **per site**. The dot in `.-` broadcasts
    subtraction element by element, producing one signed discrepancy per target.
11. `@show` prints both the discrepancies and [their estimated sampling standard errors](../../src/core/thermal_data.jl#L62-L71).
    Compare corresponding entries, not just the largest discrepancy.
12. `.meta` accesses a dictionary. `nsteps` counts cumulative steps per trajectory;
    `ess` estimates how many equally weighted samples would have the same weight
    concentration.
13. Julia indexing begins at 1. `@assert` tests approximate equality (`≈`) of the
    two $\ln Z/L$ values at zero. This is an exact normalization check up to roundoff;
    the sampled energy need **not** equal ED there.

## Why two ratios, not a mean of normalized expectations?

Suppose the unnormalized draws satisfy
$\mathbb{E}[|r\rangle\langle r|]=a\Pi$ for some common scale $a$.
For draw $i$, write

$$
|\phi_i(\beta)\rangle=e^{-\beta H/2}|r_i\rangle,\qquad
w_i(\beta)=\lVert\phi_i(\beta)\rVert^2,\qquad
|\psi_i\rangle=|\phi_i\rangle/\sqrt{w_i}.
$$

The MPS `psi` represents the normalized ket. Set $o_i=\langle\psi_i|O|\psi_i\rangle$.
In exact evolution, averaging the **unnormalized** outer product gives

$$
\mathbb{E}[|\phi_i\rangle\langle\phi_i|]
=a e^{-\beta H/2}\Pi e^{-\beta H/2}=a\Pi e^{-\beta H},
$$

because the Hamiltonian preserves the sector. Trace this identity with and without
$O$: $\mathbb{E}[w_i o_i]=a Z\langle O\rangle_\beta$ and
$\mathbb{E}[w_i]=a Z$. At zero, $\mathbb{E}[w_i(0)]=aD$. Cancel the unknown $a$:

$$
\widehat{\langle O\rangle}_\beta=
\frac{\sum_i w_i(\beta)o_i(\beta)}{\sum_i w_i(\beta)},\qquad
\widehat Z(\beta)=D\,\frac{\sum_i w_i(\beta)}{\sum_i w_i(0)} .
$$

An unweighted mean of $o_i$ would give a state with tiny thermal norm just as much
influence as a large one. Dropping the **initial** norms would also change the
distribution of Gaussian draws. The ratios are consistent in the large-sample
limit for exact evolution, but generally have finite-sample bias of order $1/n$.

## Follow `simulate` in execution order

### 1. Prepare the operators and a function that will draw states

[Lines 314–329](../../src/methods/typicality.jl#L314-L329) check the ensemble and sorted,
nonnegative, finite targets. `L, st, sec = ...` unpacks the number of sites, the
ITensors site type and the sector `NamedTuple`. The [charge checks](../../src/methods/mpo_helpers.jl#L23-L84)
look for a definite, net-zero charge change in each Hamiltonian and observable term.
If a term fails, the code warns and uses dense indices. `conserve_qns = false` also
disables quantum numbers (QNs); the initial draws still respect `sec`.

[`make_sites`](../../src/core/hilbert.jl#L356-L368) returns four physical `Index`
objects, no ancillas. An MPS tensor has one such leg and links to its neighbours.
An MPO (matrix product operator) has both an input and an output physical leg.
[`to_mpo`](../../src/core/terms.jl#L108-L126) builds `H` from all Hamiltonian terms;
[`ObservableMPOs`](../../src/core/observables.jl#L118-L125) caches the separately
normalized measurement operators. Here they are $H/L$, magnetization per site, and
the [two spin correlations per bond](../../src/models/spin.jl#L219-L228).

`lnD` records the log sector dimension. [`_typ_sampler`](../../src/methods/typicality.jl#L229-L254)
returns a **function** `sample`, not yet an MPS. In `rng -> ...`, the expression on
the right runs only when `sample(rng)` is called. It remembers the sites and sector.

### 2. Prepare the half-time steps once

[Lines 330–336](../../src/methods/typicality.jl#L330-L336) call
[`beta_schedule`](../../src/core/evolution.jl#L125-L141). Each gap from the preceding
target is split into equal steps no larger than `dbeta` up to roundoff. The first gap
starts at zero.

| Target $\beta$ | `(n, step)` for this gap | Cumulative steps | Time on the ket |
|---:|:---|---:|---:|
| $0$ | `(0, 0.0)` | 0 | $0$ |
| $1/2$ | `(4, 0.125)` | 4 | $1/4$ |
| $1$ | `(4, 0.125)` | 8 | $1/2$ |

`first.(sched)` extracts the counts and `cumsum` gives `nsteps`. `props` is a
dictionary keyed by step size. `n > 0 && !haskey(...)` builds a
propagator only for a new, nonzero step, here just one. Its time is
$\tau=\Delta\beta/2=1/16$: the bra supplies another half.

For this chain [the gate builder](../../src/core/evolution.jl#L68-L80) has three bond
windows $h_j=\mathbf S_j\cdot\mathbf S_{j+1}$. Put $g_j(t)=e^{-t h_j}$. The vector
`[half; mid; reverse(half)]` implements

$$
e^{-\tau H}
=g_1(\tau/2)g_2(\tau/2)g_3(\tau)g_2(\tau/2)g_1(\tau/2)+O(\tau^3).
$$

The extra half inside the outer gates is the symmetric splitting, **not** another
factor of two in the thermal weight. The accumulated step error at fixed $\beta$
is second order in `dbeta` before truncation.

### 3. Draw one state and retain its initial norm

[Lines 338–352](../../src/methods/typicality.jl#L338-L352) allocate arrays with
`[k, i]` meaning target `k`, draw `i` (here $3\times32$). `sizes` divides the draws
as evenly as possible; `chain` stores a stream label for each. [The RNG helper](../../src/methods/typicality.jl#L286-L296)
creates one `MersenneTwister` per stream from the seed and stream index. The nested
loops draw successive states from that generator.

Here `sec` fixes every QN, so `psi, lw = sample(rng)` takes the single-sector
`:random` branch. To see why this samples the trace:

1. [Find possible paths](../../src/methods/typicality.jl#L148-L159).
   `SectorCounter` and [`sector_prefix_charges`](../../src/core/hilbert.jl#L212-L227)
   keep partial charges that admit at least one completion. With twice $S^z$ as
   integer charge, the middle bond allows $-2,0,2$. `pos` maps each charge to its
   block number.
2. [Allocate links](../../src/methods/typicality.jl#L160-L178). `flux(onehot(...))`
   reads the ITensors QN of one local basis state. The outgoing link carries minus
   the running QN so the tensor has zero net flux until the final site. Each allowed
   charge gets `chi0` positions. The raw link sizes here are $8,12,8$. The dense
   branch uses the same counts without QN blocks.
3. [Fill tensors](../../src/methods/typicality.jl#L179-L200). `dag` reverses the
   incoming link direction. `get` and `continue` discard forbidden transitions.
   For each allowed transition and pair of multiplicity indices, `iv...` expands
   the index-value pairs and `randn(rng)` places an independent real Gaussian
   entry. `psi[j] = T` stores this site's tensor.
4. For a fixed allowed spin configuration $x$ the charge path is unique, but there
   are $\chi_0^{L-1}$ choices of multiplicity path. In the average of $r_x r_y$,
   mismatched configurations or paths leave an unpaired zero-mean entry. Matched
   paths contribute one each. Thus $\mathbb{E}[r_x r_y]=\delta_{xy}\chi_0^{L-1}$
   within this sector, giving precisely the projector identity above.
5. [Normalize and save the scale](../../src/methods/typicality.jl#L237-L246).
   `normalize!` modifies `psi` and writes the previous log norm to a one-element
   vector. `2 * only(lnr)` returns $\ell_i(0)=\ln\lVert r_i\rVert^2$.
   `logw0[i]` keeps this number even when the first requested target is positive.

**Two other paths through the sampler.** `initial = :basis` draws a [uniform product
configuration](../../src/core/hilbert.jl#L159-L174) by counting allowed completions.
Its norm is one, so `lw` starts at zero and $a=1/D$. With `:random` and QNs not
fully fixed by the ensemble, [`_typ_full_sectors`](../../src/methods/typicality.jl#L204-L226)
counts compatible full sectors $Q$ of dimensions $D_Q$. The [sampler](../../src/methods/typicality.jl#L247-L254)
draws one using cumulative counts, with probability $D_Q/D$, then subtracts
$\ln D_Q$ from `lw`. Multiplying the weight by $1/D_Q$ cancels the sampling factor
so that all sector projectors enter with the same coefficient.

### 4. Follow that state through all targets

[Lines 353–372](../../src/methods/typicality.jl#L353-L372) unpack `(k, (n, step))`.
The loop `for _ in 1:n` ignores the step counter; for `n = 0` it does nothing,
but the measurement still runs.

- [`evolve_step`](../../src/core/evolution.jl#L244-L257) receives the cached propagator,
  `psi`, and forwarded keywords (`; method.cutoff` means `cutoff = method.cutoff`).
  [For each gate](../../src/core/evolution.jl#L262-L285) the code moves the orthogonality
  center to the window, contracts the local MPS tensors, applies the gate and splits
  the result back into the MPS with truncation. The relative loss of squared norm
  contributes to `info.truncerr`.
- After the gates, `ln` is the log norm **before** renormalizing. Julia's `2ln`
  means `2 * ln`. Thus `lw += 2ln` accumulates
  $\ell_i(\beta)=\ell_i(0)+2\sum_s\ln\lVert G_s\psi_{s-1}\rVert$, where $G_s$
  denotes a step including compression. `acc` separately sums truncation diagnostics.
- At each target `logw[k, i]` stores `lw`. [`measure`](../../src/core/observables.jl#L139-L144)
  contracts the bra, each cached MPO and the ket, takes the real part and divides
  by the state norm squared. `foreach` copies those unweighted expectations into
  `vals`. If `specific_heat` is true (the default), [`expectation_squared`](../../src/core/observables.jl#L153-L162)
  contracts two copies of **total** $H$ without an intervening truncation, giving
  $h_{2i}=\langle\psi_i|H^2|\psi_i\rangle$. `maxlink` and `terr` record the current
  largest bond and cumulative discarded weight. Only the next draw starts over.

### 5. Combine the samples without exponentiating large numbers

[Lines 374–389](../../src/methods/typicality.jl#L374-L389) allocate output dictionaries.
At one fixed $\beta$, `logw[k, :]` selects all draws. Subtract the largest log weight
$m=\max_i\ell_i$ before exponentiating: `exp.(... .- mk)` gives
$u_i=e^{\ell_i-m}\leq1$. The code separately computes $m_0,u_{0i}$ at zero.

[Lines 390–404](../../src/methods/typicality.jl#L390-L404) use `hcat` to make a matrix
`A` with **one row per draw**. The `...` expands one vector per observable into
separate columns:

$$
A_i=(u_i,\ u_i e_i,\ u_i o_{i,2},\ldots,\ u_i h_{2i},\ u_{0i}),
\qquad e_i=\langle H\rangle_i/L .
$$

`fs` stores functions `S -> ...` of the **column sums** `S`. For observable `j`,
`S[1 + j] / S[1]` is its weighted mean. Write $\bar e$ for `S[2] / S[1]`.
The other columns are

$$
\frac{\ln\widehat Z}{L}
=\frac{\ln D+m+\ln\sum_i u_i-m_0-\ln\sum_i u_{0i}}{L},
\qquad
\frac{\widehat S}{L}=\frac{\ln\widehat Z}{L}+\beta\bar e ,
$$

$$
\frac{\widehat C}{L}
=\frac{\beta^2}{L}\left(\frac{\sum_i u_i h_{2i}}{\sum_i u_i}-(L\bar e)^2\right).
$$

At zero the two weight sums and maxima cancel, explaining the assertion. For heat
capacity, square the **weighted total energy**, not each draw's energy before
averaging. The latter would miss fluctuations between draws. With `specific_heat = false`
the code uses a zero placeholder in `A` and omits that output column.

### 6. Estimate the uncertainty, then read the diagnostics

[Lines 405–412](../../src/methods/typicality.jl#L405-L412) call
[`_typ_jackknife`](../../src/methods/typicality.jl#L263-L269) for each column function
$f$. With $n$ draws and $S=\sum_i A_i$, the full estimate is $\theta=f(S)$.
Subtracting one **whole row** removes the same draw from every numerator and denominator:

$$
\theta_{(-i)}=f(S-A_i),\qquad
p_i=n\theta-(n-1)\theta_{(-i)},\qquad
\mathrm{SE}=\frac{\operatorname{std}(p)}{\sqrt n}.
$$

`std` is the sample standard deviation. The returned value is $\theta$, not a
bias-corrected estimate. [The final block](../../src/methods/typicality.jl#L414-L446)
warns about concentrated weights, stores estimates with `setcolumn!(...; errors = ...)`
and attaches metadata. Read three distinct diagnostics:

- **Weight concentration.** `ess` is $(\sum_i u_i)^2/\sum_i u_i^2$: it ranges from
  1 for a single dominant weight to $n$ for equal weights. Below 10 the method warns.
  Even at zero, Gaussian initial norms can differ. At low temperature a few draws
  can dominate so strongly that a leave-one-out denominator rounds to zero. A small
  or nonfinite error bar then cannot certify accuracy. Try more samples, larger
  `chi0`, independent seeds or a deterministic method.
- **Stream agreement.** `p[chain .== c]` selects pseudo-values from each stream.
  [`_typ_chain_stats`](../../src/methods/typicality.jl#L279-L284) cuts streams to
  the shortest length for [these checks](../../src/core/statistics.jl#L80-L108) only.
  For independent draws expect `tau_int_columns` near $1/2$ and `Rhat` near 1,
  with noise in short runs. Both are `NaN` for constant series or fewer than four
  draws per stream; one stream has no $\hat R$. `tau_int` and `Rhat_max` summarize
  the largest non-`NaN` values across columns. None rescales the jackknife errors.
- **Evolution error.** `maxlinkdim` takes the maximum over samples at each target;
  `truncerr` is the mean cumulative discarded weight. Neither is a sampling error.
  Reuse the seed while halving `dbeta` or tightening `cutoff` and raising `maxdim`
  to isolate systematic changes. Then repeat with fresh seeds to check the spread
  against ED. Temperatures on the same trajectories are correlated, so three rows
  are not three independent tests.

# METTS: follow one state through a thermal average

[Back to the hands-on guide](README.md)

How can a thermal average come from a sequence of **pure** states? In METTS
(minimally entangled typical thermal states), each step starts from a simple state,
evolves it in imaginary time, measures it, then draws a new starting state. We will
reproduce the first transition of a seeded chain and check exactly **which** energy
ends up in its first saved sample.

Our system is the open spin-$1/2$ chain $H=\sum_{j=1}^3 \mathbf S_j\cdot\mathbf S_{j+1}$
with $J=1$ and $k_B=1$. Total $S^z=0$ means two up spins and two down spins. All
traces below are over this six-dimensional sector, not all 16 states.

## Why half an imaginary-time evolution?

Write $G=e^{-\beta H/2}$, so $G^\dagger=G$ and $Z=\operatorname{Tr}(G^2)$.
Choose an orthonormal basis $A$ of the sector, for example the six allowed spin
strings. For each basis state define

$$
w_A(i)=\lVert G|i_A\rangle\rVert^2,\qquad
P_A(i)=\frac{w_A(i)}{Z},\qquad
|\phi_i^A\rangle=\frac{G|i_A\rangle}{\sqrt{w_A(i)}}.
$$

Insert the identity **between** the two factors of $G$:

$$
\frac{e^{-\beta H}}{Z}
=\frac{1}{Z}\sum_i G|i_A\rangle\langle i_A|G
=\sum_i P_A(i)|\phi_i^A\rangle\langle\phi_i^A|.
$$

Taking a trace gives $\sum_i P_A(i)=1$. Taking a trace with $O$ gives
$\langle O\rangle_\beta=\sum_i P_A(i)\langle\phi_i^A|O|\phi_i^A\rangle$.
The bra and ket each contribute half of $\beta$. No commutation of $O$ with $H$
is required. If the inputs already have distribution $P_A$, **average the
expectation values directly**. Weighting them again by $w_A(i)$ would count the
thermal preference twice.

### Measurement and collapse are different operations

The matrix product state (MPS) has one physical index per spin and links that
carry entanglement. No auxiliary spins are needed. `measure` contracts the
evolved MPS with each operator. It returns numbers without drawing an eigenvalue
or changing the state. `collapse` uses that same MPS to draw the **next input**,
possibly in a different basis $B$:

$$
T_{A\to B}(j\mid i)
=|\langle j_B|\phi_i^A\rangle|^2
=\frac{|\langle j_B|G|i_A\rangle|^2}{w_A(i)}.
$$

Completeness of $B$ normalizes this distribution. Hermiticity of $G$ gives

$$
P_A(i)T_{A\to B}(j\mid i)
=\frac{|\langle j_B|G|i_A\rangle|^2}{Z}
=P_B(j)T_{B\to A}(i\mid j).
$$

For $A=B$ this is detailed balance. For different bases it relates the forward
step to the **reverse choice of bases**. Sum over $i$: the output distribution
is $P_B$. Consequently an alternating schedule carries the correct distribution
from one basis to the next, even if the entire scheduled cycle is not reversible.
There is no accept/reject test and no need to know $Z$. Evolve the new input from
scratch to $\beta/2$; continuing to cool the previous MPS would change the temperature.

### Can the chain move?

The input and scheduled basis determine the next draw's distribution: this is
a Markov chain. Stationarity alone does not ensure **ergodicity**: repeated
cycles must explore the sector and lose memory of the start. With only
z-basis collapses (`collapse = :z`), $G$ is close to the identity at high
temperature: off-diagonal amplitudes are of order $\beta$, so moving to another
spin string has probability of order $\beta^2$. A diagonal Hamiltonian would
leave the string unchanged forever.

For our canonical example, `collapse = :auto` cycles through **pairing 0, z,
pairing 1, z**. Pairing 0 uses $(1,2)(3,4)$; pairing 1 uses $(1)(2,3)(4)$.
The pair basis keeps $|\uparrow\uparrow\rangle$ and $|\downarrow\downarrow\rangle$
and rotates the two states of zero pair magnetization into

$$
|\pm\rangle=\frac{|\uparrow\downarrow\rangle\pm|\downarrow\uparrow\rangle}{\sqrt{2}}.
$$

In the limit $G\to I$, starting from $|\uparrow\downarrow\rangle$ gives either
sign with probability $1/2$. Returning to z can then swap the spins with
probability $1/2$. The two pairings allow swaps across every cut without changing
total $S^z$. A product **of blocks** can thus contain entanglement within a pair.
At exactly $\beta=0$ the code takes a shortcut: it draws independent uniform
z strings in the sector, with no warm-up or collapse.

## Run one transition and replay it

Run this block in Julia with the package project active. It samples only
$\beta=1.0$, the third point of the shared grid. The two chains are deliberately
too short for a precision estimate; the assertions check reproducibility and
normalization, not a lucky agreement with exact diagonalization (ED).

```julia
using FiniteTemperatureMPS
model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]
k = 3
method = METTS(nsamples = 16, nchains = 2, nwarmup = 1, dbeta = 0.25, seed = 7)
s = MettsSampler(model, betas[k]; ensemble = ens, method = method)

rng = metts_rng(method.seed, k, 1)
x = random_sector_state(rng, sitetype(model), nsites(model), ens)
state = product_state(s.sites, x)
phi, ln, info = metts_evolve(s, state)
m = measure(s, phi)
y, next_state = collapse(rng, phi, s, 1)
@show x m["energy"] exp(2 * ln) info.truncerr y

next_phi = first(metts_evolve(s, next_state))
chains = [metts_chain(s, metts_rng(method.seed, k, c)) for c in 1:method.nchains]
@assert chains[1].configs[1] == y
@assert isapprox(chains[1]["energy"][1], measure(s, next_phi)["energy"]; atol = 1e-10)
e = chain_estimates(chains)["energy"]
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
@assert isapprox(ed["energy"][1], -1 / 16; atol = 1e-12)
@show e.value e.error e.tau_int e.ess e.rhat ed["energy"][k]
```

### Read the block line by line

The numbers count executable lines, skipping blank lines.

1. `using FiniteTemperatureMPS` brings the package's exported names into scope.
2. `Chain(4)` makes the open lattice; `Heisenberg(...)` supplies its spins and
   three exchange bonds. `=` binds the resulting model to a name.
3. `Canonical(Sz = 0)` fixes a **total**, not the magnetization at each site.
4. `[...]` constructs a vector of floating-point inverse temperatures.
5. `k = 3` selects `betas[3]`, the last element. Julia indices start at 1.
6. `METTS(...)` sets numerical options. `nsamples` requests **16 kept in total**;
   `nchains = 2` means eight each. `nwarmup = 1` discards the first evolution
   of each chain. `dbeta` limits the step in $\beta$, not the time applied to
   the ket. `seed` identifies a reproducible family of random streams.
7. `MettsSampler` prepares one temperature. The semicolon separates positional
   arguments from keywords. In `method = method`, the left side names the
   keyword, the right side supplies our object. `ensemble = ens` selects the
   sector. `s` holds the site indices, collapse bases, matrix product operators
   (MPOs) and propagator, not a sampled state.
8. `metts_rng` takes the seed field `method.seed`, the **grid index** `k` and
   chain number 1. Using a one-point grid instead would normally change `k`.
9. `random_sector_state` uses this generator, the site's type, the number of
   sites and the sector to draw a uniform input `x`. Here it is a four-entry
   integer vector with two `1`s (up) and two `2`s (down).
10. `product_state` turns those labels into a z-basis MPS. Reusing `s.sites`
    ensures the physical `Index` objects match the gates and MPOs.
11. The three names unpack the result of `metts_evolve`: normalized `phi`,
    the accumulated log norm `ln`, and a named tuple `info`. Four steps of
    imaginary time $0.25/2$ reach $1/2$ on the ket.
12. `measure` returns a dictionary keyed by strings. `m["energy"]` is
    $\langle H\rangle_\phi/4$; `m["H"]` and `m["H2"]` are whole-system moments.
    This manual measurement is for inspection: the chain will discard this step.
13. `collapse` continues the **same** generator. The last `1` means collapse
    number one, not chain one. `y` now has **two** labels, one column index per
    pair in pairing 0. Columns 1 through 4 represent
    $|\uparrow\uparrow\rangle$, $|+\rangle$, $|-\rangle$, $|\downarrow\downarrow\rangle$
    in order; `next_state` is the corresponding four-site MPS.
14. `@show` prints expressions and values. Compare `x` with `y`. `exp(2 * ln)`
    recovers the numerical $w_A(i)$, not $P_A(i)$; `info.truncerr` sums the
    weight discarded during evolution, not the sampling error.
15. `first` selects just the evolved MPS from the next three-part result.
    This is the state whose energy we expect to find first in the saved data.
16. `[... for c in 1:method.nchains]` builds a vector of `MettsChain` objects.
    The range includes both endpoints. Recreating the generator for `c = 1`
    **replays** the manual draws; `c = 2` gets a separate stream.
17. `@assert` stops on a false condition. The first saved **input** of chain
    one must equal `y` because exactly one warm-up transition preceded it.
18. `chains[1]["energy"]` is a time series; the final `[1]` selects its first
    value. `isapprox` allows roundoff (`atol` is the absolute tolerance).
    The recorded energy belongs to `next_phi`, not `phi` or `next_state`.
19. `chain_estimates` combines the two time series without joining their ends.
    The `"energy"` entry is a named tuple of estimates and diagnostics.
20. `simulate` selects the [ED implementation](../../src/core/ed.jl#L364-L404)
    because its first argument is `ExactDiag()`. It computes a `ThermalData`
    table for **all** grid points in the same sector.
21. The ED check at $\beta=0$ is analytic. On any bond, two of the six strings
    have parallel spins and four have opposite spins. Spin flips have zero
    trace, so each bond contributes $(2-4)/(6\cdot4)=-1/12$. Three bonds
    divided by four sites give $-1/16$, not the full-space value zero.
22. Read the mean, standard error, correlation time, effective sample size
    (ESS), chain agreement and exact energy **per site** at index `k`. The
    last comparison is statistical: it is not an equality test. In one run
    `e.rhat` was 1.46, above the 1.05 warning threshold. The replay assertions
    passed, but the two short chains disagreed. Don't trust that error bar.

## Follow `simulate` through the source

`simulate(method, model, betas; ensemble = ens)` runs the same chain calculation
at every grid point. Here is where the manual steps appear in that path.

### 1. Prepare the common objects, then pick a temperature

- [The method constructor](../../src/methods/metts.jl#L396-L437) checks the
  parameters and requires at least four retained samples per chain. `cld` is
  ceiling division, so a request not divisible by `nchains` rounds **up**.
  [The collapse keyword](../../src/methods/metts/bases.jl#L320-L330) can be
  a preset symbol such as `:auto`, one basis, or a nonempty vector of bases.
- [`simulate`](../../src/methods/metts.jl#L524-L532) checks the grid, builds
  one shared setup and enumerates `(k, β)` pairs. The [public sampler](../../src/methods/metts/chain.jl#L34-L57)
  combines the same two stages: [setup and step preparation](../../src/methods/metts/chain.jl#L64-L95).
  Setup reserves internal series names, builds the observable and Hamiltonian
  MPOs and prepares basis tensors on the same physical sites. The sampler calls
  `beta_schedule` on **one** target, starting at zero, and prepares a reusable
  `step / 2` propagator, or `nothing` at zero.
- [Automatic evolver selection](../../src/methods/metts.jl#L492-L502) uses the
  largest Trotter window of width $w$ and local dimension $d$. Here $d^w=2^2$,
  so `TEBD()` applies second-order gates. Above 64 states the default is
  `SwapTEBD()`; a supplied evolver such as `TDVP()` takes precedence.

### 2. Choose states that respect the ensemble

- [`collapse_cycle`](../../src/methods/metts/bases.jl#L369-L422) distinguishes
  fixed charges from free ones, checks that blocks partition the path, tests
  unitarity and rejects bases that mix a fixed charge or cycles that never mix
  a declared free charge. This cannot detect every hidden symmetry.
  [`collapse_blocks`](../../src/methods/metts/bases.jl#L204-L213) pairs adjacent
  **MPS positions**, which need not be lattice bonds on a cylinder.
- [`basis_matrix`](../../src/methods/metts/bases.jl#L230-L249) gives a unitary
  whose columns are possible block kets. The [Fourier construction](../../src/methods/metts/bases.jl#L255-L281)
  groups configurations by equal block charges, then rotates each group
  separately. [`_resolve`](../../src/methods/metts/bases.jl#L428-L475) caches
  each column as an ITensor and picks a representative spin string in its
  support. With quantum-number (QN) indices the whole support must have one flux.
- [`_product_state`](../../src/methods/metts/bases.jl#L477-L512) first builds
  an MPS from those representatives so the links carry consistent charges.
  For a rotated block it replaces the representative with the desired ket,
  splitting a multi-site block back into MPS tensors by singular value decomposition.

**Fermions and partial sectors.** For `GrandCanonical()` the default alternates
a single-site Fourier basis with z. Occupation-only collapses would trap a
number-conserving model at its initial number. For Hubbard with `Canonical(Nup = 2)`,
the pair rotation must keep the up count but allow the down count to change.
The [QN rules](../../src/core/hilbert.jl#L260-L283) can fall back to dense
indices when only `Nup` is fixed; this does not remove the sector constraint.
Fermionic signs belong to the Jordan–Wigner representation of operators and
gates. A parity-mixing basis in that tensor-product space is an auxiliary
resolution of the identity, not a proposed physical preparation. It must still
respect the chosen sector.

### 3. Draw, evolve, record, collapse

- [One row per temperature](../../src/methods/metts.jl#L570-L575) creates
  a sampler and a fresh [random stream](../../src/methods/metts.jl#L464-L465)
  per chain. [`metts_chain`](../../src/methods/metts/chain.jl#L198-L225)
  allocates series and defines two local functions. `initial` draws a z string;
  the [sector sampler](../../src/core/hilbert.jl#L157-L174) weights each possible
  spin by how many allowed completions remain. `record!` appends measurements,
  bond dimension, discarded weight and input labels. An optional
  `callback(phi, config, basis)` contributes one item to `chain.extra` per kept sample.
- [The chain loop](../../src/methods/metts/chain.jl#L227-L249) handles zero
  separately. Otherwise every iteration evolves, but only iterations after
  warm-up call `record!`. The last iteration exits before another random draw.
  [`metts_evolve`](../../src/methods/metts/chain.jl#L107-L122) adds the log
  norms and discarded weights returned by each [normalized TEBD step](../../src/core/evolution.jl#L244-L285).
  The chain ignores the log norm because its transition already samples the weights.
- [Measurement and basis selection](../../src/methods/metts/chain.jl#L131-L140)
  use `inner` for the Hamiltonian and [a separate contraction](../../src/core/observables.jl#L139-L162)
  for $H^2$. Priming distinguishes the site indices entering and leaving an
  MPO. `mod1` wraps the collapse counter into `1:length(s.cycle)`; warm-up
  advances it too.
- [Sequential Born sampling](../../src/methods/metts/bases.jl#L533-L572)
  moves the orthogonality center to site 1. For each block, `T` includes
  the condition on earlier draws. Contracting with `dag(k)` projects onto a
  candidate block ket. The remaining right tensors are isometries, so the
  squared norms of these projections give the relative probabilities after
  summing over the rest of the system. `_draw` samples the cumulative weights.
  Dividing the chosen projection by its norm gives `A` for the next block.
  The conditional probabilities multiply to the joint Born probability.

### 4. Turn time series into error bars

[`chain_estimates`](../../src/methods/metts/chain.jl#L282-L293) checks the
temperature, size and observable names and passes a vector of equally long
series per observable to [`markov_estimate`](../../src/core/statistics.jl#L80-L109).
For $C$ chains of length $n$, let $N=Cn$ and let $\rho(t)$ denote the correlation
of samples $t$ steps apart. Summing the covariances of the sample mean gives,
for long equilibrated chains,

$$
\tau_{\rm int}=\tfrac12+\sum_{t\ge1}\rho(t),\qquad
N_{\rm eff}=\frac{N}{2\tau_{\rm int}},\qquad
\operatorname{Var}(\bar x)\simeq\frac{\operatorname{Var}(x)}{N_{\rm eff}}.
$$

[The lag estimator](../../src/core/statistics.jl#L111-L148) combines
within-chain autocovariances with the spread of the means. It uses Geyer's
initial monotone sequence: truncate noisy lag pairs and make their sums
nonincreasing. The reported `tau_int` has a
floor of $1/2$, the independent-sample value. Thus `e.ess` cannot exceed 16
here when defined.

Let $W$ be the mean within-chain variance, $B$ the variance of the chain means
and $V_+=(1-1/n)W+B$. The code returns the **larger** of
$\sqrt{V_+/N_{\rm eff}}$ and $\sqrt{B/C}$ as `error`. The latter can reveal
slow modes that a short lag estimate misses. Unsplit Gelman–Rubin
$\widehat R=\sqrt{V_+/W}$ compares the chains. One chain has no between-chain
check. A constant observable such as total magnetization here has zero error
and `NaN` diagnostics. If each chain is constant but their means differ, the
code reports `rhat = Inf` instead.

**Specific heat needs two moments.** Write $h_i=\langle H\rangle_{\phi_i}$
and $q_i=\langle H^2\rangle_{\phi_i}$. Replacing $q_i$ by $h_i^2$ would lose
the quantum variance inside each state. Also, squaring a noisy mean adds the
variance of that mean. The [specific-heat estimator](../../src/methods/metts/statistics.jl#L12-L23)
therefore uses

$$
\widehat c=\frac{\beta^2}{L}
\left(\bar q-\bar h^2+\widehat{\operatorname{SE}}(\bar h)^2\right).
$$

The last term is an estimated bias correction. For the uncertainty, linearize
around $\bar h$: the series $\beta^2(q_i-2\bar h h_i)/L$ retains the covariance
of the two moments. The code keeps its diagnostics but replaces its mean with
$\widehat c$.

### 5. Read the result and decide what to rerun

[Per-temperature diagnostics](../../src/methods/metts.jl#L577-L630) retain
the largest correlation time and $\widehat R$, the smallest ESS, energy
skewness, largest final bond dimension and mean accumulated discarded weight.
[Table assembly](../../src/methods/metts.jl#L534-L567) stores the means and
standard errors by column, plus diagnostics in `td.meta`. `simulate` warns
and sets `td.meta["converged"][k]` to false if **any** column has
$\widehat R>1.05$ or ESS below 50. `chain_estimates` alone does not warn.
Passing the checks does not establish equilibration.

- **Sampling:** try `longer = METTS(method; nsamples = 400, nchains = 4, nwarmup = 10)`
  and `td = simulate(longer, model, betas; ensemble = ens)`. Use
  [`metts_report(td, ed)`](../../src/methods/metts.jl#L664-L709) to compare
  deviations in units of the standard error. Repeat with other seeds. To
  choose warm-up, inspect the mean energy versus iteration across pilot
  chains with `nwarmup = 0`. A common drift can fool $\widehat R$, and at
  low temperature all chains can miss [rare high-energy states](../../src/methods/metts.jl#L160-L176).
- **Evolution:** with the same grid and seed, halve `dbeta`, then separately
  tighten `cutoff` by a factor of 100 or double `maxdim`. Compare each
  observable, not just energy. The balance argument assumed exact $G$;
  Trotter and truncation errors can change both the measured states and
  the transition probabilities. Neither bias is in the sampling error bar.

## Where are `lnZ` and entropy?

One norm gives one $w_A(i)$, not their sum. The chain uses normalized
probabilities and `simulate` returns neither `lnZ` nor `entropy` for METTS.
With $e=\langle H\rangle/L$ and sector dimension $D=6$, integrate
$\partial_\beta\log Z=-Le$ from $Z(0)=D$:

$$
\frac{S(\beta)}{L}=\frac{\log D}{L}+\beta e(\beta)-\int_0^\beta e(b)\,db.
$$

On a **fine grid starting at zero**, use
`entropy_from_energy(td.betas, td["energy"], log(6) / 4; errors = errorbars(td, "energy"))`.
The [quadrature code](../../src/methods/metts/entropy.jl#L41-L90) combines
the endpoint and integral weights before propagating errors from independent
temperatures. The returned pair contains entropy per site and its statistical
error. Refine the grid or compare `rule = :trapezoid` with `rule = :quadratic`
to test integration error; our three points are only a demonstration.

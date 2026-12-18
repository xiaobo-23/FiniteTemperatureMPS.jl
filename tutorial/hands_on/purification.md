# Purification: cool one state, recover the thermal trace

[← Hands-on index](README.md)

How can a **normalized** wavefunction tell us the partition function? At every
cooling step we divide out a norm. Its logarithm is precisely the information
we need to keep. We'll follow those numbers and measure an end-to-end spin
correlation on four sites, checking both against exact diagonalization (ED).

## From a trace to a ket

Set $k_B=1$, so $\beta=1/T$. Write $\Pi$ for the ensemble projector,
$D=\operatorname{Tr}\Pi$, and $Z(\beta)=\operatorname{Tr}(\Pi e^{-\beta H})$.
Give each physical site $P_j$ an auxiliary site $A_j$ (an *ancilla*). Let
$\mathcal S$ be the set of allowed product configurations and $f$ a permutation
of local states applied site by site. Start with the [copy state](../../src/methods/purification.jl#L55-L78)

$$
|\Omega\rangle=\frac{1}{\sqrt D}\sum_{x\in\mathcal S} |x\rangle_P|f(x)\rangle_A .
$$

- **Grand canonical:** $\Pi=I$ and $D=d^L$ for local dimension $d$. The sum
  factorizes into $L$ independent pairs. With spin quantum numbers (QNs),
  each pair is $(|\uparrow\downarrow\rangle+|\downarrow\uparrow\rangle)/\sqrt{2}$:
  the combined magnetization is fixed but the physical magnetization fluctuates.
  A chemical potential or field belongs in $H$.
- **Canonical:** sum only over the specified conserved totals. Here
  $S^z_{\mathrm{tot}}=0$ means two up and two down, so $D=\binom{4}{2}=6$.
  The ancilla copies each spin, $f(x)=x$. The pairs are no longer independent.
  With a partial constraint, e.g. only `Nup` fixed for electrons, the map
  copies fixed charges and flips free ones. With no QNs requested it simply copies.

Orthogonality gives $\langle f(y)|f(x)\rangle=\delta_{xy}$, hence tracing out
$A$ gives $\Pi/D$. Cool only $P$: $|\Phi_\beta\rangle=(e^{-\beta H/2}\otimes I)|\Omega\rangle$.
Since $[H,\Pi]=0$, the two half evolutions, on ket and bra, give

$$
\operatorname{Tr}_A |\Phi_\beta\rangle\langle\Phi_\beta|
= e^{-\beta H/2}\frac{\Pi}{D}e^{-\beta H/2}
= \frac{\Pi e^{-\beta H}}{D},
\qquad \|\Phi_\beta\|^2=\frac{Z(\beta)}{D}.
$$

Thus on the normalized ket $\psi_\beta=\Phi_\beta/\|\Phi_\beta\|$,
$\langle\psi_\beta|O\otimes I|\psi_\beta\rangle=\operatorname{Tr}(\Pi e^{-\beta H}O)/Z$.
There is no sampling. For a step $h=\Delta\beta$, the exact [norm update](../../src/methods/purification.jl#L17-L53) is

$$
u=e^{-hH/2}\psi_\beta,\qquad r=\|u\|,\qquad
\psi_{\beta+h}=u/r,\qquad
\ln Z(\beta+h)=\ln Z(\beta)+2\ln r .
$$

Start at $\ln Z(0)=\ln D$. The factor two is essential: $r^2$, not $r$,
is the ratio of partition functions. Numerically we store the **actual**
log norm after gate application and truncation, before renormalization.

**Fermions.** The MPS order is $P_1 A_1 P_2 A_2\ldots$. Write bare creation and
annihilation operators in a `Term`: [OpSum](../../src/core/terms.jl#L103-L126)
inserts Jordan–Wigner parity strings across *all* intervening sites, including
ancillas. Reordering all physical sites ahead of the ancillas gives a sign
$V(x,a)=(-1)^{\sum_{i<j}p(a_i)p(x_j)}$, with $p$ the local occupation parity.
An even physical operator in interleaved order is $V^\dagger(O\otimes I)V$.
On the **initial** state $a=f(x)$ determines $x$, so its sign can be assigned
to the ancilla ket alone. In the reordered basis that phase commutes with
cooling and cancels in the partial trace. [Fermionic swaps](../../src/core/swaptebd.jl#L208-L238)
implement the same crossing sign; don't insert a second string by hand.

## Run the calculation

Run this block in Julia with the package project active. It prints the five
measurements, ED values and signed differences; it reads and writes no data files.

```julia
using FiniteTemperatureMPS
model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]
obs = [correlator("zz14", "Sz", 1, "Sz", 4)]
ed = simulate(ExactDiag(), model, betas; ensemble = ens, observables = obs)
ps = infinite_temperature_state(model, ens)
H = hamiltonian(ps)
cache = ObservableMPOs(obs, ps)
for (i, β) in enumerate(betas)
    cool_to!(ps, β; dbeta = 0.05, cutoff = 1e-12, maxdim = 32)
    th = thermodynamics(ps; H = H)
    zz = measure(cache, ps)["zz14"]
    @show β ps.nsteps ps.lnZ ps.truncerr
    for (name, value) in pairs((; th..., zz14 = zz))
        exact = ed[string(name)][i]
        println(name, ": ", value, "  ED: ", exact, "  Δ: ", value - exact)
    end
end
```

### Read each line

1. `using` brings the package's exported names into scope. You need not construct
   any raw `ITensor` objects yourself.
2. `=` binds `model` to the result of two nested constructors. The [open chain](../../src/core/lattices.jl#L135-L160)
   has three bonds; [Heisenberg's defaults](../../src/models/spin.jl#L172-L184)
   give $H=\sum_{j=1}^3\mathbf S_j\cdot\mathbf S_{j+1}$ with spin $1/2$, not Pauli matrices.
3. `Sz = 0` is a [keyword argument](../../src/core/ensembles.jl#L21-L44)
   specifying a **total**, not zero spin on each site.
4. `[...]` builds a vector of floating-point inverse temperatures. Zero means
   infinite temperature; later entries are targets, not increments.
5. The brackets here make a one-element vector of [observables](../../src/core/observables.jl#L79-L85).
   `"zz14"` names $S^z_1S^z_4$ on **physical** sites. There is no division by $L$.
6. Julia dispatches `simulate` on the type of its first argument, here
   [`ExactDiag()`](../../src/core/ed.jl#L387-L404). After `;` the keywords
   specify the same ensemble and operator. The result `ed` is a `ThermalData` table.
7. [`infinite_temperature_state`](../../src/methods/purification/state.jl#L109-L118)
   creates a mutable `PurifiedState`. `ps.psi` is its normalized matrix product
   state (MPS): eight site tensors connected by shared link indices.
8. [`hamiltonian(ps)`](../../src/methods/purification/state.jl#L147-L153)
   builds the **total** $H$ as a matrix product operator (MPO), with input and
   output site indices. It uses this MPS's actual indices, not just their dimensions.
9. [`ObservableMPOs`](../../src/methods/purification/state.jl#L155-L161)
   builds the correlation MPO once. Its two spin operators sit at MPS positions 1 and 7.
10. `enumerate` yields `(index, element)` pairs. The `for` loop unpacks each:
    `i` starts at 1; `β` starts at 0.0.
11. The `!` in [`cool_to!`](../../src/methods/purification/state.jl#L219-L239)
    signals mutation. Reuse `ps`, with steps at most 0.05, a relative discarded
    weight target of $10^{-12}$ per split and at most 32 states per link.
12. [`thermodynamics`](../../src/methods/purification/state.jl#L283-L289)
    returns a named tuple of four **per-site** scalars. In `H = H`, the left
    side names the keyword and the right side supplies our cached MPO.
13. [`measure`](../../src/methods/purification/state.jl#L163-L172) contracts
    the MPO with the current MPS; `["zz14"]` retrieves the real number from a dictionary.
14. `@show` prints expressions and values. Dots access fields: cumulative
    steps, **total** $\ln Z$ and cumulative discarded weight.
15. `(; ...)` builds a named tuple; `th...` spreads its fields into it,
    `zz14 = zz` adds a fifth. `pairs` yields field names (symbols) and values.
16. `string` converts e.g. `:energy` to `"energy"`. The first brackets
    [select a column](../../src/core/thermal_data.jl#L48-L64); `[i]` selects the matching temperature.
17. `println` prints its arguments on one line. The final subtraction is
    purification minus ED, not a relative error (which would fail at zero).
18. The inner `end` finishes the measurement loop for this temperature.
19. The outer `end` finishes the temperature loop. `ps` is now at $\beta=1$.

**Check the first row by hand.** Of the six configurations, two have equal end
spins and four opposite, so `zz14` is $(2-4)/(6\cdot4)=-1/12$. The same holds
for each bond, and spin flips have zero trace in this basis. Thus `energy` is
$3(-1/12)/4=-1/16$, `specific_heat` is zero, and `entropy` and `lnZ` are
$\ln(6)/4$. In contrast, `ps.lnZ` starts at $\ln 6$. Change only `ens` to
`GrandCanonical()` and rerun: now $D=16$, `zz14` and `energy` vanish at
$\beta=0$, and the entropy per site is $\ln 2$.

## Follow the implementation

The high-level equivalent is `simulate(Purification(maxdim = 32), model, betas; ensemble = ens, observables = obs)`.
Use the links in execution order; the [entry file](../../src/methods/purification.jl#L1-L10)
keeps the derivation and includes three smaller files in the same Julia module.

### 1. Prepare the run

- The [`Purification` constructor](../../src/methods/purification.jl#L279-L305)
  validates the controls and stores them in a `struct`. [`simulate` calls the driver](../../src/methods/purification.jl#L449-L476)
  with `substeps` set to 1 (no refinement). The driver checks the [sector](../../src/core/ensembles.jl#L56-L66)
  and [grid](../../src/core/methods.jl#L64-L70), adds [$H/L$ to the measurements](../../src/core/observables.jl#L88-L106)
  and allocates empty vectors for columns and diagnostics.
- Each [exchange bond](../../src/models/spin.jl#L86-L94) in the
  [Hamiltonian term list](../../src/models/spin.jl#L204-L217) contributes $S^z_iS^z_j$
  and two opposite spin flips with coefficient $1/2$. The [QN check](../../src/methods/purification.jl#L340-L389)
  reads charge differences between rows and columns of each nonzero local
  matrix element. Each factor must have a definite change and each term must
  sum to zero. Otherwise `simulate` warns and disables QNs. The low-level
  initializer hasn't seen your observables: supply conserving terms as here,
  or explicitly request `conserve_qns = false`.
- [`:auto`](../../src/methods/purification.jl#L314-L331) estimates the largest
  gate dimension including ancillas. Here $d^w=2^3=8\le128$, so it selects
  time-evolving block decimation (`TEBD()`). Above 128 it selects
  [`SwapTEBD()`](../../src/core/swaptebd.jl#L92-L128), which brings distant
  sites together by swaps. An explicit evolver overrides this choice.

### 2. Build six amplitudes without listing six states

1. [`infinite_temperature_mps`](../../src/methods/purification/initial_state.jl#L201-L221)
   rejects empty sectors and partitions the requested QNs into fixed and free.
   The [ancilla map](../../src/methods/purification/initial_state.jl#L5-L25)
   matches groups with identical fixed and complementary free charges. Here
   `ps.ancilla_map` is `[1, 2]`; there is nothing to flip.
2. [`SectorCounter`](../../src/core/hilbert.jl#L120-L146) counts completions
   from right to left. [`sector_prefix_charges`](../../src/core/hilbert.jl#L205-L227)
   then keeps only left prefixes that can reach the target. In units of
   $2S^z$, after two spins the running charge can be $-2,0,2$; after three
   only $-1,1$ survive. Three up spins cannot be repaired by one remaining spin.
3. [Transitions](../../src/methods/purification/initial_state.jl#L27-L46)
   carry $c\to(c,s)$ on $P_j$ and $(c,s)\to c+q(s)$ on $A_j$, emitting $s$
   and $f(s)$ respectively. `.+` adds charge vectors elementwise; `|| continue`
   skips a forbidden prefix. Count the possible labels on the seven links:
   $2,2,4,3,4,2,2$.
4. [Site indices](../../src/methods/purification/initial_state.jl#L109-L150)
   carry `Sz` and `Sz_A` separately. Conserving only their sum could let a
   truncation change the physical sector with a compensating ancilla change.
   Multiple copied totals are encoded as digits in a single ancilla QN to fit
   the available names.
5. [Link construction](../../src/methods/purification/initial_state.jl#L54-L91)
   checks that paths meeting at a label agree on accumulated QNs, groups
   equal QNs into index blocks and reverses link arrows with `dag`.
   [Tensor assembly](../../src/methods/purification/initial_state.jl#L92-L104)
   sets `T[iv...] = 1.0` for each allowed transition; `...` passes the index-value
   pairs separately. Contracting shared links sums paths, one per allowed string.
6. [Fallbacks and normalization](../../src/methods/purification/initial_state.jl#L221-L241)
   warn if separate QNs cannot be used, check $2\ln\|\psi_{\mathrm{raw}}\|=\ln D$
   and call `normalize!`. [The state constructor](../../src/methods/purification/state.jl#L88-L90)
   initializes $\beta=0$, `lnZ = lnD`, zero counters and an empty propagator cache.

### 3. Watch one cooling step

- [`beta_schedule`](../../src/core/evolution.jl#L125-L141) divides each positive
  interval into equal steps, rounding the required count up with a small
  floating-point guard. An unchanged target takes zero steps; a lower target
  is rejected. Expect `ps.nsteps` to read **0, 10, 20**.
- [`get! ... do`](../../src/methods/purification/state.jl#L181-L190) builds a
  propagator only on a cache miss, keyed by evolver and step. Here $\tau=h/2=0.025$.
  [Windows](../../src/core/evolution.jl#L18-L52) group terms by leftmost site,
  build each local MPO and contract its links to a single `ITensor`. The
  windows are `1:3`, `3:5`, `5:7` (both endpoints included).
- For bond operators $H_1,H_2,H_3$, the [symmetric gate list](../../src/core/evolution.jl#L68-L80)
  uses $e^{-\tau H_1/2},e^{-\tau H_2/2},e^{-\tau H_3}$, then the first
  two in reverse. **Two halvings have different origins:** $\tau=h/2$ comes
  from purification; splitting the outer gates in half makes the sweep symmetric.
- [Gate application](../../src/core/evolution.jl#L262-L285) moves the MPS
  orthogonality center to the window so its tensor norm is the state norm.
  It contracts the site tensors, applies the gate, then `setindex!` splits
  the result back into the MPS by singular value decompositions (SVDs).
  The relative squared norm lost *during splitting* contributes to `truncerr`.
- [`evolve_step`](../../src/core/evolution.jl#L244-L257) computes `ln = lognorm(psi)`
  before `normalize!`. [The cooling loop](../../src/methods/purification/state.jl#L224-L239)
  unpacks the returned MPS, log norm and diagnostics. `ps.lnZ += 2ln` means
  `ps.lnZ = ps.lnZ + 2 * ln`; the lost weight is already reflected in the
  norm, so do not subtract it again. The loop accumulates errors and steps,
  then writes the exact target into `ps.beta`.

### 4. Contract and record

[Physical site $j$ maps to $2j-1$](../../src/core/hilbert.jl#L313-L346).
The [MPO cache and contractions](../../src/core/observables.jl#L118-L144)
pair each operator with its name and divide the real matrix element by the
state norm squared. In `inner(psi', W, psi)`, the prime matches the MPO's
output indices; `inner` forms the bra. With $E=\langle H\rangle$, the four fields are

$$
e=E/L,\qquad c=\beta^2(\langle H^2\rangle-E^2)/L,\qquad
s=(\ln Z+\beta E)/L,\qquad \ell=\ln Z/L .
$$

[`expectation_squared`](../../src/core/observables.jl#L153-L162) contracts
ket, two copies of $H$ and bra left to right. Distinct prime levels keep
the copies' links separate. No extra truncation of $H\psi$ is needed.
At $\beta=0$ the code returns $c=0$ directly. With `specific_heat = false`
it returns `NaN` locally and the driver omits the column.

The [driver loop](../../src/methods/purification.jl#L477-L497) fills energy
from the cached $H/L$ and the last three fields from `thermodynamics`.
`push!` appends each value and diagnostic. [Output assembly](../../src/methods/purification.jl#L498-L524)
sets columns and [copies the settings](../../src/methods/purification.jl#L307-L312)
with the actual evolver and step limit for `meta`. It also records link dimensions,
step counts and timings. The [sector check](../../src/methods/purification.jl#L391-L407)
measures the largest $\langle(Q-Q_0)^2\rangle$ over fixed charges. Here
$\langle(S^z_{\mathrm{tot}})^2\rangle$ bounds the probability of leaving the sector:
every wrong total has magnitude at least one. A zero **mean** alone would not suffice.

ED takes a different path: it [diagonalizes the physical symmetry blocks](../../src/core/ed.jl#L252-L287)
(one $6\times6$ block here), then [averages eigenstate values](../../src/core/ed.jl#L364-L385)
with weights proportional to $e^{-\beta(E_n-E_{\min})}$. Restoring the
shift in $\ln Z$ gives an independent check on the norm bookkeeping.

## Which errors matter?

- **Time step.** A symmetric step has local error $O(h^3)$ and, at fixed
  $\beta$, global error $O(h^2)$. Rerun from $\beta=0$ with `substeps = 2`
  and then `4` on line 11. This subdivides **each** step even for uneven
  targets. Where step error dominates, $(X_h-X_{h/2})/(X_{h/2}-X_{h/4})$
  approaches four. Ignore vanishing denominators, especially at $\beta=0$.
- **Truncation.** Discarding squared weight $\epsilon$ removes amplitude
  of order $\sqrt{\epsilon}$. For step losses $\epsilon_n$, `ps.truncerr`
  sums $\epsilon_n$; `infidelity_estimate` uses $\tfrac12(\sum_n\sqrt{\epsilon_n})^2$.
  Neither is an observable error bar.
  Double `maxdim` and divide `cutoff` by 100 at fixed step. Here the maximum
  possible Schmidt rank is $2^4=16$ on eight spin sites, so the cap of 32
  cannot bind. Try `cutoff = 0.0` to isolate step error or `maxdim = 2` to
  expose truncation. Swaps also truncate; [TDVP](../../src/core/evolution.jl#L340-L362)
  uses an MPO and a variational sweep whose projection error is not in the discarded weight.
- **Automate the comparison.** Use `convergence_check(Purification(maxdim = 32), model, betas; ensemble = ens, observables = obs, dbeta_levels = 3)`.
  It [subdivides and repeats the finest run with tighter SVD settings](../../src/methods/purification/convergence.jl#L60-L85).
  For the two finest levels, [Richardson](../../src/core/thermal_data.jl#L129-L162)
  adds $(X_{\mathrm{fine}}-X_{\mathrm{coarse}})/3$ to $X_{\mathrm{fine}}$.
  [The reported estimate](../../src/methods/purification/convergence.jl#L86-L106)
  adds the absolute correction and the truncation change, using
  $|\Delta\ell|+\beta|\Delta e|$ for entropy to avoid cancellation. This is
  a systematic estimate, not a guarantee.
- **Without ED**, use a finer, strictly increasing grid (at least seven points
  by default) and [`consistency_check`](../../src/core/thermal_data.jl#L288-L315)
  to test $e=-d\ell/d\beta$, $c=-\beta^2\,de/d\beta$, nonincreasing energy
  and nonnegative entropy. Compare residuals with the finite-difference errors.
  The three rows above are too few for this test.

For worked checks in the test suite, see [copy amplitudes and partial traces](../../test/test_purification.jl#L141-L185),
[the low-level API versus `simulate`](../../test/test_purification.jl#L464-L509)
and [step refinement versus ED](../../test/test_purification.jl#L366-L403).

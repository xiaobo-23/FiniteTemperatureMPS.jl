# XTRG: double the inverse temperature by squaring an operator

[Hands-on index](README.md) · [Compare with random pure states](typicality.md)

Why does a calculation at $\beta=1$ stop evolving at $1/2$? XTRG (exponential thermal
tensor renormalization group) stores the thermal operator at **half the requested
inverse temperature** as a matrix product operator (MPO). Contracting it with its
adjoint supplies the other half.
On four spins we can check the entire calculation by exact diagonalization (ED).

## Run once, then read the lines

Start Julia with `julia --project=.` at the repository root. This example needs no files
of input or output and has no random seed: XTRG is deterministic.

```julia
using FiniteTemperatureMPS
model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]
method = XTRG(tau0 = 1 / 16, maxdim = 16, fit_sweeps = 1)
xt = simulate(method, model, betas; ensemble = ens)
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
@show xt.meta["tau0_used"] xt.meta["ndoublings"] xt.meta["series_order"]
@show xt["energy"] xt["lnZ"] compare(xt, ed)
@assert xt["lnZ"][1] ≈ log(6) / 4
```

1. `using` brings the package's exported names into scope. You don't need to import
   ITensors separately to run a method.
2. `=` binds a name to the value on its right. `Chain(4)` builds an open lattice;
   [`Heisenberg`](../../src/models/spin.jl#L172-L184) wraps it in a model with spin
   $1/2$, $J=\Delta=1$, no field and no next-nearest-neighbour coupling. Its Hamiltonian is
   $H=\sum_{j=1}^3\mathbf S_j\cdot\mathbf S_{j+1}$, not a matrix allocated by this line.
3. `Sz = 0` is a keyword specifying **total** $S^z$. Let $\Pi$ project onto this sector.
   Two up spins among four give $D=\operatorname{Tr}\Pi=\binom{4}{2}=6$ states, not 16.
4. Brackets create a `Vector{Float64}` of target inverse temperatures $\beta=1/T$
   with $k_B=1$. The first entry means infinite temperature.
5. The [constructor](../../src/methods/xtrg.jl#L140-L169) checks the keywords and stores
   them in an `XTRG` struct. `/` gives the floating-point **upper limit** `tau0` on the
   starting imaginary time. `maxdim` caps the compressed MPO link dimension. Here 16
   suffices in principle: the middle cut has two spins on each side, hence $4^2=16$
   operator basis elements per side. `fit_sweeps` requests one forward-and-backward
   optimization of each square.
6. `simulate` dispatches on the types of the positional arguments, here an `XTRG` and
   a spin model. After `;`, `ensemble = ens` replaces the default full-space trace.
   Omitting `observables` keeps the model defaults. The result `xt` is a `ThermalData`,
   not the MPO itself.
7. Replacing only the method with `ExactDiag()` selects the [ED implementation](../../src/core/ed.jl#L364-L404):
   diagonalize the same sector and sum Boltzmann-weighted eigenstate expectations.
8. `@show` prints expressions and their values. `.meta` selects a dictionary field;
   the string keys fetch vectors of starting times, numbers of squarings and Taylor
   orders, indexed like `betas`.
9. `xt["energy"]` and `xt["lnZ"]` select **per-site** columns. [The comparison](../../src/core/thermal_data.jl#L89-L98)
   returns `name => maximum absolute difference` over common temperatures for each
   shared column, including observables not printed separately.
10. Julia indexes from 1. `@assert` stops on a false condition; `≈` tests approximate
    equality and `log` is natural. At $\beta=0$ the partition function must be $D$.

## Derive the quantity stored in memory

The [source header](../../src/methods/xtrg.jl#L44-L58) distinguishes the physical
Hamiltonian from the shifted one $H_s=H-cI$. Define $X(b)=\Pi e^{-bH_s}$.
Since $H$ is Hermitian, $[\Pi,H]=0$ and $\Pi^2=\Pi$,

$$
X(b)^\dagger X(b)=X(2b).
$$

Store $X(b)=e^t A$ with $\lVert A\rVert_F^2=\operatorname{Tr}(AA^\dagger)=1$
in exact arithmetic. This keeps the MPO small in **norm**; SVD compression separately
controls its **bond dimension**. At $\beta=2b$ we therefore have

$$
\Pi e^{-\beta H}=e^{2t-\beta c} A^\dagger A,\qquad
\ln Z=2t+\ln q-\beta c,\qquad q=\operatorname{Tr}(AA^\dagger).
$$

The two layers double the log scale. Undoing the shift **subtracts** $\beta c$ because
$H=H_s+cI$. Even if truncation makes $A$ non-Hermitian, the measured operator
$A^\dagger A$ remains positive semidefinite.

## Follow `simulate` in execution order

### 1. Turn the model into indexed tensors

- [Lines 328–339](../../src/methods/xtrg.jl#L328-L339) start the clock, check that the
  sector exists and is conserved, and collect finite, nonnegative, sorted targets.
  [`measurement_list`](../../src/core/observables.jl#L92-L106) adds $H/L$ to the
  [default observables](../../src/models/spin.jl#L204-L228): magnetization per site
  and two nearest-neighbour correlations per **bond**. `L, st, sec = ...` unpacks
  the site count, site-type string and sector `NamedTuple`.
- [The charge checks](../../src/methods/mpo_helpers.jl#L23-L80) find each local operator's
  charge change from its matrix elements, then add changes within each term.
  For instance $S^+_j S^-_{j+1}$ conserves total $S^z$. If a term fails, the code
  warns and drops block sparsity, **not** the canonical projector. `conserve_qns = false`
  also disables quantum numbers (QNs). [`make_sites`](../../src/core/hilbert.jl#L356-L368)
  builds one physical `Index` per site. ITensor contracts matching indices, not axes
  that merely have equal size.
- [Lines 341–345](../../src/methods/xtrg.jl#L341-L345) choose $c$ and a radius $R$.
  [`_oth_spectral_bounds`](../../src/methods/mpo_helpers.jl#L193-L219) groups terms by
  leftmost site and sums the smallest and largest eigenvalues of those local windows.
  For windows with more than 1024 basis states it uses operator-norm bounds instead.
  Here each bond has singlet/triplet energies $-3/4,1/4$, so the three windows bound
  the spectrum by $[-9/4,3/4]$. The midpoint $c=-3/4$ and half-width $R=3/2$ bound
  every shifted eigenvalue in magnitude by $R$; the endpoints need not be eigenvalues.
- [`to_mpo`](../../src/core/terms.jl#L108-L126) converts the `Term` list via an `OpSum`
  to an MPO: one `ITensor` per site with a column index, a primed row index and links
  to neighbours. `H` is for measurement; `Hs` appends `Term(-shift, "Id" => 1)` for
  propagation. One identity at site 1 suffices since untouched sites carry identities.
  `ObservableMPOs` caches the names and measurement MPOs for reuse.

### 2. Make the sector projector and handle zero separately

[Lines 346–347](../../src/methods/xtrg.jl#L346-L347) need both `Pt` and `lnD`.
Look inside [`_oth_projector_mpo`](../../src/methods/mpo_helpers.jl#L102-L132):

1. `SectorCounter` counts completions of partial spin configurations. The
   [allowed prefixes](../../src/core/hilbert.jl#L212-L227) `P[j+1]` are the charges
   after $j$ sites that can still reach the target. In units of twice $S^z$, the
   three internal links have respectively 2, 3 and 2 possibilities. At the middle
   link these are $-2,0,2$.
2. `right` maps each allowed outgoing charge to a link position. For incoming $q$
   and local state $x$, `get` looks up $q+Q_x$; zero means skip. `T[iv...] = 1.0`
   expands a list of index-value pairs into tensor coordinates. Row and column both
   take $x$, so only diagonal entries survive. The link **positions** count charges;
   their ITensor QN flux is zero since the two physical legs cancel.
3. Each allowed configuration has one path. Contracting the links gives $\Pi$.
   [Normalization](../../src/methods/mpo_helpers.jl#L134-L146) multiplies each tensor
   by $e^{-\ln D/(2L)}$, so `Pt` represents $\Pi/\sqrt D$ since
   $\lVert\Pi\rVert_F^2=D$. In the grand-canonical case the code starts from the
   identity instead and [uses](../../src/methods/mpo_helpers.jl#L82-L84) $\ln D=L\ln d$.

[Lines 349–373](../../src/methods/xtrg.jl#L349-L373) allocate vectors for columns and
diagnostics. The nested function `record!` captures them and writes one row at index `i`
using the measurement described below. The loop over `findall(iszero, bs)` calls
it immediately for zero targets with `A = Pt` and $t=\ln D/2$. No polynomial or
squaring is needed.

### 3. Work out the actual grid

[The planner](../../src/methods/xtrg.jl#L175-L187) loops over `(i, β)` from `enumerate(bs)`,
skips zero and works **backwards** from $b=\beta/2$:

$$
n=\max(0,\lceil\log_2(b/\tau_0)\rceil),\qquad \tau=b/2^n .
$$

The small subtraction inside `ceil` guards integer boundaries against roundoff.
`findfirst` groups approximately equal starting times. For the example there is one
run with $\tau=1/16$ and `targets = [(2, 2), (3, 3)]`: each pair is **output index,
number of squarings**.

| Loop `k` | Time $b=2^k\tau$ in the MPO | Bilayer $\beta=2b$ | Action |
|---:|---:|---:|:---|
| 0 | $1/16$ | $1/8$ | Taylor start, no row |
| 1 | $1/8$ | $1/4$ | Square, no row |
| 2 | $1/4$ | $1/2$ | Square, record row 2 |
| 3 | $1/2$ | $1$ | Square, record row 3 |

Row 1 has zeros in the plan diagnostics. The two positive targets share the first
two squarings: three in total, not five.

### 4. Build the first MPO without Trotter gates

[Lines 375–382](../../src/methods/xtrg.jl#L375-L382) choose one Taylor order for
the largest target in each run. For $x=\tau R$, the exponential remainder is at
most $e^x x^{N+1}/(N+1)!$; dividing by the smallest possible exponential gives
another $e^x$. An initial relative error $\epsilon$ enters a final weight as
$(1+\epsilon)^{\beta/\tau}$. The [order selector](../../src/methods/xtrg.jl#L189-L202)
uses the resulting small-error criterion

$$
B_N=\frac{\beta_{\max}}{\tau}\frac{e^{2x}x^{N+1}}{(N+1)!}.
$$

`order = 0` searches from 1 up to 100, returning 1 directly if $x=0$.
Here $x=3/32$, $\beta_{\max}/\tau=16$ and
$B_8<10^{-12}<B_7$, so the default `series_tol` selects 8. A positive `order`
overrides the search. This criterion does **not** include compression.

[`_xtrg_series`](../../src/methods/xtrg.jl#L208-L228) evaluates the polynomial by
Horner's rule. Denote the working MPO `R` by $Y$ to distinguish it from the spectral
radius. `copy(Pt)` initializes $Y=\widetilde\Pi$ and `N:-1:1` counts down:

$$
Y\leftarrow \widetilde\Pi-\frac{\tau}{k}H_sY,\qquad
\widetilde\Pi=\Pi/\sqrt D .
$$

For $N=2$ this gives $(I-\tau H_s+\tau^2H_s^2/2)\widetilde\Pi$. `apply` forms the
product without truncating; `+` with `"directsum"` adds the two MPOs. Only then
does `truncate!` compress. Its callback updates a shared scalar `Ref` via `total[]`.
`normalize!` modifies the MPO in place and writes its log norm to a one-element
vector; `only` extracts that value `lnr`. Set `t = lnD / 2 + lnr` to restore both
the projector scale and the polynomial norm.

### 5. Square, fit, and keep the scale

[The doubling loop](../../src/methods/xtrg.jl#L383-L398) uses the series unchanged
at `k = 0`. At every later `k` it calls [`_xtrg_square`](../../src/methods/xtrg.jl#L235-L247).
The notation `; method.cutoff` forwards the keyword `cutoff = method.cutoff`.

1. `apply` starts a compressed product $C\approx A^\dagger A$ with `"zipup"`,
   intermediate cutoff `cutoff / 10` and up to `ceil(zipup_factor * maxdim)` states
   (32 here), then compresses to `maxdim`. The unprocessed side is not orthonormal,
   so a locally small discarded weight need not imply a good product.
2. [Set up the fit](../../src/methods/xtrg.jl#L256-L267). `orthogonalize` puts the
   center of $C$ at site 1. `X` and `Y` represent $A^\dagger$ and $A$ with the
   contracted physical index at prime level 2. `sim` gives one layer independent
   link identities. `Lenv` and `Renv` store contractions of the three layers
   $C^\dagger,A^\dagger,A$ outside the active two sites, starting from scalar 1.
3. [Sweep both ways](../../src/methods/xtrg.jl#L268-L290). `PL * PR` is the two-site
   target in the surrounding bases of $C$. `uniqueinds` selects the left side for
   the singular value decomposition (SVD). Retaining the largest singular values
   minimizes the local Frobenius error in these orthonormal bases. Moving right
   stores `U, S * V`; moving left stores `U * S, V`. Absorb the orthonormal factor
   into the corresponding environment. The last sweep's `spec.truncerr` sum replaces
   the initial guess's error; `fit_sweeps = 0` skips this refinement.
4. Normalize $C$ and return its previous log norm `lnc`. Since $X(2b)\approx e^{2t}C$,
   update $t\leftarrow 2t+\ln\lVert C\rVert_F$ **using the pre-normalization norm**.
   Add the discarded weight to `acc`. `n == k || continue` skips nonmatching targets;
   for a match, store the diagnostics and call `record!`.

### 6. Contract observables and return the table

[`_xtrg_measure`](../../src/methods/xtrg.jl#L293-L307) forms `Ad` by
[swapping physical prime levels and conjugating](../../src/methods/mpo_helpers.jl#L152-L153).
For each `(name, W)` from `zip(cache.names, cache.mpos)`, cyclicity of the trace gives

$$
\langle W\rangle=\frac{\operatorname{Re}\operatorname{Tr}(A W A^\dagger)}{q},
\qquad
\langle H^2\rangle=\frac{\operatorname{Re}\operatorname{Tr}(A H H A^\dagger)}{q}.
$$

[`_oth_trace_product`](../../src/methods/mpo_helpers.jl#L163-L178) gives each MPO
fresh links and relabels each physical column to match the next row, wrapping the
last back to the first. `env *= ...` contracts site by site until `scalar(env)`
remains. No extra SVD is made, even for the two copies of $H$. `nrm` measures $q$
rather than assuming it is exactly 1.

Recover the **total** energy with `E = L * vals["energy"]`. The code returns $\ln Z/L$,
$S/L=(\ln Z+\beta E)/L$ and $C/L=\beta^2(\langle H^2\rangle-E^2)/L$.
[Lines 400–425](../../src/methods/xtrg.jl#L400-L425) put the vectors in `ThermalData`
and attach settings, timing and diagnostics. `specific_heat = false` skips the expensive
four-layer trace and omits that column.

## Check the physics and the approximations

- **Check the sector by hand.** At $\beta=0$ each bond has two parallel and four
  antiparallel configurations among the six; the spin-flip terms have zero trace.
  The mean bond energy is $(2-4)/(4\cdot6)=-1/12$, so the first energy per site is
  $-1/16$, not zero. At all targets `energy` should equal $3/4$ times `ss_nn`.
- **Separate errors.** Inspect `xt.meta["series_error_bound"]` and try a higher
  order or smaller `tau0`. Then tighten `cutoff` (default $10^{-24}$), increase
  `maxdim` or add a fit sweep. `maxlinkdim` is the largest link of the recorded MPO;
  `truncerr` sums the series truncations and reported square errors. Neither gives
  an error bar on energy. Early compression errors are amplified by later squarings.
- **Check cost before scaling up.** There is no sampling or Trotter error, but
  a fit can cost order $\chi^4$ per site in MPO bond dimension $\chi$ at fixed
  local dimension. A dense grid may require many starts; `xt.meta["nruns"]`
  counts them. Geometric targets exploit reuse.

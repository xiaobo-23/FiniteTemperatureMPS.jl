# Four ways to compute the same thermal average

Start with four spins. All six states in the chosen sector fit on paper, so we can
check a tensor contraction or a statistical estimate against an exact answer. Each
chapter explains a runnable Julia example **line by line**, then follows the
corresponding implementation in `src/` with links to the relevant lines.

| Read in this order | What represents the thermal state? | What to check |
|:--|:--|:--|
| [1. Exact diagonalization and one MPS step](basics.md) | A weighted list of eigenstates; a single ket for the step exercise | Sector, energy units and normalization |
| [2. Purification](purification.md) | One pure state on physical sites and ancillas | Where the norm goes, step size and bond truncation |
| [3. METTS](metts.md) | Correlated pure states sampled by a Markov chain | Collapse basis, warm-up and autocorrelation |
| [4. XTRG](xtrg.md) | A thermal operator compressed after each squaring | Taylor start, product fit and bond dimension |
| [5. Random-MPS typicality](typicality.md) | Independent pure states with unequal weights | Effective sample size and ratio errors |

## Run the comparison

From the directory containing `Project.toml`, with Julia 1.10 or later:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. tutorial/hands_on/compare.jl
```

The first run compiles tensor operations. No benchmark files, HDF5 installation or
plotting packages are needed. To try the individual chapters, start `julia --project=.`
and paste a chapter's Julia block. Run blocks in separate sessions if you want to
inspect their variables without reusing names.

### The common physics

For an open spin-½ Heisenberg chain with $J=k_B=1$,
$H=\sum_{j=1}^{3}\mathbf S_j\cdot\mathbf S_{j+1}$. Let $\Pi$ project onto total
$S^z=0$. Write $G=e^{-\beta H/2}\Pi$. Because $[H,\Pi]=0$,

$$
Z=\operatorname{Tr}(G^\dagger G),\qquad
\langle O\rangle_\beta=\frac{\operatorname{Tr}(G^\dagger O G)}{Z}.
$$

Each column $G|i\rangle$ is a cooled basis state. **Purification** keeps all
columns coherently, with the column label on the ancillas. **METTS** samples
normalized columns with probability proportional to their squared norms. **XTRG**
builds the operator itself by squaring, undoing any energy shift when it measures.
**Typicality** applies $G$ to random vectors and retains their norm weights.
These give the same trace in the exact, fully sampled limit.

### Read [compare.jl](compare.jl) from top to bottom

| Lines | What Julia is doing |
|:--|:--|
| [1–3](compare.jl#L1-L3) | `#` is a comment. `using` loads the package; `using Printf: @printf` imports just the table-formatting macro. |
| [5](compare.jl#L5) | `Chain(4)` creates three bonds. `Heisenberg` supplies the interaction, not a dense matrix. |
| [6](compare.jl#L6) | `Canonical(Sz = 0)` restricts the **total** spin projection. There must be two up spins. |
| [7](compare.jl#L7) | `betas` lists inverse temperatures, not increments. Zero means infinite temperature. |
| [9](compare.jl#L9) | Julia selects a `simulate` implementation by its first argument. `ensemble = ens` passes the same constraint to each method. `ed` is a [ThermalData table](../../src/core/thermal_data.jl#L1-L71). |
| [10](compare.jl#L10) | `@assert` stops on a failed check. There are $\binom42=6$ states, so `ed["lnZ"][1]` must equal $\ln(6)/4$ up to roundoff. Julia indices start at 1. |
| [12](compare.jl#L12) | Cool one purified state through the grid, with $\Delta\beta\le 0.05$ and at most 16 states on a link. |
| [13](compare.jl#L13) | Square a matrix product operator (MPO). The two positive targets differ by a factor of two and share a run. An MPO link of size 16 is not the same cost as an MPS link of size 16. |
| [15–16](compare.jl#L15-L16) | Configure METTS, then run it. Each positive target has four independent chains, 50 kept samples each after warm-up. At zero the sampler draws independent configurations. |
| [17–18](compare.jl#L17-L18) | Configure 64 random states and evolve each through **all** targets. Unlike METTS, different temperatures now share the same draws. Seeds identify reproducible random streams. |
| [20–22](compare.jl#L20-L22) | Print column headings. `enumerate` gives both the row number `i` and the value `beta`. |
| [23–24](compare.jl#L23-L24) | `@printf` formats the row. `%11.7f` reserves 11 characters with 7 decimals. The first three energies are deterministic. |
| [25–27](compare.jl#L25-L27) | For each sampled method print its mean and estimated standard error (SE) at row `i`. `end` finishes the loop. |

### Interpret one run

Energy **per physical site** in units of $J$, rounded. Sampled values can differ
with random seed or Julia version.

| $\beta J$ | ED | Purification | XTRG | METTS ± SE | Typicality ± SE |
|---:|---:|---:|---:|---:|---:|
| 0 | −0.0625000 | −0.0625000 | −0.0625000 | −0.0575 ± 0.0127 | −0.0476 ± 0.0437 |
| 0.5 | −0.1504867 | −0.1504873 | −0.1504867 | −0.1469 ± 0.0128 | −0.1404 ± 0.0449 |
| 1 | −0.2335773 | −0.2335780 | −0.2335773 | −0.2365 ± 0.0104 | −0.2277 ± 0.0346 |

**Why isn't the first energy zero?** On any bond, two of the six configurations
have parallel spins and four antiparallel. The spin flips have no diagonal matrix
elements. The mean bond energy is $(2-4)/(6\cdot4)=-1/12$, and three bonds
divided by four sites give $-1/16$. Tracing over all 16 states instead gives zero.
An exactly sampled *distribution* at zero does not make a short sample mean exact.

**Which numbers are reliable?** At $\beta J=1$ the METTS discrepancy here is
$(-0.2365+0.2336)/0.0104\simeq-0.28$ SE. That is compatible with ED, not proof
of convergence. The SE covers sampling, not evolution or truncation. Repeat
with other seeds, halve `dbeta`, and independently raise `maxdim` and tighten
`cutoff`. For XTRG vary `tau0` and `fit_sweeps` instead of `dbeta`.

## Change the physical problem

Try the [four-site Hubbard check](basics.md#switch-to-electrons) before scaling up.
Changing `model` in the script also means changing `ens` **and** the dimension
in the assertion. Do not keep spin-specific checks for electrons.

| Model | Ensemble | $D=Z(0)$ | `lnZ` at zero |
|:--|:--|--:|--:|
| `Heisenberg(Chain(4))` | `GrandCanonical()` | 16 | 0.69314718 |
| `Hubbard(Chain(4); U = 4)` | `Canonical(Nup = 2, Ndn = 2)` | 36 | 0.89587973 |
| `Hubbard(Chain(8); U = 4)` | `Canonical(Nup = 4, Ndn = 4)` | 4,900 | 1.06212381 |
| `Hubbard(Chain(8); U = 4)` | `GrandCanonical()` | 65,536 | 1.38629436 |

`Cylinder(4, 2)` is an eight-site ladder. `Cylinder(4, 3)` is open along its
length and periodic around its circumference. The same `simulate` call works,
but crossings of long bonds can make tensor evolution expensive. Start with the
[ladder](../../examples/purification_ladder.jl) or [cylinder](../../examples/metts_cylinder.jl)
examples, not the tiny `maxdim` of this exercise. See [measured errors and costs](../../RESULTS.md),
[width scaling](../../docs/2D_ROADMAP.md) and [proposed methods](../../docs/next_methods.md).

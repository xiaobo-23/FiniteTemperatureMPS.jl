# FiniteTemperatureMPS.jl

Compute equilibrium properties of spin and fermion models on chains, ladders and
cylinders using [ITensors.jl](https://github.com/ITensor/ITensors.jl) and
[ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl). Use the same model,
ensemble and observables for four tensor-network methods and exact diagonalization (ED).

**[Hands-on tutorial](tutorial/hands_on/README.md)** · [Examples](examples/) ·
[Benchmark results](RESULTS.md) · [Design and extension guide](DESIGN.md)

## Quick start

With Julia 1.10 or later, run these commands from the cloned repository:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. tutorial/hands_on/compare.jl
```

The [comparison](tutorial/hands_on/compare.jl) prints energy per spin for an open
four-site Heisenberg chain. No downloaded data are required. For an interactive
calculation, start `julia --project=.` and try:

```julia
using FiniteTemperatureMPS

model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]

ed = simulate(ExactDiag(), model, betas; ensemble = ens)
pur = simulate(Purification(dbeta = 0.05, maxdim = 16), model, betas; ensemble = ens)

@show ed["energy"] pur["energy"]
@show compare(pur, ed)
```

`simulate` returns a [ThermalData](src/core/thermal_data.jl) table, **not a wavefunction**.
The targets are inverse temperatures β = 1/T with k_B = 1. Energy, heat capacity,
entropy and `lnZ` are per physical site; nearest-neighbor correlations are per bond.
At β = 0 the six states with two spins up give `lnZ = log(6)/4`. At β = 1 ED gives
`energy ≈ -0.2335773` in units of J. `compare` reports the maximum absolute
difference in each shared column across the common temperatures.

## Keep the finite-temperature state

For the purified MPS itself, initialize once and cool to successive targets:

```julia
using FiniteTemperatureMPS

model = Hubbard(Chain(4); t = 1.0, U = 4.0)
ens = Canonical(Nup = 2, Ndn = 2)
ps = infinite_temperature_state(model, ens)
for beta in [0.0, 0.5, 1.0]
    cool_to!(ps, beta; dbeta = 0.05, maxdim = 128)
    @show beta thermodynamics(ps)
end
```

`ps.psi` is the current normalized MPS on eight interleaved physical and ancilla
sites. `cool_to!` mutates it. `ps.lnZ` is the **total** log partition function,
whereas `thermodynamics(ps).lnZ` is per site. The Hubbard interaction is
$U(n_\uparrow-1/2)(n_\downarrow-1/2)-\mu(n-1)$. With the default $\mu=0$ the
Hamiltonian is particle-hole symmetric on this chain; fixing both particle
numbers is a separate choice. See the [Hubbard derivation](tutorial/hands_on/basics.md#switch-to-electrons).

## Choose a method

| Guide | When to try it | Main limitations |
|:--|:--|:--|
| [Purification](tutorial/hands_on/purification.md) | A deterministic cooling curve, including `lnZ` and entropy | Entanglement of the doubled system; time-step and truncation errors |
| [METTS](tutorial/hands_on/metts.md) | A single pure-state trajectory fits but a purification does not | Warm-up, autocorrelation, rare samples and evolution bias; no direct `lnZ` |
| [XTRG](tutorial/hands_on/xtrg.md) | A geometric β grid and deterministic thermodynamics | Cost of fitting squared operators; early compression errors propagate |
| [Typicality](tutorial/hands_on/typicality.md) | Independent random states, including estimates of `lnZ` and entropy | Weight concentration at low temperature and finite-sample bias |
| [ED](tutorial/hands_on/basics.md) | Small systems and checks of signs, sectors and normalization | Dense diagonalization scales cubically in the largest symmetry block |

On the [recorded benchmarks](RESULTS.md), XTRG reached a maximum energy error
per site of 1.3e-9 on a 12-spin chain. Purification reached 2.0e-5 on the
eight-site Hubbard chain. On the Hubbard ladder METTS reached β = 4 while
the purification run stopped at β = 2. These depend on the numerical settings,
not just the algorithm. Test convergence in step size and bond dimension
separately from sampling uncertainty.

## Find the code

| Path | Contents |
|:--|:--|
| [src/FiniteTemperatureMPS.jl](src/FiniteTemperatureMPS.jl) | Package entry point, exports and include order |
| [src/core/](src/core/) | Terms, observables, layouts, ensembles, `TEBD`, `SwapTEBD`, `TDVP`, statistics, `ExactDiag` and result tables |
| [src/models/](src/models/) and [src/twod/](src/twod/) | Heisenberg, transverse-field Ising, Hubbard and spinless fermions; extra cylinder geometries and site orderings |
| [src/methods/](src/methods/) | One entry file per tensor method; purification and METTS helpers in matching subdirectories |
| [src/ed/](src/ed/) | Independent bit-string Hamiltonians (`BitED`), Lanczos, stochastic `FTLM` and free-fermion references |
| [examples/](examples/) and [scripts/](scripts/README.md) | Julia examples, TOML runner, record I/O and optional HDF5 archive exporter |
| [benchmarks/](benchmarks/README.md) and [experiments/](experiments/) | Fixed comparison cases, parameter scans, width scaling and METTS diagnostics |

`Chain(L)` is open by default. `Cylinder(Lx, 2)` is a ladder; for `Ly ≥ 3`
the cylinder wraps around y. The default `GrandCanonical()` traces over all
states. `Canonical(...)` fixes the specified conserved totals, including partial
constraints such as `Canonical(Nup = 2)`. See [DESIGN.md](DESIGN.md) for the
`GenericModel` interface and how to add lattices, observables or methods.

## Run from a configuration file

```bash
julia --project=. scripts/run_thermal.jl scripts/examples/heisenberg_chain.toml --dry-run
```

Remove `--dry-run` to compute and save records. The larger examples and
benchmarks can take minutes or hours. Generated results, archives, notebooks
and PDFs stay local. The [reference-data guide](data/reference/README.md)
explains how to regenerate ED and FTLM tables for file-based comparisons.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. test/runtests.jl core purification  # selected suites
```

The [tests](test/) use small systems and self-contained references. To limit
CPU use, prefix Julia commands with `OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1`.

## Further reading

- [Short article and slides](tutorial/README.md): method diagrams, derivations and numerical examples.
- [Survey](docs/other_methods.md) and [2D roadmap](docs/2D_ROADMAP.md): tradeoffs and measured scaling.
- [Proposed extensions](docs/next_methods.md): sampling from a partly cooled purification,
  staged tangent-space evolution and low-temperature Schmidt subspaces. These are
  proposed experiments, **not implemented methods**.

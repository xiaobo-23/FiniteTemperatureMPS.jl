# scripts/: run finite-temperature calculations from a TOML file

```bash
julia --project=. scripts/run_thermal.jl scripts/examples/heisenberg_chain.toml
julia --project=. scripts/run_thermal.jl my.toml --dry-run     # check the file: build all, run nothing
```

The runner loads `FiniteTemperatureMPS` from the active project. It reads a lattice, a model, an ensemble, a list of
inverse temperatures and one or more methods from the TOML file. It runs the methods and writes
one `.dat` file per method. Everything is chosen **by name**, and keywords are passed through
unchanged. So a new lattice, model, method or keyword can be used from a TOML file as soon as it
exists in the package; the runner does not need to change.

Use `--dry-run` to inspect the sector dimension, observables and output prefix before
starting an expensive calculation. To limit CPU use, prefix the command with
`OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1`.

## A configuration file

```toml
output   = "output/heisenberg_L12"      # prefix of the output files (relative to this file)
lattice  = "Chain(12)"
model    = "Heisenberg(J = 1.0)"        # the lattice is passed as the first argument
ensemble = "Canonical(Sz = 0)"          # default: GrandCanonical()
betas    = [0.2, 0.5, 1, 2, 4, 8]       # β steps: multiples of dbeta (Richardson, below)
observables = ["ss_nn"]                 # optional: a subset of the model's default observables

[[method]]                              # one [[method]] table per method
type = "ExactDiag"
reference = true                        # run first; the other methods are compared with it

[[method]]
type = "Purification"
dbeta = 0.1                             # every other key is a keyword of the method
maxdim = 200
evolver = "TDVP(krylovdim = 3)"
richardson = true                       # also run dbeta/2 and extrapolate dbeta → 0
```

| key | meaning |
|:--|:--|
| `lattice` | `"Chain(12)"`, `"Chain(12; periodic = true)"`, `"Cylinder(6, 3)"`. Or a table: `[lattice]` with `type = "Cylinder"`, `Lx = 6`, `Ly = 3`. Optional if the model's constructor needs no lattice. |
| `model` | `"Heisenberg(J2 = 0.5)"`, `"Hubbard(U = 8.0, mu = 0.5)"`, `"TransverseFieldIsing(hx = 1.0)"`, `"SpinlessFermions(V = 2.0)"`. Or a table with `type`. |
| `ensemble` | `"GrandCanonical"`, `"Canonical(Sz = 0)"`, `"Canonical(Nup = 6, Ndn = 6)"`, or a table: `{Sz = 0}` means `Canonical(Sz = 0)`. Missing or `{}` means grand canonical. |
| `betas` | `[0.5, 1, 2]`, `"0.5, 1, 2"`, `{start = 0.25, stop = 8, length = 6, spacing = "log"}` (`"linear"` is the default spacing; log-spaced values are rounded to 12 digits), or `{values = [...]}`. |
| `observables` | names from `default_observables(model)`. The energy is always measured. Other thermodynamic columns depend on the method: METTS does not report entropy or ln Z directly. |
| `output` | output prefix, relative to the directory of the TOML file. The default is the name of the TOML file. |
| `[[method]]` | `type`: a method type (`ExactDiag`, `Purification`, `METTS`, …) or its label (`ED`, `purif`, `metts`; case-insensitive). Every other key is a constructor keyword, except these four: `label` (the output label; default `method_label(method)`); `reference = true` (at most one method: it runs first, and the others are compared with it in the output); `richardson = true` (also run with `dbeta/2` and write the extrapolation `richardson(coarse, fine)`, which removes the dβ² step error; every β step of `betas` must be a multiple of `dbeta`, else the steps are shortened, the error does not fall by 4, and the runner warns). |

### Values

Keyword values are TOML values. Strings that name an object of the package become that object:

| TOML | Julia |
|:--|:--|
| `evolver = "TEBD"` | `TEBD()` |
| `evolver = "TDVP(krylovdim = 3)"` | `TDVP(krylovdim = 3)` |
| `evolver = {type = "TDVP", krylovdim = 3}` | `TDVP(krylovdim = 3)` |
| `collapse = ":auto"` | `:auto` |
| `key = "nothing"` | `nothing` |
| `1`, `0.1`, `true`, `"text"`, `[1, 2]` | unchanged (arrays become `Vector{Int}`, `Vector{Float64}`, …) |

The parser accepts literals, vectors, tuples, `1//2`, `-x` and constructors defined in
FiniteTemperatureMPS, not arbitrary Julia expressions.

## Output

Each method writes `<output>_<label>.dat`. With `richardson = true` it writes
`<label>_dbeta<h>.dat`, `<label>_dbeta<h/2>.dat` and `<label>_richardson.dat`. A file has
three parts:

1. The `write_dat` table: β, T, and for each observable the value, its error bar if available
   and the reference value, followed by the maximal deviations from the reference.
2. `# meta key = value` lines: the run's metadata (`time_s`, `maxlinkdim`, `truncerr`,
   `tau_int`, …) as TOML.
3. `# data` lines: the columns again at full precision (and the reference's error bars, if it
   has any, e.g. an FTLM reference). If a method has the label of the reference (two ED runs),
   the reference columns are labelled `<label>ref`.

`read_record(path)` (in `scripts/datfiles.jl`) reads a file back into a `ThermalData` with its
metadata, and also returns the reference columns (with their error bars in `ref.errors`):

```julia
include("scripts/load.jl")
td, ref = read_record("scripts/examples/output/heisenberg_L12_purif.dat")
td["energy"], td.meta["maxlinkdim"], ref["energy"]
```

The runner prints the run times, the maximal deviation from the reference for each column and,
for methods with error bars, how many points lie within 1σ and 2σ of the reference (about 68 %
and 95 % if the error bars are right), with σ = √(σ_method² + σ_ref²) if the reference has error
bars σ_ref. For methods without error bars against such a reference, it prints how many points
deviate by less than 2σ_ref: deviations below the reference's resolution.

## Examples (`scripts/examples/`)

| file | system | methods | size of the run |
|:--|:--|:--|:--|
| `heisenberg_chain.toml` | Heisenberg chain L = 12, Sz = 0 | ED (reference), purification + Richardson, METTS | minutes |
| `tfim_chain_grand.toml` | transverse-field Ising chain L = 12 at h = J, all 4096 states | ED, purification on 11 log-spaced β | minutes |
| `free_fermions.toml` | spinless fermions L = 14, V = 0, μ = 0.3, grand canonical | ED, purification (checks the fermion signs) | minutes |
| `hubbard_ladder.toml` | Hubbard 6 × 2 ladder, U = 4, Nup = Ndn = 6 (853776 states: no ED) | purification, METTS | an hour |
| `j1j2_cylinder.toml` | J1-J2 model on a 6 × 4 cylinder, J2 = 0.5, Sz = 0 | purification with TDVP | hours |

## Files

| file | content |
|:--|:--|
| `run_thermal.jl` | the runner (`read_config`, `main`) |
| `load.jl` | imports the package and includes the two helper files below (used by `benchmarks/` too) |
| `build_objects.jl` | names → objects: `make_lattice`, `make_model`, `make_ensemble`, `make_method`, `parse_betas`, `check_commensurate` (β steps vs dbeta), `config_value`, the safe expression reader `interpret` |
| `datfiles.jl` | `write_record`, `read_record`, `write_table` (plain tables for pgfplots), `coverage` (error bars vs the reference), `resolution` (deviations below the reference's error bars) |
| `hdf5/` | Optional archive exporter, separate from running a model. See prerequisites below. |

## Rebuilding the research archive

`hdf5/export_hdf5.jl` is a strict collector for an existing set of runs, **not** a way to
download data or generate it from a fresh clone. It expects the directories and formats
in [`SOURCES`](hdf5/export_hdf5.jl), including benchmark, plot, experiment and example
outputs and the historical `data/purification_check/check_exact_L8_N4_4.dat`. With these
local inputs present, run from the repository root:

```bash
julia --project=scripts/hdf5 -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/hdf5 scripts/hdf5/export_hdf5.jl
```

This replaces `data/hdf5/finite_temperature_data.h5` and `data/hdf5/README.md`. To save an
individual calculation instead, use `write_dat` or the TOML runner above.

# readme.jl — writes data/hdf5/README.md, the guide to the HDF5 file (included by export_hdf5.jl).
#
# README.md is regenerated with every export, so its counts, tables and lists always match the file.
# README_TEMPLATE (at the end) holds the text, with {{name}} placeholders for the generated parts.
# Edit the text here, not in README.md.

"""
Free text for Markdown: escape what Markdown would interpret (`|` would split a table cell, `<x` would
start an HTML tag), but not `_` inside a word, which is never emphasis (keeps names like
check_b9_series readable in the raw file)."""
mdesc(s) = replace(string(s), r"[\\`*|]|<(?=[A-Za-z/!?])|(?<![\p{L}\p{N}])_|_(?![\p{L}\p{N}])" => s"\\\0")

"Inline code."
code(s) = "`" * string(s) * "`"

"A Markdown table from a header and rows of formatted cells."
function mdtable(header, rows)
    lines = ["| " * join(header, " | ") * " |", "|" * join(fill("---", length(header)), "|") * "|"]
    for row in rows
        length(row) == length(header) || fail("readme.jl: a row with ", length(row), " cells for ", length(header), " columns")
        push!(lines, "| " * join(row, " | ") * " |")
    end
    return join(lines, "\n")
end

"Source entries for the README: listed if few, else counted per directory."
function mdfiles(files)
    length(files) ≤ 12 && return code(compact(files))
    dirs = unique(dirname(rstrip(p, '/')) for p in files)
    length(dirs) == 1 && return "all in " * code(dirs[1] * "/")
    return join(["$(count(p -> dirname(rstrip(p, '/')) == d, files)) in " * code(d * "/") for d in dirs], ", ")
end

"The run at an HDF5 path."
function runat(runs, path)
    k = findfirst(r -> h5path(r) == path, runs)
    k === nothing && fail("readme.jl: no run ", path)
    return runs[k]
end

"Method labels in README order: reference methods first."
const LABEL_ORDER = ["ED", "EDref", "can", "gc", "FTLM", "exact", "purif", "purif_dbeta", "metts", "typ", "xtrg"]

function labelrank(label)
    k = findfirst(==(label), LABEL_ORDER)
    k === nothing && fail("readme.jl: add the method label ", repr(label), " to LABEL_ORDER")
    return k
end

"Observables in README order (every key of OBSERVABLES must be here)."
const OBS_ORDER = ["energy", "specific_heat", "entropy", "lnZ", "sz", "sx", "ss_nn", "szsz_nn", "ss_leg",
    "ss_rung", "docc", "density", "nn_nn", "kinetic"]

"What happened to the consumed entries, by the start of their detail in /index/sources."
const CONSUMED_KINDS = [
    "verified copy of" => "copies of exported records, written by benchmarks/collect.jl for the plots and " *
        "checked value by value",
    "verified reshaped copy of" => "figure tables of experiments/2d/analyze.jl that only reshape an exported " *
        "run (Σε or the time per step vs Ly), checked value by value",
    "consolidated into" => "figure tables of experiments/2d/analyze.jl, recomputed and consolidated into the " *
        "runs width_error_vs_chi and width_chistar",
    "read by" => "read and checked by the handler of another file",
]

"The run where the README's example comes from, and a run that repeats it (named in the notes)."
const EXAMPLE_RUN = "/hubbard_1d/L8_obc_U4_Nup4_Ndn4/benchmarks/B5_metts"
const DUPLICATE_EXAMPLE = "/hubbard_1d/L8_obc_U4_Nup4_Ndn4/examples/metts_B5"
const B9_SERIES = "/heisenberg_1d/L32_obc_Sz0/experiments/check_b9_series"

"The generated parts of the README, by placeholder name."
function readme_parts(runs, info, statuses)
    P = Dict{String, String}()
    data = filter(!insummary, runs)
    records = filter(r -> r.kind == "record", runs)
    systems = unique(r.system for r in data)
    nrows(r) = size(r.datasets[1][2], 1)
    nstatus(status) = count(s -> s[2] == status, statuses)
    P["n_runs"], P["n_systems"] = string(length(runs)), string(length(systems))
    P["n_records"], P["n_tables"] = string(length(records)), string(count(r -> r.kind == "table", runs))
    P["n_checks"] = string(length(CHECKS))
    P["n_sources"], P["n_exported"] = string(length(statuses)), string(nstatus("exported"))
    P["n_consumed"], P["n_excluded"] = string(nstatus("consumed")), string(nstatus("excluded"))

    # families, collections, benchmark cases, systems
    infamily(f) = filter(r -> startswith(r.system, f * "/"), data)
    sum(f -> length(infamily(f)), first.(FAMILIES)) == length(data) || fail("readme.jl: runs outside the families")
    rows = [[code(f), string(length(unique(r.system for r in infamily(f)))), string(length(infamily(f))), mdesc(d)]
            for (f, d) in FAMILIES]
    push!(rows, [code("summary"), "", string(count(insummary, runs)), "tables across systems"])
    P["families"] = mdtable(["family", "systems", "runs", "contents"], rows)
    sum(c -> count(r -> r.collection == c, data), first.(COLLECTIONS)) == length(data) ||
        fail("readme.jl: runs outside the collections")
    P["collections"] = mdtable(["collection", "runs", "contents"],
        [[code(c), string(count(r -> r.collection == c, data)), mdesc(d)] for (c, d) in COLLECTIONS])
    labels_of(s) = sort!(unique(r.attrs["label"] for r in records if r.system == s); by = labelrank)
    cases = sort!([(c, s, t) for (s, (c, t)) in info]; by = x -> natkey(x[1]))
    P["cases"] = mdtable(["case", "system", "title", "methods", "runs"],
        [[c, code("/" * s), mdesc(t), join(labels_of(s), ", "), string(count(r -> r.system == s, data))]
         for (c, s, t) in cases])
    blocks = String[]
    for (f, d) in FAMILIES
        fs = [s for s in systems if startswith(s, f * "/")]
        table = mdtable(["system", "description", "case", "runs"],
            [[code(split(s, "/")[2]), mdesc(Dict(SYSTEMS[s])["description"]), get(info, s, ("", ""))[1],
              string(count(r -> r.system == s, data))] for s in fs])
        push!(blocks, "### " * code(f) * "\n\n" * table)
    end
    P["systems"] = join(blocks, "\n\n")

    # the example run
    ex = runat(runs, EXAMPLE_RUN)
    β, E, dE, Eref = (dataset(ex, k) for k in ("beta", "energy", "energy_err", "energy_ref"))
    P["example"] = mdtable(["beta", "energy", "energy_err", "energy_ref"],
        [[@sprintf("%g", β[i]), @sprintf("%.5f", E[i]), @sprintf("%.5f", dE[i]), @sprintf("%.5f", Eref[i])]
         for i in eachindex(β)])

    # records: observables, extra columns, methods, error bars
    for b in keys(OBSERVABLES)
        b in OBS_ORDER || fail("readme.jl: add the observable ", b, " to OBS_ORDER")
    end
    found = Set(b for r in records for b in bases(r))
    P["observables"] = mdtable(["observable", "meaning", "records"],
        [[code(b), mdesc(OBSERVABLES[b]), string(count(r -> b in bases(r), records))] for b in OBS_ORDER if b in found])
    extras = [(h5path(r), [b for b in bases(r) if !haskey(OBSERVABLES, b)]) for r in records]
    filter!(e -> !isempty(e[2]), extras)
    P["extra_columns"] = isempty(extras) ? "" : "$(length(extras)) records have more columns (their " *
        "`description` gives the details): `szsz_r<r>` is ⟨S^z_c S^z_(c+r)⟩ from the central site c = L÷2, " *
        "`<X>_dbeta<dβ>` purification at a fixed dβ, and `<X>_richardson` its Richardson extrapolation to dβ → 0.\n\n" *
        join(["- " * code(p) * ": " * join(code.(bs), ", ") for (p, bs) in extras], "\n")
    used = filter!(!isempty, unique([[r.attrs["label"] for r in records]; [r.attrs["reference_label"] for r in records]]))
    P["labels"] = mdtable(["label", "method", "records", "as reference"],
        [[code(l), mdesc(labeldesc(l)), string(count(r -> r.attrs["label"] == l, records)),
          string(count(r -> r.attrs["reference_label"] == l, records))] for l in sort!(used; by = labelrank)])
    ekey(r) = (r.attrs["error_kind"], r.attrs["error_description"])
    erank(k) = (i = findfirst(==(k), ("systematic", "statistical", "none"));
        i === nothing ? fail("readme.jl: unknown error kind ", repr(k)) : i)
    kinds = sort!(unique(ekey.(records)); by = k -> (erank(k[1]), k[2]))
    P["errors"] = mdtable(["error_kind", "records", "error_description"],
        [[code(k), string(count(r -> ekey(r) == (k, d), records)),
          k == "none" ? "no error bars (exact data, or no error estimate in the source)" : mdesc(d)] for (k, d) in kinds])

    # summary and index tables
    P["summary"] = mdtable(["table", "rows", "contents"],
        [[code(r.name), string(nrows(r)), mdesc(r.attrs["description"])] for r in runs if insummary(r)])
    P["index_runs"] = join(code.(first.(index_runs(runs))), ", ")
    P["index_systems"] = join(code.(first.(index_systems(systems, info, runs))), ", ")

    # notes
    dups = [(r.collection, runat(runs, r.attrs["same_data_as"]).collection) for r in runs if !isempty(r.attrs["same_data_as"])]
    P["duplicates"] = join(["$(count(==(d), dups)) runs in " * code(d[1]) * " repeat a run in " * code(d[2])
                            for d in unique(dups)], "; ")
    runat(runs, DUPLICATE_EXAMPLE).attrs["same_data_as"] == EXAMPLE_RUN ||
        fail("readme.jl: ", DUPLICATE_EXAMPLE, " no longer repeats ", EXAMPLE_RUN, " (fix the Duplicates note)")
    matrices = [h5path(r) * "/" * d[1] for r in runs for d in r.datasets if ndims(d[2]) == 2]
    all(m -> startswith(m, B9_SERIES * "/"), matrices) || fail("readme.jl: matrices outside ", B9_SERIES, ": ", matrices)
    b9 = runat(runs, B9_SERIES)
    E9 = dataset(b9, "energy")
    P["b9_original"] = @sprintf("%.5f", mean(E9[Bool.(dataset(b9, "in_original_benchmark"))]))
    P["b9_record"] = @sprintf("%.5f", mean(E9[Bool.(dataset(b9, "in_record"))]))
    P["b9_purification"] = @sprintf("%.5f", b9.attrs["purification_energy"])
    P["n_stale"] = string(count(s -> s[2] == "consumed" && occursin("written before the meta key", s[3]), statuses))

    # sources that are not runs, and the checks
    groups = Dict{String, Vector{String}}()
    for (src, status, detail) in statuses
        status == "consumed" || continue
        k = findfirst(p -> startswith(detail, p[1]), CONSUMED_KINDS)
        k === nothing && fail("readme.jl: add the detail of ", src, " to CONSUMED_KINDS: ", detail)
        push!(get!(groups, CONSUMED_KINDS[k][2], String[]), src)
    end
    P["consumed"] = join(["- " * mdesc(what) * " ($(length(groups[what]))): " * mdfiles(groups[what])
                          for (_, what) in CONSUMED_KINDS if haskey(groups, what)], "\n")
    excluded = filter(s -> s[2] == "excluded", statuses)
    # a plot copy of an excluded record is listed under the reason of its record
    reason(detail) = (m = match(r"^copy of \S+, which is excluded: (.*)$", detail)) === nothing ? detail : String(m[1])
    lines = String[]
    for why in unique(reason(s[3]) for s in excluded)
        files = [s[1] for s in excluded if reason(s[3]) == why]
        push!(lines, "- " * mdesc(why) * " ($(length(files))): " * mdfiles(files))
    end
    P["excluded"] = join(lines, "\n")
    P["checks"] = join(["- " * mdesc(c) for c in CHECKS], "\n")
    return P
end

"""
    readme_text(runs, info, statuses) -> String

README.md: README_TEMPLATE with every {{name}} replaced by its generated part. Every part must be
used, and every run attribute (RUN_ATTRS) must be documented in the template."""
function readme_text(runs, info, statuses)
    parts = readme_parts(runs, info, statuses)
    for k in RUN_ATTRS
        occursin(code(k), README_TEMPLATE) || fail("readme.jl: the run attribute ", k, " is not in README_TEMPLATE")
    end
    used = Set{String}()
    text = replace(README_TEMPLATE, r"\{\{\w+\}\}" => function (m)
        key = String(m[3:(end - 2)])
        haskey(parts, key) || fail("readme.jl: no part for {{", key, "}}")
        push!(used, key)
        return parts[key]
    end)
    unused = setdiff(keys(parts), used)
    isempty(unused) || fail("readme.jl: parts missing from README_TEMPLATE: ", join(sort!(collect(unused)), ", "))
    return rstrip(text) * "\n"
end

const README_TEMPLATE = raw"""
# Finite-temperature data in HDF5

<!-- Generated by scripts/hdf5/export_hdf5.jl from the template in scripts/hdf5/readme.jl: edit those, not this file. -->

`finite_temperature_data.h5` holds the finite-temperature results of FiniteTemperatureMPS in one
file: {{n_runs}} runs on {{n_systems}} systems, computed with purification, METTS, typicality, XTRG,
exact diagonalization (ED), the finite-temperature Lanczos method (FTLM) and exact free fermions.
Units: k_B = 1, β = 1/T, and energies in units of J (spin models) or t (fermion models).

{{families}}

Every number is parsed strictly from the text outputs of the package (`data/reference`,
`benchmarks`, `examples/output`, `experiments`, `purification`). {{n_checks}} cross-checks between
these files pass (see [Checks](#checks)), and the file is read back and compared with what was
written.

## Quick start

Python (h5py and pandas):

```python
import h5py
import pandas as pd

def table(group):
    # the 1-D datasets of a group as a DataFrame, with strings decoded
    return pd.DataFrame({name: d.asstr()[()] if d.dtype.kind == "O" else d[()]
                         for name, d in group.items()
                         if isinstance(d, h5py.Dataset) and d.ndim == 1})

f = h5py.File("finite_temperature_data.h5", "r")
runs = table(f["index/runs"])          # one row per run
systems = table(f["index/systems"])    # one row per system

g = f["hubbard_1d/L8_obc_U4_Nup4_Ndn4/benchmarks/B5_metts"]
print(g.attrs["method"])
print(table(g)[["beta", "energy", "energy_err", "energy_ref"]])
```

This run is METTS against ED for the Hubbard chain L = 8, U = 4, N↑ = N↓ = 4 (energy per site,
1σ error bars):

{{example}}

Find runs through the index, e.g. all METTS runs on cylinders:

```python
cylinders = systems.path[systems.lattice == "cylinder"]
runs[runs.system.isin(cylinders) & runs.method.str.startswith("METTS")]
```

Julia (HDF5.jl):

```julia
using HDF5
h5open("finite_temperature_data.h5", "r") do f
    g = f["hubbard_1d/L8_obc_U4_Nup4_Ndn4/benchmarks/B5_metts"]
    beta, E, dE = read(g["beta"]), read(g["energy"]), read(g["energy_err"])
    println(read_attribute(g, "method"))
end
```

## Layout

```
/<family>/<system>/<collection>/<run>    the data: one group per run
/summary/<table>                         tables across systems
/index/runs, /index/systems, /index/sources
```

- **family**: `heisenberg_1d`, `hubbard_1d` or `quasi_1d` (ladders and cylinders).
- **system**: one model on one lattice in one ensemble. The name gives the lattice and size, the
  parameters that differ from their defaults, and the ensemble:
  - `L12_obc_Sz0`: chain of L = 12 sites, open boundary (`pbc`: periodic), canonical with S^z = 0;
  - `L8_obc_U4_Nup4_Ndn4`: Hubbard chain with U = 4, canonical with N↑ = N↓ = 4 (`Nup3` alone:
    only N↑ is fixed);
  - `heisenberg_cyl4x4_J2_0.5_Sz0`: Lx × Ly = 4 × 4 cylinder (open in x, periodic in y), J2 = 0.5;
  - `spinless_ladder6x2_V1_mu0.2_gc`: 6 × 2 ladder (open), V = 1, mu = 0.2, grand canonical;
  - `heisenberg_cyl4xLy_gc`: the width scan Ly = 2–6 of `experiments/2d`, one system for all widths.

  Defaults: J = 1, J2 = 0, Delta = 1, h = 0 (Heisenberg); t = 1, mu = 0, V = 0, t2 = 0 (fermions).
  U (Hubbard) and V (spinless fermions) always appear. The attributes of a system give the model
  call (`model`), the lattice (`lattice`, `L`, `Lx`, `Ly`, `boundary`), every parameter (`J`, `U`,
  `mu`, …), the ensemble (`ensemble`, `sector`) and the benchmark case (`case`, `case_title`).
- **collection**: where the data come from (table below).
- **run**: one source file, or one table consolidated from several. Its columns are datasets of
  equal length (`n_rows` in `/index/runs`; `check_b9_series` also holds a matrix); its title,
  header, comments and `# meta` block are attributes. Every group and dataset has a `description`
  attribute.

{{collections}}

## Benchmark cases

The benchmark cases of `benchmarks/cases.jl` are the best place to start: each has an exact or
controlled reference and results from several methods.

{{cases}}

## Systems

{{systems}}

## Runs

A run is a **record** or a **table** (attribute `kind`).

A **record** ({{n_records}} runs) holds β-resolved thermodynamics of one method, usually against a
reference. Its datasets are `beta`, `T` and, for each observable `X`:

| dataset | meaning |
|---|---|
| `X` | value from the method (attribute `label`) |
| `X_err` | its error bar: kind in `error_kind`, recipe in `error_description` |
| `X_ref` | reference value (attributes `reference_label` and `reference_description`) |
| `X_ref_err` | error bar of the reference, where it has one (`reference_error_kind`) |

`X_err`, `X_ref` and `X_ref_err` exist only where the source has them. The observables:

{{observables}}

{{extra_columns}}

A **table** ({{n_tables}} runs) has the columns of its source file. The `description` of each
dataset says what it holds, and `source_column`, where present, gives its name in the source.

### Methods

{{labels}}

### Error bars

{{errors}}

### Run attributes

Every run has these attributes, in this order; some runs add a few more after them, sorted by name
(e.g. `dbeta` and `cutoff`, or `L`, `Lx` and `Ly` for a run of a width scan).

| attribute | meaning |
|---|---|
| `description` | what the run contains |
| `kind` | `record` or `table` |
| `source` | source file, relative to the package root (a glob for a consolidated table) |
| `title`, `header`, `comments` | title line, column header and other comment lines of the source |
| `columns`, `columns_original` | the dataset names in order, and the column names in the source |
| `label`, `reference_label`, `reference_description` | the method of the values and of the reference ([Methods](#methods)) |
| `model`, `ensemble`, `method` | model call, ensemble, and method call with all its parameters |
| `case` | benchmark case, empty if none |
| `error_kind`, `error_description`, `reference_error_kind` | the error bars ([Error bars](#error-bars)) |
| `precision` | digits of the values: `full float64` (from the `# data` block of the source), as printed (e.g. `8 decimals (printed)`), or `8 decimals (imported from <file>)` where the source copied its values from another file; empty for most tables, which keep the printed values |
| `beta_source` | where the full-precision β values come from (records) |
| `derived`, `derived_from` | 1 if computed from other files, and those files |
| `same_data_as` | path of an earlier run with the same printed data, empty if none |
| `meta_toml` | the `# meta` block of the source (TOML); its entries are also attributes of the subgroup `meta` |

## Summary and index tables

`/summary` holds tables across systems:

{{summary}}

`/index` holds three tables, one dataset per column:

- `runs`, one row per run: {{index_runs}};
- `systems`, one row per system: {{index_systems}};
- `sources`, one row per entry of the source directories: `source`, `status` (exported, consumed
  or excluded) and `detail` (its runs, how it was used, or why it was excluded).

## Conventions

- k_B = 1 and β = 1/T. Observables are per site unless their description says otherwise.
- NaN marks a missing value. Booleans are int8 (1 = true).
- Strings are variable-length UTF-8. In h5py, string attributes come back as `str`, string
  datasets need `.asstr()`, and list attributes are arrays.
- The sources print β with 2 or 4 decimals. Where these are not exact, the exporter restores the
  full values from the meta block or the known β grid (attribute `beta_source`) and checks them
  against the printed T = 1/β.
- The only matrices are in `check_b9_series`: h5py reads `energy[chain, sample]` with shape
  (8, 75); HDF5.jl reads the transpose, 75 × 8.

## Notes on the data

- **Duplicates.** {{duplicates}},
  with the same printed values (e.g. `examples/metts_B5` and `benchmarks/B5_metts`). The
  attribute `same_data_as` (also a column of `/index/runs`) gives the original; use one of each.
- **B9 METTS series.** `/heisenberg_1d/L32_obc_Sz0/experiments/check_b9_series` holds E/L of every
  METTS sample at β = 4 for the Heisenberg chain L = 32: 8 chains × 75 samples from the random
  start, without warm-up. Chains 1–4 are those of the benchmark. `in_original_benchmark` marks the
  samples of the original benchmark run (chains 1–4, samples 11–35: mean {{b9_original}} ± 0.00207,
  2.5σ above purification, flagged by the benchmark), and `in_record` those of the current record
  `benchmarks/B9_metts` (samples 41–65: mean {{b9_record}}, its β = 4 energy). Purification gives
  {{b9_purification}}.
- **χ\* tables.** `width_error_vs_chi` and `width_chistar` (in `/quasi_1d/heisenberg_cyl4xLy_gc`
  and `/quasi_1d/spinless_cyl4xLy_V0_gc`) consolidate the figure tables of
  `experiments/2d/analyze.jl`: the purification error vs the bond dimension χ at each (β, Ly), and
  χ\*(ε), the χ beyond which the error stays below ε. χ\* is a number only where its `_status`
  column is `interpolated`; `<= chi_min` (below ε at every χ), `> chi_max` (above ε at the largest
  χ) and `no reference` give NaN. `reference_kind` gives the reference of the errors: `exact` (full
  ED or free fermions), `FTLM`, or `chi_max` (none; the largest-χ run).
- **METTS plot copies.** {{n_stale}} of the verified copies in `benchmarks/plots/data` predate a
  patch of their METTS records, which made the meta key `nsamples_per_chain` a per-β list
  (nsamples ÷ nchains; data unchanged). They lack only that column.
- **Standalone purification check.**
  `/hubbard_1d/L8_obc_U4_Nup4_Ndn4/purification_check/check_exact_L8_N4_4` uses the historical
  `data/purification_check/check_exact_L8_N4_4.dat` for the model and sector of B5. Paths under
  `purification/` in the metadata refer to the original standalone code, not this package.
  The ED columns match `data/reference/B5.dat` within 1e-8.

## Sources not exported as runs

Of the {{n_sources}} entries in the source directories, {{n_exported}} are exported as runs.
`/index/sources` lists every entry with its status and detail.

{{n_consumed}} entries were read but are not runs of their own:

{{consumed}}

{{n_excluded}} entries are not exported:

{{excluded}}

## Checks

The exporter recomputes the tables that are derived from other files and compares them; all
{{n_checks}} checks passed (also in the root attribute `checks`):

{{checks}}

## Regenerate

From the package root:

```sh
julia --project=scripts/hdf5 -e 'using Pkg; Pkg.instantiate()'   # once
julia --project=scripts/hdf5 scripts/hdf5/export_hdf5.jl
```

The exporter needs only HDF5.jl and runs in about 20 s. It stops at any file, column or format it
does not recognize, writes to a temporary file, reads every group, dataset and attribute back, and
replaces `finite_temperature_data.h5` only if all of them agree.
"""

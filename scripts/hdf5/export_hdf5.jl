# export_hdf5.jl — export the finite-temperature data of FiniteTemperatureMPS to one HDF5 file.
#
# Run from the package root (finite_temperature/), in the HDF5-only environment of this directory:
#
#     julia --project=scripts/hdf5 scripts/hdf5/export_hdf5.jl
#
# It writes data/hdf5/finite_temperature_data.h5 and data/hdf5/README.md (both are overwritten).
#
# Steps
#   1. collect  Every entry of the SOURCES directories must match a rule (first match wins). The rule
#               runs a handler that parses the file strictly into runs (records.jl, tables.jl, figs.jl),
#               or excludes the entry (with the reason), or marks it as read by another handler.
#   2. link     Scan tables get the system of their benchmark case, the fig_* tables of experiments/2d
#               are consolidated (figs.jl), derived tables are recomputed from the records and compared
#               (crosscheck.jl), and runs with identical data are linked (same_data_as).
#   3. write    /<family>/<system>/<collection>/<run>, /summary/<run> and /index/{runs,systems,sources},
#               into a temporary file.
#   4. verify   The file is reopened: every attribute and dataset must equal what was written, and the
#               file must contain nothing else. Only then does it replace the previous export.
#   5. report   Counts, the cross-checks that passed, and the entries that were not exported.
#
# Nothing is guessed: an unknown file, column, model or format stops the export with an ExportError.

include("common.jl")       # helpers, HDF5 writing, vocabulary, the Run type, registries
include("records.jl")      # β-resolved records → runs; model calls → systems
include("tables.jl")       # all other source formats
include("crosscheck.jl")   # checks across files
include("figs.jl")         # the fig_* tables written by experiments/2d/analyze.jl
include("readme.jl")       # data/hdf5/README.md

const READMEFILE = joinpath(dirname(OUTFILE), "README.md")

# ------------------------------------------------------------------------------------------------
# 1. Sources
# ------------------------------------------------------------------------------------------------

"Rule outcome: the entry is not exported, for the given reason."
struct Exclude
    reason::String
end

"Rule outcome: the file is read by the handler of another file (checked at the end)."
struct ReadBy
    handler::String
end

"Rule outcome for a subdirectory that is a source directory of its own."
struct Scanned end

"The families of systems (the groups below the root), in the order written."
const FAMILIES = [
    "heisenberg_1d" => "spin-1/2 Heisenberg chains",
    "hubbard_1d" => "Hubbard chains, and a Hubbard ring threaded by a flux",
    "quasi_1d" => "quasi-one-dimensional lattices: ladders (Ly = 2, open) and cylinders (open in x, periodic " *
        "in y) of the Heisenberg, Hubbard and spinless-fermion models",
]

"The collections of a system (where its data come from), in the order written."
const COLLECTIONS = [
    "reference" => "reference data from data/reference: exact diagonalization (ED), the finite-temperature " *
        "Lanczos method (FTLM), or exact free fermions",
    "benchmarks" => "benchmark runs from benchmarks/results (benchmarks/run.jl; the cases are defined in " *
        "benchmarks/cases.jl)",
    "benchmark_plots" => "tables derived from the benchmark records for the plots (benchmarks/plots/data, written " *
        "by benchmarks/collect.jl): parameter scans and the Richardson extrapolation in dbeta",
    "examples" => "outputs of the example scripts (examples/*.jl → examples/output)",
    "experiments" => "studies in experiments/: width scaling on Cylinder(4, Ly) (experiments/2d/data) and the " *
        "METTS sample series of case B9 (experiments/metts)",
    "purification_check" => "historical Hubbard purification vs ED from data/purification_check " *
        "(standalone check_exact.jl, not part of this package)",
]

const CODE = Exclude("code")
const CONSOLE = "console output of a script, not a data file"

"""
The source directories (scanned non-recursively), the collection of their runs, and the rules for
their entries: regex => handler | Exclude(reason) | ReadBy(handler) | Scanned(). The first matching
rule wins; directories are matched with a trailing `/`; an entry without a rule stops the export.
Directories not listed here hold code, documentation, configuration or figures and are not scanned."""
const SOURCES = [
    ("data/reference", "reference", Pair{Regex, Any}[
        r"^(B\d+c?|W\d+)\.dat$" => parse_record,
        r"^README\.md$" => Exclude("documentation; the title and meta block of each reference file are " *
            "exported as run attributes"),
    ]),
    ("benchmarks/results", "benchmarks", Pair{Regex, Any}[
        r"^summary\.txt$" => parse_summary,
        r"\.dat$" => parse_record,
    ]),
    ("benchmarks/plots/data", "benchmark_plots", Pair{Regex, Any}[
        r"^zscores_\w+_cases\.txt$" => ReadBy("parse_zscores, with zscores_<method>.txt (the case of each icase)"),
        r"^zscores_\w+\.txt$" => parse_zscores,
        r"^width_reference\.txt$" => parse_width_reference,
        r"_scan_\w+\.txt$|_richardson\.txt$" => parse_scan,
        r"\.txt$" => parse_copy,
    ]),
    ("examples/output", "examples", Pair{Regex, Any}[
        r"^ed_ftlm_validation\.dat$" => parse_ftlm_validation,
        r"^ed_bondmodel_flux_ring\.dat$" => parse_flux_ring,
        r"^purification_convergence_(cutoff|maxdim)\.dat$" => parse_convergence,
        r"^fermion_free_bulk\.dat$" => Exclude("free spinless fermions in the bulk (L = 1000, grand canonical): " *
            "not one of the exported models"),
        r"\.dat$" => parse_record,
        r"\.txt$" => Exclude(CONSOLE * " (examples/*.jl)"),
    ]),
    ("experiments/2d", "experiments", Pair{Regex, Any}[
        r"^data/$" => Scanned(),
        r"\.jl$" => CODE,
        r"\.(tex|pdf)$" => Exclude("figure (made from the tables in experiments/2d/data)"),
    ]),
    ("experiments/2d/data", "experiments", Pair{Regex, Any}[
        r"^ref_\w+\.dat$" => parse_2d_reference,
        r"^width_[\w.]+\.dat$" => parse_width,
        r"^evolver_cost_\w+\.dat$" => parse_evolver_cost,
        r"^tebd_gate_cost\.out$" => parse_tebd_gate_cost,
        r"^fig_[\w.]+\.dat$" => defer_fig,
    ]),
    ("experiments/metts", "experiments", Pair{Regex, Any}[
        r"^check_b9_series\.txt$" => parse_b9_series,
        r"^check_b9\.log$" => ReadBy("parse_b9_series, which checks the 40 means printed here against " *
            "check_b9_series.txt"),
        r"\.log$" => Exclude(CONSOLE * " (experiments/metts/*.jl)"),
        r"\.(jl|py)$" => CODE,
    ]),
    ("data/purification_check", "purification_check", Pair{Regex, Any}[
        r"^check_exact_L8_N4_4\.dat$" => parse_check_exact,
    ]),
    ("tutorial/scripts/output", "", Pair{Regex, Any}[
        r"\.txt$" => Exclude(CONSOLE * " (tutorial/scripts/*.jl)"),
    ]),
]

"""
    collect_runs() -> (runs, scanned)

Apply the SOURCES rules to every entry of the source directories. `scanned` lists the entries in
the order visited (paths relative to the package root; directories end with `/`)."""
function collect_runs()
    runs, scanned = Run[], String[]
    for (dir, collection, rules) in SOURCES
        isdir(joinpath(ROOT, dir)) || fail("missing source directory ", dir)
        for entry in sort(readdir(joinpath(ROOT, dir)); by = natkey)
            path = joinpath(ROOT, dir, entry)
            isdir(path) && (entry *= "/")
            src = dir * "/" * entry
            k = findfirst(rule -> occursin(rule.first, entry), rules)
            k === nothing && fail(src, ": no rule in SOURCES matches this entry")
            action = rules[k].second
            if action isa Scanned
                any(s -> s[1] * "/" == src, SOURCES) || fail(src, ": marked as scanned but not in SOURCES")
                continue
            end
            push!(scanned, src)
            if action isa Exclude
                push!(EXCLUDED, (src, action.reason))
            elseif action isa ReadBy
                push!(CONSUMED, (src, "read by " * action.handler))
            else
                endswith(entry, "/") && fail(src, ": a handler rule matches a directory")
                append!(runs, action(path, collection))
            end
        end
    end
    return runs, scanned
end

# ------------------------------------------------------------------------------------------------
# 2. Link: systems of the cases, index order, duplicates, what became of each source
# ------------------------------------------------------------------------------------------------

"""
    case_systems!(runs) -> Dict(system => (case, case_title))

The benchmark case of each system (B1–B9, B8c, W1–W4, taken from the records) and its title (meta
`case_title`). A case must belong to one system, a system to at most one case, and the records of a
case must agree on its title. Table runs without a system (the scan and Richardson tables) get the
system of their case."""
function case_systems!(runs)
    sys, title = Dict{String, String}(), Dict{String, String}()
    for r in runs
        c = r.attrs["case"]
        (r.kind == "record" && !isempty(c)) || continue
        get!(sys, c, r.system) == r.system || fail("case ", c, " belongs to ", sys[c], " and to ", r.system, " (", r.source, ")")
        t = string(get(r.meta, "case_title", ""))
        isempty(t) || get!(title, c, t) == t || fail("case ", c, " has the titles ", repr(title[c]), " and ", repr(t))
    end
    for r in runs
        c = r.attrs["case"]
        if isempty(r.system)
            haskey(sys, c) || fail(r.source, ": no system for the case ", repr(c))
            r.system = sys[c]
        elseif !isempty(c) && r.system != "summary"
            get(sys, c, r.system) == r.system || fail(r.source, ": case ", c, " but system ", r.system)
        end
    end
    info = Dict{String, Tuple{String, String}}()
    for (c, s) in sys
        haskey(info, s) && fail("system ", s, " has the cases ", info[s][1], " and ", c)
        info[s] = (c, get(title, c, ""))
    end
    return info
end

function rank(list, x, what)
    k = findfirst(p -> p.first == x, list)
    k === nothing && fail("unknown ", what, " ", repr(x), " (add it to ", uppercase(what), "S in export_hdf5.jl)")
    return k
end

"Index order: families as in FAMILIES, systems by name (numbers by value), collections as in
COLLECTIONS, runs by name; /summary last."
function sortkey(r::Run)
    r.system == "summary" && return (length(FAMILIES) + 1, "", 0, natkey(r.name))
    parts = split(r.system, "/")
    length(parts) == 2 || fail(r.source, ": the system ", repr(r.system), " is not family/name")
    return (rank(FAMILIES, parts[1], "family"), natkey(parts[2]), rank(COLLECTIONS, r.collection, "collection"),
        natkey(r.name))
end

"""
Records with identical printed data (β, values and error bars, as strings) get the attribute
same_data_as = the path of the first of them in index order, e.g. examples/output/metts_B5.dat
repeats benchmarks/results/B5_metts.dat."""
function link_duplicates!(runs)
    original = Dict{Any, String}()
    for r in runs
        r.dupkey === nothing && continue
        p = get!(original, r.dupkey, h5path(r))
        p == h5path(r) || (r.attrs["same_data_as"] = p)
    end
    return count(r -> !isempty(r.attrs["same_data_as"]), runs)
end

"Regex of a glob with `*` (no other special characters)."
glob_regex(g) = Regex("^" * replace(g, "." => "\\.", "*" => "[^/]*") * "\$")

"""
    source_statuses(runs, scanned) -> [(source, status, detail)]

What became of each scanned entry: "exported" (detail: the paths of its runs), "consumed" (read by
another handler or verified as a copy; detail: how), or "excluded" (detail: why). Every entry has
exactly one status, every exported or consumed file was read, and every run comes from scanned
files (consolidated tables: a glob over consumed files)."""
function source_statuses(runs, scanned)
    exported = Dict{String, Vector{String}}()
    for r in runs
        push!(get!(exported, r.source, String[]), h5path(r))
    end
    consumed, excluded = Dict(CONSUMED), Dict(EXCLUDED)
    length(consumed) == length(CONSUMED) || fail("a file is consumed twice: ", CONSUMED)
    length(excluded) == length(EXCLUDED) || fail("an entry is excluded twice: ", EXCLUDED)
    rows = Tuple{String, String, String}[]
    for s in scanned
        st = [(haskey(exported, s), "exported", join(get(exported, s, String[]), ", ")),
            (haskey(consumed, s), "consumed", get(consumed, s, "")),
            (haskey(excluded, s), "excluded", get(excluded, s, ""))]
        k = findall(first, st)
        length(k) == 1 || fail(s, isempty(k) ? ": neither exported, consumed nor excluded" :
            ": several statuses: " * join([st[i][2] for i in k], ", "))
        _, status, detail = st[only(k)]
        status == "excluded" || s in READ || fail(s, ": ", status, " but never read")
        push!(rows, (s, status, detail))
    end
    known = Set(scanned)
    for s in [collect(keys(consumed)); collect(keys(excluded))]
        s in known || fail(s, ": consumed or excluded, but not a scanned entry")
    end
    for (s, paths) in exported
        s in known && continue
        occursin('*', s) || fail(paths[1], ": its source ", s, " is not a scanned entry")
        files = filter(x -> occursin(glob_regex(s), x), scanned)
        (!isempty(files) && all(x -> haskey(consumed, x), files)) ||
            fail(paths[1], ": the files of its source ", s, " are not all consumed")
    end
    return rows
end

# ------------------------------------------------------------------------------------------------
# 3. Write
# ------------------------------------------------------------------------------------------------

const DESCRIPTION = "Finite-temperature data of the Julia package FiniteTemperatureMPS (ITensors/ITensorMPS): " *
    "thermodynamics of 1D Heisenberg and Hubbard chains and of quasi-1D ladders and cylinders from purification, " *
    "METTS, typicality, XTRG, exact diagonalization (ED), the finite-temperature Lanczos method (FTLM) and exact " *
    "free fermions. Exported from the text outputs of the package by scripts/hdf5/export_hdf5.jl; see README.md."

const LAYOUT = "/<family>/<system>/<collection>/<run>. family: heisenberg_1d, hubbard_1d or quasi_1d. " *
    "system: one model on one lattice in one ensemble; its attributes give the model call, lattice, sizes, " *
    "parameters, ensemble and benchmark case. collection: where the data come from (reference, benchmarks, " *
    "benchmark_plots, examples, experiments, purification_check). run: one source file or one consolidated table; " *
    "its columns are datasets of equal length, its title, header, comments and meta block are attributes. " *
    "/summary: tables across systems. /index: tables of the runs, the systems and the scanned source files " *
    "(one dataset per column)."

const CONVENTIONS = "k_B = 1 and β = 1/T. Observables are per site unless the dataset description says " *
    "otherwise. In a record (kind = \"record\") an observable X has its error bar X_err (kind: run attribute " *
    "error_kind), the reference value X_ref (method: run attribute reference_label) and its error bar X_ref_err. " *
    "NaN means not available. Booleans are int8 (1 = true). A matrix has the shape its description gives when " *
    "read with h5py (NumPy, row-major); HDF5.jl reads the transpose (column-major), so use permutedims in Julia. " *
    "Strings are UTF-8 (h5py: .asstr() for string datasets). Every group and dataset has a description " *
    "attribute; a dataset that is a column of its source file has source_column, the column name there."

const SUMMARY_DESCRIPTION = "tables across systems: the benchmark summary (benchmarks/results/summary.txt), " *
    "the z-scores of METTS and typicality against the references, the coverage of the FTLM error bars against " *
    "ED, and the reference error bars of the width cases W1–W4"

"Write a run: attributes (RUN_ATTRS in order, then the others sorted), datasets, and the meta group."
function write_run!(parent, ppath, r::Run)
    g, path = newgroup!(parent, ppath, r.name, r.attrs["description"])
    for k in RUN_ATTRS
        k == "description" || setattr!(g, path, k, r.attrs[k])
    end
    for k in sort!([k for k in keys(r.attrs) if k ∉ RUN_ATTRS])
        setattr!(g, path, k, r.attrs[k])
    end
    for (name, data, description, column) in r.datasets
        setdata!(g, path, name, data, description, isempty(column) ? nothing : column)
    end
    isempty(r.meta) || write_meta!(g, path, "meta", r.meta)
    close(g)
    return nothing
end

"Write the group of a system: the attributes of its model, then its benchmark case and case title."
function write_system!(parent, ppath, system, case, title)
    attributes = SYSTEMS[system]
    g, path = newgroup!(parent, ppath, split(system, "/")[2], Dict(attributes)["description"])
    for (k, v) in attributes
        k == "description" || setattr!(g, path, k, v)
    end
    setattr!(g, path, "case", case)
    setattr!(g, path, "case_title", title)
    return g, path
end

"Write a table: a group of datasets of equal length, given as (name, data, description)."
function write_table!(parent, ppath, name, description, columns)
    g, path = newgroup!(parent, ppath, name, description)
    for (cname, data, cdesc) in columns
        length(data) == length(columns[1][2]) || fail(path, ": column ", cname, " has another length")
        setdata!(g, path, cname, data, cdesc)
    end
    close(g)
    return nothing
end

insummary(r::Run) = r.system == "summary"

"The columns of /index/runs."
function index_runs(runs)
    A(k) = [string(r.attrs[k]) for r in runs]
    return [
        ("path", h5path.(runs), "HDF5 path of the run group"),
        ("family", [insummary(r) ? "" : String(split(r.system, "/")[1]) for r in runs], "family (empty for /summary)"),
        ("system", [insummary(r) ? "" : "/" * r.system for r in runs], "HDF5 path of the system (empty for /summary)"),
        ("collection", [insummary(r) ? "" : r.collection for r in runs], "collection (empty for /summary)"),
        ("name", [r.name for r in runs], "run name: the source file name without its extension, or the table name"),
        ("kind", [r.kind for r in runs], "\"record\" (β-resolved: beta, T, X, X_err, X_ref, X_ref_err) or \"table\""),
        ("model", A("model"), "model call, as in the source"),
        ("ensemble", A("ensemble"), "ensemble"),
        ("method", A("method"), "method call with its parameters, as in the source"),
        ("label", A("label"), "method label of the values (records)"),
        ("reference_label", A("reference_label"), "method label of the reference values X_ref (records)"),
        ("case", A("case"), "benchmark case (B1–B9, B8c, W1–W4), empty if none"),
        ("source", [r.source for r in runs], "source file, relative to the package root (a glob for consolidated tables)"),
        ("n_rows", [size(r.datasets[1][2], 1) for r in runs], "number of rows (β values for records)"),
        ("derived", [r.attrs["derived"] for r in runs], "1 if the run is derived from other files (attribute derived_from)"),
        ("same_data_as", A("same_data_as"), "path of an earlier run with identical printed data, empty if none"),
        ("description", A("description"), "what the run contains"),
    ]
end

svalue(v) = v isa AbstractVector ? join(string.(v), ", ") : string(v)

"The columns of /index/systems."
function index_systems(systems, info, runs)
    S(k) = [svalue(Dict(SYSTEMS[s])[k]) for s in systems]
    return [
        ("path", ["/" * s for s in systems], "HDF5 path of the system group"),
        ("family", [String(split(s, "/")[1]) for s in systems], "family"),
        ("description", S("description"), "model, lattice, parameters and ensemble"),
        ("model_type", S("model_type"), "Heisenberg, Hubbard or SpinlessFermions"),
        ("lattice", S("lattice"), "chain, ring, ladder or cylinder"),
        ("L", S("L"), "number of sites (a list if the runs of the system have several sizes)"),
        ("Lx", S("Lx"), "length"),
        ("Ly", S("Ly"), "width (1 for chains; a list if the runs have several widths)"),
        ("boundary", S("boundary"), "boundary conditions"),
        ("parameters", S("parameters"), "model parameters"),
        ("ensemble", S("ensemble"), "ensemble: grand canonical, or canonical with the conserved quantum numbers"),
        ("case", [get(info, s, ("", ""))[1] for s in systems], "benchmark case, empty if none"),
        ("case_title", [get(info, s, ("", ""))[2] for s in systems], "title of the benchmark case"),
        ("n_runs", [count(r -> r.system == s, runs) for s in systems], "number of runs of the system"),
    ]
end

"Root attributes: what the file is, its layout and conventions, provenance, counts, and the checks."
function write_root_attrs!(f, runs, statuses)
    n(status) = count(s -> s[2] == status, statuses)
    for (k, v) in [
        "description" => DESCRIPTION, "layout" => LAYOUT, "conventions" => CONVENTIONS,
        "readme" => "README.md next to this file (data/hdf5/README.md in the package)",
        "generator" => "scripts/hdf5/export_hdf5.jl of FiniteTemperatureMPS, run from the package root as " *
            "`julia --project=scripts/hdf5 scripts/hdf5/export_hdf5.jl`",
        "generated_on" => Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"),
        "n_systems" => length(unique(r.system for r in runs if !insummary(r))),
        "n_runs" => length(runs), "n_sources" => length(statuses), "n_exported" => n("exported"),
        "n_consumed" => n("consumed"), "n_excluded" => n("excluded"),
        "checks" => copy(CHECKS),
    ]
        setattr!(f, "/", k, v)
    end
    return nothing
end

"""
    write_file(path, runs, info, statuses)

Write the runs (in index order) below their family, system and collection groups, the /summary runs,
and the /index tables."""
function write_file(path, runs, info, statuses)
    h5open(path, "w"; track_order = true) do f
        write_root_attrs!(f, runs, statuses)
        nwritten = 0
        for (family, fdesc) in FAMILIES
            fr = filter(r -> startswith(r.system, family * "/"), runs)
            isempty(fr) && continue
            fg, fpath = newgroup!(f, "/", family, fdesc)
            for system in unique(r.system for r in fr)
                sr = filter(r -> r.system == system, fr)
                sg, spath = write_system!(fg, fpath, system, get(info, system, ("", ""))...)
                for collection in unique(r.collection for r in sr)
                    cg, cpath = newgroup!(sg, spath, collection, Dict(COLLECTIONS)[collection])
                    for r in sr
                        r.collection == collection && (write_run!(cg, cpath, r); nwritten += 1)
                    end
                    close(cg)
                end
                close(sg)
            end
            close(fg)
        end
        sg, spath = newgroup!(f, "/", "summary", SUMMARY_DESCRIPTION)
        for r in filter(insummary, runs)
            write_run!(sg, spath, r)
            nwritten += 1
        end
        close(sg)
        nwritten == length(runs) || fail("wrote ", nwritten, " of ", length(runs), " runs")
        systems = unique(r.system for r in runs if !insummary(r))
        ig, ipath = newgroup!(f, "/", "index", "tables of contents, one dataset per column (README.md shows " *
            "how to read them into pandas)")
        write_table!(ig, ipath, "runs", "one row per run, in the order of the file", index_runs(runs))
        write_table!(ig, ipath, "systems", "one row per system", index_systems(systems, info, runs))
        write_table!(ig, ipath, "sources", "every entry of the scanned source directories and what became of it: " *
            "exported (detail: its runs), consumed (read by another handler or verified as a copy; detail: how) or " *
            "excluded (detail: why)", [
                ("source", first.(statuses), "path relative to the package root (directories end with /)"),
                ("status", [s[2] for s in statuses], "exported, consumed or excluded"),
                ("detail", [s[3] for s in statuses], "the runs, how it was consumed, or why it was excluded")])
        close(ig)
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------
# 4. Verify
# ------------------------------------------------------------------------------------------------

"Collect the paths of the groups and datasets below `g`; each object must carry exactly the
attributes written to it."
function inventory!(g, gpath, expected, groups, datasets)
    have = Set(keys(attrs(g)))
    have == get(expected, gpath, Set{String}()) || fail(gpath, ": attributes ", sort!(collect(have)), " were not all written")
    for k in keys(g)
        p = h5join(gpath, k)
        obj = g[k]
        if obj isa HDF5.Group
            push!(groups, p)
            inventory!(obj, p, expected, groups, datasets)
        else
            obj isa HDF5.Dataset || fail(p, ": neither a group nor a dataset")
            push!(datasets, p)
            Set(keys(attrs(obj))) == get(expected, p, Set{String}()) || fail(p, ": attributes not all written")
        end
        close(obj)
    end
    return nothing
end

"""
    verify_file(path) -> (attributes, datasets, groups)

Reopen the file and compare every logged write with what HDF5 returns (isequal: NaN equals NaN);
then check that the file holds exactly the groups, datasets and attributes written."""
function verify_file(path)
    expected, written = Dict{String, Set{String}}(), Set{String}()
    for (p, a, _) in WRITES
        isempty(a) ? push!(written, p) : push!(get!(expected, p, Set{String}()), a)
    end
    h5open(path, "r") do f
        for (p, a, v) in WRITES
            obj = p == "/" ? f : f[p]
            got = isempty(a) ? read(obj) : attrs(obj)[a]
            p == "/" || close(obj)
            isequal(got, v) || fail("read-back of ", p, isempty(a) ? "" : " (attribute " * a * ")", ": ",
                repr(got), " ≠ written ", repr(v))
        end
        groups, datasets = Set{String}(), Set{String}()
        inventory!(f, "/", expected, groups, datasets)
        groups == Set(GROUPS) || fail("groups in the file ≠ groups written: ", symdiff(groups, Set(GROUPS)))
        datasets == written || fail("datasets in the file ≠ datasets written: ", symdiff(datasets, written))
    end
    return count(w -> !isempty(w[2]), WRITES), length(written), length(GROUPS)
end

# ------------------------------------------------------------------------------------------------
# 5. Report
# ------------------------------------------------------------------------------------------------

"Paths grouped by directory: \"dir/{a, b}\"."
function compact(paths)
    dirs = unique(dirname(rstrip(p, '/')) for p in paths)
    return join([(b = [p[(length(d) + 2):end] for p in paths if dirname(rstrip(p, '/')) == d];
                  length(b) == 1 ? d * "/" * b[1] : d * "/{" * join(b, ", ") * "}") for d in dirs], ", ")
end

function report(runs, statuses, counts, ndup, seconds)
    nattr, ndata, ngroups = counts
    println("Wrote ", rel(OUTFILE), @sprintf(" (%.1f MB)", filesize(OUTFILE) / 1.0e6), " and ", rel(READMEFILE),
        @sprintf(" in %.0f s.", seconds))
    for (family, _) in FAMILIES
        fr = filter(r -> startswith(r.system, family * "/"), runs)
        println(@sprintf("  %-14s %3d systems %4d runs", family, length(unique(r.system for r in fr)), length(fr)))
    end
    println(@sprintf("  %-14s %16d runs", "summary", count(insummary, runs)))
    n(status) = count(s -> s[2] == status, statuses)
    println("  sources: ", length(statuses), " entries scanned: ", n("exported"), " exported, ", n("consumed"),
        " consumed, ", n("excluded"), " excluded; ", ndup, " runs linked by same_data_as")
    println("  read back: ", ngroups, " groups, ", ndata, " datasets and ", nattr,
        " attributes, all identical to what was written")
    println("\nChecks passed (", length(CHECKS), "):")
    foreach(c -> println("  - ", c), CHECKS)
    println("\nNot exported (excluded), by reason:")
    for reason in unique(s[3] for s in statuses if s[2] == "excluded")
        files = [s[1] for s in statuses if s[2] == "excluded" && s[3] == reason]
        println("  - ", reason, " (", length(files), "): ", compact(files))
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------

function main()
    t0 = time()
    runs, scanned = collect_runs()
    info = case_systems!(runs)
    consolidate_figs!(runs)
    run_crosschecks!(runs)
    sort!(runs; by = sortkey)
    paths = h5path.(runs)
    allunique(paths) || fail("runs with the same path: ", unique(filter(p -> count(==(p), paths) > 1, paths)))
    ndup = link_duplicates!(runs)
    statuses = source_statuses(runs, scanned)
    readme = readme_text(runs, info, statuses)        # before the file is replaced: a failure leaves both as they were
    mkpath(dirname(OUTFILE))
    tmp = OUTFILE * ".tmp"
    counts = try
        write_file(tmp, runs, info, statuses)
        c = verify_file(tmp)
        mv(tmp, OUTFILE; force = true)
        c
    finally
        isfile(tmp) && rm(tmp)
    end
    write(READMEFILE, readme)
    report(runs, statuses, counts, ndup, time() - t0)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

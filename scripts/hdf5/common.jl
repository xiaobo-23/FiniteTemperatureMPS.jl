# common.jl — helpers shared by the HDF5 exporter (included by export_hdf5.jl).
#
#   1. small helpers (errors, number formatting, a whitespace-table reader)
#   2. HDF5 writing helpers (every write is logged in WRITES and read back at the end)
#   3. vocabulary: observables, method labels, error-bar kinds
#   4. the `Run` type: one exported data set, i.e. one HDF5 group of datasets
#   5. global registries: systems, exclusions, files read, passed checks

using HDF5, TOML, Printf, Dates

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))                 # the package root
const OUTFILE = joinpath(ROOT, "data", "hdf5", "finite_temperature_data.h5")

# ------------------------------------------------------------------------------------------------
# 1. Small helpers
# ------------------------------------------------------------------------------------------------

"An input the exporter does not understand. The export stops instead of guessing."
struct ExportError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ExportError) = print(io, "ExportError: ", e.msg)
fail(parts...) = throw(ExportError(string(parts...)))

mean(x) = sum(x) / length(x)
rel(path) = relpath(path, ROOT)                                       # path relative to ROOT
isdata(l) = !isempty(strip(l)) && !startswith(lstrip(l), "#")         # as `_isdata` in scripts/datfiles.jl
uncomment(l) = String(replace(l, r"^#\s?" => ""))
fmtg(x) = @sprintf("%g", x)
h5join(parent, name) = parent == "/" ? "/" * name : parent * "/" * name

"Sort key that orders embedded numbers by value, so L8 comes before L12."
natkey(s) = replace(s, r"\d+(?:\.\d+)?" => m -> @sprintf("%024.10f", parse(Float64, m)))

close_to(a, b; atol = 0.0, rtol = 0.0) = isequal(a, b) || abs(a - b) ≤ atol + rtol * abs(b)
allclose(a, b; atol = 0.0, rtol = 0.0) =
    length(a) == length(b) && all(close_to(x, y; atol, rtol) for (x, y) in zip(a, b))

"Read a source file and remember that it was read (every consumed file must be read)."
readsource(path) = (push!(READ, rel(path)); readlines(path))

"A column of strings as Int64 if all are integers, else Float64 if all are numbers, else String."
function autocol(raw::AbstractVector{<:AbstractString})
    ints = [tryparse(Int, s) for s in raw]
    all(!isnothing, ints) && return Int64[x for x in ints]
    flts = [tryparse(Float64, s) for s in raw]
    all(!isnothing, flts) && return Float64[x for x in flts]
    return String.(raw)
end

"""
    read_table(path; header = :auto) -> (names, cols, raw, comments)

A whitespace-separated table. Leading `#` lines are comments. The header is the first non-comment
line (`header = :line`) or the last leading comment (`header = :comment`); `:auto` picks `:line` if
the first non-comment line has a non-numeric field. Every row must have as many fields as the header,
and only comments may follow the rows. `cols` are typed with `autocol`, `raw` keeps the strings.
"""
function read_table(path; header::Symbol = :auto)
    lines = [l for l in readsource(path) if !isempty(strip(l))]
    first = findfirst(isdata, lines)
    first === nothing && fail(rel(path), ": no table rows")
    lead = lines[1:(first - 1)]
    if header === :auto
        header = any(s -> tryparse(Float64, s) === nothing, split(lines[first])) ? :line : :comment
    end
    if header === :comment
        isempty(lead) && fail(rel(path), ": no header comment")
        names, start, comments = split(uncomment(lead[end])), first, lead[1:(end - 1)]
    elseif header === :line
        names, start, comments = split(lines[first]), first + 1, lead
    else
        fail("read_table: header must be :auto, :line or :comment")
    end
    rows = Vector{Vector{SubString{String}}}()
    k = start
    while k ≤ length(lines) && isdata(lines[k])
        row = split(lines[k])
        length(row) == length(names) ||
            fail(rel(path), ": a row has ", length(row), " fields, the header ", length(names), ": ", lines[k])
        push!(rows, row)
        k += 1
    end
    any(isdata, lines[k:end]) && fail(rel(path), ": table rows after a comment line")
    comments = [uncomment(l) for l in [comments; lines[k:end]]]
    raw = [String[r[j] for r in rows] for j in eachindex(names)]
    return String.(names), autocol.(raw), raw, filter(c -> !isempty(strip(c)), comments)
end

# ------------------------------------------------------------------------------------------------
# 2. HDF5 writing helpers
# ------------------------------------------------------------------------------------------------
# Every attribute and dataset goes through setattr!/setdata!, which log what was written in WRITES;
# `verify_file` reopens the file and compares each logged value with what HDF5 returns.

const WRITES = Tuple{String, String, Any}[]     # (object path, attribute name or "" for data, value)
const GROUPS = String[]                         # paths of all groups written

"""
    h5convert(v)

The value stored in HDF5 for `v`: Bool → Int8 (h5py has no portable bool), integers → Int64,
reals → Float64, strings → String, and arrays of these (an empty array becomes Float64[], or String[]
if its element type is a string type). Anything else is an error."""
function h5convert(v)
    v isa Bool && return Int8(v)
    v isa Int8 && return v
    v isa Integer && return Int64(v)
    v isa AbstractFloat && return Float64(v)
    v isa AbstractString && return String(v)
    v isa AbstractArray || fail("cannot store a value of type ", typeof(v))
    T = eltype(v)
    T == Bool && return Int8.(v)
    T == Int8 && return Array(v)
    isempty(v) && return T <: AbstractString ? String[] : Float64[]
    all(x -> x isa Bool, v) && return Int8.(v)
    all(x -> x isa Integer, v) && return Int64.(v)
    all(x -> x isa Real, v) && return Float64.(v)
    all(x -> x isa AbstractString, v) && return String.(v)
    fail("cannot store an array with mixed element types: ", repr(v))
end

"A scalar variable-length string attribute (h5py reads it as `str`, not bytes)."
function vattr(obj, name, s::String)
    dt = HDF5.datatype([s])
    ds = HDF5.Dataspace(HDF5.API.h5s_create(HDF5.API.H5S_SCALAR))
    a = HDF5.create_attribute(obj, name, dt, ds)
    HDF5.write_attribute(a, dt, [s])
    close(a)
    close(ds)
    close(dt)
    return nothing
end

"Write attribute `name` of the object at `path`."
function setattr!(obj, path::AbstractString, name::AbstractString, value)
    haskey(attrs(obj), name) && fail("duplicate attribute ", name, " on ", path)
    w = h5convert(value)
    w isa String ? vattr(obj, String(name), w) : (attrs(obj)[name] = w)
    push!(WRITES, (String(path), String(name), w))
    return nothing
end

"""
    setdata!(parent, parent_path, name, data, description[, source_column])

Write a dataset with a `description` attribute (and `source_column`, the column name in the source
file). Matrices are stored transposed, so that Python (row-major) sees the Julia shape."""
function setdata!(parent, ppath, name, data, description, source_column = nothing)
    haskey(parent, name) && fail("duplicate dataset ", h5join(ppath, name))
    w = h5convert(data)
    w isa AbstractArray || fail(h5join(ppath, name), ": a dataset must be an array")
    ndims(w) == 2 && (w = permutedims(w))
    path = h5join(ppath, name)
    parent[name] = w
    push!(WRITES, (path, "", w))
    ds = parent[name]
    setattr!(ds, path, "description", description)
    source_column === nothing || setattr!(ds, path, "source_column", source_column)
    close(ds)
    return nothing
end

"Create group `name` (insertion-ordered, so h5py lists it in the order written) with a description."
function newgroup!(parent, ppath, name, description)
    haskey(parent, name) && fail("duplicate group ", h5join(ppath, name))
    g = create_group(parent, name; track_order = true)
    path = h5join(ppath, name)
    setattr!(g, path, "description", description)
    push!(GROUPS, path)
    return g, path
end

"""
    meta_value(v)

TOML values of a `# meta` block as HDF5 attributes: like `h5convert`, plus dates → strings and
arrays that HDF5 cannot hold (mixed types, nested arrays, tables) → their TOML-like `repr`."""
function meta_value(v)
    v isa Union{Dates.Date, Dates.DateTime, Dates.Time} && return string(v)
    v isa AbstractVector || return v
    isempty(v) && return Float64[]
    all(x -> x isa Real, v) || all(x -> x isa AbstractString, v) || return repr(v)
    return v
end

"Write a (nested) `# meta` dictionary as group `name`: values as attributes, tables as subgroups."
function write_meta!(parent, ppath, name, meta::AbstractDict)
    haskey(meta, "description") && fail(ppath, ": a meta table has a key `description`")
    g, path = newgroup!(parent, ppath, name,
        name == "meta" ? "the `# meta` entries of the source file (TOML) as attributes; tables are subgroups" :
        "meta table $name")
    for k in sort!(collect(keys(meta)); by = natkey)
        occursin(r"^[\w.\-]+$", k) || fail(path, ": meta key ", repr(k), " is not a plain name")
        v = meta[k]
        v isa AbstractDict ? write_meta!(g, path, k, v) : setattr!(g, path, k, meta_value(v))
    end
    close(g)
    return nothing
end

# ------------------------------------------------------------------------------------------------
# 3. Vocabulary: observables, method labels, error bars
# ------------------------------------------------------------------------------------------------

"Observables of the β-resolved records (definitions from the docstrings in src/models)."
const OBSERVABLES = Dict(
    "energy" => "energy per site ⟨H⟩/L",
    "specific_heat" => "specific heat per site β²(⟨H²⟩ − ⟨H⟩²)/L",
    "entropy" => "thermal entropy per site S/L, S = ln Z + β⟨H⟩",
    "lnZ" => "log partition function per site ln(Z)/L, Z = Tr e^{−βH} over the states of the ensemble",
    "sz" => "magnetization per site (1/L) Σ_j ⟨S^z_j⟩",
    "sx" => "transverse magnetization per site (1/L) Σ_j ⟨S^x_j⟩",
    "ss_nn" => "nearest-neighbour spin correlation (1/N_b) Σ_⟨ij⟩ ⟨S_i·S_j⟩ over the N_b bonds (fermions: S = ½ c†σc)",
    "szsz_nn" => "nearest-neighbour correlation (1/N_b) Σ_⟨ij⟩ ⟨S^z_i S^z_j⟩",
    "ss_leg" => "⟨S_i·S_j⟩ averaged over the leg (x) bonds",
    "ss_rung" => "⟨S_i·S_j⟩ averaged over the rung (y) bonds",
    "docc" => "double occupancy per site (1/L) Σ_j ⟨n_j↑ n_j↓⟩",
    "density" => "density per site (1/L) Σ_j ⟨n_j⟩",
    "nn_nn" => "nearest-neighbour density correlation (1/N_b) Σ_⟨ij⟩ ⟨n_i n_j⟩",
    "kinetic" => "kinetic energy per site (1/L) ⟨H_t⟩ (the t and t2 hopping terms)",
)

"The description of an observable column base, or `nothing` if it is not a known observable."
function describe_base(base::AbstractString)
    haskey(OBSERVABLES, base) && return OBSERVABLES[base]
    m = match(r"^szsz_r(\d+)$", base)
    m === nothing || return "spin correlation ⟨S^z_c S^z_{c+r}⟩ from the central site c = L÷2, r = $(m[1])"
    m = match(r"^(energy|lnZ)_dbeta([\d.]+)$", base)
    m === nothing || return OBSERVABLES[m[1]] * ", purification with dbeta = $(m[2])"
    m = match(r"^(energy|lnZ)_richardson$", base)
    m === nothing || return OBSERVABLES[m[1]] *
        ", Richardson extrapolation (4 X(dbeta = 0.125) − X(dbeta = 0.25))/3 to dbeta → 0"
    return nothing
end

"Method labels of the record titles (`# <label> vs <reference label>: …`)."
const LABELS = Dict(
    "purif" => "purification (purified MPS cooled in imaginary time)",
    "metts" => "METTS (minimally entangled typical thermal states, Monte Carlo)",
    "typ" => "typicality (random MPS cooled in imaginary time, thermal pure quantum states)",
    "xtrg" => "XTRG (exponential tensor renormalization group)",
    "ED" => "exact diagonalization",
    "EDref" => "exact diagonalization (an independent run)",
    "FTLM" => "finite-temperature Lanczos method",
    "exact" => "free fermions, exact (single-particle spectrum and Wick's theorem; canonical ensembles by " *
        "particle-number projection)",
    "gc" => "exact diagonalization, grand canonical ensemble",
    "can" => "exact diagonalization, canonical ensemble",
    "purif_dbeta" => "purification at several dbeta and the Richardson extrapolation dbeta → 0",
)
labeldesc(l) = haskey(LABELS, l) ? LABELS[l] : fail("unknown method label ", repr(l), " (add it to LABELS)")

"Descriptions of the error bars (attribute error_description of a run)."
const ERROR_TEXT = Dict(
    "systematic" => "systematic error estimate: |Richardson correction| (dbeta) + |change with maxdim × 0.5, " *
        "cutoff × 100| (truncation)",
    "METTS" => "statistical 1σ error from nchains independent Markov chains: the larger of σ̂ √(2 τ_int/N) " *
        "(Geyer initial monotone sequence, multi-chain) and std(chain means)/√nchains; R̂ and ESS are in " *
        "meta, and meta converged = false flags β values whose chains have not mixed",
    "Typicality" => "statistical 1σ error: leave-one-out jackknife over independent random samples of the " *
        "ratio estimators",
    "FTLM" => "statistical 1σ error: jackknife over the R random starting vectors",
)

"Records whose error bars need their own description (no meta block says what they are)."
const ERROR_OVERRIDES = Dict(
    "examples/output/purification_convergence_B1.dat" => ("systematic",
        "systematic error estimate of convergence_check: |Richardson correction| (dbeta = 0.1, 0.05) + " *
        "|change in a run with maxdim = 128, cutoff = 1e-10| (truncation); examples/purification_convergence.jl"),
)

"The error-bar kind of a record: (\"systematic\" | \"statistical\" | \"none\", description)."
function error_kind(src, label, method, meta, comments, has_errors)
    has_errors || return "none", ""
    haskey(ERROR_OVERRIDES, src) && return ERROR_OVERRIDES[src]
    if startswith(string(get(meta, "errors", "")), "systematic") ||
            any(c -> occursin(r"^errors d\S+ = systematic error estimate", c), comments)
        return "systematic", ERROR_TEXT["systematic"]
    end
    (startswith(method, "METTS(") || label == "metts") && return "statistical", ERROR_TEXT["METTS"]
    (startswith(method, "Typicality(") || label == "typ") && return "statistical", ERROR_TEXT["Typicality"]
    (startswith(method, "FTLM(") || label == "FTLM") && return "statistical", ERROR_TEXT["FTLM"]
    fail(src, ": error bars of unknown kind (label ", label, ", method ", repr(method), ")")
end

"The error-bar kind of a reference (records carry reference error bars only in `# data`)."
function reference_error_kind(src, reflabel)
    reflabel == "purif" && return "systematic"
    reflabel in ("metts", "typ", "FTLM") && return "statistical"
    fail(src, ": reference error bars of unknown kind (reference label ", reflabel, ")")
end

# ------------------------------------------------------------------------------------------------
# 4. Runs
# ------------------------------------------------------------------------------------------------

"""
One exported data set: the HDF5 group `/<system>/<collection>/<name>` (or `/summary/<name>`).

`kind` is "record" (β-resolved: datasets beta, T, X, X_err, X_ref, X_ref_err) or "table" (the
columns of a source table). `attrs` holds the run attributes (RUN_ATTRS plus extras), `datasets`
the columns as (name, data, description, source column), `meta` the `# meta` block of a record."""
mutable struct Run
    collection::String
    name::String
    source::String
    kind::String
    system::String              # "family/system", "summary", or "" until assigned from the case
    attrs::Dict{String, Any}
    datasets::Vector{Tuple{String, Any, String, String}}
    meta::Dict{String, Any}
    dupkey::Any                 # printed values, to find runs with identical data
end

"Attributes present on every run, in this order (extra attributes follow, sorted)."
const RUN_ATTRS = [
    "description", "kind", "source", "title", "header", "comments", "columns", "columns_original",
    "label", "reference_label", "reference_description", "model", "ensemble", "method", "case",
    "error_kind", "error_description", "reference_error_kind", "precision", "beta_source",
    "derived", "derived_from", "same_data_as", "meta_toml",
]

function newrun(collection, name, source; kind = "table", system = "", description = "")
    a = Dict{String, Any}(k => "" for k in RUN_ATTRS)
    for k in ("comments", "columns", "columns_original", "derived_from")
        a[k] = String[]
    end
    a["derived"] = false
    a["kind"], a["source"], a["description"] = kind, source, description
    a["error_kind"] = a["reference_error_kind"] = "none"
    return Run(collection, name, source, kind, system, a, [], Dict{String, Any}(), nothing)
end

"Add a dataset to a run (all datasets of a run have the same number of rows unless same_rows = false)."
function add!(r::Run, name, data, description, source_column = ""; same_rows = true)
    occursin(r"^[\w.\-]+$", name) || fail(r.source, ": bad dataset name ", repr(name))
    any(d -> d[1] == name, r.datasets) && fail(r.source, ": duplicate dataset ", name)
    if same_rows && !isempty(r.datasets) && size(data, 1) != size(r.datasets[1][2], 1)
        fail(r.source, ": dataset ", name, " has ", size(data, 1), " rows, ", r.datasets[1][1], " has ",
            size(r.datasets[1][2], 1))
    end
    push!(r.datasets, (String(name), data, String(description), String(source_column)))
    push!(r.attrs["columns"], String(name))
    return r
end
dataset(r::Run, name) = (k = findfirst(d -> d[1] == name, r.datasets);
    k === nothing ? fail(r.source, ": no dataset ", name) : r.datasets[k][2])
hasdataset(r::Run, name) = any(d -> d[1] == name, r.datasets)

# ------------------------------------------------------------------------------------------------
# 5. Registries filled while collecting
# ------------------------------------------------------------------------------------------------

const SYSTEMS = Dict{String, Vector{Pair{String, Any}}}()     # "family/system" → attributes
const EXCLUDED = Tuple{String, String}[]                     # (source, reason)
const CONSUMED = Tuple{String, String}[]                     # (source, consumer)
const READ = Set{String}()                                   # sources read by a handler
const CHECKS = String[]                                      # cross-checks that passed
passed!(msg) = (push!(CHECKS, msg); nothing)

"Register the attributes of a system; two sources must describe a system identically."
function register_system!(path, attributes)
    if haskey(SYSTEMS, path)
        SYSTEMS[path] == attributes ||
            fail("system ", path, " is described differently by two sources:\n  ", SYSTEMS[path], "\n  ", attributes)
    else
        SYSTEMS[path] = attributes
    end
    return path
end

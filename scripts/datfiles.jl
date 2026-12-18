# Reading and writing result files.
#
# A *record* (benchmarks/results/*.dat, the output files of scripts/run_thermal.jl) is the
# output of `write_dat`, followed by the run's metadata as TOML in comment lines:
#
#     # purif vs ED: HubbardChain(L=8, …) canonical Nup=4 Ndn=4 Purification(…)
#     #     beta        T    energy_purif       energy_ED  …
#       0.5000   2.0000     -0.87526464     -0.87527533  …
#     # max |purif - ED|:  energy 2.0e-05  …
#     # meta case = "B5"
#     # meta maxlinkdim = [12, 40, 87]
#     # meta time_s = 12.3
#     # data [values]
#     # data energy = [-0.8752646412345, …]
#
# The `# data` lines repeat the columns at full precision (`write_dat` prints 8 decimals, too
# few for errors below 1e-8), in the tables `values`, `errors`, `reference` and, for references
# with error bars (FTLM), `reference_errors` (these are only in the `# data` lines).
# `read_record` gives back the method's ThermalData (with its meta) and the reference columns.
#
# pgfplots cannot use the header of such files (it skips every line starting with `#`), so
# `write_table` writes plain tables, with a first line of column names, for the figures.
# `bounded`, `coverage` and `resolution` (at the end) compare with the reference within the
# error bars: systematic estimates (purification's convergence check), standard errors
# (METTS, typicality, FTLM), and deterministic values against a reference with error bars.

# --- TOML-compatible metadata ------------------------------------------------------------------

tomlable(x::Union{AbstractString, Bool, Integer, AbstractFloat}) = x
tomlable(x::Real) = float(x)
tomlable(x::Symbol) = string(x)
tomlable(::Nothing) = "nothing"
tomlable(x::AbstractVector) = [tomlable(v) for v in x]
tomlable(x::Tuple) = [tomlable(v) for v in x]
tomlable(x::AbstractDict) = Dict{String, Any}(string(k) => tomlable(v) for (k, v) in x)
tomlable(x::NamedTuple) = Dict{String, Any}(string(k) => tomlable(v) for (k, v) in pairs(x))
tomlable(x) = string(x)

"""    toml_lines(prefix, dict) -> Vector{String}

`dict` as TOML, one `prefix …` comment line per TOML line."""
function toml_lines(prefix::AbstractString, d::AbstractDict)
    buf = IOBuffer()
    TOML.print(buf, tomlable(d); sorted = true)
    return [prefix * " " * l for l in split(String(take!(buf)), '\n') if !isempty(strip(l))]
end

"""    distinct_reference(td, ref) -> ref

`ref`, or a copy labelled `<label>ref` if it has the label of `td` (ED against an ED reference):
otherwise the file would have two columns `energy_ED`, and `read_record` could not tell the
method's from the reference's."""
distinct_reference(td::ThermalData, ref) =
    (ref === nothing || ref.label != td.label) ? ref : (r = deepcopy(ref); r.label *= "ref"; r)

# The index of β in the β grid of `ref` (nothing if absent), up to the roundoff of β grids.
_refindex(ref, β) = findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas)

"""
    write_record(path, td; reference = nothing, meta = Dict())

`write_dat(path, td; reference)`, then `td.meta` (merged with `meta`) as `# meta` lines and the
columns at full precision as `# data` lines (with the reference's error bars, if it has any).
Creates the directory of `path` if needed."""
function write_record(
        path::AbstractString, td::ThermalData; reference = nothing, meta = Dict{String, Any}()
    )
    isempty(dirname(path)) || mkpath(dirname(path))
    reference = distinct_reference(td, reference)
    open(path, "w") do io
        write_dat(io, td; reference)
        foreach(l -> println(io, l), toml_lines("# meta", merge(Dict{String, Any}(td.meta), meta)))
        rows = reference === nothing ? collect(eachindex(td.betas)) :
            [i for (i, β) in enumerate(td.betas) if _refindex(reference, β) !== nothing]
        length(rows) == length(td.betas) || return          # rows were dropped: no exact block
        data = Dict{String, Any}("values" => Dict(n => td[n] for n in td.names),
            "errors" => Dict(n => e for (n, e) in td.errors))
        if reference !== nothing
            k = [_refindex(reference, β) for β in td.betas]
            data["reference"] = Dict(n => reference[n][k] for n in td.names if haskey(reference, n))
            σref = Dict(n => e[k] for (n, e) in reference.errors if n in td.names)
            isempty(σref) || (data["reference_errors"] = σref)
        end
        foreach(l -> println(io, l), toml_lines("# data", data))
    end
    return path
end

# --- reading ------------------------------------------------------------------------------------

_isdata(l) = !isempty(strip(l)) && !startswith(lstrip(l), "#")

"""
    read_record(path) -> (td, ref)

Read a file written by `write_dat` (or `write_record`): `td` is the main `ThermalData` (columns,
error bars, and the `# meta` entries in `td.meta`), `ref` the reference columns, with their error
bars if the record has them (`nothing` if there is no reference). Only the first block of data
rows is read."""
function read_record(path::AbstractString)
    lines = readlines(path)
    first_data = findfirst(_isdata, lines)
    first_data === nothing && throw(ArgumentError("$path: no data rows"))
    hline = findlast(
        l -> startswith(lstrip(l), "#") && occursin(r"\bbeta\b", l), lines[1:(first_data - 1)]
    )
    hline === nothing && throw(ArgumentError("$path: no header line with `beta` before the data"))
    cols = split(lstrip(lines[hline], ['#', ' ']))
    (length(cols) ≥ 2 && cols[1] == "beta" && cols[2] == "T") ||
        throw(ArgumentError("$path: the header must start with `beta T`"))
    last_data = something(findnext(!_isdata, lines, first_data), length(lines) + 1) - 1
    rows = [parse.(Float64, split(l)) for l in lines[first_data:last_data]]
    all(r -> length(r) == length(cols), rows) ||
        throw(ArgumentError("$path: rows and header differ in length"))
    data = [[r[c] for r in rows] for c in eachindex(cols)]

    # labels from the title line "# purif vs ED: …", or from the first column (energy_<label>)
    m = match(r"^#\s*(\S+?)(?:\s+vs\s+(\S+?))?:", lines[1])
    label = m === nothing ? split(cols[3], '_')[end] : String(m[1])
    reflabel = (m === nothing || m[2] === nothing) ? nothing : String(m[2])

    meta = Dict{String, Any}()
    mlines = [l[8:end] for l in lines if startswith(l, "# meta ")]
    isempty(mlines) || merge!(meta, TOML.parse(join(mlines, "\n")))
    dlines = [l[8:end] for l in lines if startswith(l, "# data ")]
    exact = isempty(dlines) ? Dict{String, Any}() : TOML.parse(join(dlines, "\n"))
    full(table, name, v) = Float64.(get(get(exact, table, Dict()), name, v))
    td = ThermalData(label, data[1]; meta)
    ref = reflabel === nothing ? nothing : ThermalData(reflabel, data[1])
    previous = ""
    for c in 3:length(cols)
        name = cols[c]
        if endswith(name, "_" * label)
            base = name[1:(end - length(label) - 1)]
            if base == "d" * previous                     # error bar of the previous column
                td.errors[previous] = full("errors", previous, data[c])
            else
                setcolumn!(td, base, full("values", base, data[c]))
                previous = base
            end
        elseif reflabel !== nothing && endswith(name, "_" * reflabel)
            base = name[1:(end - length(reflabel) - 1)]
            setcolumn!(ref, base, full("reference", base, data[c]))
        else
            @warn "$path: column $name has neither label $label nor $reflabel; skipped"
        end
    end
    if ref !== nothing
        for (name, e) in get(exact, "reference_errors", Dict())
            haskey(ref, name) && (ref.errors[name] = Float64.(e))
        end
    end
    return td, ref
end

# --- pgfplots tables ----------------------------------------------------------------------------

_tabfmt(x::Real) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : @sprintf("%.10g", x)

"""
    write_table(path, names, columns; comments = String[])

A whitespace-separated table for pgfplots: optional `# comment` lines, one line of column
names, then the rows (`nan` for missing values, which pgfplots skips)."""
function write_table(path::AbstractString, names::AbstractVector{<:AbstractString},
        columns::AbstractVector; comments = String[])
    length(names) == length(columns) || throw(DimensionMismatch("names and columns"))
    n = isempty(columns) ? 0 : length(first(columns))
    all(c -> length(c) == n, columns) ||
        throw(DimensionMismatch("columns of $path have different lengths"))
    isempty(dirname(path)) || mkpath(dirname(path))
    open(path, "w") do io
        foreach(c -> println(io, "# ", c), comments)
        println(io, join(names, " "))
        for i in 1:n
            println(io, join((_tabfmt(c[i]) for c in columns), " "))
        end
    end
    return path
end

# Error bars below this are roundoff (FTLM gives σ ~ 1e-31 for sz ≡ 0): such points count as exact.
const ROUNDOFF_ERROR = 1.0e-14

"""    systematic_errors(td) -> Bool

Whether the error bars of `td` are a systematic error estimate, i.e. an estimated bound on
`|x - x_exact|` (purification's `convergence_check`: step + truncation estimate, marked by
`meta["errors"] = "systematic error estimate: …"`), rather than standard errors (METTS,
typicality, FTLM). Systematic estimates are tested by [`bounded`](@ref), standard errors by
[`coverage`](@ref)."""
systematic_errors(td::ThermalData) = startswith(string(get(td.meta, "errors", "")), "systematic")

"""
    bounded(td, ref) -> (fraction, npoints) or nothing

Test of systematic error estimates (see [`systematic_errors`](@ref)): the fraction of the
(β, column) points with an estimate `dx` for which `|x - x_ref| ≤ dx + 2σ_ref + slack`
(`σ_ref`: error bar of the reference, 0 if exact; `slack`: 1e-12, or half of
`meta["resolution"]` for values imported from a file with fewer digits). Should be 100 %.
`nothing` if `td` has no systematic estimates or there is no reference."""
function bounded(td::ThermalData, ref)
    (ref === nothing || !systematic_errors(td)) && return nothing
    slack = max(1.0e-12, Float64(get(td.meta, "resolution", 0.0)) / 2)
    hits, n = 0, 0
    for (name, dx) in td.errors
        haskey(ref, name) || continue
        σref = get(ref.errors, name, nothing)
        for (i, β) in enumerate(td.betas)
            j = _refindex(ref, β)
            j === nothing && continue
            n += 1
            allowed = dx[i] + (σref === nothing ? 0.0 : 2 * σref[j]) + slack
            hits += abs(td[name][i] - ref[name][j]) ≤ allowed
        end
    end
    return n == 0 ? nothing : (hits / n, n)
end

"""
    coverage(td, ref, k) -> (fraction, npoints) or nothing

Test of the error bars of `td` (METTS, typicality, FTLM): the fraction of the (β, column) points
with an error bar `σ > 0` for which `|x - x_ref| < k √(σ² + σ_ref²)`, with `σ_ref` the error bar
of the reference (0 if exact): about 68 % for `k = 1` and 95 % for `k = 2` if the error bars are
right. Columns without error bars, and roundoff-sized σ ≤ `ROUNDOFF_ERROR`, are skipped:
`nothing` if no point is left (deterministic methods: see `resolution`), and for systematic
error estimates (see `bounded`)."""
function coverage(td::ThermalData, ref, k::Real)
    (ref === nothing || systematic_errors(td)) && return nothing
    hits, n = 0, 0
    for (name, σ) in td.errors
        haskey(ref, name) || continue
        σref = get(ref.errors, name, nothing)
        for (i, β) in enumerate(td.betas)
            j = _refindex(ref, β)
            (j === nothing || !(σ[i] > ROUNDOFF_ERROR)) && continue
            n += 1
            σtotal = σref === nothing ? σ[i] : hypot(σ[i], σref[j])
            hits += abs(td[name][i] - ref[name][j]) < k * σtotal
        end
    end
    return n == 0 ? nothing : (hits / n, n)
end

"""
    resolution(td, ref; k = 2) -> (nbelow, npoints, floor) or nothing

For the columns of `td` without error bars (purification, XTRG, ED) and a reference with error
bars (FTLM: W3, W4): of the `npoints` (β, column) points with `σ_ref > ROUNDOFF_ERROR`, `nbelow`
have `|x - x_ref| < k σ_ref`, a deviation the reference cannot resolve (neither an error nor an
agreement). `floor`: column => largest `k σ_ref` over β. `nothing` if there are no such points."""
function resolution(td::ThermalData, ref; k::Real = 2)
    ref === nothing && return nothing
    nbelow, n, floor = 0, 0, Pair{String, Float64}[]
    for name in td.names
        (haskey(td.errors, name) || !haskey(ref, name) || !haskey(ref.errors, name)) && continue
        f = 0.0
        for (i, β) in enumerate(td.betas)
            j = _refindex(ref, β)
            (j === nothing || !(ref.errors[name][j] > ROUNDOFF_ERROR)) && continue
            n += 1
            nbelow += abs(td[name][i] - ref[name][j]) < k * ref.errors[name][j]
            f = max(f, k * ref.errors[name][j])
        end
        f > 0 && push!(floor, name => f)
    end
    return n == 0 ? nothing : (nbelow, n, floor)
end

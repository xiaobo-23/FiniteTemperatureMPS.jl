# crosscheck.jl — checks across files (included by export_hdf5.jl, run after all sources are collected).
#
# benchmarks/collect.jl derives tables from the records in benchmarks/results and data/reference.
# Each derived table is recomputed here from the exported record runs, with the formulas of
# collect.jl and scripts/datfiles.jl, and compared value by value:
#   - the copies of records in benchmarks/plots/data (verified, then listed as consumed, not exported);
#   - benchmarks/results/summary.txt (every field of every line, as formatted strings);
#   - the z-score, scan, Richardson and width_reference tables (exported, with links to the records).
# It also runs the POSTCHECKS registered by tables.jl, compares FTLM with full ED for the 4 × 4
# cylinder, checks that every file named in derived_from exists, and fills the cross-references
# h5_path and system.

const ROUNDOFF_ERROR = 1.0e-14                      # scripts/datfiles.jl: error bars below are roundoff
const STANDARD_COLUMNS = ("energy", "specific_heat", "entropy", "lnZ")   # benchmarks/collect.jl
const WIDTH_BETAS = [0.5, 1.0, 2.0, 4.0]            # benchmarks/cases.jl: β of the width cases W1–W4

"HDF5 path of the group of a run."
h5path(r::Run) = r.system == "summary" ? "/summary/" * r.name : "/" * join((r.system, r.collection, r.name), "/")

# ------------------------------------------------------------------------------------------------
# Record runs as collect.jl sees them (td = values and error bars, ref = reference columns)
# ------------------------------------------------------------------------------------------------

"Observables of a record run in file order (its datasets except beta, T, X_err, X_ref, X_ref_err)."
bases(r::Run) = [d[1] for d in r.datasets[3:end] if !endswith(d[1], "_err") && !endswith(d[1], "_ref")]
nbeta(r::Run) = length(dataset(r, "beta"))
hasref(r::Run) = !isempty(r.attrs["reference_label"])
errbars(r::Run, X) = hasdataset(r, X * "_err") ? dataset(r, X * "_err") : nothing
refvals(r::Run, X) = hasdataset(r, X * "_ref") ? dataset(r, X * "_ref") : fill(NaN, nbeta(r))
referrs(r::Run, X) = hasdataset(r, X * "_ref_err") ? dataset(r, X * "_ref_err") : zeros(nbeta(r))
errvec(r::Run, X) = abs.(dataset(r, X) .- refvals(r, X))
systematic(r::Run) = startswith(string(get(r.meta, "errors", "")), "systematic")
nanmax(v) = (w = filter(!isnan, v); isempty(w) ? NaN : maximum(w))
lastval(v) = v isa AbstractVector && !isempty(v) ? Float64(v[end]) : v isa Real ? Float64(v) : NaN
maxval(v) = v isa AbstractVector && !isempty(v) ? Float64(maximum(v)) : v isa Real ? Float64(v) : NaN
zscores(x, σ, r, σr) = [(s = hypot(a, b)) > ROUNDOFF_ERROR ? (xi - ri) / s : NaN for (xi, a, ri, b) in zip(x, σ, r, σr)]
matchbeta(β, betas) = findfirst(b -> isapprox(b, β; atol = 1.0e-10), betas)

"`bounded` (scripts/datfiles.jl): fraction of points with |X − X_ref| ≤ dX + 2σ_ref + slack."
function bounded_fraction(r::Run)
    (!hasref(r) || !systematic(r)) && return nothing
    slack = max(1.0e-12, Float64(get(r.meta, "resolution", 0.0)) / 2)
    hits, n = 0, 0
    for X in bases(r)
        (dx = errbars(r, X)) === nothing && continue
        hasdataset(r, X * "_ref") || continue
        x, xr, σr = dataset(r, X), dataset(r, X * "_ref"), referrs(r, X)
        for i in eachindex(x)
            n += 1
            hits += abs(x[i] - xr[i]) ≤ dx[i] + 2 * σr[i] + slack
        end
    end
    return n == 0 ? nothing : (hits / n, n)
end

"`coverage` (scripts/datfiles.jl): fraction of points with σ > roundoff and |X − X_ref| < k √(σ² + σ_ref²)."
function coverage_fraction(r::Run, k)
    (!hasref(r) || systematic(r)) && return nothing
    hits, n = 0, 0
    for X in bases(r)
        (σ = errbars(r, X)) === nothing && continue
        hasdataset(r, X * "_ref") || continue
        x, xr, σr = dataset(r, X), dataset(r, X * "_ref"), referrs(r, X)
        for i in eachindex(x)
            σ[i] > ROUNDOFF_ERROR || continue
            n += 1
            hits += abs(x[i] - xr[i]) < k * hypot(σ[i], σr[i])
        end
    end
    return n == 0 ? nothing : (hits / n, n)
end

"`resolution` (scripts/datfiles.jl): columns without error bars vs σ_ref > roundoff: (nbelow, npoints)."
function resolution_count(r::Run; k = 2)
    hasref(r) || return nothing
    nbelow, n = 0, 0
    for X in bases(r)
        (errbars(r, X) !== nothing || !hasdataset(r, X * "_ref") || !hasdataset(r, X * "_ref_err")) && continue
        x, xr, σr = dataset(r, X), dataset(r, X * "_ref"), dataset(r, X * "_ref_err")
        for i in eachindex(x)
            σr[i] > ROUNDOFF_ERROR || continue
            n += 1
            nbelow += abs(x[i] - xr[i]) < k * σr[i]
        end
    end
    return n == 0 ? nothing : (nbelow, n)
end

"`harmonize_meta!` + `perbeta_meta` (benchmarks/collect.jl): the per-β meta columns of a record copy."
function perbeta_meta(r::Run)
    m, n = deepcopy(r.meta), nbeta(r)
    percolumn(d) = [Float64.(v) for v in values(d) if v isa AbstractVector && length(v) == n]
    largest(d) = [nanmax([v[i] for v in percolumn(d)]) for i in 1:n]
    if get(m, "tau_int", nothing) isa AbstractDict
        m["tau_int_columns"] = m["tau_int"]
        m["tau_int"] = largest(m["tau_int_columns"])
    end
    get(m, "Rhat", nothing) isa AbstractDict && !haskey(m, "Rhat_max") && (m["Rhat_max"] = largest(m["Rhat"]))
    cols = Pair{String, Vector{Float64}}[]
    isreal(v) = v isa AbstractVector && length(v) == n && all(x -> x isa Real, v)
    for key in sort!(collect(keys(m)))
        v = m[key]
        if isreal(v)
            push!(cols, key => Float64.(v))
        elseif v isa AbstractDict
            for (k2, w) in sort!(collect(v); by = first)
                isreal(w) && push!(cols, "$(key)_$(k2)" => Float64.(w))
            end
        end
    end
    return cols
end

"""
`richardson(coarse, fine; ratio)` (src/core/thermal_data.jl) for column X: the indices i of the fine
β values that the coarse run also has, X_rich = X_fine + (X_fine − X_coarse)/(ratio² − 1) there, and
the correction X_rich − X_fine."""
function richardson_column(coarse::Run, fine::Run, X, ratio)
    rp = float(ratio)^2
    bc = dataset(coarse, "beta")
    idx = [(i, k) for (i, k) in enumerate(matchbeta(β, bc) for β in dataset(fine, "beta")) if k !== nothing]
    xf = [dataset(fine, X)[i] for (i, _) in idx]
    xc = [dataset(coarse, X)[k] for (_, k) in idx]
    c = (xf .- xc) ./ (rp - 1)
    return first.(idx), last.(idx), xf .+ c, c
end

# ------------------------------------------------------------------------------------------------
# Comparing a table with its recomputation
# ------------------------------------------------------------------------------------------------

"""
Compare table columns (`names`, `cols`) with the recomputed `expected` (name => values): the same
column names in the same order; `beta` within 5e-5 of the record's β (collect.jl prints the record's
printed β); `T` = 1/beta; all other values within rtol 1e-9 (the tables print %.10g) or atol 1e-13
(differences of O(1) numbers recomputed in another operation order); NaN where the table has `nan`."""
function compare_table(src, names, cols, expected)
    names == first.(expected) || fail(src, ": columns differ from the recomputed ones\n  table:      ",
        join(names, " "), "\n  recomputed: ", join(first.(expected), " "))
    for (j, (n, e)) in enumerate(expected)
        c = Float64.(cols[j])
        length(c) == length(e) || fail(src, ": column ", n, " has ", length(c), " rows, recomputed ", length(e))
        ok = n == "beta" ? allclose(c, e; atol = 5.0e-5) :
            n == "T" ? allclose(c, 1 ./ Float64.(cols[findfirst(==("beta"), names)]); rtol = 1.0e-9) :
            allclose(c, e; rtol = 1.0e-9, atol = 1.0e-13)
        if !ok
            i = findfirst(k -> !close_to(c[k], e[k]; rtol = 1.0e-9, atol = n == "beta" ? 5.0e-5 : 1.0e-13), eachindex(c))
            fail(src, ": column ", n, " differs from the recomputation", i === nothing ? "" : " at row $i: $(c[i]) vs $(e[i])")
        end
    end
    return nothing
end

"The data columns of a table run (the first datasets, one per source column)."
function table_columns(r::Run)
    names = r.attrs["columns_original"]
    all(j -> r.datasets[j][4] == names[j], eachindex(names)) || fail(r.source, ": datasets out of column order")
    return names, [r.datasets[j][2] for j in eachindex(names)]
end

"Mark `src` as a copy of an excluded record, or fail if `record` was not collected at all."
function excluded_copy!(src, record)
    k = findfirst(e -> e[1] == record, EXCLUDED)
    k === nothing && fail(src, ": its record ", record, " was neither exported nor excluded")
    push!(EXCLUDED, (src, "copy of $record, which is excluded: " * EXCLUDED[k][2]))
    return nothing
end

"""
Meta keys of records changed after benchmarks/collect.jl last wrote benchmarks/plots/data, with the
rule that defines the new value. `nsamples_per_chain` of the METTS records (benchmarks/results/
B*_metts.dat) was a number and became the per-β list nsamples ÷ nchains (data unchanged), so the
older copies lack its per-β column. A copy may lack only these columns, and only if the record's
value follows the rule; every other column must still be identical."""
const PATCHED_META = Dict("nsamples_per_chain" => m -> Int.(m["nsamples"]) .÷ Int(m["nchains"]))

"Copies verified without a column of PATCHED_META: (copy, record, keys)."
const PATCHED_COPIES = Tuple{String, String, Vector{String}}[]

"""
    verify_copy(src, kind, record, names, cols, comments, bysource)

A table of benchmarks/plots/data recomputed from its record (`record_table` or `reference_table` of
benchmarks/collect.jl, `kind` :run or :reference) and compared column by column, comments included.
Verified copies are listed as consumed (their data are in the record's run); copies of excluded
records are excluded."""
function verify_copy(src, kind, record, names, cols, comments, bysource)
    r = get(bysource, record, nothing)
    r === nothing && return excluded_copy!(src, record)
    β, m = dataset(r, "beta"), r.meta
    method = string(get(m, "method", r.attrs["label"]))
    expected_comments = kind === :run ?
        [string(get(m, "case", "?"), ": ", get(m, "model", ""), " ", get(m, "ensemble", "")), "method: " * method,
            "reference: " * string(get(m, "reference_source", "none"))] :
        [string(get(m, "case", ""), " reference (", record, "): ", get(m, "model", ""), " ", get(m, "ensemble", ""), " ", method)]
    comments == expected_comments || fail(src, ": comments ", comments, " ≠ the ones collect.jl writes for ", record,
        ": ", expected_comments)
    expected = Pair{String, Vector{Float64}}["beta" => β, "T" => 1 ./ β]
    patched = String[]
    if kind === :run
        for X in bases(r)
            x, σ, xr, σr = dataset(r, X), something(errbars(r, X), zeros(length(β))), refvals(r, X), referrs(r, X)
            append!(expected, ["$X" => x, "d$X" => σ, "$(X)_ref" => xr, "d$(X)_ref" => σr, "err_$X" => abs.(x .- xr),
                "z_$X" => zscores(x, σ, xr, σr)])
        end
        for X in STANDARD_COLUMNS
            X in bases(r) && continue
            nanv = fill(NaN, length(β))
            append!(expected, ["$X" => nanv, "d$X" => nanv, "$(X)_ref" => refvals(r, X), "d$(X)_ref" => referrs(r, X),
                "err_$X" => nanv, "z_$X" => nanv])
        end
        meta = perbeta_meta(r)
        patched = [k for (k, _) in meta if haskey(PATCHED_META, k) && !(k in names)]
        for k in patched
            m[k] == PATCHED_META[k](m) || fail(record, ": meta ", k, " = ", m[k], " does not follow its patch rule")
        end
        append!(expected, filter(p -> !(first(p) in patched), meta))
        isempty(patched) || push!(PATCHED_COPIES, (src, record, patched))
    else
        for X in bases(r)
            push!(expected, X => dataset(r, X))
            (σ = errbars(r, X)) === nothing || push!(expected, "d$X" => σ)
        end
    end
    compare_table(src, names, cols, expected)
    push!(CONSUMED, (src, "verified copy of " * record * (isempty(patched) ? "" :
        " (written before the meta key(s) $(join(patched, ", ")) of the record were patched; lacks only those per-β columns)")))
    return nothing
end

# ------------------------------------------------------------------------------------------------
# Derived tables that are exported: recomputed, then linked to their records
# ------------------------------------------------------------------------------------------------

"The record run of `path`, or `nothing` if the record was excluded (its model is not exported)."
function record_or_excluded(src, path, bysource)
    r = get(bysource, path, nothing)
    r === nothing && !any(e -> e[1] == path, EXCLUDED) && fail(src, ": no record ", path)
    return r
end

"""
benchmarks/results/summary.txt: every field of every line is recomputed from the record with
`summary_line` (benchmarks/collect.jl) and formatted as printed (%.1f, %.1e, %d, the check and
unres strings, the method); fills h5_path."""
function check_summary(r::Run, bysource)
    src = r.source
    runs = dataset(r, "run")
    files = sort(filter(endswith(".dat"), readdir(joinpath(ROOT, "benchmarks", "results"))))   # as collect.jl
    expected_runs = [f[1:(end - 4)] for f in files if !endswith(f[1:(end - 4)], "_reference")]
    runs == expected_runs || fail(src, ": the runs are not the records of benchmarks/results")
    f1(x) = @sprintf("%.1f", x)
    e1(x) = @sprintf("%.1e", x)
    h5, nchecked = fill("", length(runs)), 0
    for (i, run) in enumerate(runs)
        rec = record_or_excluded(src, "benchmarks/results/$run.dat", bysource)
        rec === nothing && continue
        h5[i] = h5path(rec)
        m, names = rec.meta, bases(rec)
        errs = hasref(rec) ? [nanmax(errvec(rec, X)) for X in names] : Float64[]
        ke = findfirst(==("energy"), names)
        !isempty(errs) && ke === nothing && fail(src, ": ", run, " has a reference but no energy")
        erre, errall = isempty(errs) ? (NaN, NaN) : (errs[ke], nanmax(errs))
        floorE = "energy" in names ? 2 * maximum(referrs(rec, "energy")) : 0.0
        b, c, u = bounded_fraction(rec), coverage_fraction(rec, 2), resolution_count(rec)
        conv = all(==(true), vcat(get(m, "converged", true)))
        check = b !== nothing ? @sprintf("≤dX %.0f%%/%d", 100 * b[1], b[2]) :
            c !== nothing ? @sprintf("2σ %.0f%%/%d", 100 * c[1], c[2]) * (conv ? "" : "*") : ""
        got(n) = dataset(r, n)[i]
        fields = [("time_s", f1(lastval(get(m, "time_s", NaN))), f1(got("time_s"))),
            ("chi", string(round(Int, maxval(get(m, "maxlinkdim", 0)))), string(round(Int, got("chi")))),
            ("truncerr", e1(lastval(get(m, "truncerr", NaN))), e1(got("truncerr"))),
            ("err_E", e1(erre), e1(got("err_energy"))),
            ("floor_E", floorE > 0 ? e1(floorE) : "", isnan(got("floor_energy")) ? "" : e1(got("floor_energy"))),
            ("err_max", e1(errall), e1(got("err_max"))), ("check", check, got("check")),
            ("unres", u === nothing ? "" : @sprintf("%d/%d", u[1], u[2]), got("unres")),
            ("method", string(get(m, "method", "")), got("method"))]
        for (n, want, have) in fields
            want == have || fail(src, ": ", run, " ", n, " = ", repr(have), ", recomputed ", repr(want))
        end
        nchecked += 1
    end
    setdataset!(r, "h5_path", h5)
    passed!("$src: every field of the $nchecked lines of exported records equals summary_line (benchmarks/collect.jl) " *
        "recomputed from the record and formatted as printed ($(length(runs) - nchecked) lines of excluded records not checked)")
end

"Record runs of benchmarks/results that benchmarks/collect.jl reads (the *_reference.dat caches excluded)."
benchmark_records(bysource) = [x for (s, x) in bysource if startswith(s, "benchmarks/results/") && !endswith(s, "_reference.dat")]

"""
zscores_<method>.txt: every z and flag recomputed from the records (z printed with %.6g); every
finite z of the records listed exactly once; the cases are all untagged, unscanned runs of this
method with standard errors (as grouped by collect.jl); fills h5_path."""
function check_zscores(r::Run, bysource)
    src, method = r.source, r.name[9:end]
    case, beta, column, z, flagged = (dataset(r, n) for n in ("case", "beta", "column", "z", "flagged"))
    expected_cases = sort([string(get(x.meta, "case", "?")) for x in benchmark_records(bysource)
                           if !haskey(x.meta, "scan_key") && isempty(string(get(x.meta, "tag", ""))) &&
                              coverage_fraction(x, 2) !== nothing && string(get(x.meta, "run_name", x.attrs["label"])) == method])
    sort(filter(c -> haskey(bysource, "benchmarks/results/$(c)_$method.dat"), unique(case))) == expected_cases ||
        fail(src, ": the cases are not the runs of ", method, " with standard errors: ", expected_cases)
    h5, seen, nskip = fill("", length(case)), Set{Tuple{String, Int, String}}(), 0
    for i in eachindex(case)
        rec = record_or_excluded(src, "benchmarks/results/$(case[i])_$method.dat", bysource)
        rec === nothing && (nskip += 1; continue)
        h5[i] = h5path(rec)
        k = findfirst(b -> isapprox(b, beta[i]; rtol = 1.0e-5), dataset(rec, "beta"))
        X = column[i]
        (k === nothing || errbars(rec, X) === nothing) && fail(src, ": row ", i, " is not a point of ", case[i], "_", method)
        zk = zscores(dataset(rec, X), errbars(rec, X), refvals(rec, X), referrs(rec, X))[k]
        close_to(z[i], zk; rtol = 1.0e-5, atol = 1.0e-12) || fail(src, ": row ", i, ": z = ", z[i], ", recomputed ", zk)
        conv = get(rec.meta, "converged", true)
        flagged[i] == (conv isa AbstractVector ? conv[k] == false : conv == false) || fail(src, ": row ", i, ": flag")
        (case[i], k, X) in seen && fail(src, ": row ", i, " repeats a point")
        push!(seen, (case[i], k, X))
    end
    for c in unique(case)
        rec = get(bysource, "benchmarks/results/$(c)_$method.dat", nothing)
        rec === nothing && continue
        for X in bases(rec)
            (σ = errbars(rec, X)) === nothing && continue
            zs = zscores(dataset(rec, X), σ, refvals(rec, X), referrs(rec, X))
            all(k -> isnan(zs[k]) || (c, k, X) in seen, eachindex(zs)) || fail(src, ": a finite z of ", c, " ", X, " is missing")
        end
    end
    setdataset!(r, "h5_path", h5)
    passed!("$src: the $(length(seen)) z-scores and flags of exported records are recomputed from the records " *
        "(rtol 1e-5), and every finite z of these records is listed once ($nskip rows of excluded records not checked)")
end

"The family of a scan run: the --tag given with --scan, without the appended <key><value> (collect.jl)."
function scan_family(meta)
    tag, key = string(get(meta, "tag", "")), string(meta["scan_key"])
    i = findlast(key, tag)
    return i === nothing ? tag : rstrip(tag[1:(first(i) - 1)], '_')
end

"""
<case>_<name>_scan_<key>.txt: `scan_table` (benchmarks/collect.jl) recomputed from the scan's
records, which are regrouped from their meta data as collect.jl does (case, run_name, family, key)."""
function check_scan(r::Run, bysource)
    src, key = r.source, r.attrs["scan_key"]
    sm = match(r"^(.+)_scan_(\w+)\.txt$", basename(src))
    (sm !== nothing && sm[2] == key) || fail(src, ": unexpected file name")
    stem(m) = (f = scan_family(m); string(m["case"], "_", m["run_name"], isempty(f) ? "" : "_" * f))
    recs = sort!([x for x in benchmark_records(bysource)
                  if string(get(x.meta, "scan_key", "")) == key && stem(x.meta) == sm[1]];
                 by = x -> Float64(x.meta["scan_value"]))
    [x.source for x in recs] == r.attrs["derived_from"][1:(end - 1)] ||
        fail(src, ": the records grouped as by collect.jl are not ", r.attrs["derived_from"][1:(end - 1)])
    v = [Float64(x.meta["scan_value"]) for x in recs]
    v == Float64.(dataset(r, key)) || fail(src, ": the rows are not the records in increasing ", key)
    best = occursin(r"beta|cutoff|tol|tau"i, key) ? recs[1] : recs[end]
    r.attrs["comments"][1] == "scan of $key; most accurate run: $key = $(best.meta["scan_value"])" ||
        fail(src, ": unexpected first comment")
    allclose(r.attrs["beta_i"], dataset(recs[1], "beta"); atol = 5.0e-5) || fail(src, ": beta_i ≠ the β of ", recs[1].source)
    h0 = Float64(best.meta["scan_value"])
    expected = Pair{String, Vector{Float64}}["value" => v, "time_s" => [lastval(get(x.meta, "time_s", NaN)) for x in recs],
        "maxlinkdim" => [maxval(get(x.meta, "maxlinkdim", NaN)) for x in recs],
        "truncerr" => [lastval(get(x.meta, "truncerr", NaN)) for x in recs]]
    stepscan = occursin(r"beta|tau"i, key) && length(recs) ≥ 2
    for X in bases(recs[1])
        all(x -> X in bases(x), recs) || continue
        errmax = [nanmax(errvec(x, X)) for x in recs]
        push!(expected, "errmax_$X" => errmax, "errlast_$X" => [errvec(x, X)[end] for x in recs],
            "diff_$X" => [dataset(x, "beta") == dataset(best, "beta") ? maximum(abs.(dataset(x, X) .- dataset(best, X))) : NaN
                          for x in recs])
        if stepscan
            i, _, xr, _ = richardson_column(recs[2], recs[1], X, v[2] / v[1])
            push!(expected, "guide_$X" => [errmax[1] * (vi / h0)^2 for vi in v],
                "errrich_$X" => [j == 1 ? nanmax(abs.(xr .- refvals(recs[1], X)[i])) : NaN for j in eachindex(recs)])
        end
        for j in 1:nbeta(recs[1])
            push!(expected, "err_$(X)_b$j" => [nbeta(x) ≥ j ? errvec(x, X)[j] : NaN for x in recs])
        end
    end
    compare_table(src, table_columns(r)..., expected)
    passed!("$src: every column equals scan_table (benchmarks/collect.jl) recomputed from its $(length(recs)) records")
end

"<case>_<name>_richardson.txt: `richardson_table` recomputed from the two finest runs of the dbeta scan."
function check_richardson(r::Run, bysource, runs)
    src = r.source
    coarse, fine = (get(bysource, f, nothing) for f in r.attrs["derived_from"][1:2])
    (coarse === nothing || fine === nothing) && fail(src, ": its records were not exported")
    scan = findfirst(s -> s.name == replace(r.name, r"_richardson$" => "_scan_dbeta"), runs)
    scan === nothing && fail(src, ": no dbeta scan for this Richardson table")
    runs[scan].attrs["derived_from"][1:2] == [fine.source, coarse.source] ||
        fail(src, ": the coarse and fine runs are not the two finest of ", runs[scan].source)
    ratio = Float64(coarse.meta["scan_value"]) / Float64(fine.meta["scan_value"])
    r.attrs["comments"][1] == "richardson(dbeta = $(coarse.meta["scan_value"]), dbeta = $(fine.meta["scan_value"])), ratio $ratio" ||
        fail(src, ": unexpected first comment")
    i0 = richardson_column(coarse, fine, "beta", ratio)[1]
    β = dataset(fine, "beta")[i0]
    expected = Pair{String, Vector{Float64}}["beta" => β, "T" => 1 ./ β]
    for X in bases(fine)
        X in bases(coarse) || continue
        i, k, xr, c = richardson_column(coarse, fine, X, ratio)
        ref = refvals(fine, X)[i]
        push!(expected, "errcoarse_$X" => abs.(dataset(coarse, X)[k] .- ref), "errfine_$X" => abs.(dataset(fine, X)[i] .- ref),
            "errrich_$X" => abs.(xr .- ref), "corr_$X" => abs.(c))
    end
    compare_table(src, table_columns(r)..., expected)
    passed!("$src: every column equals richardson_table (benchmarks/collect.jl) recomputed from $(coarse.source) and $(fine.source)")
end

"width_reference.txt: the largest energy error bar of data/reference/W<Ly>.dat at β = 0.5, 1, 2, 4; fills system."
function check_width_reference(r::Run, bysource)
    src = r.source
    r.attrs["comments"] == ["largest error bar of the reference energy per site over beta = $(join(WIDTH_BETAS, ", ")) (0: exact)"] ||
        fail(src, ": unexpected comments ", r.attrs["comments"])
    Ly, val = dataset(r, "Ly"), dataset(r, "referrmax_energy")
    sys = fill("", length(Ly))
    for (j, l) in enumerate(Ly)
        rec = get(bysource, "data/reference/W$l.dat", nothing)
        rec === nothing && fail(src, ": no record data/reference/W$l.dat")
        ks = filter(!isnothing, [matchbeta(β, dataset(rec, "beta")) for β in WIDTH_BETAS])
        e = hasdataset(rec, "energy_err") && !isempty(ks) ? maximum(dataset(rec, "energy_err")[ks]) : 0.0
        close_to(val[j], e; rtol = 1.0e-9) || fail(src, ": Ly = ", l, ": ", val[j], ", recomputed ", e)
        sys[j] = "/" * rec.system
    end
    setdataset!(r, "system", sys)
    passed!("$src: referrmax_energy equals the largest energy error bar of data/reference/W<Ly>.dat at β = 0.5, 1, 2, 4")
end

"FTLM (R random vectors) against full ED for the Heisenberg 4 × 4 cylinder: max |z| over β and observables."
function check_ftlm_vs_ed(bysource)
    f = bysource["experiments/2d/data/ref_heisenberg_ftlm_Lx4_Ly4.dat"]
    e = bysource["experiments/2d/data/ref_heisenberg_Lx4_Ly4.dat"]
    dataset(f, "beta") == dataset(e, "beta") || fail(f.source, ": another β grid than ", e.source)
    zmax, n = 0.0, 0
    for X in ("energy", "specific_heat", "entropy")
        d, σ = abs.(dataset(f, X) .- dataset(e, X)), dataset(f, X * "_err")
        all(k -> σ[k] > ROUNDOFF_ERROR || d[k] ≤ 1.0e-12, eachindex(d)) || fail(f.source, ": ", X, " deviates with zero error bar")
        zmax = max(zmax, maximum(d[k] / σ[k] for k in eachindex(d) if σ[k] > ROUNDOFF_ERROR))
        n += length(d)
    end
    zmax ≤ 5 || fail(f.source, ": FTLM deviates from full ED by ", zmax, " error bars")
    passed!(@sprintf("%s: FTLM agrees with full ED (%s) on the 4 × 4 cylinder: max |z| = %.2f over %d (β, observable) points",
        f.source, e.source, zmax, n))
end

"""
    run_crosschecks!(runs)

All checks across files, after every source has been collected: the POSTCHECKS of tables.jl
(record copies, B9 series, check_exact), the derived tables, FTLM vs ED, and derived_from."""
function run_crosschecks!(runs)
    bysource = Dict{String, Run}()
    for r in runs
        r.kind == "record" || continue
        haskey(bysource, r.source) && fail("two record runs from ", r.source)
        bysource[r.source] = r
    end
    ncons, nexcl = length(CONSUMED), length(EXCLUDED)
    for (_, check) in POSTCHECKS
        check(bysource)
    end
    ncopies = count(c -> startswith(c[2], "verified copy of "), CONSUMED[(ncons + 1):end])
    passed!("benchmarks/plots/data: $ncopies copies of records equal record_table/reference_table (benchmarks/collect.jl) " *
        "recomputed from the exported records (rtol 1e-9; comments included); $(length(EXCLUDED) - nexcl) copies of " *
        "excluded records are excluded with them")
    isempty(PATCHED_COPIES) || passed!("benchmarks/plots/data: $(length(PATCHED_COPIES)) copies (" *
        join((basename(c[1]) for c in PATCHED_COPIES), ", ") * ") predate the patch of the meta key(s) " *
        join(unique(vcat(last.(PATCHED_COPIES)...)), ", ") * " of their records and lack only that per-β column; " *
        "the records' new values follow the patch rule (nsamples ÷ nchains) and all other columns are identical")
    for r in runs
        if r.source == "benchmarks/results/summary.txt"
            check_summary(r, bysource)
        elseif startswith(r.name, "zscores_")
            check_zscores(r, bysource)
        elseif haskey(r.attrs, "scan_key")
            check_scan(r, bysource)
        elseif endswith(r.name, "_richardson")
            check_richardson(r, bysource, runs)
        elseif r.name == "width_reference"
            check_width_reference(r, bysource)
        end
    end
    check_ftlm_vs_ed(bysource)
    for r in runs, p in r.attrs["derived_from"]
        isfile(joinpath(ROOT, first(split(p, " (")))) || fail(r.source, ": derived_from names a missing file ", p)
    end
    passed!("every file named in a derived_from attribute exists")
    return bysource
end

# @@END-CROSSCHECK@@

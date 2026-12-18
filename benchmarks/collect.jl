# Post-process benchmarks/results/*.dat into tables for the figures (benchmarks/plots/data/)
# and a one-line-per-run summary (benchmarks/results/summary.txt). No simulation: seconds.
#
#   julia --project=. benchmarks/collect.jl
#
# Tables for pgfplots (first line = column names, `nan` = missing value):
#
#   <case>_<name>[_<tag>].txt     one row per β of a run: beta T, then for every column X
#                                 X dX X_ref dX_ref err_X z_X
#                                   X, dX      value and error bar (0 if none): a standard error
#                                              (METTS, typicality), or a systematic error
#                                              estimate (purification convergence check; meta
#                                              "errors" = "systematic …": |err_X| ≤ dX expected)
#                                   X_ref      reference value
#                                   dX_ref     its standard error (0 if exact; FTLM for W3, W4:
#                                              an err_X below ~2 dX_ref is not resolved)
#                                   err_X      |X - X_ref|
#                                   z_X        (X - X_ref)/sqrt(dX^2 + dX_ref^2), nan if both are 0
#                                              (or below 1e-14, roundoff such as sz of FTLM);
#                                              systematic estimates: |z_X| ≤ 1 means covered
#                                 (the standard columns energy specific_heat entropy lnZ are
#                                 always present, `nan` if the run lacks them),
#                                 and per-β diagnostics found in the meta data
#                                 (maxlinkdim, truncerr, tau_int, ess, Rhat_max,
#                                 tau_int_columns_X, Rhat_X, …; see `harmonize_meta!`)
#   <case>_reference.txt          reference curve: beta T X [dX] …, from data/reference/<case>.dat
#                                 (dX: the FTLM error bars of W3, W4), else from the harness's
#                                 results/<case>_reference.dat (dense β grid)
#   <case>_<name>[_<tag>]_scan_<key>.txt
#                                 one row per value of a `--scan=key:… [--tag=<tag>]` run
#                                 (runs with different tags are different scans):
#                                 value time_s maxlinkdim truncerr, and for every column X
#                                 errmax_X   max over β of |X - X_ref|
#                                 errlast_X  |X - X_ref| at the largest β
#                                 diff_X     max over β of |X - X_best|, the change relative to
#                                            the most accurate run of the scan (smallest dbeta,
#                                            cutoff; largest maxdim, nsamples, …)
#                                 err_X_b<i> |X - X_ref| at β_i (listed in a comment line)
#   <case>_<name>[_<tag>]_richardson.txt
#                                 dbeta scans: per β, |error| of the two finest runs and of
#                                 richardson(coarse, fine), and the estimated remaining error
#   width_<name>.txt              the width family W1–W4 (untagged runs): Ly L time_s wall_s
#                                 maxlinkdim truncerr energy_last errmax_energy referrmax_energy
#                                 (largest dX_ref of the energy over β: 0 for the exact W1, W2;
#                                 errmax_energy below ~2 referrmax_energy is not resolved)
#   width_reference.txt           Ly referrmax_energy of data/reference/W<Ly>.dat at the β of
#                                 the width family (for the figures, independent of the runs)
#   zscores_<name>.txt            methods with standard errors (METTS, typicality; untagged runs):
#                                 one row per (case, β, column) with a reference: icase x beta z
#                                 flagged kind column (x = case position + β offset; kind 0
#                                 energy, 1 specific heat, 2 other; flagged = meta converged
#                                 false); zscores_<name>_cases.txt: the case ids (x tick labels)

const BENCH = @__DIR__
const ROOT = normpath(joinpath(BENCH, ".."))
include(joinpath(ROOT, "scripts", "load.jl"))
include(joinpath(BENCH, "cases.jl"))

const RESULTS = joinpath(BENCH, "results")
const DATA = joinpath(BENCH, "plots", "data")

const STANDARD_COLUMNS = ("energy", "specific_heat", "entropy", "lnZ")

matchβ(β, betas) = findfirst(b -> isapprox(b, β; atol = 1.0e-10), betas)

"Reference value of column `name` at every β of `td` (NaN where missing)."
function refvalues(td, ref, name)
    (ref === nothing || !haskey(ref, name)) && return fill(NaN, length(td.betas))
    return [(k = matchβ(β, ref.betas)) === nothing ? NaN : ref[name][k] for β in td.betas]
end

"Error bar of the reference for column `name` at every β of `td` (0 where it has none: exact)."
referrors(td, ref, name) = (ref === nothing || !haskey(ref.errors, name)) ? zeros(length(td.betas)) :
    [(k = matchβ(β, ref.betas)) === nothing ? 0.0 : ref.errors[name][k] for β in td.betas]

"z = (x - r)/√(σ² + σ_ref²) per β; NaN where both error bars are 0 (or roundoff)."
zscores(x, σ, r, σr) = [(s = hypot(a, b)) > ROUNDOFF_ERROR ? (xi - ri) / s : NaN for (xi, a, ri, b) in zip(x, σ, r, σr)]

"""
    harmonize_meta!(td) -> td

One layout for the Markov-chain diagnostics (DESIGN.md §2, METTS and typicality): `tau_int` and
`Rhat_max` per β (largest over the columns), `tau_int_columns` and `Rhat` per column. Older
typicality records have `tau_int` per column and no `Rhat_max`: converted here."""
function harmonize_meta!(td)
    m, n = td.meta, length(td.betas)
    percolumn(d) = [Float64.(v) for v in values(d) if v isa AbstractVector && length(v) == n]
    largest(d) = [nanmax([v[i] for v in percolumn(d)]) for i in 1:n]
    if get(m, "tau_int", nothing) isa AbstractDict
        m["tau_int_columns"] = m["tau_int"]
        m["tau_int"] = largest(m["tau_int_columns"])
    end
    get(m, "Rhat", nothing) isa AbstractDict && !haskey(m, "Rhat_max") && (m["Rhat_max"] = largest(m["Rhat"]))
    return td
end

"Per-β diagnostics in `meta`: vectors with one entry per β, and Dicts of such vectors."
function perbeta_meta(td)
    n = length(td.betas)
    cols = Pair{String, Vector{Float64}}[]
    for key in sort!(collect(keys(td.meta)))
        v = td.meta[key]
        if v isa AbstractVector && length(v) == n && all(x -> x isa Real, v)
            push!(cols, key => Float64.(v))
        elseif v isa AbstractDict
            for (k2, w) in sort!(collect(v); by = first)
                w isa AbstractVector && length(w) == n && all(x -> x isa Real, w) &&
                    push!(cols, "$(key)_$(k2)" => Float64.(w))
            end
        end
    end
    return cols
end

function record_table(path, td, ref)
    names, cols = ["beta", "T"], Vector{Float64}[td.betas, 1 ./ td.betas]
    for n in td.names
        x, r, σr = td[n], refvalues(td, ref, n), referrors(td, ref, n)
        σ = something(errorbars(td, n), zeros(length(x)))
        append!(names, [n, "d" * n, n * "_ref", "d" * n * "_ref", "err_" * n, "z_" * n])
        append!(cols, [x, σ, r, σr, abs.(x .- r), zscores(x, σ, r, σr)])
    end
    for n in STANDARD_COLUMNS                     # the plots read them: `nan` if the run has none
        n in td.names && continue
        nanv = fill(NaN, length(td.betas))
        append!(names, [n, "d" * n, n * "_ref", "d" * n * "_ref", "err_" * n, "z_" * n])
        append!(cols, [nanv, nanv, refvalues(td, ref, n), referrors(td, ref, n), nanv, nanv])
    end
    for (k, v) in perbeta_meta(td)
        push!(names, k)
        push!(cols, v)
    end
    write_table(path, names, cols; comments = [string(get(td.meta, "case", "?"), ": ", get(td.meta, "model", ""),
        " ", get(td.meta, "ensemble", "")), "method: " * string(get(td.meta, "method", td.label)),
        "reference: " * string(get(td.meta, "reference_source", "none"))])
end

lastval(v) = v isa AbstractVector && !isempty(v) ? Float64(v[end]) : v isa Real ? Float64(v) : NaN
maxval(v) = v isa AbstractVector && !isempty(v) ? Float64(maximum(v)) : v isa Real ? Float64(v) : NaN
errvec(td, ref, n) = abs.(td[n] .- refvalues(td, ref, n))
nanmax(v) = (w = filter(!isnan, v); isempty(w) ? NaN : maximum(w))

# The family of a scan run: the --tag given with --scan (run.jl appends "<key><value>" to it).
function scan_family(meta)
    tag, key = string(get(meta, "tag", "")), string(meta["scan_key"])
    i = findlast(key, tag)
    return i === nothing ? tag : rstrip(tag[1:(first(i) - 1)], '_')
end

# Which end of a scan is the most accurate run.
finest_is_smallest(key) = occursin(r"beta|cutoff|tol|tau"i, key)

function scan_table(path, runs, key)
    sort!(runs; by = r -> Float64(r.td.meta["scan_value"]))
    best = finest_is_smallest(key) ? first(runs) : last(runs)
    betas = first(runs).td.betas
    colnames = first(runs).td.names
    names = ["value", "time_s", "maxlinkdim", "truncerr"]
    cols = Vector{Float64}[[Float64(r.td.meta["scan_value"]) for r in runs],
        [lastval(get(r.td.meta, "time_s", NaN)) for r in runs],
        [maxval(get(r.td.meta, "maxlinkdim", NaN)) for r in runs],
        [lastval(get(r.td.meta, "truncerr", NaN)) for r in runs]]
    # step-size scans: a dβ² guide through the finest point, and Richardson from the two finest
    stepscan = occursin(r"beta|tau"i, key) && length(runs) ≥ 2
    rich = stepscan ? richardson(runs[2].td, runs[1].td;
        ratio = Float64(runs[2].td.meta["scan_value"]) / Float64(runs[1].td.meta["scan_value"])) : nothing
    for n in colnames
        all(r -> haskey(r.td, n), runs) || continue
        errmax = [nanmax(errvec(r.td, r.ref, n)) for r in runs]
        push!(names, "errmax_" * n, "errlast_" * n, "diff_" * n)
        push!(cols, errmax, [errvec(r.td, r.ref, n)[end] for r in runs],
            [r.td.betas == best.td.betas ? maximum(abs.(r.td[n] .- best.td[n])) : NaN for r in runs])
        if stepscan
            h0 = Float64(best.td.meta["scan_value"])
            push!(names, "guide_" * n, "errrich_" * n)
            push!(cols, [errmax[1] * (Float64(r.td.meta["scan_value"]) / h0)^2 for r in runs],
                [i == 1 ? nanmax(errvec(rich, runs[1].ref, n)) : NaN for i in eachindex(runs)])
        end
        for i in eachindex(betas)
            push!(names, "err_$(n)_b$i")
            push!(cols, [length(r.td.betas) ≥ i ? errvec(r.td, r.ref, n)[i] : NaN for r in runs])
        end
    end
    write_table(path, names, cols; comments = ["scan of $key; most accurate run: $key = $(best.td.meta["scan_value"])",
        "beta_i: " * join(("b$i = $(β)" for (i, β) in enumerate(betas)), ", "),
        stepscan ? "guide_X: errmax_X of the finest run times (value/finest)^2; errrich_X: max error of richardson(two finest)" : ""])
end

function richardson_table(path, runs)
    sort!(runs; by = r -> Float64(r.td.meta["scan_value"]))
    fine, coarse = runs[1], runs[2]
    ratio = Float64(coarse.td.meta["scan_value"]) / Float64(fine.td.meta["scan_value"])
    x = richardson(coarse.td, fine.td; ratio)
    ref = fine.ref
    names, cols = ["beta", "T"], Vector{Float64}[x.betas, 1 ./ x.betas]
    for n in x.names
        haskey(coarse.td, n) || continue
        push!(names, "errcoarse_" * n, "errfine_" * n, "errrich_" * n, "corr_" * n)
        push!(cols, abs.(coarse.td[n][[matchβ(β, coarse.td.betas) for β in x.betas]] .- refvalues(x, ref, n)),
            abs.(fine.td[n][[matchβ(β, fine.td.betas) for β in x.betas]] .- refvalues(x, ref, n)),
            abs.(x[n] .- refvalues(x, ref, n)), abs.(x.meta["richardson_correction"][n]))
    end
    write_table(path, names, cols; comments = ["richardson(dbeta = $(coarse.td.meta["scan_value"]), dbeta = $(fine.td.meta["scan_value"])), ratio $ratio",
        "errcoarse/errfine/errrich: |X - X_ref| of the coarse, fine and extrapolated runs; corr: |X_rich - X_fine|"])
end

function width_table(path, runs)
    sort!(runs; by = r -> Int(r.td.meta["width"]))
    names = ["Ly", "L", "time_s", "wall_s", "maxlinkdim", "truncerr", "energy_last", "errmax_energy",
        "referrmax_energy"]
    cols = Vector{Float64}[[r.td.meta["width"] for r in runs], [r.td.meta["L"] for r in runs],
        [lastval(get(r.td.meta, "time_s", NaN)) for r in runs], [lastval(get(r.td.meta, "wall_s", NaN)) for r in runs],
        [maxval(get(r.td.meta, "maxlinkdim", NaN)) for r in runs], [lastval(get(r.td.meta, "truncerr", NaN)) for r in runs],
        [r.td["energy"][end] for r in runs], [nanmax(errvec(r.td, r.ref, "energy")) for r in runs],
        [maximum(referrors(r.td, r.ref, "energy")) for r in runs]]
    write_table(path, names, cols; comments = ["width family: " * join((r.file for r in runs), ", "),
        "referrmax_energy: largest error bar of the reference energy over beta (0: exact)"])
end

"The reference curve of one case: beta T, then X [dX] for every column (dX if it has error bars)."
function reference_table(path, td, source)
    names, cols = ["beta", "T"], Vector{Float64}[td.betas, 1 ./ td.betas]
    for n in td.names
        push!(names, n)
        push!(cols, td[n])
        haskey(td.errors, n) && (push!(names, "d" * n); push!(cols, td.errors[n]))
    end
    write_table(path, names, cols; comments = [string(get(td.meta, "case", ""), " reference (", source, "): ",
        get(td.meta, "model", ""), " ", get(td.meta, "ensemble", ""), " ", get(td.meta, "method", td.label))])
end

"""
    zscore_table(path, runs)

All z = (X - X_ref)/√(σ² + σ_ref²) of one method with standard errors (METTS, typicality) over
the cases, one row per (case, β, column): the strip plot of benchmarks/plots/zscores_all.tex.
Cases in the order of `benchmark_cases()`; x = case position + 0.13 (log₂β - 1/2): β = 1/4 … 8
from left to right within a case."""
function zscore_table(path, runs)
    order = Dict(c.id => i for (i, c) in enumerate(benchmark_cases()))
    rs = sort(runs; by = r -> get(order, string(r.td.meta["case"]), typemax(Int)))
    rows = Vector{Float64}[]
    colnames, cases = String[], String[]
    for (i, r) in enumerate(rs)
        td, n = r.td, length(r.td.betas)
        push!(cases, string(td.meta["case"]))
        conv = get(td.meta, "converged", true)
        flagged(k) = conv isa AbstractVector ? conv[k] == false : conv == false
        for name in td.names
            σ = errorbars(td, name)
            σ === nothing && continue
            z = zscores(td[name], σ, refvalues(td, r.ref, name), referrors(td, r.ref, name))
            for k in 1:n
                isnan(z[k]) && continue
                push!(rows, [i, i + clamp(0.13 * (log2(td.betas[k]) - 0.5), -0.42, 0.42), td.betas[k], z[k], flagged(k),
                    name == "energy" ? 0 : name == "specific_heat" ? 1 : 2])
                push!(colnames, name)
            end
        end
    end
    isempty(rows) && return
    open(path, "w") do io
        println(io, "# z-scores of ", join((r.file for r in rs), ", "), " (benchmarks/collect.jl)")
        println(io, "# kind: 0 energy, 1 specific heat, 2 other columns; flagged: meta converged = false at this beta")
        println(io, "icase x beta z flagged kind column")
        for (v, col) in zip(rows, colnames)
            println(io, @sprintf("%d %.4f %.6g %.6g %d %d %s", v[1], v[2], v[3], v[4], v[5], v[6], col))
        end
    end
    open(replace(path, ".txt" => "_cases.txt"), "w") do io
        println(io, "# cases of ", basename(path), " (x tick labels)")
        println(io, "icase case")
        foreach(((i, c),) -> println(io, i, " ", c), enumerate(cases))
    end
    return nothing
end

function summary_line(r)
    m = r.td.meta
    errs = r.ref === nothing ? Pair{String, Float64}[] : [n => nanmax(errvec(r.td, r.ref, n)) for n in r.td.names]
    erre = isempty(errs) ? NaN : last(errs[findfirst(p -> first(p) == "energy", errs)])
    errall = isempty(errs) ? NaN : nanmax(last.(errs))
    floorE = haskey(r.td, "energy") ? 2 * maximum(referrors(r.td, r.ref, "energy")) : 0.0
    c = coverage(r.td, r.ref, 2)                  # methods with error bars, combined with σ_ref
    b = bounded(r.td, r.ref)                      # systematic estimates (purification): |err| ≤ dX
    u = resolution(r.td, r.ref)                   # columns without error bars vs σ_ref > 0
    conv = all(==(true), vcat(get(m, "converged", true)))   # METTS: false where R̂ > 1.05 or ess < 50
    check = b !== nothing ? @sprintf("≤dX %.0f%%/%d", 100 * b[1], b[2]) :
        c !== nothing ? @sprintf("2σ %.0f%%/%d", 100 * c[1], c[2]) * (conv ? "" : "*") : ""
    return @sprintf("%-34s %8.1f %6s %9.1e %9.1e %9s %9.1e %-12s %7s  %s", r.file, lastval(get(m, "time_s", NaN)),
        string(round(Int, maxval(get(m, "maxlinkdim", 0)))), lastval(get(m, "truncerr", NaN)), erre,
        floorE > 0 ? @sprintf("%.1e", floorE) : "", errall, check,
        u === nothing ? "" : @sprintf("%d/%d", u[1], u[2]), get(m, "method", ""))
end

function main()
    mkpath(DATA)
    runs = []
    for f in sort(filter(endswith(".dat"), readdir(RESULTS)))
        base = f[1:(end - 4)]
        endswith(base, "_reference") && continue          # harness caches: reference curves below
        td, ref = read_record(joinpath(RESULTS, f))
        harmonize_meta!(td)
        push!(runs, (file = base, td = td, ref = ref))
        record_table(joinpath(DATA, base * ".txt"), td, ref)
    end
    # reference curves: data/reference/<case>.dat (as run.jl's --reference=auto), else the cache
    floors = Pair{Int, Float64}[]
    for c in benchmark_cases()
        file = joinpath(ROOT, "data", "reference", c.id * ".dat")
        isfile(file) || (file = joinpath(RESULTS, c.id * "_reference.dat"))
        isfile(file) || continue
        ref = first(read_record(file))
        reference_table(joinpath(DATA, c.id * "_reference.txt"), ref, relpath(file, ROOT))
        if startswith(c.id, "W")                         # the width family: σ_ref at its β
            ks = filter(!isnothing, [matchβ(β, ref.betas) for β in c.betas])
            push!(floors, case_width(c) => haskey(ref.errors, "energy") && !isempty(ks) ?
                maximum(ref.errors["energy"][ks]) : 0.0)
        end
    end
    isempty(floors) || write_table(joinpath(DATA, "width_reference.txt"), ["Ly", "referrmax_energy"],
        Vector{Float64}[first.(floors), last.(floors)]; comments = ["largest error bar of the reference " *
            "energy per site over beta = $(join(WIDTH_BETAS, ", ")) (0: exact)"])
    # scans: same case, run name, scanned key and family (the --tag given with --scan)
    groups = Dict{NTuple{4, String}, Vector{Any}}()
    for r in runs
        haskey(r.td.meta, "scan_key") || continue
        k = (string(r.td.meta["case"]), string(r.td.meta["run_name"]), scan_family(r.td.meta),
             string(r.td.meta["scan_key"]))
        push!(get!(groups, k, Any[]), r)
    end
    for ((case, name, family, key), rs) in groups
        stem = case * "_" * name * (isempty(family) ? "" : "_" * family)
        if length(unique(Float64(r.td.meta["scan_value"]) for r in rs)) < length(rs)
            @warn "scan $stem of $key has repeated values; skipped" files = [r.file for r in rs]
            continue
        end
        scan_table(joinpath(DATA, "$(stem)_scan_$(key).txt"), rs, key)
        if key == "dbeta" && length(rs) ≥ 2
            richardson_table(joinpath(DATA, "$(stem)_richardson.txt"), copy(rs))
        end
    end
    # width family: untagged runs of W1–W4, per run name
    wgroups = Dict{String, Vector{Any}}()
    for r in runs
        startswith(string(get(r.td.meta, "case", "")), "W") && isempty(string(get(r.td.meta, "tag", ""))) &&
            push!(get!(wgroups, string(r.td.meta["run_name"]), Any[]), r)
    end
    for (name, rs) in wgroups
        width_table(joinpath(DATA, "width_$(name).txt"), rs)
    end
    # z-scores of the methods with standard errors (METTS, typicality): untagged, unscanned runs
    zgroups = Dict{String, Vector{Any}}()
    for r in runs
        (haskey(r.td.meta, "scan_key") || !isempty(string(get(r.td.meta, "tag", "")))) && continue
        coverage(r.td, r.ref, 2) === nothing && continue
        push!(get!(zgroups, string(get(r.td.meta, "run_name", r.td.label)), Any[]), r)
    end
    for (name, rs) in zgroups
        zscore_table(joinpath(DATA, "zscores_$(name).txt"), rs)
    end
    open(joinpath(RESULTS, "summary.txt"), "w") do io
        println(io, "# benchmarks/results: one line per run (benchmarks/collect.jl)")
        println(io, "# time_s: method's own timing; chi: max bond dimension; truncerr: discarded weight at the largest β;")
        println(io, "# err_E / err_max: max over β of |X - X_ref| for the energy / for all columns;")
        println(io, "# floor_E: max over β of 2σ_ref of the energy, for references with error bars (FTLM: W3, W4):")
        println(io, "#   an err_E below it is not resolved by the reference;")
        println(io, "# check: how the run's error bars compare with the actual errors, over all (β, column) points:")
        println(io, "#   ≤dX  systematic error estimates (purification convergence check): fraction of points with")
        println(io, "#        |X - X_ref| ≤ dX (+ 2σ_ref) / number of points (should be 100%);")
        println(io, "#   2σ   standard errors (METTS, typicality, FTLM): fraction with |X - X_ref| < 2√(σ² + σ_ref²)")
        println(io, "#        / number of points (95% if the error bars are right); * = the method flags its error bars")
        println(io, "#        as unreliable at some β (meta converged; METTS: R̂ > 1.05 or ess < 50)")
        println(io, "# unres: columns without error bars vs σ_ref > 0: points with |X - X_ref| < 2σ_ref (not resolved) / points")
        println(io, @sprintf("%-34s %8s %6s %9s %9s %9s %9s %-12s %7s  %s", "# run", "time_s", "chi", "truncerr", "err_E",
            "floor_E", "err_max", "check", "unres", "method"))
        foreach(r -> println(io, summary_line(r)), runs)
    end
    println(read(joinpath(RESULTS, "summary.txt"), String))
    println("tables in ", relpath(DATA, ROOT), ": ", length(readdir(DATA)))
end

main()

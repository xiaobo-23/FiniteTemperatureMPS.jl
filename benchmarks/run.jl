# Run one method on one benchmark case and write benchmarks/results/<case>_<name>[_<tag>].dat.
#
#   julia --project=. benchmarks/run.jl B5 purification                 # configs/purification.toml
#   julia --project=. benchmarks/run.jl B5 purification my.toml         # another config file
#   julia --project=. benchmarks/run.jl B5 metts nsamples=100 seed=2    # override parameters
#   julia --project=. benchmarks/run.jl B5 purification --scan=dbeta:0.25,0.125,0.0625
#   julia --project=. benchmarks/run.jl B1 purification --scan=cutoff:1e-10,1e-12 --convergence
#   julia --project=. benchmarks/run.jl W3 reference                    # only the reference
#   julia --project=. benchmarks/run.jl B5 purification --import=examples/output/purification_B5.dat
#   julia --project=. benchmarks/run.jl --list                          # cases, methods, configs
#
# Run from the package root (on a shared machine with OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1).
# A run takes from seconds (references, small cases) to about 30 min (METTS on the largest cases;
# see the cost table of benchmarks/README.md); its `time_s` is in the output.
#
# Options:
#   --tag=T              output benchmarks/results/<case>_<name>_T.dat
#   --betas=0.5,1,2      β grid instead of the case's
#   --scan=key:v1,v2,…   one run per value; outputs <case>_<name>[_<tag>]_<key><v>.dat (with --tag,
#                        the tag names the scan family: collect.jl keeps families apart).
#                        Scans are single runs (no convergence check), unless --convergence
#   --convergence        with --scan: the config's [convergence] check at every value (e.g. the
#                        cutoff dependence of Richardson-extrapolated results)
#   --plain              a single `simulate` run even if the config has a [convergence] table
#   --import=FILE        no run: add FILE (`write_dat` output made elsewhere, e.g.
#                        examples/output/purification_B5.dat) as <case>_<name>[_<tag>].dat, with
#                        the reference and metadata of a run (see `import_record`)
#   --reference=auto     auto: data/reference/<case>.dat if present, else the harness reference
#                        (ExactDiag or free fermions, cached in results/<case>_reference.dat);
#                        file | harness | none. B3, W3, W4 have only the file; W3, W4 are FTLM
#                        with error bars σ_ref, which the output keeps (`# data` lines)
#   --warmup             a run at the smallest β first, so that `time_s` excludes compilation
#
# The config file (default benchmarks/configs/<name>.toml) is TOML:
#   method = "Purification"            # optional; default: <name> (type name or method label)
#   [params]                           # keywords of the method, passed through unchanged
#   dbeta = 0.05                       # (strings naming types are constructed: "TDVP" → TDVP())
#   [convergence]                      # optional: run convergence_check(method, …; these keywords)
#   dbeta_levels = 2                   # instead of simulate (purification: Richardson over dβ, dβ/2
#                                      # and a truncation run; error bars = systematic estimate)
#   [case.B2]                          # overrides for one case; `betas` sets its β grid
#   evolver = "TDVP"
#   [case.B2.convergence]              # overrides of [convergence] for one case
#
# Output: the method's columns, the reference columns and the deviations (`write_dat`), then the
# run's metadata (`# meta`: case, parameters, time_s, maxlinkdim, truncerr, …) and the columns at
# full precision (`# data`). Post-process with benchmarks/collect.jl.

const BENCH = @__DIR__
const ROOT = normpath(joinpath(BENCH, ".."))
include(joinpath(ROOT, "scripts", "load.jl"))
include(joinpath(BENCH, "cases.jl"))

const RESULTS = joinpath(BENCH, "results")

# ---------------------------------------------------------------------------------------------
# Command line

function parse_command_line(args)
    positional, overrides, options = String[], Dict{String, Any}(), Dict{String, String}()
    for a in args
        if startswith(a, "--")
            k, v = occursin('=', a) ? split(a[3:end], '='; limit = 2) : (a[3:end], "true")
            options[k] = v
        elseif occursin('=', a) && !endswith(a, ".toml")
            k, v = split(a, '='; limit = 2)
            overrides[k] = v
        else
            push!(positional, a)
        end
    end
    return positional, overrides, options
end

"""
    load_config(name, path, case) -> (method name, params, betas or nothing, convergence)

Parameters from the config file (`[params]`, then `[case.<id>]`), without the overrides, and the
keywords of the convergence check (`[convergence]`, then `[case.<id>.convergence]`; empty if the
config has none)."""
function load_config(name, path, case)
    explicit = path !== nothing
    path = explicit ? path : joinpath(BENCH, "configs", name * ".toml")
    cfg = isfile(path) ? TOML.parsefile(path) :
        explicit ? throw(ArgumentError("config file $path not found")) : Dict{String, Any}()
    params = Dict{String, Any}(get(cfg, "params", Dict()))
    percase = Dict{String, Any}(get(get(cfg, "case", Dict()), case.id, Dict()))
    betas = pop!(percase, "betas", nothing)
    convergence = merge(Dict{String, Any}(get(cfg, "convergence", Dict())),
        Dict{String, Any}(pop!(percase, "convergence", Dict())))
    merge!(params, percase)
    isfile(path) && println("config: ", relpath(path, ROOT))
    return get(cfg, "method", name), params, betas === nothing ? nothing : parse_betas(betas), convergence
end

# ---------------------------------------------------------------------------------------------
# Reference data

covers(ref, betas) = all(β -> any(b -> isapprox(b, β; atol = 1.0e-10), ref.betas), betas)

"Dense β grid for smooth reference curves (log-spaced) plus the benchmark's β values."
dense_betas(betas) = sort!(unique!([round.(exp.(range(log(0.05), log(max(16.0, 2 * maximum(betas))); length = 61));
                                         sigdigits = 6); betas]))

"Exact data for `case` at `betas` computed here, or `nothing` if the case is too large."
function compute_reference(case::BenchmarkCase, betas)
    if case.reference == :free_fermions
        return free_fermion_thermodynamics(case.model, betas; ensemble = case.ensemble)
    elseif case.reference == :ED
        try
            return simulate(ExactDiag(), case.model, betas; ensemble = case.ensemble)
        catch e
            e isa ArgumentError || rethrow()
            println("no harness ED for $(case.id): ", e.msg)
        end
    end
    return nothing
end

"""
    get_reference(case, betas; mode = "auto") -> (reference or nothing, source)

See `--reference` at the top of this file. The harness reference is cached in
results/<case>_reference.dat on a dense β grid (for the curves in the figures)."""
function get_reference(case::BenchmarkCase, betas; mode = "auto")
    mode == "none" && return nothing, "none"
    file = joinpath(ROOT, "data", "reference", case.id * ".dat")
    if mode in ("auto", "file") && isfile(file)
        ref = first(read_record(file))
        covers(ref, betas) && return ref, relpath(file, ROOT)
        msg = "$(relpath(file, ROOT)) does not contain all β = $betas"
        mode == "file" ? throw(ArgumentError(msg)) : println(msg, "; trying the harness reference")
    end
    mode == "file" && throw(ArgumentError("no reference file $(relpath(file, ROOT))"))
    cache = joinpath(RESULTS, case.id * "_reference.dat")
    if isfile(cache)
        ref = first(read_record(cache))
        covers(ref, betas) && return ref, relpath(cache, ROOT)
    end
    t0 = time()
    ref = compute_reference(case, dense_betas(betas))
    ref === nothing && return nothing, "none"
    write_record(cache, ref; meta = Dict("case" => case.id, "case_title" => case.title,
        "reference_kind" => string(case.reference), "wall_s" => time() - t0))
    println("reference: $(relpath(cache, ROOT)) ($(round(time() - t0; digits = 1)) s)")
    return ref, relpath(cache, ROOT)
end

"Check the reference against values quoted in DESIGN.md; returns the largest deviation."
function check_known(case::BenchmarkCase, ref)
    (ref === nothing || isempty(case.known)) && return nothing
    dev = 0.0
    for (name, vals) in case.known, (β, v) in zip(case.known_betas, vals)
        k = findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas)
        k === nothing || (dev = max(dev, abs(ref[name][k] - v)))
    end
    @printf("reference vs the values in DESIGN.md: max deviation %.1e\n", dev)
    dev < 1.0e-7 || @warn "the reference of $(case.id) disagrees with DESIGN.md by $dev"
    return dev
end

"The reference's columns at `betas`, with their error bars (FTLM references) if it has any."
function show_reference(ref, betas)
    @printf("%s: %d β values in [%g, %g]; error bars: %s\n", ref.label, length(ref.betas), minimum(ref.betas),
        maximum(ref.betas), isempty(ref.errors) ? "none (exact)" : join(filter(n -> haskey(ref.errors, n), ref.names), ", "))
    for n in ref.names
        vals = String[]
        for β in betas
            k = findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas)
            k === nothing && continue
            push!(vals, @sprintf("%g: %.8f", β, ref[n][k]) * (haskey(ref.errors, n) ? @sprintf(" ± %.1e", ref.errors[n][k]) : ""))
        end
        println("  ", rpad(n, 14), join(vals, ", "))
    end
end

# ---------------------------------------------------------------------------------------------
# Running

function report(td, ref, path)
    println("wrote ", relpath(path, ROOT))
    for key in ("time_s", "evolver", "maxlinkdim", "truncerr", "tau_int",
                haskey(td.meta, "Rhat_max") ? "Rhat_max" : "Rhat", "converged")
        haskey(td.meta, key) || continue
        v = td.meta[key]
        if v isa AbstractDict && !isempty(v) && all(x -> x isa AbstractVector{<:Real}, values(v))
            v = [maximum(x[i] for x in values(v)) for i in eachindex(first(values(v)))]
            key *= " (max)"                 # column → per-β values: the maximum over the columns
        end
        s = v isa AbstractVector{Bool} ? "[" * join(string.(v), ", ") * "]" :
            v isa AbstractVector{<:Real} ? "[" * join((@sprintf("%.3g", x) for x in v), ", ") * "]" :
            v isa Real && !(v isa Bool) ? @sprintf("%.3g", v) : string(v)
        println("  ", rpad(key, 14), first(s, 200))
    end
    ref === nothing && return
    println("  max |", td.label, " - ", ref.label, "|: ",
        join((@sprintf("%s %.1e", n, d) for (n, d) in compare(td, ref)), ", "))
    b = bounded(td, ref)
    b === nothing || @printf("  |%s - %s| ≤ d%s%s: %.0f%% of %d points (systematic error estimate)\n",
        td.label, ref.label, td.label, isempty(ref.errors) ? "" : " + 2σ_ref", 100 * b[1], b[2])
    combined = isempty(ref.errors) ? "" : " (σ² = σ_method² + σ_ref²)"
    for k in (1, 2)
        c = coverage(td, ref, k)
        c === nothing || @printf("  within %dσ%s: %.0f%% of %d points\n", k, combined, 100 * c[1], c[2])
    end
    r = resolution(td, ref)
    r === nothing && return
    @printf("  below the reference resolution 2σ_ref: %d of %d points (columns without error bars)\n", r[1], r[2])
    println("  2σ_ref, max over β: ", join((@sprintf("%s %.1e", n, f) for (n, f) in r[3]), ", "))
end

"""
    run_convergence(method, case, betas, kwargs) -> ThermalData

`convergence_check(method, model, betas; ensemble, kwargs...)` (purification: runs with dβ and
dβ/2, Richardson extrapolation, a truncation run), returning its `result`: the extrapolated
columns with systematic error estimates (step + truncation) as error bars. `meta["time_s"]` is
the total over all runs (`time_s_runs`: each run, the truncation run last)."""
function run_convergence(method, case::BenchmarkCase, betas, kwargs::AbstractDict)
    check = FiniteTemperatureMPS.convergence_check
    applicable(check, method, case.model, betas) || throw(ArgumentError(
        "the config has a [convergence] table, but there is no convergence_check for " *
        "$(nameof(typeof(method))); run with --plain"))
    cc = check(method, case.model, betas; ensemble = case.ensemble,
        (Symbol(k) => v for (k, v) in kwargs)...)
    td = cc.result
    runs = cc.truncation_run === nothing ? cc.runs : [cc.runs; cc.truncation_run]
    times = [Float64(lastval_meta(r.meta, "time_s")) for r in runs]
    td.meta["time_s"] = sum(times)
    td.meta["time_s_runs"] = times
    td.meta["convergence_check"] = Dict{String, Any}(kwargs)
    if cc.truncation_run !== nothing
        tm = cc.truncation_run.meta
        td.meta["truncation_run"] = Dict{String, Any}(k => tm[k] for k in ("maxdim", "cutoff", "maxlinkdim", "truncerr") if haskey(tm, k))
    end
    return td
end
lastval_meta(m, key) = (v = get(m, key, NaN); v isa AbstractVector ? (isempty(v) ? NaN : v[end]) : v)

function run_case(case::BenchmarkCase, name, method::ThermalMethod, betas, ref, refsource;
        tag = "", meta = Dict{String, Any}(), warmup = false, convergence = Dict{String, Any}())
    println("\n", case.id, " (", case.title, "): ", describe(method),
        isempty(convergence) ? "" : "; convergence_check(" * join(("$k = $v" for (k, v) in convergence), ", ") * ")")
    flush(stdout)
    if warmup
        t = time()
        simulate(method, case.model, betas[1:1]; ensemble = case.ensemble)
        @printf("warm-up run at β = %g: %.1f s\n", betas[1], time() - t)
    end
    t0 = time()
    td = isempty(convergence) ? simulate(method, case.model, betas; ensemble = case.ensemble) :
        run_convergence(method, case, betas, convergence)
    wall = time() - t0
    m = merge(Dict{String, Any}("case" => case.id, "case_title" => case.title, "run_name" => name,
            "tag" => tag, "wall_s" => wall, "warmup" => warmup, "reference_source" => refsource,
            "width" => case_width(case), "date" => Libc.strftime("%Y-%m-%d %H:%M", time()),
            "julia" => string(VERSION), "blas_threads" => get(ENV, "OPENBLAS_NUM_THREADS", "?")), meta)
    path = joinpath(RESULTS, case.id * "_" * name * (isempty(tag) ? "" : "_" * tag) * ".dat")
    ref = distinct_reference(td, ref)       # ED vs an ED reference: the reference becomes "EDref"
    write_record(path, td; reference = ref, meta = m)
    report(td, ref, path); flush(stdout)
    return td
end

"""
    import_record(case, name, file; tag = "", mode = "auto") -> path

`--import=FILE`: add a result file made outside the harness (`write_dat` output, e.g.
examples/output/purification_B5.dat) as results/<case>_<name>[_<tag>].dat, so that collect.jl
treats it like a run. The record gets
- FILE's columns and error bars. `write_dat` prints 8 decimals: then `meta["resolution"] = 1e-8`
  (unless FILE has `# data` lines at full precision);
- the reference as for a run (`--reference`), not FILE's reference columns, which must agree
  with it to 1e-8 (checked). Cross-method cases (B9: no exact data) keep FILE's reference
  columns and their error bars (another method's result, e.g. purification for METTS);
- meta: case, run_name, `source` = FILE, the model and ensemble of the case (FILE's title line
  must contain them: checked) and the method of the title line. FILE's comment lines after the
  data are kept in `meta["notes"]`; lines `# key (…): v₁ v₂ …` with one number per β become
  `meta[key]` (maxlinkdim, truncerr, nsteps, …), `# errors … systematic …` becomes
  `meta["errors"]` (error bars = systematic estimate), `# time_s: … total T …` gives
  `time_s = T`, and `evolver = X() (rule)` gives `evolver`, `evolver_rule`."""
function import_record(case::BenchmarkCase, name, file; tag = "", mode = "auto")
    td, fileref = read_record(file)
    lines = readlines(file)
    expect = describe(case.model) * " " * describe(case.ensemble)
    i = findfirst(expect, lines[1])
    i === nothing && throw(ArgumentError("$file: the title line does not contain \"$expect\" (case $(case.id))"))
    meta = Dict{String, Any}("model" => describe(case.model), "ensemble" => describe(case.ensemble),
        "method" => strip(lines[1][(last(i) + 1):end]), "L" => nsites(case.model), "sitetype" => sitetype(case.model))
    any(startswith("# data "), lines) || (meta["resolution"] = 1.0e-8)
    notes = String[]
    for l in lines[(findfirst(_isdata, lines) + 1):end]
        (_isdata(l) || startswith(l, "# meta ") || startswith(l, "# data ") || startswith(l, "# max |")) && continue
        s = strip(lstrip(l, '#'))
        isempty(s) && continue
        push!(notes, s)
        if startswith(s, "errors") && occursin("systematic", s)
            meta["errors"] = s[first(findfirst("systematic", s)):end]
        end
        (m = match(r"evolver = (\w+\([^)]*\))(?: \((.*)\))?", s)) === nothing ||
            (meta["evolver"] = m[1]; m[2] === nothing || (meta["evolver_rule"] = m[2]))
        m = match(r"^([^:]+):\s*(.*)$", s)
        m === nothing && continue
        words = split(replace(m[1], r"\([^)]*\)" => " "))
        key = join(filter(w -> occursin(r"^[A-Za-z_]\w*$", w), words), "_")
        key in ("beta", "T") && continue                   # the β grid itself
        vals = tryparse.(Float64, split(m[2]))
        if !isempty(key) && length(vals) == length(td.betas) && all(!isnothing, vals)
            meta[key] = Float64.(vals)
        elseif key == "time_s" && (t = match(r"total\s+([-+0-9.eE]+)", m[2])) !== nothing
            meta["time_s"] = parse(Float64, t[1])
        end
    end
    meta["notes"] = notes
    ref, source = case.reference != :cross_method ? get_reference(case, td.betas; mode) :
        fileref === nothing ? (nothing, "none") :
        (fileref, "cross-method: the $(fileref.label) columns of $(relpath(file, ROOT))")
    if ref !== nothing && fileref !== nothing && ref !== fileref
        d = compare(fileref, ref)
        dmax = isempty(d) ? 0.0 : maximum(last, d)
        @printf("reference of %s vs %s: max deviation %.1e\n", relpath(file, ROOT), source, dmax)
        dmax ≤ 1.0e-8 || throw(ArgumentError("$file: its reference differs from $source by $dmax"))
    end
    m = merge(meta, Dict{String, Any}("case" => case.id, "case_title" => case.title, "run_name" => name,
        "tag" => tag, "reference_source" => source, "width" => case_width(case), "source" => relpath(file, ROOT),
        "imported" => Libc.strftime("%Y-%m-%d %H:%M", time())))
    path = joinpath(RESULTS, case.id * "_" * name * (isempty(tag) ? "" : "_" * tag) * ".dat")
    ref = distinct_reference(td, ref)
    merge!(td.meta, m)                             # write_dat's title line uses model/ensemble/method
    write_record(path, td; reference = ref)
    report(read_record(path)..., path)             # as collect.jl will see it
    return path
end

function list_everything()
    println("cases:")
    for c in benchmark_cases()
        D = sector_dimension(sitetype(c.model), nsites(c.model), c.ensemble)
        @printf("  %-4s %-48s %3d sites  dim %-9.3g %-14s β = %s\n", c.id, c.title, nsites(c.model), D,
            c.reference, join((@sprintf("%g", b) for b in c.betas), ","))
    end
    println("methods: ", join(available(ThermalMethod), ", "))
    println("evolvers: ", join(available(AbstractEvolver), ", "))
    println("configs: ", join(replace.(filter(endswith(".toml"), readdir(joinpath(BENCH, "configs"))), ".toml" => ""), ", "))
end

function main(args)
    positional, overrides, options = parse_command_line(args)
    haskey(options, "list") && return list_everything()
    length(positional) in (2, 3) || error("usage: julia --project=. benchmarks/run.jl CASE NAME [CONFIG.toml] [key=value …] [--options]")
    case = benchmark_case(positional[1])
    name = positional[2]
    mode = get(options, "reference", "auto")
    if name == "reference"                  # compute (or load) the reference only
        mode == "auto" && (mode = case.reference == :file ? "file" : "harness")
        ref, source = get_reference(case, case.betas; mode)
        println("reference: ", source)
        check_known(case, ref)
        ref === nothing || show_reference(ref, case.betas)
        file = joinpath(ROOT, "data", "reference", case.id * ".dat")
        if ref !== nothing && isfile(file) && source != relpath(file, ROOT)   # two exact codes must agree
            println("harness reference vs $(relpath(file, ROOT)): ",
                join((@sprintf("%s %.1e", n, d) for (n, d) in compare(first(read_record(file)), ref)), ", "))
        end
        return
    end
    if haskey(options, "import")            # a result file made elsewhere (no config, no run)
        import_record(case, name, options["import"]; tag = get(options, "tag", ""), mode)
        return
    end
    methodname, params, cfgbetas, convergence = load_config(name, length(positional) == 3 ? positional[3] : nothing, case)
    betas = haskey(options, "betas") ? parse_betas(options["betas"]) :
        cfgbetas === nothing ? case.betas : cfgbetas
    for (k, v) in overrides
        params[k] = cli_value(v)
    end
    (haskey(options, "plain") || (haskey(options, "scan") && !haskey(options, "convergence"))) &&
        empty!(convergence)                                 # single runs
    ref, source = get_reference(case, betas; mode)
    println("reference: ", source)
    check_known(case, ref)
    tag = get(options, "tag", "")
    warmup = haskey(options, "warmup")
    if haskey(options, "scan")
        key, vals = split(options["scan"], ':'; limit = 2)
        key == "dbeta" && foreach(v -> check_commensurate(betas, cli_value(v)), split(vals, ','))
        for v in split(vals, ',')
            p = merge(params, Dict{String, Any}(key => cli_value(v)))
            run_case(case, name, make_method(methodname, p), betas, ref, source;
                tag = (isempty(tag) ? "" : tag * "_") * key * v, warmup, convergence,
                meta = Dict{String, Any}("scan_key" => key, "scan_value" => p[key]))
            warmup = false                                  # compiled after the first value
        end
    else
        run_case(case, name, make_method(methodname, params), betas, ref, source; tag, warmup, convergence)
    end
end

main(ARGS)

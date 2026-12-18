# Run finite-temperature calculations described in a TOML file.
#
#   julia --project=. scripts/run_thermal.jl scripts/examples/heisenberg_chain.toml
#   julia --project=. scripts/run_thermal.jl my.toml --dry-run     # build everything, run nothing
#
# Run from the package root (on a shared machine with OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1).
# The run time is that of the methods in the file: minutes for the files in scripts/examples/.
#
# A configuration (all keys are explained in scripts/README.md; see also scripts/examples/):
#
#   output   = "output/heisenberg_L12"   # output prefix, relative to the TOML file
#   lattice  = "Chain(12)"               # or a table: [lattice] type = "Chain", L = 12
#   model    = "Heisenberg(J = 1.0)"     # the lattice becomes the first argument
#   ensemble = "Canonical(Sz = 0)"       # or "GrandCanonical"; default grand canonical
#   betas    = [0.5, 1, 2, 4]            # or {start = 0.25, stop = 8, length = 6, spacing = "log"}
#   observables = ["ss_nn"]              # optional: a subset of the model's default observables
#
#   [[method]]                           # one table per method
#   type = "ExactDiag"
#   reference = true                     # run first; the others are compared with it
#
#   [[method]]
#   type = "Purification"
#   dbeta = 0.05                         # every key except type/label/reference/richardson is
#   maxdim = 400                         # passed to the method's constructor as a keyword
#   richardson = true                    # also run dbeta/2 and extrapolate dbeta -> 0
#
# Every method writes <output>_<label>.dat (label: `label` key, default the method's label such
# as "ED", "purif", "metts"): `write_dat` columns with the reference, the meta data and the
# columns at full precision (scripts/datfiles.jl).

include(joinpath(@__DIR__, "load.jl"))

const CONFIG_KEYS =
    ("output", "lattice", "model", "ensemble", "betas", "observables", "method", "methods")
const RESERVED = ("type", "label", "reference", "richardson")   # keys of [[method]] not passed on

"One `[[method]]` table: the method, its output label and the reserved options."
struct MethodEntry
    label::String
    method::ThermalMethod
    type::String
    params::Dict{String, Any}
    reference::Bool
    richardson::Bool
end

function method_entries(tables)
    entries = MethodEntry[]
    for t in tables
        haskey(t, "type") || throw(ArgumentError("every [[method]] needs a `type`: $t"))
        params = Dict{String, Any}(k => v for (k, v) in t if !(k in RESERVED))
        m = make_method(t["type"], params)
        label = string(get(t, "label", method_label(m)))
        any(e -> e.label == label, entries) && (label *= "_$(length(entries) + 1)")
        rich = get(t, "richardson", false)
        rich && !haskey(params, "dbeta") &&
            throw(ArgumentError("richardson = true needs dbeta in [[method]] $label"))
        push!(entries, MethodEntry(label, m, t["type"], params, get(t, "reference", false), rich))
    end
    count(e -> e.reference, entries) ≤ 1 ||
        throw(ArgumentError("at most one method can be the reference"))
    return sort!(entries; by = e -> !e.reference)              # the reference runs first
end

function select_observables(model, names)
    names === nothing && return default_observables(model)
    all_obs = default_observables(model)
    known = [o.name for o in all_obs]
    for n in names
        n in known ||
            throw(ArgumentError("unknown observable $n; the model has $(join(known, ", "))"))
    end
    return filter(o -> o.name in names, all_obs)
end

function read_config(path)
    cfg = TOML.parsefile(path)
    for k in keys(cfg)
        k in CONFIG_KEYS || @warn "$path: unknown key `$k` ignored"
    end
    lat = haskey(cfg, "lattice") ? make_lattice(cfg["lattice"]) : nothing
    haskey(cfg, "model") || throw(ArgumentError("$path: `model` is missing"))
    model = make_model(cfg["model"], lat)
    ensemble = make_ensemble(get(cfg, "ensemble", nothing))
    check_ensemble(model, ensemble)
    haskey(cfg, "betas") || throw(ArgumentError("$path: `betas` is missing"))
    betas = parse_betas(cfg["betas"])
    obs = select_observables(model, get(cfg, "observables", nothing))
    entries = method_entries(get(cfg, "method", get(cfg, "methods", Any[])))
    isempty(entries) && throw(ArgumentError("$path: no [[method]] table"))
    output = joinpath(dirname(abspath(path)), get(cfg, "output", splitext(basename(path))[1]))
    return (; model, ensemble, betas, obs, entries, output)
end

function print_plan(c)
    D = sector_dimension(sitetype(c.model), nsites(c.model), c.ensemble)
    println("model:    ", describe(c.model), " (", nsites(c.model), " sites, ",
        sitetype(c.model), ")")
    println("lattice:  ", describe(lattice(c.model)))
    println("ensemble: ", describe(c.ensemble), @sprintf(" (dimension %.6g)", D))
    println("betas:    ", c.betas)
    println("columns:  ", join(["energy"; [o.name for o in c.obs]], ", "), ", …")
    w = maximum(e -> length(e.label), c.entries) + 2
    for e in c.entries
        println("method:   ", rpad(e.label, w), describe(e.method),
            e.reference ? "  [reference]" : "", e.richardson ? "  [+ dbeta/2, Richardson]" : "")
    end
    println("output:   ", c.output, "_<label>.dat")
end

function run_one(c, label, method, ref)
    print("running ", label, ": ", describe(method), " … "); flush(stdout)
    t0 = time()
    td = simulate(method, c.model, c.betas; ensemble = c.ensemble, observables = c.obs)
    @printf("%.1f s\n", time() - t0)
    save(c, label, td, ref)
    return td
end

function save(c, label, td, ref)
    usable = ref !== nothing && all(β -> _refindex(ref, β) !== nothing, td.betas)
    ref = usable ? distinct_reference(td, ref) : nothing
    path = write_record(c.output * "_" * label * ".dat", td; reference = ref,
        meta = Dict{String, Any}("output_label" => label))
    println("  wrote ", relpath(path))
    if usable
        println("  max |", td.label, " - ", ref.label, "|: ",
            join((@sprintf("%s %.1e", n, d) for (n, d) in compare(td, ref)), ", "))
        for k in (1, 2)
            cov = coverage(td, ref, k)
            cov === nothing || @printf("  within %dσ of the reference: %.0f%% of %d points\n",
                k, 100 * cov[1], cov[2])
        end
        r = resolution(td, ref)
        r === nothing ||
            @printf("  below the reference resolution 2σ_ref: %d of %d points\n", r[1], r[2])
    end
    flush(stdout)
end

function main(args)
    paths = filter(a -> !startswith(a, "--"), args)
    length(paths) == 1 ||
        error("usage: julia --project=. scripts/run_thermal.jl CONFIG.toml [--dry-run]")
    c = read_config(only(paths))
    print_plan(c)
    foreach(e -> e.richardson && check_commensurate(c.betas, e.params["dbeta"]), c.entries)
    "--dry-run" in args && return
    ref = nothing
    for e in c.entries
        if e.richardson
            h = e.params["dbeta"]
            coarse = run_one(c, e.label * "_dbeta$(h)", e.method, ref)
            fine_method = make_method(e.type, merge(e.params, Dict{String, Any}("dbeta" => h / 2)))
            fine = run_one(c, e.label * "_dbeta$(h / 2)", fine_method, ref)
            x = richardson(coarse, fine)
            println("Richardson extrapolation of ", e.label, ":")
            save(c, e.label * "_richardson", x, ref)
        else
            td = run_one(c, e.label, e.method, ref)
            e.reference && (ref = td)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__     # run as a script (not when included)
    main(ARGS)
end

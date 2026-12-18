# METTS on the benchmark cases of DESIGN.md §4, against exact diagonalization (ED).
#
# Every case runs at β ∈ {0.25, 0.5, 1, 2, 4, 8} (B6, B9: β ≤ 4) with 4 independent Markov chains
# per β, dβ = 0.1 (second-order TEBD steps: step error ∝ dβ²), cutoff 1e-10, maxdim 300, and
# `collapse = :auto`. Each β is a separate `simulate` call with its own number of samples and
# seed: high temperatures are cheap per sample and have the longest autocorrelation times, so
# they get more samples (CASES below). Then
#   1. statistics: (METTS - ED)/σ for every (β, column), with R̂, τ_int and the effective number
#      of samples (`metts_report`), and the fraction of points within 1σ and 2σ;
#   2. systematic errors (cases marked `syscheck`), at β = 2, from paired differences of chains
#      that use the same random numbers (`metts_rng`): dβ vs dβ/2 (the step error of the dβ run is
#      ≈ 4/3 of the difference) and cutoff vs cutoff/100 (truncation). The paired differences have
#      a much smaller statistical error than either run.
# B9 (L = 32) has no ED: its reference is the purification result
# examples/output/purification_B9.dat if present (DESIGN.md §4: cross-method reference), else its
# values and diagnostics only.
#
# RESULTS (all cases; :auto chose TEBD everywhere): (β, column) points within 1σ and 2σ of ED,
# largest |Δ/σ|, β flagged as unreliable (R̂ > 1.05 or < 50 effective samples), time:
#   B1  Heisenberg chain L = 12        20/24  24/24  1.49   β = 1, 2           METTS 1097 s, ED  8 s
#   B5  Hubbard chain L = 8            23/36  29/36  3.74   β = 0.5, 1         METTS 1312 s, ED 42 s
#   B7  spinless V = 2 cylinder 4×3    15/24  19/24  2.63   –                  METTS 1812 s, ED  3 s
#   B2  Heisenberg cylinder 4×3        18/24  21/24  4.56   β = 0.25, 1        METTS 1316 s, ED  1 s
#   B6  Hubbard ladder 4×2             24/30  28/30  2.39   β = 0.25, 0.5, 4   METTS 1182 s, ED 48 s
#   B9  Heisenberg chain L = 32        18/20  19/20  2.63   all β (R̂ ≤ 1.25)   METTS  744 s
# B9 has no ED; its reference is purification (examples/output/purification_B9.dat, errors ≤ 3e-5
# per site, combined in quadrature by `metts_report`). A first run with nwarmup = 10 was off by
# +2.5σ in E at β = 4: warm-up drift (section 3 of the header of src/methods/metts.jl); with
# nwarmup = 40, Δ/σ(E) = +0.89, +0.19, -0.24, +0.76, -0.57 at β = 0.25 … 4. The 2.63 is C at
# β = 0.5 (C has heavy-tailed error bars, header section 6).
# With ED (B1–B7): 138 points, 72% within 1σ, 88% within 2σ. The outliers have known causes
# (header of src/methods/metts.jl):
#   * B5, β = 8: docc +3.7σ, nn_nn -3.5σ: the O(dβ²) step bias of local observables (§7; exact
#     enumeration on L = 4 accounts for it); the energy is within 0.3σ.
#   * B2, β = 8: E and ss_nn -4.4σ, C -4.6σ (B7, β = 4: E -2.6σ, C -2.5σ): heavy tails at low
#     temperature (§6). These runs missed rare samples dominated by excited states, so E and C
#     come out low with error bars that are too small; nothing flags it (meta["skewness"] > 2
#     marks the regime).
# Systematic checks at β = 2 (paired differences, per site): dβ → dβ/2 changes E by +5.8(16)e-6
# (B1), +3.9(4)e-5 (B5), +1.4(9)e-5 (B7); cutoff → cutoff/100 by -3e-6 in all three: far below
# the statistical errors (1e-3 to 1e-2 at β = 2).
#
# Run from the package root, all cases (B1 B5 B9 B7 B2 B6, in this order) or a selection; all
# cases take ≈ 2.3 h on 2 BLAS threads, dominated by the largest β ("time" lines of
# metts_benchmarks.txt):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_benchmarks.jl [cases...]
# Output (examples/output/):
#   metts_B<k>.dat          METTS ± error bars next to ED (`write_record`: the `write_dat` table,
#                           the meta as `# meta` TOML lines and the data at full precision), then
#                           "#" lines with the per-β diagnostics and the systematic checks;
#   metts_benchmarks.txt    the report of every case (appended).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # + write_record
using Statistics: mean

const BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# id => (model, ensemble, β values, samples per β (all chains), syscheck, nwarmup). The sample
# numbers keep every case ≲ 25 min; the measured τ_int and R̂ show whether they suffice. B9 needs a
# longer warm-up: from the random start, its energies relax over ≈ 30 samples at β = 4
# (experiments/metts/check_b9.jl; header of src/methods/metts.jl, section 3).
const CASES = Dict(
    "B1" => (Heisenberg(Chain(12)), Canonical(Sz = 0), BETAS, [800, 800, 400, 400, 200, 200], true, 10),
    "B2" => (Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0), BETAS, [400, 400, 200, 200, 100, 100], false, 10),
    "B5" => (Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4), BETAS, [400, 400, 400, 200, 200, 100], true, 10),
    "B6" => (Hubbard(Cylinder(4, 2); U = 4.0), Canonical(Nup = 4, Ndn = 4), BETAS[1:5], [200, 200, 200, 100, 100], false, 10),
    "B7" => (SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6), BETAS, [400, 400, 200, 200, 100, 100], true, 10),
    "B9" => (Heisenberg(Chain(32)), Canonical(Sz = 0), BETAS[1:5], [400, 400, 200, 200, 100], false, 40),
)
const ORDER = ["B1", "B5", "B9", "B7", "B2", "B6"]
const METHOD = METTS(nchains = 4, nwarmup = 10, dbeta = 0.1, cutoff = 1.0e-10, maxdim = 300)
const OUT = mkpath(joinpath(@__DIR__, "output"))

# One `simulate` per β (own sample number, seed 100·case + k), joined into one ThermalData.
function run_metts(caseno, model, ens, betas, nsamples, nwarmup)
    runs = ThermalData[]
    for (k, (β, n)) in enumerate(zip(betas, nsamples))
        m = METTS(METHOD; nsamples = n, nwarmup, seed = 100 * caseno + k)
        push!(runs, simulate(m, model, [β]; ensemble = ens))
        @printf("  β = %-5g %4d samples: E/L = %.6f ± %.6f, R̂ ≤ %.3f, τ_int ≤ %.2f, χ ≤ %d, %.0f s\n", β, n,
            runs[end]["energy"][1], errorbars(runs[end], "energy")[1], runs[end].meta["Rhat_max"][1],
            runs[end].meta["tau_int"][1], runs[end].meta["maxlinkdim"][1], runs[end].meta["time_s"])
        flush(stdout)
    end
    return join_betas(runs)
end

function join_betas(runs)
    r1 = first(runs)
    td = ThermalData(r1.label, reduce(vcat, (r.betas for r in runs)); meta = copy(r1.meta))
    for n in r1.names
        setcolumn!(td, n, reduce(vcat, (r[n] for r in runs)); errors = reduce(vcat, (errorbars(r, n) for r in runs)))
    end
    for key in ("tau_int", "ess", "Rhat_max", "converged", "skewness", "maxlinkdim", "truncerr", "nsteps", "time_s_beta")
        td.meta[key] = reduce(vcat, (r.meta[key] for r in runs))
    end
    for key in ("Rhat", "tau_int_columns")
        td.meta[key] = Dict(n => reduce(vcat, (r.meta[key][n] for r in runs)) for n in keys(r1.meta[key]))
    end
    td.meta["nsamples"] = [r.meta["nsamples"] for r in runs]
    td.meta["nsamples_per_chain"] = [r.meta["nsamples_per_chain"] for r in runs]
    td.meta["seed"] = [r.meta["seed"] for r in runs]
    td.meta["time_s"] = sum(r.meta["time_s"] for r in runs)
    return td
end

# Paired differences at β: chain c of the reference run and of the modified run use the same
# random numbers. Returns lines of text. All columns by default: at low T the step error of the
# energy is much smaller than that of the other observables (B5: the energy is nearly variational,
# docc and nn_nn are not), so an energy-only check can miss it.
function syscheck(model, ens, β; nchains = 4, nsamples = 15, names = nothing)
    chains(m) = (s = MettsSampler(model, β; ensemble = ens, method = m);
        [metts_chain(s, metts_rng(m.seed, 1, c); nsamples) for c in 1:nchains])
    names = something(names, [MettsSampler(model, β; ensemble = ens, method = METHOD).names; "specific_heat"])
    t = @elapsed ref = chains(METHOD)
    lines = [@sprintf("systematic errors at β = %g (paired differences, %d chains × %d samples; reference run %.0f s):", β,
        nchains, nsamples, t)]
    for (label, m) in (("dbeta/2", METTS(METHOD; dbeta = METHOD.dbeta / 2)), ("cutoff/100", METTS(METHOD; cutoff = METHOD.cutoff / 100)))
        t = @elapsed b = chains(m)
        same = mean(mean(x.configs .== y.configs) for (x, y) in zip(ref, b))
        parts = String[]
        hbar = mean(mean(x["H"]) for x in ref)
        for n in names
            # C = β²(⟨H²⟩ - ⟨H⟩²)/L: to first order, ΔC is the mean of β²[ΔH²_φ - 2⟨H⟩ΔH_φ]/L
            d = n == "specific_heat" ?
                [β^2 / nsites(model) .* ((y["H2"] .- x["H2"]) .- 2hbar .* (y["H"] .- x["H"])) for (x, y) in zip(ref, b)] :
                [y[n] .- x[n] for (x, y) in zip(ref, b)]
            e = markov_estimate(d)
            push!(parts, @sprintf("Δ%s = %+.2e ± %.1e", n, e.value, e.error))
        end
        push!(lines, @sprintf("  %-10s (same collapse outcomes: %3.0f%%, %.0f s): ", label, 100same, t) * join(parts, ", "))
    end
    push!(lines, "  (Δ = run - reference; the step error of the reference (dbeta) run is ≈ -4/3 Δ(dbeta/2), " *
                 "its truncation error ≈ -Δ(cutoff/100))")
    return lines
end

function run_case(id)
    model, ens, betas, nsamples, check, nwarmup = CASES[id]
    caseno = parse(Int, id[2:end])
    # the method without its nsamples and seed, which are set per β (run_metts)
    mline = replace(describe(METTS(METHOD; nwarmup)), r"nsamples=\d+, " => "", r"seed=\d+, " => "") *
            "; per β: samples (all chains) $(join(nsamples, ", ")), seeds $(join(100caseno .+ eachindex(betas), ", "))"
    header = "=== $id: $(describe(model)), $(describe(ens))\n$mline"
    println("\n", header)
    flush(stdout)
    ted = @elapsed ed = id == "B9" ? nothing : simulate(ExactDiag(), model, betas; ensemble = ens)
    ref, refline = ed === nothing ? cross_reference(id) : (ed, "reference: exact diagonalization")
    met = run_metts(caseno, model, ens, betas, nsamples, nwarmup)
    buf = IOBuffer()
    println(buf, header)
    println(buf, "evolver: ", met.meta["evolver"], " (", met.meta["evolver_rule"], "); collapse cycle: ", met.meta["collapse"])
    println(buf, refline)
    z = metts_report(buf, met, ref)
    sys = check ? syscheck(model, ens, 2.0) : String[]
    foreach(l -> println(buf, l), sys)
    @printf(buf, "time: METTS %.0f s (per β: %s), ED %.1f s\n", met.meta["time_s"],
        join((@sprintf("%.0f", t) for t in met.meta["time_s_beta"]), ", "), ted)
    report = String(take!(buf))
    print(chopprefix(report, header * "\n"))          # the header was printed above
    open(io -> println(io, report), joinpath(OUT, "metts_benchmarks.txt"), "a")

    path = joinpath(OUT, "metts_$id.dat")
    extra = Dict{String, Any}("case" => id, "betas" => betas, "nsamples_per_beta" => nsamples, "nwarmup" => nwarmup)
    write_record(path, met; reference = ref, meta = extra)
    open(path, "a") do io
        println(io, "# case $id: ", describe(model), ", ", describe(ens))
        println(io, "# ", mline, " (one simulate per β)")
        println(io, "# ", refline)
        println(io, "# beta: ", join(betas, " "))
        for (key, f) in (("tau_int", x -> @sprintf("%.2f", x)), ("ess", x -> @sprintf("%.0f", x)),
                ("Rhat_max", x -> @sprintf("%.3f", x)), ("converged", string), ("maxlinkdim", string),
                ("truncerr", x -> @sprintf("%.1e", x)), ("nsteps", string), ("time_s_beta", x -> @sprintf("%.0f", x)))
            println(io, "# $key: ", join(f.(met.meta[key]), " "))
        end
        isempty(z) || @printf(io, "# (METTS - reference)/σ: %d of %d within 1σ, %d within 2σ, largest |Δ/σ| = %.2f\n",
            count(x -> abs(x) < 1, z), length(z), count(x -> abs(x) < 2, z), maximum(abs, z))
        foreach(l -> println(io, "# ", l), sys)
    end
    println("-> ", relpath(path))
    flush(stdout)
    return z
end

# B9 has no ED. If the purification result for the case exists (examples/output/purification_B9.dat,
# from the purification benchmarks; Richardson-extrapolated, errors ≤ 3e-5 per site, far below the
# METTS error bars), it is the reference: a cross-method check, not an exact one.
function cross_reference(id)
    path = joinpath(OUT, "purification_$id.dat")
    isfile(path) || return (nothing, "reference: none (no ED; $(relpath(path)) not found)")
    lines = readlines(path)
    h = findfirst(l -> occursin(r"^#\s+beta\s+T\s", l), lines)
    h === nothing && return (nothing, "reference: none ($(relpath(path)): no column header)")
    cols = split(lines[h])[2:end]                         # beta T name dname name dname …
    rows = [parse.(Float64, split(l)) for l in lines[(h + 1):end] if !startswith(l, "#") && !isempty(strip(l))]
    td = ThermalData("purif", [r[1] for r in rows])
    for k in 3:2:(length(cols) - 1)
        cols[k + 1] == "d" * cols[k] || continue
        setcolumn!(td, replace(cols[k], r"_purif$" => ""), [r[k] for r in rows]; errors = [r[k + 1] for r in rows])
    end
    return (td, "reference: purification ($(relpath(path)); cross-method, not exact)")
end

ids = isempty(ARGS) ? ORDER : ARGS
all(in(keys(CASES)), ids) || error("unknown case in $ids; available: $(join(ORDER, ", "))")
zs = Float64[]
for id in ids
    append!(zs, run_case(id))
end
if !isempty(zs)
    summary = @sprintf("all cases (%s): %d points, %.0f%% within 1σ (68%% expected), %.0f%% within 2σ (95%% expected)",
        join(ids, ", "), length(zs), 100 * count(x -> abs(x) < 1, zs) / length(zs),
        100 * count(x -> abs(x) < 2, zs) / length(zs))
    println("\n", summary)
    open(io -> println(io, "\n", summary), joinpath(OUT, "metts_benchmarks.txt"), "a")
end

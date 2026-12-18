# The package's METTS on the Heisenberg chain L = 10 (J = 1, open, canonical Sz = 0), compared
# with exact diagonalization. Numbers for the frames "Systematic errors" and "Validation" of
# metts_tutorial.tex.
#
#   [1] one run with the default statistics (nsamples = 400 in nchains = 4, nwarmup = 10, seed = 1)
#       and dbeta = 0.1 at β = 0.5, 1, 2, 4: metts_report against ED (value ± error, Δ/σ, R̂, τ_int);
#   [2] the time step: the same seed with dbeta = 0.2, 0.1, 0.05 (β = 2; 4 chains × 25, cutoff
#       1e-12). Chains with the same random numbers visit the same product states until one
#       collapse outcome differs, so the per-sample differences of two runs (paired differences,
#       combined with markov_estimate) have a much smaller error than either run;
#   [3] the truncation: the same seed with cutoff = 1e-6, 1e-8, 1e-10, 1e-12 (dbeta = 0.1, β = 2).
#
# Run from the package root (≈ 10 min including compilation; 516 s on the shared machine):
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#     julia --project=. tutorial/scripts/metts_checks.jl > tutorial/scripts/output/metts_checks.txt
include(joinpath(@__DIR__, "..", "..", "scripts", "load.jl"))
using Statistics

model = Heisenberg(Chain(10))
ens = Canonical(Sz = 0)
line(args...) = (println(args...); flush(stdout))

line("Heisenberg chain L = 10, J = 1, open, canonical Sz = 0; ED: ExactDiag (dimension 252)")

# ---------------------------------------------------------------------------------------------
betas = [0.5, 1.0, 2.0, 4.0]
meth = METTS(nsamples = 400, nchains = 4, nwarmup = 10, dbeta = 0.1, seed = 1)
line("\n[1] simulate(METTS(nsamples = 400, nchains = 4, nwarmup = 10, dbeta = 0.1, seed = 1)), β = ", betas)
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
t0 = time()
mts = simulate(meth, model, betas; ensemble = ens)
@printf("    %.0f s (including compilation); evolver %s; collapse %s\n", time() - t0, mts.meta["evolver"],
    mts.meta["collapse"])
z = metts_report(stdout, mts, ed)
flush(stdout)
line("    energy column:")
for (i, β) in enumerate(betas)
    @printf("      β = %-4g E/L = %.5f ± %.5f   exact %.5f   Δ/σ = %+.2f   τ_int = %.2f   R̂ = %.3f   χ ≤ %d\n", β,
        mts["energy"][i], errorbars(mts, "energy")[i], ed["energy"][i],
        (mts["energy"][i] - ed["energy"][i]) / errorbars(mts, "energy")[i], mts.meta["tau_int_columns"]["energy"][i],
        mts.meta["Rhat"]["energy"][i], mts.meta["maxlinkdim"][i])
end

# ---------------------------------------------------------------------------------------------
# Paired chains: the same seed, k and c, a different dbeta or cutoff. The number of samples (of 35
# per chain, warm-up included) before the first different product state measures how long the
# chains stay paired.
function paired(methods, β, k)
    out = []
    for m in methods
        s = MettsSampler(model, β; ensemble = ens, method = m)
        push!(out, [metts_chain(s, metts_rng(m.seed, k, c); nwarmup = 0, nsamples = m.nwarmup + cld(m.nsamples, m.nchains))
                    for c in 1:m.nchains])
    end
    return out
end
firstdiff(a, b) = something(findfirst(i -> a.configs[i] != b.configs[i], eachindex(a.configs)), length(a.configs) + 1)

function scan(label, methods, values, sbetas)
    nw = first(methods).nwarmup
    for (k, β) in enumerate(sbetas)
        chains = paired(methods, β, k)
        exact = simulate(ExactDiag(), model, [β]; ensemble = ens)["energy"][1]
        e(c) = c["energy"][(nw + 1):end]
        ests = [markov_estimate([e(c) for c in ch]) for ch in chains]
        line(@sprintf("    β = %g (exact E/L = %.6f), %d chains × %d samples after %d warm-up", β, exact,
            length(chains[1]), length(chains[1][1]) - nw, nw))
        line("    ΔE: paired difference to the previous row (per-sample differences, markov_estimate); ratio: previous ΔE / ΔE")
        @printf("      %-7s %21s %6s %5s %10s %22s %7s %5s %8s  %s\n", label, "E/L ± error", "R̂", "ess", "E - exact",
            "ΔE ± error", "ratio", "max χ", "mean ε", "paired samples (4 chains)")
        dprev = NaN
        for j in eachindex(methods)
            d = j == 1 ? nothing : markov_estimate([e(a) .- e(b) for (a, b) in zip(chains[j], chains[j - 1])])
            dval = d === nothing ? NaN : d.value
            pairs = j == 1 ? "" : join((firstdiff(a, b) - 1 for (a, b) in zip(chains[j - 1], chains[j])), " ")
            χ = maximum(maximum(c["maxlinkdim"]) for c in chains[j])
            ε = mean(mean(c["truncerr"]) for c in chains[j])
            dstr = d === nothing ? "" : @sprintf("%+.2e ± %.1e", d.value, d.error)
            @printf("      %-7g %10.6f ± %8.6f %6.3f %5.0f %10.2e %22s %7.2f %5d %8.1e  %s\n", values[j], ests[j].value,
                ests[j].error, ests[j].rhat, ests[j].ess, ests[j].value - exact, dstr, dprev / dval, χ, ε, pairs)
            dprev = dval
        end
        line("      chain means of the first row: ", join((@sprintf("%.4f", mean(e(c))) for c in chains[1]), ", "),
            @sprintf("  (largest single sample %.4f)", maximum(maximum(e(c)) for c in chains[1])))
        flush(stdout)
    end
end

line("\n[2] time step: METTS(nsamples = 100, nchains = 4, cutoff = 1e-12, seed = 1) with dbeta = 0.2, 0.1, 0.05 (n = β/dbeta steps")
line("    of τ = dbeta/2, the same random numbers); 'paired samples': samples (of 35 per chain, warm-up included)")
line("    before the two chains first visit different product states")
hs = [0.2, 0.1, 0.05]
scan("dbeta", [METTS(nsamples = 100, nchains = 4, dbeta = h, cutoff = 1.0e-12, seed = 1) for h in hs], hs, [2.0])

line("\n[3] truncation: METTS(nsamples = 100, nchains = 4, dbeta = 0.1, seed = 1) with cutoff = 1e-6, 1e-8, 1e-10, 1e-12")
cs = [1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12]
scan("cutoff", [METTS(nsamples = 100, nchains = 4, dbeta = 0.1, cutoff = c, seed = 1) for c in cs], cs, [2.0])
line("\n# wall time ", round(Int, time() - t0), " s")

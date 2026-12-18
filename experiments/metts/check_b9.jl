# B9 cross-check (Heisenberg chain L = 32, Sz = 0, β = 4): the benchmark run (4 chains × 25 samples
# after nwarmup = 10, seed 905) gave E/L = -0.41109 ± 0.00207, flagged (ESS 18, R̂ 1.083), while
# purification (examples/output/purification_B9.dat) gives -0.41635 ± 3e-5: z = +2.5.
# Here: the same 4 chains (same RNG streams metts_rng(905, 1, c)) recorded from the first sample
# (nwarmup = 0) and extended, plus 4 new chains (c = 5..8). Samples 11..35 of chains 1..4 are the
# benchmark's kept samples. The time series go to check_b9_series.txt (one line per chain).
#
# Run from the package root:
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --project=. experiments/metts/check_b9.jl
using FiniteTemperatureMPS
using Printf, Statistics

const PURIF = -0.41635225          # purification_B9.dat, β = 4 (error 2.7e-5)
const NSAMP = parse(Int, get(ENV, "B9_NSAMP", "75"))
const NCHAINS = parse(Int, get(ENV, "B9_NCHAINS", "8"))

model = HeisenbergChain(L = 32)
ens = Canonical(Sz = 0)
β = 4.0
method = METTS(nsamples = 100, nchains = 4, nwarmup = 10, dbeta = 0.1, cutoff = 1.0e-10, maxdim = 300, seed = 905)
s = MettsSampler(model, β; ensemble = ens, method)
println(describe(model), ", ", describe(ens), ", β = ", β, "\n", describe(method), "\n", NCHAINS, " chains × ", NSAMP,
    " samples from the first one (nwarmup = 0)")
flush(stdout)

outfile = joinpath(@__DIR__, "check_b9_series.txt")
open(outfile, "w") do io
    println(io, "# B9 β = 4, E/L of every sample from the first (nwarmup = 0); one chain per line; chain c uses metts_rng(905, 1, c)")
end
chains = MettsChain[]
for c in 1:NCHAINS
    t = @elapsed ch = metts_chain(s, metts_rng(905, 1, c); nsamples = NSAMP, nwarmup = 0)
    push!(chains, ch)
    open(outfile, "a") do io
        println(io, join(ch["energy"], " "))
    end
    @printf("chain %d: %.0f s, mean E/L of samples 1-10 / 11-35 / 36-end: %.5f %.5f %.5f, max χ %d\n", c, t,
        mean(ch["energy"][1:10]), mean(ch["energy"][11:min(35, end)]), mean(ch["energy"][36:end]),
        maximum(ch["maxlinkdim"]))
    flush(stdout)
end

E = [ch["energy"] for ch in chains]
println("\nmean E/L over chains, by sample window (relaxation from the random start), purification ", PURIF)
for (a, b) in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 35), (36, 50), (51, NSAMP))
    b ≤ NSAMP || continue
    x = [mean(e[a:b]) for e in E]
    @printf("  samples %3d-%3d  %.5f ± %.5f (chain spread / √C)   Δ = %+.5f\n", a, b, mean(x), std(x) / sqrt(length(x)),
        mean(x) - PURIF)
end

println("\nestimates (markov_estimate over chains) and z = (E - purification)/error")
function show_est(label, sel, keep)
    est = markov_estimate([e[keep] for e in E[sel]])
    @printf("  %-44s %.5f ± %.5f  z = %+5.2f  τ_int %5.2f  ESS %6.1f  R̂ %.3f\n", label, est.value, est.error,
        (est.value - PURIF) / est.error, est.tau_int, est.ess, est.rhat)
end
show_est("benchmark: chains 1-4, samples 11-35", 1:4, 11:35)
show_est("chains 1-4, samples 11-$NSAMP", 1:4, 11:NSAMP)
show_est("chains 1-4, samples 36-$NSAMP", 1:4, 36:NSAMP)
NCHAINS > 4 && show_est("chains 5-$NCHAINS, samples 11-35", 5:NCHAINS, 11:35)
NCHAINS > 4 && show_est("chains 5-$NCHAINS, samples 11-$NSAMP", 5:NCHAINS, 11:NSAMP)
show_est("all chains, samples 11-$NSAMP", 1:NCHAINS, 11:NSAMP)
show_est("all chains, samples 21-$NSAMP", 1:NCHAINS, 21:NSAMP)
show_est("all chains, samples 36-$NSAMP", 1:NCHAINS, 36:NSAMP)
println("\nseries: ", outfile)

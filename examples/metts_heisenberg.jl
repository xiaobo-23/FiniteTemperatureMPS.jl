# METTS for the spin-1/2 Heisenberg chain, against exact diagonalization (ED)
#
#     H = J Σ_j S_j·S_{j+1},   J = 1,   L = 12,   open boundaries,   sector Sᶻ_tot = 0 (924 states)
#
# 1. `simulate` at β = 0.5, 1, 2, 4 and `metts_report`: every column with its error bar, the
#    deviation from ED in units of the error bar (Δ/σ), and the convergence diagnostics of the 4
#    Markov chains (Gelman–Rubin R̂, integrated autocorrelation time τ_int, effective samples).
#    With 200 samples (4 chains × 50) the high-temperature points are flagged as unreliable: at
#    β = 1 one chain starts far off and the chains disagree (R̂ ≈ 1.19, τ_int ≈ 11). Continued to
#    4 × 400 samples, the same chains give τ_int = 3.4, R̂ = 1.02 and E/L = -0.2125 ± 0.0079
#    (ED: -0.2164); the autocorrelation decays slowly (ρ = 0.45, 0.14, 0.05, 0.03 at lags 1, 3,
#    10, 20 samples): high temperatures need more samples (examples/metts_benchmarks.jl).
# 2. Systematic errors with common random numbers. Chain c of a run with dβ, dβ/2 or cutoff/100
#    uses the same random numbers (`metts_rng(seed, k, c)`), so it collapses to the same product
#    states as long as the METTS of the two runs are nearly equal. The paired differences of the
#    measurements then estimate the systematic change with a much smaller statistical error than
#    either run (`markov_estimate` of the difference series is unbiased even after the two chains
#    have drifted apart).
# 3. One β by hand, β = 0.5: chains from `metts_chain`, combined by `chain_estimates`, for the
#    collapse cycles :auto (P0, z, P1, z), :pairs (P0, P1) and :z. z-only chains decorrelate slowly
#    at high temperature (τ_int ∝ 1/β²): R̂ and the effective sample size flag them.
#
# Run from the package root (≈ 7 min on 2 BLAS threads, 1.5 of them compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_heisenberg.jl
# Output: examples/output/metts_heisenberg_L12_sz0.dat (METTS with error bars next to ED; the last
# line holds the largest deviations); the printed output of a run is in
# examples/output/metts_heisenberg.txt.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))
using Statistics: mean

model = Heisenberg(Chain(12))
ens = Canonical(Sz = 0)
betas = [0.5, 1.0, 2.0, 4.0]
method = METTS(nsamples = 200, nchains = 4, dbeta = 0.1, seed = 1)
outdir = mkpath(joinpath(@__DIR__, "output"))

# ---------------------------------------------------------------------------------------------
println("1. ", describe(model), ", ", describe(ens), "\n   ", describe(method))
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
met = simulate(method, model, betas; ensemble = ens)
println("   evolver: ", met.meta["evolver"], " (", met.meta["evolver_rule"], ")\n   collapse cycle: ", met.meta["collapse"])
metts_report(met, ed)
println("   -> ", relpath(write_dat(joinpath(outdir, "metts_heisenberg_L12_sz0.dat"), met; reference = ed)))
flush(stdout)

# ---------------------------------------------------------------------------------------------
# 2. Paired differences: chain c of run a and of run b use the same random numbers.
β, nchains, nsamples = 2.0, 4, 25
println("\n2. systematic errors at β = $β: paired differences of $nchains chains × $nsamples samples")
chains(m) = (s = MettsSampler(model, β; ensemble = ens, method = m);
    [metts_chain(s, metts_rng(m.seed, 1, c); nsamples) for c in 1:nchains])
ref = chains(method)
@printf("   %-16s %9s %24s %24s\n", "run b", "same |i⟩", "E_b - E_a", "ss_nn_b - ss_nn_a")
for (label, m) in (("dβ = 0.05", METTS(method; dbeta = 0.05)), ("cutoff = 1e-12", METTS(method; cutoff = 1.0e-12)))
    b = chains(m)
    same = mean(mean(x.configs .== y.configs) for (x, y) in zip(ref, b))
    d = Dict(n => markov_estimate([y[n] .- x[n] for (x, y) in zip(ref, b)]) for n in ("energy", "ss_nn"))
    @printf("   %-16s %8.0f%% %+12.2e ± %.1e %+12.2e ± %.1e\n", label, 100same, d["energy"].value, d["energy"].error,
        d["ss_nn"].value, d["ss_nn"].error)
end
k = findfirst(==(β), betas)
@printf("   statistical error bars of part 1 at β = %g: energy %.1e, ss_nn %.1e\n", β, errorbars(met, "energy")[k],
    errorbars(met, "ss_nn")[k])
println("""   The time-step error is ∝ dβ²: the dβ = 0.1 run is off by ≈ 4/3 of the first difference, far
   below its statistical error; the truncation error (second line) is smaller still.""")
flush(stdout)

# ---------------------------------------------------------------------------------------------
# 3. Collapse cycles at high temperature, by hand
β = 0.5
println("\n3. one β by hand, β = $β, ED: E/L = ", @sprintf("%.6f", ed["energy"][1]))
@printf("   %-6s %22s %7s %7s %6s  %s\n", "cycle", "E/L", "Δ/σ", "τ_int", "R̂", "collapse bases")
for collapse in (:auto, :pairs, :z)
    m = METTS(method; collapse)
    s = MettsSampler(model, β; ensemble = ens, method = m)
    est = chain_estimates([metts_chain(s, metts_rng(m.seed, 1, c)) for c in 1:m.nchains])["energy"]
    @printf("   %-6s %10.6f ± %.6f %+7.2f %7.2f %6.3f  %s\n", collapse, est.value, est.error,
        (est.value - ed["energy"][1]) / est.error, est.tau_int, est.rhat, join(string.(s.cycle), ", "))
    (est.rhat > 1.05 || est.ess < 50) &&
        @printf("          unreliable error bar: %.0f effective samples, R̂ = %.3f\n", est.ess, est.rhat)
end

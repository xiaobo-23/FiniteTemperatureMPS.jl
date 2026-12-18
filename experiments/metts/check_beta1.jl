# Heisenberg L = 12, Sz = 0, β = 1: is τ_int ≈ 11 (examples/metts_heisenberg.jl, 4 × 50 samples) real?
# Same chains as the example (seed 1, k = 2), continued to 400 samples per chain.
using FiniteTemperatureMPS
using Printf, Statistics
model, ens = Heisenberg(Chain(12)), Canonical(Sz = 0)
m = METTS(nsamples = 200, nchains = 4, dbeta = 0.1, seed = 1)
s = MettsSampler(model, 1.0; ensemble = ens, method = m)
t = @elapsed chains = [metts_chain(s, metts_rng(1, 2, c); nsamples = 400) for c in 1:4]
E = simulate(ExactDiag(), model, [1.0]; ensemble = ens)["energy"][1]
@printf("%.0f s; ED E/L = %.6f\n", t, E)
for n in (50, 100, 200, 400)
    e = markov_estimate([c["energy"][1:n] for c in chains])
    @printf("n = %3d per chain: E = %.5f ± %.5f (within %.5f, between %.5f), tau %.2f, Rhat %.3f, (E-ED)/σ = %+.2f; chain means %s\n",
        n, e.value, e.error, e.error_within, e.error_between, e.tau_int, e.rhat, (e.value - E) / e.error,
        join((@sprintf("%.4f", mean(c["energy"][1:n])) for c in chains), " "))
end
# blocks of 50 along each chain
for c in 1:4
    println("chain $c block means (50): ", join((@sprintf("%.4f", mean(chains[c]["energy"][i:i+49])) for i in 1:50:351), " "))
end
# autocorrelation of all chains around the grand mean, lags 0..40
x = [c["energy"] for c in chains]; μ = mean(reduce(vcat, x)); v = mean(var.(x; corrected = false))
ρ(t) = mean(mean((y[1:end-t] .- mean(y)) .* (y[1+t:end] .- mean(y))) for y in x) / v
println("rho(t), t = 0..20, 30, 40: ", join((@sprintf("%.3f", ρ(t)) for t in [0:20; 30; 40]), " "))

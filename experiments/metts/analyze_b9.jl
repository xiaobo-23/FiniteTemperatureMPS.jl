# Analysis of experiments/metts/check_b9_series.txt (B9, β = 4): relaxation from the random start,
# plain vs split R̂, and MSER truncation points. Standalone (no ITensors):
#   julia experiments/metts/analyze_b9.jl
using Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "..", "src", "core", "statistics.jl"))            # markov_estimate
include(joinpath(@__DIR__, "..", "..", "src", "methods", "metts", "statistics.jl"))   # specific heat
const PURIF = -0.41635225
lines = filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(joinpath(@__DIR__, "check_b9_series.txt")))
E = [parse.(Float64, split(l)) for l in lines]
C, n = length(E), length(E[1])
println("$C chains × $n samples; block means of 5 samples (Δ from purification, 1e-3):")
for (c, e) in enumerate(E)
    @printf("  chain %d: %s\n", c, join([@sprintf("%+6.1f", 1e3 * (mean(e[k:k+4]) - PURIF)) for k in 1:5:n-4], " "))
end
function splitrhat(chs)
    m = length(chs[1]) ÷ 2
    halves = vcat([[c[1:m], c[end-m+1:end]] for c in chs]...)
    return markov_estimate(halves).rhat
end
# MSER: truncation d minimizing Σ_{i>d}(x_i - x̄_d)²/(n-d)², d ≤ n/2 (White 1997), on batch means of 5 (MSER-5)
function mser(x; batch = 1)
    nb = length(x) ÷ batch
    y = [mean(x[(k-1)*batch+1:k*batch]) for k in 1:nb]
    best, dbest = Inf, 0
    for d in 0:(nb ÷ 2)
        z = y[d+1:end]
        v = sum(abs2, z .- mean(z)) / length(z)^2
        v < best && ((best, dbest) = (v, d))
    end
    return dbest * batch
end
println("\nwindow                         value      error     z    τ_int  R̂ plain  R̂ split")
for (lab, sel, a, b) in (("chains 1-4, 11-35 (benchmark)", 1:4, 11, 35), ("chains 1-4, 11-75", 1:4, 11, 75),
        ("chains 5-8, 11-35", 5:8, 11, 35), ("all, 11-35", 1:C, 11, 35), ("all, 11-75", 1:C, 11, 75),
        ("all, 21-75", 1:C, 21, 75), ("all, 36-75", 1:C, 36, 75), ("all, 51-75", 1:C, 51, 75), ("all, 1-75", 1:C, 1, 75))
    chs = [e[a:b] for e in E[sel]]
    est = markov_estimate(chs)
    @printf("  %-28s %.5f  %.5f  %+5.2f  %5.2f  %6.3f  %6.3f\n", lab, est.value, est.error, (est.value - PURIF) / est.error,
        est.tau_int, est.rhat, splitrhat(chs))
end
println("\nMSER truncation per chain (all 75 samples; batch 1 / batch 5): ",
    join([string(mser(e), "/", mser(e; batch = 5)) for e in E], "  "))

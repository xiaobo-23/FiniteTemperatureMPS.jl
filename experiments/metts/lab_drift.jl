# Drift (warm-up) diagnostics on exact METTS chains and on the B9 series: split-R̂ vs a Geweke-type
# z-score of (first halves - second halves) with `markov_estimate` errors.
# Run: OPENBLAS_NUM_THREADS=2 julia --startup-file=no experiments/metts/lab_drift.jl [R]
include("lab_errorbars_defs.jl")

function drift_z(chs)
    n = length(chs[1]); m = n ÷ 2
    a = markov_estimate([c[1:m] for c in chs]); b = markov_estimate([c[(n - m + 1):n] for c in chs])
    return (a.value - b.value) / sqrt(a.error^2 + b.error^2)
end

function case(name, cycle, idx, β; C = 4, n = 100, nwarm = 10, R = 2000, seed = 1)
    st, T = tables(cycle, idx, β)
    rng = MersenneTwister(seed)
    zmax = zeros(R); ze = zeros(R); inside = falses(R)
    for r in 1:R
        runs = [run_chain(st, T, cycle, nwarm, n, rng) for _ in 1:C]
        es, h2s, ss = [x[1] for x in runs], [x[2] for x in runs], [x[3] for x in runs]
        hs = [L .* e for e in es]; hbar = mean(mean.(hs))
        us = [β^2 / L .* (h2 .- 2hbar .* h) for (h, h2) in zip(hs, h2s)]
        zs = [drift_z(x) for x in (es, ss, us)]
        zmax[r] = maximum(abs, zs); ze[r] = zs[1]
        a = markov_estimate(es)
        inside[r] = abs(a.value - st.exact_e) < 2a.error
    end
    @printf("%-5s β=%4.2f nwarm=%2d | drift |z| > 2.5 / 3 / 4 (any column): %.3f %.3f %.3f | energy z: mean %+.2f std %.2f | E 2σ cov all %.3f, |z|≤3: %.3f\n",
        name, β, nwarm, mean(zmax .> 2.5), mean(zmax .> 3), mean(zmax .> 4), mean(ze), std(ze), mean(inside), mean(inside[zmax .≤ 3]))
    flush(stdout)
end
const R = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2000
for β in (0.25, 1.0, 4.0)
    case("auto", [:A, :z, :B, :z], SEC, β; R)
end
case("pair", [:A, :B], SEC, 0.25; R)
case("xz", [:x, :z], collect(1:D), 1.0; R)
for β in (1.0, 4.0)
    case("auto", [:A, :z, :B, :z], SEC, β; nwarm = 0, R)
end
case("z", [:z], SEC, 4.0; nwarm = 0, R)
case("auto", [:A, :z, :B, :z], SEC, 4.0; nwarm = 0, n = 400, R = R ÷ 2)

# The B9 comparison uses saved MPS samples, unlike the exact-chain experiments above.
function b9_drift(path)
    if !isfile(path)
        println("Skipping B9: run experiments/metts/check_b9.jl first.")
        return
    end
    purif = -0.41635225
    E = [parse.(Float64, split(l)) for l in eachline(path) if !startswith(l, "#") && !isempty(strip(l))]
    println("\nB9 β = 4 energy series (8 chains): drift z and split-R̂ per window")
    for (lab, sel, a, b) in (("chains 1-4, 11-35 (benchmark)", 1:4, 11, 35), ("chains 1-4, 11-75", 1:4, 11, 75),
            ("chains 5-8, 11-35", 5:8, 11, 35), ("all, 11-75", 1:8, 11, 75), ("all, 21-75", 1:8, 21, 75),
            ("all, 36-75", 1:8, 36, 75), ("all, 41-75", 1:8, 41, 75), ("all, 51-75", 1:8, 51, 75))
        chs = [e[a:b] for e in E[sel]]
        est = markov_estimate(chs)
        @printf("  %-30s E = %.5f ± %.5f (z vs purification %+5.2f)  drift z %+5.2f  split-R̂ %.3f  ESS %5.1f\n", lab, est.value,
            est.error, (est.value - purif) / est.error, drift_z(chs), rhat_split(chs), est.ess)
    end
end
b9_drift(joinpath(@__DIR__, "check_b9_series.txt"))

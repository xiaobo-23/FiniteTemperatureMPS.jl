# Test the energy skewness diagnostic on exact B2 chains: julia experiments/metts/lab_lowT_skew.jl
include("lab_lowT_defs.jl")

println("sample skewness g1 of all energy samples as a warning: recall = fraction of runs with |z| > 2 that are flagged")
for β in (1.0, 2.0, 4.0, 8.0), n in (25, 100)
    ex = exact_avg(β)
    data, T = chains_setup(β)
    rng = MersenneTwister(3)
    zs, gs = Float64[], Float64[]
    for run in 1:2000
        ch = [run_chain(data, T, rng; n) for _ in 1:4]
        hs = [h ./ L for h in first.(ch)]
        a = markov_estimate(hs)
        push!(zs, (a.value - ex.E) / a.error); push!(gs, g1(reduce(vcat, hs)))
    end
    bad = abs.(zs) .> 2
    @printf("β = %g n = %3d: coverage %.1f%%, g1 quartiles %.2f %.2f %.2f; g1 of bad runs: median %.2f\n", β, n,
        100 * mean(.!bad), quantile(gs, 0.25), median(gs), quantile(gs, 0.75), count(bad) > 0 ? median(gs[bad]) : NaN)
    for thr in (1.0, 1.5, 2.0, 3.0)
        f = gs .> thr
        @printf("    g1 > %.1f: flagged %5.1f%%, recall %5.1f%%, coverage unflagged %.1f%%\n", thr, 100 * mean(f),
            count(bad) > 0 ? 100 * count(f .& bad) / count(bad) : NaN, count(.!f) > 0 ? 100 * mean(.!bad[.!f]) : NaN)
    end
    flush(stdout)
end

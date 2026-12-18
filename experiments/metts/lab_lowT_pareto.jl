# Test the Pareto tail diagnostic on exact B2 chains: julia experiments/metts/lab_lowT_pareto.jl
include("lab_lowT_defs.jl")
include("pareto.jl")

println("Pareto k̂ of all energy samples (both tails) as a warning; threshold min(1 - 1/log10(S), 0.7); recall = flagged fraction of runs with |z| > 2")
# sanity: known distributions
rng0 = MersenneTwister(9)
@printf("sanity (S = 400): normal %.2f, exponential %.2f, Pareto(α=2, k=0.5) %.2f, Pareto(α=1.25, k=0.8) %.2f, uniform %.2f\n",
    median([_pareto_khat(randn(rng0, 400)) for _ in 1:200]), median([_pareto_khat(-log.(rand(rng0, 400))) for _ in 1:200]),
    median([_pareto_khat(rand(rng0, 400) .^ (-1 / 2)) for _ in 1:200]), median([_pareto_khat(rand(rng0, 400) .^ (-1 / 1.25)) for _ in 1:200]),
    median([_pareto_khat(rand(rng0, 400)) for _ in 1:200]))
for β in (1.0, 2.0, 4.0, 8.0), n in (25, 100)
    ex = exact_avg(β)
    data, T = chains_setup(β)
    rng = MersenneTwister(3)
    zs, ks, zC, kC = Float64[], Float64[], Float64[], Float64[]
    for run in 1:1000
        ch = [run_chain(data, T, rng; n) for _ in 1:4]
        hs = [h ./ L for h in first.(ch)]
        a = markov_estimate(hs)
        push!(zs, (a.value - ex.E) / a.error); push!(ks, _pareto_khat(reduce(vcat, hs)))
        hs0, h2s = first.(ch), last.(ch)
        c = _specific_heat_estimate(hs0, h2s, β, L)
        us = [β^2 / L .* (h2 .- 2 * mean(mean.(hs0)) .* h) for (h, h2) in zip(hs0, h2s)]
        push!(zC, (c.value - ex.C) / c.error); push!(kC, _pareto_khat(reduce(vcat, us)))
    end
    thr = _khat_threshold(4n)
    for (name, z, k) in (("E", zs, ks), ("C", zC, kC))
        bad = abs.(z) .> 2; f = k .> thr
        @printf("β = %g n = %3d %s: coverage %.1f%%, k̂ quartiles %.2f %.2f %.2f (thr %.2f): flagged %5.1f%%, recall %5.1f%%, coverage unflagged %.1f%%, flagged %.1f%%\n",
            β, n, name, 100 * mean(.!bad), quantile(k, 0.25), median(k), quantile(k, 0.75), thr, 100 * mean(f),
            count(bad) > 0 ? 100 * count(f .& bad) / count(bad) : NaN, count(.!f) > 0 ? 100 * mean(.!bad[.!f]) : NaN,
            count(f) > 0 ? 100 * mean(.!bad[f]) : NaN)
    end
    flush(stdout)
end

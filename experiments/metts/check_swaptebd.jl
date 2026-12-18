# Exact METTS average with SwapTEBD (fermionic swap signs, ring), and the dβ² scaling of its
# step bias. Short check (≤ 2 min).
include(joinpath(@__DIR__, "..", "..", "test", "common.jl"))
const FTM = FiniteTemperatureMPS

function all_configs(basis, sites)
    blocks = collapse_blocks(basis, length(sites))
    return [collect(c) for c in Iterators.product((1:prod(dim.(sites[blk])) for blk in blocks)...)]
end

function exact_avg(model, β, dβ, basis, ev)
    s = MettsSampler(model, β; method = METTS(dbeta = dβ, evolver = ev))
    w, avg = Float64[], Dict(n => Float64[] for n in s.names)
    for c in all_configs(basis, s.sites)
        phi, ln = metts_evolve(s, product_state(s.sites, c, basis))
        push!(w, exp(2ln))
        m = measure(s, phi)
        foreach(n -> push!(avg[n], m[n]), s.names)
    end
    return log(sum(w)) / nsites(model), Dict(n => dot(w, avg[n]) / sum(w) for n in s.names)
end

rng = MersenneTwister(5)
β = 0.5
cases = [
    ("spinless L=4 t2 Fourier", ref_spinless(4; t2 = 0.5, V = 0.5, mu = 0.2), FourierBasis()),
    ("spinless L=4 t2 custom", ref_spinless(4; t2 = 0.5, V = 0.5, mu = 0.2), CustomBasis(Matrix(qr(randn(rng, 2, 2)).Q))),
    ("ring L=4 h=0.2 z", HeisenbergChain(L = 4, periodic = true, h = 0.2), ZBasis()),
    ("spinless ring L=4 Fourier", SpinlessFermions(Chain(4; periodic = true); V = 0.5, mu = 0.2), FourierBasis()),
    ("hubbard L=3 pairs", ref_hubbard(3; mu = 0.4), PairBasis(offset = 1)),
]
for (label, model, basis) in cases
    ed = simulate(ExactDiag(), model, [β])
    t = @elapsed (lnZ, avg) = exact_avg(model, β, 0.125, basis, SwapTEBD())
    @printf("%-28s lnZ %+.1e  %s  (%.1f s)\n", label, lnZ - ed["lnZ"][1],
        join((@sprintf("%s %+.1e", n, avg[n] - ed[n][1]) for n in sort(collect(keys(avg)))), "  "), t)
    flush(stdout)
end
for (label, model) in (("xxz L=4 h=0.2 open", ref_xxz(4; h = 0.2)), ("ring L=4 h=0.2", HeisenbergChain(L = 4, periodic = true, h = 0.2)))
    β = 2.0
    ed = simulate(ExactDiag(), model, [β])
    b = map((0.5, 0.25)) do dβ
        lnZ, avg = exact_avg(model, β, dβ, ZBasis(), SwapTEBD())
        (avg["energy"] - ed["energy"][1], lnZ - ed["lnZ"][1])
    end
    @printf("%-28s β = 2: bias E %+.2e → %+.2e (ratio %.2f), lnZ %+.2e → %+.2e (ratio %.2f)\n", label,
        b[1][1], b[2][1], b[1][1] / b[2][1], b[1][2], b[2][2], b[1][2] / b[2][2])
    flush(stdout)
end

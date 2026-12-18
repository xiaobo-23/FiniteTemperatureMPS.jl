# Exact METTS average with TEBD at dβ, dβ/2, dβ/4: bias ratio (expected ≈ 4: Ũ Hermitian, even series in τ)
include(joinpath(@__DIR__, "..", "..", "test", "common.jl"))
const FTM = FiniteTemperatureMPS
function configs(sites)
    return [collect(c) for c in Iterators.product((1:dim(s) for s in sites)...)]
end
for (label, model, β) in (("xxz L=4 h=0.2", ref_xxz(4; h = 0.2), 2.0), ("hubbard L=3 mu=0.4", ref_hubbard(3; mu = 0.4), 2.0),
                          ("spinless L=4 t2", ref_spinless(4; t2 = 0.5, V = 0.5, mu = 0.2), 2.0))
    ed = simulate(ExactDiag(), model, [β])
    biasE, biasZ = Float64[], Float64[]
    for dβ in (0.5, 0.25, 0.125)
        t = @elapsed begin
            s = MettsSampler(model, β; method = METTS(dbeta = dβ, evolver = TEBD()))
            w, e = Float64[], Float64[]
            for c in configs(s.sites)
                phi, ln = metts_evolve(s, product_state(s.sites, c, ZBasis()))
                push!(w, exp(2ln)); push!(e, measure(s, phi)["energy"])
            end
        end
        push!(biasE, dot(w, e) / sum(w) - ed["energy"][1])
        push!(biasZ, log(sum(w)) / nsites(model) - ed["lnZ"][1])
        @printf("%-20s dβ = %-6g nsteps %2d: bias E %+.3e, lnZ %+.3e (%.1f s)\n", label, dβ, s.nsteps, biasE[end], biasZ[end], t)
    end
    @printf("   ratios E: %.3f %.3f   lnZ: %.3f %.3f\n", biasE[1] / biasE[2], biasE[2] / biasE[3], biasZ[1] / biasZ[2], biasZ[2] / biasZ[3])
    flush(stdout)
end

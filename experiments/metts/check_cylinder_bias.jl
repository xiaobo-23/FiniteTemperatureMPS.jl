# Exact METTS averages (no sampling) for the Hubbard 2 × 3 cylinder of examples/metts_cylinder.jl
# (U = 4, N↑ = N↓ = 3, 400 states): Σᵢ⟨i|Ũ O Ũ|i⟩ / Σᵢ⟨i|Ũ²|i⟩ over the z-basis states of the
# sector, Ũ = the evolver's approximation of e^{-βH/2}. Its difference from ED is the step bias of
# the evolver at dβ = 0.25 (the example's setting), separate from the statistics. Short (≤ 2 min).
using FiniteTemperatureMPS
using ITensors, ITensorMPS, LinearAlgebra, Printf

model = Hubbard(Cylinder(2, 3); U = 4.0)
ens = Canonical(Nup = 3, Ndn = 3)
# Electron states: 1 = empty, 2 = ↑, 3 = ↓, 4 = ↑↓
configs = [collect(c) for c in Iterators.product(ntuple(_ -> 1:4, 6)...) if
    count(x -> x == 2 || x == 4, c) == 3 && count(x -> x == 3 || x == 4, c) == 3]
println(describe(model), ", ", describe(ens), ": ", length(configs), " product states")

function exact_avg(β, dβ, ev)
    s = MettsSampler(model, β; ensemble = ens, method = METTS(dbeta = dβ, evolver = ev))
    w, avg = Float64[], Dict(n => Float64[] for n in s.names)
    for c in configs
        phi, ln = metts_evolve(s, product_state(s.sites, c))
        push!(w, exp(2ln))
        m = measure(s, phi)
        foreach(n -> push!(avg[n], m[n]), s.names)
    end
    return Dict(n => dot(w, avg[n]) / sum(w) for n in s.names)
end

for β in (0.5, 1.0)
    ed = simulate(ExactDiag(), model, [β]; ensemble = ens)
    for (label, ev, dβ) in (("TEBD", TEBD(), 0.25), ("SwapTEBD", SwapTEBD(), 0.25), ("SwapTEBD", SwapTEBD(), 0.125))
        t = @elapsed avg = exact_avg(β, dβ, ev)
        @printf("β = %.1f  %-9s dβ = %.3f: bias %s  (%.1f s)\n", β, label, dβ,
            join((@sprintf("%s %+.1e", n, avg[n] - ed[n][1]) for n in sort(collect(keys(avg)))), "  "), t)
        flush(stdout)
    end
end

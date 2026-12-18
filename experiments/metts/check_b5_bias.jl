# Systematic bias of the METTS average for the Hubbard chain (B5 model, smaller L), by exact
# enumeration over all z product states of the sector: Σ_i ‖Ũ|i⟩‖² ⟨φ_i|O|φ_i⟩ / Σ_i ‖Ũ|i⟩‖² - ED.
using FiniteTemperatureMPS
using ITensors, ITensorMPS, Printf, LinearAlgebra
L = parse(Int, get(ARGS, 1, "4"))
model = Hubbard(Chain(L); U = 4.0)
ens = Canonical(Nup = L ÷ 2, Ndn = L ÷ 2)
# z configs of the sector (Electron: 1 Emp, 2 Up, 3 Dn, 4 UpDn)
nup(c) = count(x -> x == 2 || x == 4, c); ndn(c) = count(x -> x == 3 || x == 4, c)
cfgs = [collect(c) for c in Iterators.product(fill(1:4, L)...) if nup(c) == L ÷ 2 && ndn(c) == L ÷ 2]
println("L = $L, ", length(cfgs), " configs"); flush(stdout)
for β in (2.0, 8.0)
    ed = simulate(ExactDiag(), model, [β]; ensemble = ens)
    for dβ in (0.1, 0.05), cutoff in (1e-10,)
        t = @elapsed begin
            s = MettsSampler(model, β; ensemble = ens, method = METTS(dbeta = dβ, cutoff = cutoff))
            w = Float64[]; avg = Dict(n => Float64[] for n in s.names)
            for c in cfgs
                phi, ln = metts_evolve(s, product_state(s.sites, c, ZBasis()))
                push!(w, exp(2ln))
                m = measure(s, phi)
                foreach(n -> push!(avg[n], m[n]), s.names)
            end
        end
        parts = [@sprintf("%s %+.2e", n, dot(w, avg[n]) / sum(w) - ed[n][1]) for n in s.names if n != "density"]
        @printf("β = %g dβ = %-5g cutoff %.0e: lnZ %+.2e  %s  (%.1f s)\n", β, dβ, cutoff,
            log(sum(w)) / L - ed["lnZ"][1], join(parts, "  "), t)
        flush(stdout)
    end
end

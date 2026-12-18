# Exact free-fermion thermodynamics beyond exact diagonalization (L = 40):
# - open tight-binding chain at half filling: canonical (N = 20) vs grand canonical (μ = 0, where
#   ⟨N⟩ = 20 by particle–hole symmetry), and the bulk limit (periodic ring of L = 1000, grand
#   canonical; its finite-size corrections are exponentially small at these temperatures);
# - the U = 0 Hubbard chain at N↑ = N↓ = 20: the exact reference for MPS methods at L = 40.
#
# Run from the package root (about a second after loading):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/fermion_free_fermions.jl
# Output: examples/output/fermion_free_L40_canonical.dat, fermion_free_L40_grand.dat,
# fermion_free_bulk.dat and fermion_hubbard_U0_L40_canonical.dat.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

L = 40
betas = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
outdir = mkpath(joinpath(@__DIR__, "output"))

chain = SpinlessFermionChain(L = L, t = 1.0)
can = free_fermion_thermodynamics(chain, betas; ensemble = Canonical(N = L ÷ 2))
can.label = "can"
gc = free_fermion_thermodynamics(chain, betas)
gc.label = "gc"

# bulk: ring of Lb sites, h = -t Σ_j (c†_j c_{j+1} + h.c.) with c_{Lb+1} = c_1
Lb = 1000
ring = zeros(Lb, Lb)
for j in 1:Lb
    ring[j, mod1(j + 1, Lb)] = ring[mod1(j + 1, Lb), j] = -1.0
end
bulk = free_fermion_thermodynamics(ring, betas)
bulk.label = "bulk"

write_dat(joinpath(outdir, "fermion_free_L40_canonical.dat"), can; reference = gc)
write_dat(joinpath(outdir, "fermion_free_L40_grand.dat"), gc; reference = bulk)
write_dat(joinpath(outdir, "fermion_free_bulk.dat"), bulk)

println(describe(chain), ": canonical N = $(L ÷ 2) vs grand canonical μ = 0 vs bulk (ring, L = $Lb)")
@printf("%6s %7s | %10s %10s %10s | %9s %9s %9s | %9s %9s %9s\n", "β", "T", "E/L can", "E/L gc", "E/L bulk",
    "S/L can", "S/L gc", "S/L bulk", "C/L can", "C/L gc", "C/L bulk")
for (i, β) in enumerate(betas)
    @printf("%6.2f %7.3f | %10.6f %10.6f %10.6f | %9.6f %9.6f %9.6f | %9.6f %9.6f %9.6f\n", β, 1 / β,
        can["energy"][i], gc["energy"][i], bulk["energy"][i], can["entropy"][i], gc["entropy"][i], bulk["entropy"][i],
        can["specific_heat"][i], gc["specific_heat"][i], bulk["specific_heat"][i])
end
@printf("bulk ground state: E/L = %.6f (exact -2/π = %.6f)\n", bulk.meta["E0"] / Lb, -2 / π)

# U = 0 Hubbard chain: two species, canonical N↑ = N↓ = L/2
hub = HubbardChain(L = L, t = 1.0, U = 0.0)
ff = free_fermion_thermodynamics(hub, betas; ensemble = Canonical(Nup = L ÷ 2, Ndn = L ÷ 2))
write_dat(joinpath(outdir, "fermion_hubbard_U0_L40_canonical.dat"), ff)
@printf("\n%s, N↑ = N↓ = %d: E/L = %s (twice the spinless canonical energy: max deviation %.1e)\n", describe(hub), L ÷ 2,
    join((@sprintf("%.6f", e) for e in ff["energy"]), ", "), maximum(abs.(ff["energy"] .- 2 .* can["energy"])))
@printf("solver time: %.2f ms (L = %d, %d β values, two species)\n", 1000 * ff.meta["time_s"], L, length(betas))
println("wrote fermion_free_L40_canonical.dat, fermion_free_L40_grand.dat, fermion_free_bulk.dat, fermion_hubbard_U0_L40_canonical.dat in ", outdir)

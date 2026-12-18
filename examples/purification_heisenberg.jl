# Purification for spin-1/2 Heisenberg chains, H = J Σ_⟨ij⟩ S_i·S_j, J = 1.
#
# 1. Open chain, L = 12, in the sector Sz = 0 and in the grand-canonical ensemble (h = 0):
#    `simulate` vs exact diagonalization (924 and 4096 states). The evolver is chosen
#    automatically (TEBD: the Trotter gates act on 3 MPS sites, P_j A_j P_j+1).
# 2. Periodic chain, L = 8, Sz = 0, vs ED: a TEBD gate for the wrap bond (1, L) would span
#    2L - 1 = 15 MPS sites, so `evolver = :auto` takes SwapTEBD (two-site gates; site L is
#    brought next to site 1 by swap gates and moved back); nothing else changes. (maxdim
#    256 = 2⁸ is the exact rank of the 16-site purified state: only the step error is left.)
# 3. Open chain, L = 16, Sz = 0, with the building blocks (no ED): one `PurifiedState` is cooled
#    with `cool_to!`; at each β the thermodynamics and a custom observable, the correlations
#    ⟨S^z_c S^z_{c+r}⟩ from the central site c, which `simulate` does not compute by default.
#
# Run from the package root (≈ 2–3 min on 2 BLAS threads, about half of it compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_heisenberg.jl
# Output in examples/output/:
#     purification_heisenberg_L12_sz0.dat, purification_heisenberg_L12_gc.dat,
#     purification_heisenberg_L8_pbc_sz0.dat (purification next to ED);
#     purification_heisenberg_L16_sz0.dat (thermodynamics and correlations).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))
using ITensorMPS: maxlinkdim

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))

# One table row per β: purification, ED, the bond dimension χ and the discarded weight Σε.
function print_table(pur, ed)
    @printf("%5s | %12s %12s %8s | %9s %9s | %9s %9s | %10s %10s | %4s %8s\n", "β", "E/L purif", "E/L ED",
        "|ΔE/L|", "C/L pur", "C/L ED", "S/L pur", "S/L ED", "lnZ/L pur", "lnZ/L ED", "χ", "Σε")
    for (i, β) in enumerate(pur.betas)
        @printf("%5.2f | %12.8f %12.8f %8.1e | %9.6f %9.6f | %9.6f %9.6f | %10.6f %10.6f | %4d %8.1e\n", β,
            pur["energy"][i], ed["energy"][i], abs(pur["energy"][i] - ed["energy"][i]),
            pur["specific_heat"][i], ed["specific_heat"][i], pur["entropy"][i], ed["entropy"][i],
            pur["lnZ"][i], ed["lnZ"][i], pur.meta["maxlinkdim"][i], pur.meta["truncerr"][i])
    end
    println("max |purif - ED| over β:", join([@sprintf("  %s %.1e", n, e) for (n, e) in compare(pur, ed)]))
    @printf("evolver %s (%s); cost: purification %.1f s, %d steps\n", pur.meta["evolver"],
        pur.meta["evolver_rule"], pur.meta["time_s"], pur.meta["nsteps"][end])
end

method = Purification(dbeta = 0.05, cutoff = 1.0e-12, maxdim = 500)
betas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]

# 1. Open chain, L = 12: simulate vs ED --------------------------------------------------------
model = Heisenberg(Chain(12))
println(describe(model), "\n", describe(method))
for (ens, tag) in ((Canonical(Sz = 0), "sz0"), (GrandCanonical(), "gc"))
    pur = simulate(method, model, betas; ensemble = ens)
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    write_dat(joinpath(OUTDIR, "purification_heisenberg_L12_$tag.dat"), pur; reference = ed)
    println("\n", describe(ens), " (D = ", round(Int, pur.meta["D"]), " states)")
    print_table(pur, ed)
end

# 2. Periodic chain, L = 8: the same call; :auto picks SwapTEBD ---------------------------------
model = Heisenberg(Chain(8; periodic = true))
ens = Canonical(Sz = 0)
pur = simulate(Purification(dbeta = 0.1, cutoff = 1.0e-12, maxdim = 256), model, betas; ensemble = ens)
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
write_dat(joinpath(OUTDIR, "purification_heisenberg_L8_pbc_sz0.dat"), pur; reference = ed)
println("\n", describe(model), ", ", describe(ens))
print_table(pur, ed)

# 3. Open chain, L = 16: building blocks and a custom observable --------------------------------
L = 16
model = Heisenberg(Chain(L))
ens = Canonical(Sz = 0)
c = L ÷ 2
rs = 1:5
t0 = time()
ps = infinite_temperature_state(model, ens)     # the β = 0 state, ln Z = ln D
cache = ObservableMPOs([correlator("szsz_r$r", "Sz", c, "Sz", c + r) for r in rs], ps)
H = hamiltonian(ps)                              # reused by every thermodynamics call
cols = Dict{String, Vector{Float64}}()
println("\n", describe(model), ", ", describe(ens), ": ⟨S^z_c S^z_{c+r}⟩ from the central site c = $c")
@printf("%5s | %12s %9s %9s |%s | %4s %8s %7s\n", "β", "E/L", "C/L", "S/L",
    join([@sprintf("%10s", "r = $r") for r in rs]), "χ", "Σε", "time")
for β in betas
    cool_to!(ps, β; method.dbeta, method.cutoff, method.maxdim)
    th = thermodynamics(ps; H)
    corr = measure(cache, ps)
    for (n, v) in [pairs(th)...; ["szsz_r$r" => corr["szsz_r$r"] for r in rs]]
        push!(get!(cols, string(n), Float64[]), v)
    end
    @printf("%5.2f | %12.8f %9.6f %9.6f | %s | %4d %8.1e %6.1fs\n", β, th.energy, th.specific_heat, th.entropy,
        join([@sprintf("%10.6f", corr["szsz_r$r"]) for r in rs]), maxlinkdim(ps), ps.truncerr, time() - t0)
end
td = ThermalData(method_label(method), betas)
for n in ["energy", "specific_heat", "entropy", "lnZ", ["szsz_r$r" for r in rs]...]
    setcolumn!(td, n, cols[n])
end
merge!(td.meta, standard_meta(method, model, ens))
write_dat(joinpath(OUTDIR, "purification_heisenberg_L16_sz0.dat"), td)
@printf("Cost: L = 16 purification %.1f s (%d steps of %s)\n", time() - t0, ps.nsteps, ps.evolver)
println("wrote purification_heisenberg_{L12_sz0,L12_gc,L8_pbc_sz0,L16_sz0}.dat in ", OUTDIR)

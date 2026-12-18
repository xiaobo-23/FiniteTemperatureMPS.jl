# Purification and METTS vs exact diagonalization for the Hubbard chain (L = 6, t = 1, U = 4) in
# the canonical sector N↑ = N↓ = 3, with the method API of DESIGN.md.
#
# What to expect.
# - Purification is deterministic. Its error is the second-order Trotter error, O(dbeta²): a few
#   1e-5 in E/L for dbeta = 0.05, and 3e-4 in S/L and lnZ, which accumulate it over β.
# - METTS is unbiased but statistical. Its collapses alternate between pair states, which keep the
#   charges of each pair of sites and hence N↑ and N↓, and the occupation (z) basis
#   (src/methods/metts.jl §4). With 200 samples (4 chains × 50) the error bar of E/L falls from
#   0.04 at β = 0.5 to 0.001 at β = 4, and E/L and docc lie within 2σ of ED at every β (the z
#   columns). Successive samples are correlated (τ_int ≈ 2–6 at β ≤ 2, last column), so METTS
#   warns there that its chains are too short (fewer than 50 effective samples, or R̂ > 1.05):
#   raise nsamples for reliable error bars.
#
# Run from the package root (≈ 9 min on 2 BLAS threads, mostly METTS):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/fermion_hubbard_methods.jl
# Output: examples/output/fermion_hubbard_L6_purif.dat and fermion_hubbard_L6_metts.dat, each with
# the ED values next to the method's and a last line of maximum deviations.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

model = HubbardChain(L = 6, t = 1.0, U = 4.0, mu = 0.0)
ens = Canonical(Nup = 3, Ndn = 3)
betas = [0.5, 1.0, 2.0, 4.0]
outdir = mkpath(joinpath(@__DIR__, "output"))

ed = simulate(ExactDiag(), model, betas; ensemble = ens)
pur = simulate(Purification(dbeta = 0.05, cutoff = 1e-12, maxdim = 500), model, betas; ensemble = ens)
met = simulate(METTS(nsamples = 200, nwarmup = 10, dbeta = 0.05, seed = 1), model, betas; ensemble = ens)

write_dat(joinpath(outdir, "fermion_hubbard_L6_purif.dat"), pur; reference = ed)
write_dat(joinpath(outdir, "fermion_hubbard_L6_metts.dat"), met; reference = ed)

# METTS columns are sample means; their standard errors (if any) come from errorbars
err(td, name) = (e = errorbars(td, name); e === nothing ? fill(NaN, length(td.betas)) : e)
tau = get(met.meta, "tau_int", fill(NaN, length(betas)))
println(describe(model), ", ", describe(ens))
@printf("%5s | %11s %11s %20s %6s %8s\n", "β", "E/L ED", "E/L purif", "E/L METTS", "z", "τ_int")
for (i, β) in enumerate(betas)
    e, de = met["energy"][i], err(met, "energy")[i]
    @printf("%5.2f | %11.6f %11.6f %11.6f ± %.4f %6.2f %8.1f\n", β, ed["energy"][i], pur["energy"][i],
        e, de, (e - ed["energy"][i]) / de, tau[i])
end
@printf("%5s | %9s %9s %18s %6s | %8s %8s\n", "β", "docc ED", "docc pur", "docc METTS", "z", "S/L ED", "S/L pur")
for (i, β) in enumerate(betas)
    d, dd = met["docc"][i], err(met, "docc")[i]
    @printf("%5.2f | %9.6f %9.6f %9.6f ± %.4f %6.2f | %8.5f %8.5f\n", β, ed["docc"][i], pur["docc"][i],
        d, dd, (d - ed["docc"][i]) / dd, ed["entropy"][i], pur["entropy"][i])
end
for td in (pur, met)
    println("max |", td.label, " - ED|: ", join((@sprintf("%s %.1e", n, v) for (n, v) in compare(td, ed)), ", "))
end
println("wrote fermion_hubbard_L6_purif.dat and fermion_hubbard_L6_metts.dat in ", outdir)

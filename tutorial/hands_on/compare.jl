# From the project root: julia --project=. tutorial/hands_on/compare.jl
using FiniteTemperatureMPS
using Printf: @printf

model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
betas = [0.0, 0.5, 1.0]

ed = simulate(ExactDiag(), model, betas; ensemble = ens)
@assert ed["lnZ"][1] ≈ log(6) / 4

pur = simulate(Purification(dbeta = 0.05, maxdim = 16), model, betas; ensemble = ens)
xt = simulate(XTRG(maxdim = 16), model, betas; ensemble = ens)

sampler = METTS(nsamples = 200, nchains = 4, dbeta = 0.1, maxdim = 16, seed = 7)
met = simulate(sampler, model, betas; ensemble = ens)
random_mps = Typicality(nsamples = 64, dbeta = 0.1, maxdim = 16, seed = 11)
typ = simulate(random_mps, model, betas; ensemble = ens)

println("Energy per site (J = 1); SE = estimated standard error")
println(" beta          ED       Purif        XTRG       METTS        SE  Typicality        SE")
for (i, beta) in enumerate(betas)
    @printf("%5.2f %11.7f %11.7f %11.7f %11.7f %9.6f %11.7f %9.6f\n",
        beta, ed["energy"][i], pur["energy"][i], xt["energy"][i],
        met["energy"][i], errorbars(met, "energy")[i],
        typ["energy"][i], errorbars(typ, "energy")[i])
end

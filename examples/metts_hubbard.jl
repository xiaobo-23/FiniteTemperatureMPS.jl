# METTS for the Hubbard chain in three ensembles, against exact diagonalization (ED)
#
#     H = -t Σ_{j,σ} (c†_{jσ} c_{j+1,σ} + h.c.) + U Σ_j (n_{j↑} - ½)(n_{j↓} - ½) - μ Σ_j n_j,
#
# t = 1, U = 4, L = 6 sites, open boundaries, at β = 0.5 and 2:
#   (a) canonical N↑ = N↓ = 3 (half filling, 400 states; QN-conserving MPS);
#   (b) partial sector N↑ = 3 with N↓ free, μ = 0.5 (1280 states; no QNs);
#   (c) grand canonical, μ = 0.5 (4096 states; no QNs).
# The collapse cycle depends on the ensemble (`collapse = :auto`, printed below): canonical
# ensembles alternate symmetric pair collapses, which keep the fixed charges of every pair of
# neighbouring sites, with occupation-basis (z) collapses; the pair states of (b) superpose
# different N↓, so that N↓ fluctuates; the grand-canonical chain alternates "x" (FourierBasis)
# and z collapses. METTS then samples the requested ensemble without any reweighting, and each
# chain is checked against ED with `metts_report`. Fixed columns (the density in (a)) have no
# error bar and are not listed.
#
# Run from the package root (≈ 5 min on 2 BLAS threads, 1.5 of them compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_hubbard.jl
# Output: examples/output/metts_hubbard_L6_{canonical,partial,grand}.dat (METTS next to ED); the
# printed output of a run is in examples/output/metts_hubbard.txt.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

betas = [0.5, 2.0]
method = METTS(nsamples = 200, nchains = 4, dbeta = 0.1, seed = 1)
outdir = mkpath(joinpath(@__DIR__, "output"))
println(describe(method))

zs = Float64[]
for (label, model, ens) in [
        ("canonical", Hubbard(Chain(6); U = 4.0), Canonical(Nup = 3, Ndn = 3)),
        ("partial", Hubbard(Chain(6); U = 4.0, mu = 0.5), Canonical(Nup = 3)),
        ("grand", Hubbard(Chain(6); U = 4.0, mu = 0.5), GrandCanonical()),
    ]
    println("\n", label, ": ", describe(model), ", ", describe(ens))
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    met = simulate(method, model, betas; ensemble = ens)
    println("  evolver: ", met.meta["evolver"], ", QN-conserving sites: ", met.meta["conserve_qns"],
        "\n  collapse cycle: ", met.meta["collapse"])
    append!(zs, metts_report(met, ed))
    println("  -> ", relpath(write_dat(joinpath(outdir, "metts_hubbard_L6_$label.dat"), met; reference = ed)))
    flush(stdout)
end
@printf("\nall ensembles: %d of %d points within 2σ (%.0f%%; 95%% expected for exact Gaussian error bars)\n",
    count(x -> abs(x) < 2, zs), length(zs), 100 * count(x -> abs(x) < 2, zs) / length(zs))

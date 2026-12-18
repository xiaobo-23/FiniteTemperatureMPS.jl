# Purification and METTS vs exact diagonalization: spin-1/2 Heisenberg chain.
#
#     H = J Σ_j S_j·S_{j+1},   J = 1,   L = 10,   open boundaries,   β = 0.5, 1, 2, 4
#
# in the grand-canonical ensemble and in the sector Sᶻ_tot = 0. Each output column of the method
# is followed by its error bar (METTS) and by the ED value; the last line holds the largest
# deviations. Expected accuracy:
# - Purification: Trotter error O(dbeta²), about 1e-6 in E/L here (1e-5 in C/L and S/L);
# - METTS: statistical errors of 1e-3 to 3e-2 in E/L with 200 samples (4 chains × 50; the
#   "error" column), plus the same Trotter error. At β ≤ 1 successive samples are strongly
#   correlated, and METTS warns that these chains are too short (Sᶻ = 0, β = 1: R̂ = 1.2,
#   9 effective samples); raise nsamples there. METTS gives no lnZ or entropy columns.
#
# Run from the package root (≈ 11 min on 2 BLAS threads, most of it METTS):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/spin_heisenberg_methods.jl
# Output: examples/output/spin_heisenberg_L10_{purif,metts}_{gc,sz0}.dat.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

model = HeisenbergChain(L = 10)
betas = [0.5, 1.0, 2.0, 4.0]
outdir = mkpath(joinpath(@__DIR__, "output"))
methods = (
    Purification(dbeta = 0.05, cutoff = 1.0e-12, maxdim = 500),
    METTS(nsamples = 200, nwarmup = 10, dbeta = 0.05, seed = 1),
)
errstr(td, name, i) = (e = errorbars(td, name); e === nothing ? "-" : @sprintf("%.1e", e[i]))

for (tag, ens) in ("gc" => GrandCanonical(), "sz0" => Canonical(Sz = 0))
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    println("\n", describe(model), ", ", describe(ens))
    for method in methods
        t0 = time()
        td = simulate(method, model, betas; ensemble = ens)
        seconds = time() - t0
        file = write_dat(joinpath(outdir, "spin_heisenberg_L10_$(method_label(method))_$tag.dat"), td; reference = ed)
        @printf("  %s: %.1f s -> %s\n", describe(method), seconds, relpath(file))
        @printf("  %6s %12s %9s %12s %9s   %10s %9s %10s\n", "beta", "E/L", "error", "E/L ED", "|dev|",
            "C/L", "error", "C/L ED")
        for (i, β) in enumerate(td.betas)
            @printf("  %6.2f %12.7f %9s %12.7f %9.1e   %10.5f %9s %10.5f\n", β, td["energy"][i], errstr(td, "energy", i),
                ed["energy"][i], abs(td["energy"][i] - ed["energy"][i]), td["specific_heat"][i],
                errstr(td, "specific_heat", i), ed["specific_heat"][i])
        end
        println("  max |", td.label, " - ED|:", join((@sprintf("  %s %.1e", n, d) for (n, d) in compare(td, ed))))
    end
end

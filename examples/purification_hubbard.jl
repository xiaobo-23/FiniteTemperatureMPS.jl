# Purification vs exact diagonalization (ED) for Hubbard chains
#
#     H = -t Σ_{⟨ij⟩σ} (c†_{iσ} c_{jσ} + h.c.) + U Σ_j (n_{j↑} - ½)(n_{j↓} - ½) - μ Σ_j (n_j - 1),
#
# t = 1, U = 4, open boundaries.
# 1. L = 8, canonical sector N↑ = N↓ = 4 (half filling), β up to 8: case B5 of DESIGN.md §4, also
#    the benchmark of an earlier single-model code (reference values included below).
#    See examples/purification_benchmarks.jl for the version with
#    step-size extrapolation and error estimates.
# 2. L = 6, grand canonical at μ = 0.5 (density ≠ 1): the β = 0 state pairs each physical state
#    with its particle–hole partner on the ancilla, so N↑ and N↓ stay quantum numbers.
#
# Run from the package root (≈ 4 min on 2 BLAS threads; part 1 takes ≈ 3 min, half of it
# compilation: 160 TEBD steps, bond dimension at maxdim = 400 from β = 0.5 on; ED ≈ 30 s for its
# 4900 states):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_hubbard.jl
# Output: examples/output/purification_hubbard_L8.dat, purification_hubbard_L6_gc.dat (every
# column of purification next to ED).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))

function print_table(pur, ed)
    @printf("%5s | %12s %12s %8s | %9s %9s %8s | %9s %9s | %9s %9s | %4s %8s\n", "β", "E/L purif", "E/L ED",
        "|ΔE/L|", "docc pur", "docc ED", "|Δdocc|", "S/L pur", "S/L ED", "C/L pur", "C/L ED", "χ", "Σε")
    for (i, β) in enumerate(pur.betas)
        @printf("%5.1f | %12.8f %12.8f %8.1e | %9.6f %9.6f %8.1e | %9.6f %9.6f | %9.6f %9.6f | %4d %8.1e\n", β,
            pur["energy"][i], ed["energy"][i], abs(pur["energy"][i] - ed["energy"][i]),
            pur["docc"][i], ed["docc"][i], abs(pur["docc"][i] - ed["docc"][i]),
            pur["entropy"][i], ed["entropy"][i], pur["specific_heat"][i], ed["specific_heat"][i],
            pur.meta["maxlinkdim"][i], pur.meta["truncerr"][i])
    end
    println("max |purif - ED| over β:", join([@sprintf("  %s %.1e", n, e) for (n, e) in compare(pur, ed)]))
    @printf("evolver %s; cost: purification %.0f s (%d steps)\n", pur.meta["evolver"], pur.meta["time_s"],
        pur.meta["nsteps"][end])
end

# 1. L = 8 at half filling -----------------------------------------------------------------------
model = Hubbard(Chain(8); U = 4.0)
ens = Canonical(Nup = 4, Ndn = 4)
betas = [0.5, 1.0, 2.0, 4.0, 8.0]
method = Purification(dbeta = 0.05, cutoff = 1.0e-12, maxdim = 400, verbose = true)
println(describe(model), ", ", describe(ens), "\n", describe(method))
pur = simulate(method, model, betas; ensemble = ens)
ted = @elapsed ed = simulate(ExactDiag(), model, betas; ensemble = ens)
write_dat(joinpath(OUTDIR, "purification_hubbard_L8.dat"), pur; reference = ed)
print_table(pur, ed)
# E/L from the original check_exact_L8_N4_4.dat; no external data file is needed.
E_ref = [-0.87527533, -1.23757272, -1.43022902, -1.50715391, -1.52606740]
@printf("ED vs check_exact_L8_N4_4.dat (8 decimals): max |ΔE/L| = %.1e; ED %.0f s (%d states)\n",
    maximum(abs.(ed["energy"] .- E_ref)), ted, ed.meta["nstates"])

# 2. L = 6, grand canonical, μ = 0.5 -------------------------------------------------------------
model = Hubbard(Chain(6); U = 4.0, mu = 0.5)
betas = [0.0, 0.5, 1.0, 2.0, 4.0]
pur = simulate(Purification(dbeta = 0.05), model, betas)
ed = simulate(ExactDiag(), model, betas)
write_dat(joinpath(OUTDIR, "purification_hubbard_L6_gc.dat"), pur; reference = ed)
println("\n", describe(model), ", grand canonical: conserved ", pur.meta["conserve"],
    ", ancilla map ", pur.meta["ancilla_map"], " (Emp↔UpDn, Up↔Dn)")
print_table(pur, ed)
@printf("density: purification %s, ED %s\n", join([@sprintf("%.6f", x) for x in pur["density"]], " "),
    join([@sprintf("%.6f", x) for x in ed["density"]], " "))
println("wrote purification_hubbard_L8.dat and purification_hubbard_L6_gc.dat in ", OUTDIR)

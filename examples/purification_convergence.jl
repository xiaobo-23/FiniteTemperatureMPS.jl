# How to establish the accuracy of a purification run: step size, truncation, evolver, and
# thermodynamic consistency. Model: Heisenberg chain L = 12, Sz = 0 (case B1 of DESIGN.md §4).
# Exact diagonalization (ED, 924 states) is used only to show that the error estimates work;
# none of the checks needs it.
#
# 1. Step size dβ. Every step e^{-dβ H/2} has an O(dβ³) error, so results at fixed β have an
#    O(dβ²) error: halving dβ divides the change by 4 (`ratio` ≈ 4 shows that the step error
#    dominates), and the Richardson extrapolation (4 X(dβ/2) - X(dβ))/3 removes it. Both need
#    every step halved: here every β is a multiple of the largest dβ (otherwise steps are
#    shortened to land on β; then use `cool_to!(…; substeps = 2)` or `convergence_check`).
# 2. Truncation. Each SVD discards a weight ε (relative to the norm²), so the state moves by
#    ≈ √ε: errors of averages are O(√ε) per truncation, not O(ε). `meta["truncerr"]` (Σε) and
#    `meta["infidelity_estimate"]` (½(Σ√ε)²) are diagnostics; the check is a run with a
#    different maxdim/cutoff.
# 3. Accuracy floor of the cutoff. While χ < maxdim, the truncation is set by `cutoff`, and the
#    error levels off at ≈ √cutoff (E) to ≈ 10 √cutoff (C, ln Z): Richardson removes the step
#    error, not this one. Choose cutoff ≲ (target accuracy)².
# 4. Evolver. TEBD (Trotter gates spanning each term), SwapTEBD (two-site gates and swaps) and
#    TDVP (Hamiltonian MPO) at the same dβ: on this chain SwapTEBD applies the same Trotter
#    splitting as TEBD (same errors, ≈ 2× slower); TDVP has a ≈ 100× smaller step error here and
#    costs more per step.
# 5. Thermodynamic consistency on a fine β grid: E = -d(ln Z/L)/dβ, C = -β² dE/dβ, S ≥ 0. Here
#    ln Z comes from the norms and E from the state, so this checks the bookkeeping, without
#    reference.
# 6. `convergence_check`: 1 and 2 in one call; the result carries error bars (d<col> columns of
#    the .dat file). At cutoff 1e-12 its Richardson energy is limited by the floor of 3
#    (≈ 2e-6), inside the error bars.
#
# Run from the package root (≈ 4 min on 2 BLAS threads, ≈ 1.5 min of it compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_convergence.jl
# Output in examples/output/: purification_convergence_dbeta.dat (runs and ratios),
#     purification_convergence_maxdim.dat (error vs truncation),
#     purification_convergence_cutoff.dat (accuracy floor vs cutoff),
#     purification_convergence_B1.dat (convergence_check result with error bars, next to ED).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))
e(x) = @sprintf("%8.1e", x)

model = Heisenberg(Chain(12))
ens = Canonical(Sz = 0)
betas = [0.5, 1.0, 2.0, 4.0]
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
println(describe(model), ", ", describe(ens), ", β = ", betas)

# 1. Step size ----------------------------------------------------------------------------------
# cutoff 1e-14: the truncation error (≈ √1e-14 per step at most) stays below the step error
dbetas = [0.5, 0.25, 0.125]
runs = [simulate(Purification(dbeta = h, cutoff = 1.0e-14, maxdim = 1000), model, betas; ensemble = ens) for h in dbetas]
rich = richardson(runs[2], runs[3])         # (4 X(0.125) - X(0.25))/3
println("\n1. Step size: E/L - E_ED and ln Z/L - lnZ_ED for dβ = ", join(dbetas, ", "),
    "; ratio = (X(0.5) - X(0.25))/(X(0.25) - X(0.125)) ≈ 4; Richardson of 0.25 and 0.125")
@printf("%5s | %s | %6s %8s | %s | %6s %8s\n", "β", join([@sprintf("%8s", "dβ=$h") for h in dbetas], " "),
    "ratio", "Richard.", join([@sprintf("%8s", "dβ=$h") for h in dbetas], " "), "ratio", "Richard.")
for (i, β) in enumerate(betas)
    row = String[]
    for n in ("energy", "lnZ")
        x = [r[n][i] for r in runs]
        push!(row, join(e.(x .- ed[n][i]), " ") * @sprintf(" | %6.2f %s", (x[1] - x[2]) / (x[2] - x[3]),
            e(rich[n][i] - ed[n][i])))
    end
    @printf("%5.2f | %s | %s\n", β, row...)
end
td = ThermalData("purif_dbeta", betas)
for (h, r) in zip(dbetas, runs), n in ("energy", "lnZ")
    setcolumn!(td, "$(n)_dbeta$h", r[n])
end
setcolumn!(td, "energy_richardson", rich["energy"])
setcolumn!(td, "lnZ_richardson", rich["lnZ"])
write_dat(joinpath(OUTDIR, "purification_convergence_dbeta.dat"), td)
println("cost: ", join([@sprintf("dβ = %g: %.1f s", h, r.meta["time_s"]) for (h, r) in zip(dbetas, runs)], ", "))

# 2. Truncation -------------------------------------------------------------------------------
println("\n2. Truncation at dβ = 0.1 (cutoff 1e-12): error vs ED and the discarded weight, at β = 4")
@printf("%7s %5s %9s %11s %9s %9s %9s\n", "maxdim", "χ", "Σε", "½(Σ√ε)²", "|ΔE/L|", "|ΔlnZ/L|", "time")
open(joinpath(OUTDIR, "purification_convergence_maxdim.dat"), "w") do io
    println(io, "# ", describe(model), ", ", describe(ens), ", β = 4, dbeta = 0.1, cutoff = 1e-12; errors vs ED")
    @printf(io, "# %6s %6s %12s %12s %12s %12s\n", "maxdim", "chi", "truncerr", "infidelity", "dE", "dlnZ")
    for m in (8, 16, 32, 64, 128, 256)
        r = simulate(Purification(dbeta = 0.1, cutoff = 1.0e-12, maxdim = m), model, betas; ensemble = ens)
        χ, Σε, infid = r.meta["maxlinkdim"][end], r.meta["truncerr"][end], r.meta["infidelity_estimate"][end]
        dE, dlnZ = abs(r["energy"][end] - ed["energy"][end]), abs(r["lnZ"][end] - ed["lnZ"][end])
        @printf("%7d %5d %s %s    %s %s %8.1fs\n", m, χ, e(Σε), e(infid), e(dE), e(dlnZ), r.meta["time_s"])
        @printf(io, "  %6d %6d %12.4e %12.4e %12.4e %12.4e\n", m, χ, Σε, infid, dE, dlnZ)
    end
end
println("(at large maxdim the error saturates at the step error of dβ = 0.1)")

# 3. Accuracy floor of the cutoff --------------------------------------------------------------
println("\n3. Cutoff (maxdim 2000, not limiting): Richardson of dβ = 0.1 and 0.05, max error vs ED over β")
@printf("%7s %5s | %8s %8s %8s | %8s %7s\n", "cutoff", "χ", "|ΔE/L|", "|ΔC/L|", "|ΔlnZ/L|", "√cutoff", "time")
open(joinpath(OUTDIR, "purification_convergence_cutoff.dat"), "w") do io
    println(io, "# ", describe(model), ", ", describe(ens), ", β = ", betas,
        ", Richardson of dbeta = 0.1, 0.05, maxdim = 2000; max errors vs ED over β")
    @printf(io, "# %8s %6s %12s %12s %12s\n", "cutoff", "chi", "dE", "dC", "dlnZ")
    for cut in (1.0e-10, 1.0e-12, 1.0e-14, 1.0e-16)
        rs = [simulate(Purification(dbeta = h, cutoff = cut, maxdim = 2000), model, betas; ensemble = ens)
              for h in (0.1, 0.05)]
        r = richardson(rs...)
        errs = [maximum(abs.(r[n] .- ed[n])) for n in ("energy", "specific_heat", "lnZ")]
        χ = maximum(rs[2].meta["maxlinkdim"])
        @printf("%7.0e %5d | %s %s %s | %s %6.1fs\n", cut, χ, e.(errs)..., e(sqrt(cut)),
            sum(x -> x.meta["time_s"], rs))
        @printf(io, "  %8.1e %6d %12.4e %12.4e %12.4e\n", cut, χ, errs...)
    end
end
println("(the error follows √cutoff: Richardson removes the step error, not the truncation error)")

# 4. Evolvers -----------------------------------------------------------------------------------
println("\n4. TEBD vs SwapTEBD vs TDVP at dβ = 0.2 (cutoff 1e-12, maxdim 500): error vs ED")
@printf("%-50s | %s | %s | %7s\n", "evolver", join([@sprintf("%8s", "E β=$β") for β in betas]),
    join([@sprintf("%8s", "lnZ β=$β") for β in betas]), "time")
for ev in (TEBD(), SwapTEBD(), TDVP())
    r = simulate(Purification(dbeta = 0.2, evolver = ev), model, betas; ensemble = ens)
    @printf("%-50s | %s | %s | %6.1fs\n", string(ev), join(e.(abs.(r["energy"] .- ed["energy"])), " "),
        join(e.(abs.(r["lnZ"] .- ed["lnZ"])), " "), r.meta["time_s"])
end

# 5. Thermodynamic consistency -------------------------------------------------------------------
fine = simulate(Purification(dbeta = 0.05), model, 0:0.1:4; ensemble = ens)
cc = consistency_check(fine)
println("\n5. Consistency on β = 0:0.1:4 (dβ = 0.05), derivatives from 7-point stencils:")
@printf("   max |E + dlnZ/dβ| = %.1e (differentiation error ≈ %.1e)\n", maximum(abs, cc.energy_residual),
    maximum(cc.energy_fd_error))
@printf("   max |C + β² dE/dβ| = %.1e (differentiation error ≈ %.1e)\n", maximum(abs, cc.specific_heat_residual),
    maximum(cc.specific_heat_fd_error))
@printf("   min S = %.4f (≥ 0), max E(β_{i+1}) - E(β_i) = %.1e (≤ 0)\n", cc.min_entropy, cc.max_energy_increase)

# 6. convergence_check --------------------------------------------------------------------------
c = convergence_check(Purification(dbeta = 0.1, cutoff = 1.0e-12, maxdim = 256), model, betas;
    ensemble = ens, maxdim_factor = 0.5, cutoff_factor = 100)
write_dat(joinpath(OUTDIR, "purification_convergence_B1.dat"), c.result; reference = ed)
println("\n6. convergence_check (dβ 0.1/0.05 + Richardson; truncation from a run with maxdim 128, cutoff 1e-10):")
@printf("%5s | %8s %8s %8s | %8s %8s %8s\n", "β", "E est", "E err", "E fine", "lnZ est", "lnZ err", "lnZ fine")
for (i, β) in enumerate(betas)
    @printf("%5.2f | %s %s %s | %s %s %s\n", β, e(errorbars(c.result, "energy")[i]),
        e(abs(c.result["energy"][i] - ed["energy"][i])), e(abs(c.runs[end]["energy"][i] - ed["energy"][i])),
        e(errorbars(c.result, "lnZ")[i]), e(abs(c.result["lnZ"][i] - ed["lnZ"][i])),
        e(abs(c.runs[end]["lnZ"][i] - ed["lnZ"][i])))
end
println("(est = estimated error of the result; err = |result - ED|; fine = |X(dβ = 0.05) - ED|)")
println("wrote purification_convergence_{dbeta,maxdim,cutoff,B1}.dat in ", OUTDIR)

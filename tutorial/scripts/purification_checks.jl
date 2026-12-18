# The convergence protocol of the package's Purification on benchmark B1 (Heisenberg chain
# L = 12, J = 1, open, canonical Sz = 0), compared with exact diagonalization. Numbers for the
# frames "Step error: the β grid matters" and "Convergence protocol" of purification_tutorial.tex.
#
#   [1] convergence_check: runs with dbeta = 0.2, 0.1, 0.05 on a β grid that is a multiple of 0.2
#       (so every β is reached in whole steps and the steps halve exactly), the error ratio, the
#       Richardson extrapolation, a cheaper truncation run (maxdim/2, cutoff×100), the error
#       estimates against the true errors (ED);
#   [2] the same three step sizes on the benchmark grid 0.25, 0.5, 1, …: β = 0.25 is reached in
#       2 steps of 0.125 (dbeta 0.2), 3 of 0.0833 (0.1), 5 of 0.05: the ratios are not 4;
#       [2b] convergence_check on that grid halves the steps exactly (substeps): ratios 4;
#   [3] consistency_check on a fine β grid (thermodynamic identities, no reference needed);
#   [4] B9 (L = 32, beyond ED): the ground-state energy by DMRG and the leading low-T estimate
#       E/L ≈ E0/L + T²/3 (c = 1, v = π/2), for comparison with the purification result.
#
# Run from the package root (≈ 6 min including compilation):
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#     julia --project=. tutorial/scripts/purification_checks.jl > tutorial/scripts/output/purification_checks.txt
include(joinpath(@__DIR__, "..", "..", "scripts", "load.jl"))

model = Heisenberg(Chain(12))
ens = Canonical(Sz = 0)
cols = ("energy", "specific_heat", "entropy", "lnZ")
line(args...) = (println(args...); flush(stdout))

line("B1: Heisenberg chain L = 12, canonical Sz = 0; ED: ExactDiag (dimension 924)")
grid = [0.2, 0.4, 1.0, 2.0, 4.0, 8.0]
ed = simulate(ExactDiag(), model, grid; ensemble = ens)

# ---------------------------------------------------------------------------------------------
line("\n[1] convergence_check(Purification(dbeta = 0.2, cutoff = 1e-14, maxdim = 400); dbeta_levels = 3,")
line("    maxdim_factor = 0.5, cutoff_factor = 100), β = ", grid)
t0 = time()
cc = convergence_check(Purification(dbeta = 0.2, cutoff = 1.0e-14, maxdim = 400), model, grid;
    ensemble = ens, dbeta_levels = 3, maxdim_factor = 0.5, cutoff_factor = 100)
@printf("    %.0f s for 4 runs (including compilation)\n", time() - t0)
for (k, r) in enumerate(cc.runs)
    @printf("    run %d: dbeta %-5g time %5.1f s  max χ %3d  Σε at β = 8: %.1e\n", k, cc.result.meta["dbetas"][k],
        r.meta["time_s"], maximum(r.meta["maxlinkdim"]), r.meta["truncerr"][end])
end
for c in cols
    line("  ", c, " (per site)")
    @printf("    %5s %12s %12s %12s %8s %12s %12s %12s %12s\n", "β", "|Δ| dβ=0.2", "|Δ| 0.1", "|Δ| 0.05",
        "ratio", "|Δ| Richard.", "step est.", "trunc est.", "error bar")
    for (i, β) in enumerate(grid)
        d = [abs(r[c][i] - ed[c][i]) for r in cc.runs]
        @printf("    %5g %12.2e %12.2e %12.2e %8.2f %12.2e %12.2e %12.2e %12.2e\n", β, d..., cc.ratio[c][i],
            abs(cc.result[c][i] - ed[c][i]), cc.step_error[c][i], cc.truncation_error[c][i],
            errorbars(cc.result, c)[i])
    end
    covered = count(i -> abs(cc.result[c][i] - ed[c][i]) ≤ errorbars(cc.result, c)[i], eachindex(grid))
    line("    error bar ≥ true error of the extrapolated value at $covered of $(length(grid)) β")
end

# ---------------------------------------------------------------------------------------------
bench = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
line("\n[2] the same three runs on the benchmark grid β = ", bench, " (not multiples of 0.2)")
for h in (0.2, 0.1, 0.05)
    line("    dbeta = $h: (steps, step size) per β interval: ",
        join((@sprintf("(%d, %.4g)", n, s) for (n, s) in beta_schedule(bench, h)), " "))
end
edb = simulate(ExactDiag(), model, bench; ensemble = ens)
runs = [simulate(Purification(dbeta = h, cutoff = 1.0e-14, maxdim = 400), model, bench; ensemble = ens)
        for h in (0.2, 0.1, 0.05)]
@printf("    %5s %12s %12s %12s %8s %8s\n", "β", "|ΔE| 0.2", "|ΔE| 0.1", "|ΔE| 0.05", "ratio1", "ratio2")
for (i, β) in enumerate(bench)
    d = [abs(r["energy"][i] - edb["energy"][i]) for r in runs]
    @printf("    %5g %12.2e %12.2e %12.2e %8.2f %8.2f\n", β, d..., d[1] / d[2], d[2] / d[3])
end
line("    ratios predicted from the step sizes at β = 0.25: (0.125/0.08333)² = 2.25, (0.08333/0.05)² = 2.78")
rich = richardson(runs[2], runs[3])          # warns: the steps did not halve
@printf("    Richardson of dbeta = 0.1, 0.05: max |ΔE| = %.2e (dbeta = 0.05 alone: %.2e)\n",
    maximum(abs, rich["energy"] .- edb["energy"]), maximum(abs, runs[3]["energy"] .- edb["energy"]))

line("\n[2b] convergence_check on the same grid: the levels split every step of the dbeta = 0.2 schedule")
line("     into 1, 2, 4 equal substeps (beta_schedule(...; substeps)), so the steps halve exactly on any grid")
t0 = time()
cc2 = convergence_check(Purification(dbeta = 0.2, cutoff = 1.0e-14, maxdim = 400), model, bench;
    ensemble = ens, dbeta_levels = 3, maxdim_factor = 0.5, cutoff_factor = 100)
@printf("    %.0f s for 4 runs\n", time() - t0)
@printf("    %5s %12s %12s %12s %8s %8s %13s %12s\n", "β", "|ΔE| 0.2", "|ΔE| 0.2/2", "|ΔE| 0.2/4", "ratio1", "ratio2",
    "|ΔE| Richard.", "error bar")
for (i, β) in enumerate(bench)
    d = [abs(r["energy"][i] - edb["energy"][i]) for r in cc2.runs]
    @printf("    %5g %12.2e %12.2e %12.2e %8.2f %8.2f %13.2e %12.2e\n", β, d..., d[1] / d[2], d[2] / d[3],
        abs(cc2.result["energy"][i] - edb["energy"][i]), errorbars(cc2.result, "energy")[i])
end
r2 = [cc2.ratio[c][i] for c in cols for i in eachindex(bench)]
@printf("    ratios of all %d points (%s at six β): %.2f to %.2f\n", length(r2), join(cols, ", "), extrema(r2)...)

# ---------------------------------------------------------------------------------------------
fine = collect(0.0:0.1:4.0)
line("\n[3] consistency_check(simulate(Purification(dbeta = 0.05, cutoff = 1e-12, maxdim = 400), β = 0:0.1:4))")
t0 = time()
td = simulate(Purification(dbeta = 0.05, cutoff = 1.0e-12, maxdim = 400), model, fine; ensemble = ens)
@printf("    run: %.1f s\n", time() - t0)
k = consistency_check(td)
@printf("    max |E + d lnZ/dβ|      = %.1e   (finite-difference error %.1e)\n",
    maximum(abs, k.energy_residual), maximum(k.energy_fd_error))
@printf("    max |C + β² dE/dβ|      = %.1e   (finite-difference error %.1e)\n",
    maximum(abs, k.specific_heat_residual), maximum(k.specific_heat_fd_error))
@printf("    min S = %.4f, max (E_{i+1} - E_i) = %.2e\n", k.min_entropy, k.max_energy_increase)
edf = simulate(ExactDiag(), model, fine; ensemble = ens)
@printf("    for comparison, max |E - E_ED| = %.1e, max |lnZ - lnZ_ED| = %.1e\n",
    maximum(abs, td["energy"] .- edf["energy"]), maximum(abs, td["lnZ"] .- edf["lnZ"]))

# ---------------------------------------------------------------------------------------------
line("\n[4] B9: Heisenberg chain L = 32 (open), Sz = 0: E0 by DMRG and the low-T estimate E0/L + T²/3")
using ITensors, ITensorMPS
let L = 32
    s = siteinds("S=1/2", L; conserve_qns = true)
    os = OpSum()
    for j in 1:(L - 1)
        os += "Sz", j, "Sz", j + 1
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
    end
    ψ0 = MPS(s, [isodd(j) ? "Up" : "Dn" for j in 1:L])
    E0, _ = dmrg(MPO(os, s), ψ0; nsweeps = 12, maxdim = [20, 50, 100, 200, 300, 400], cutoff = 1.0e-12,
        outputlevel = 0)
    @printf("    E0 = %.10f, E0/L = %.10f\n", E0, E0 / L)
    for β in (2.0, 4.0)
        @printf("    β = %g: E0/L + T²/3 = %.6f\n", β, E0 / L + 1 / (3β^2))
    end
end

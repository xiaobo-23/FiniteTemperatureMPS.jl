# METTS on cylinders, `Cylinder(Lx, Ly)` with Ly ≥ 3 (periodic around y), against exact
# diagonalization (ED).
#
# Sites are numbered column by column, j = Ly(x-1) + y, so a bond along the cylinder spans Ly + 1
# MPS sites and a TEBD gate on it is a d^(Ly+1) × d^(Ly+1) matrix. `evolver = :auto` uses TEBD for
# gates up to 64 × 64 and SwapTEBD (two-site gates; distant sites are brought together by
# fermionic swap gates) above (`?metts_evolver`):
#
# 1. Heisenberg on a 3 × 4 cylinder (12 sites), Sz = 0 (924 states): gates of 2⁵ = 32 → TEBD.
# 2. Hubbard on a 2 × 3 cylinder (6 sites), U = 4, N↑ = N↓ = 3 (400 states): gates of 4⁴ = 256
#    → SwapTEBD. The same chains (same seeds) with `evolver = TEBD()` and `evolver = TDVP()`
#    follow for comparison. TDVP has the smallest step error, but each step costs much more
#    (global Krylov subspace expansion, then a two-site sweep), so all three runs use dβ = 0.25
#    and 100 samples; the step error of TEBD and SwapTEBD (∝ dβ²) is still far below the
#    statistical error here.
# Each run is checked against ED with `metts_report` (value ± error bar, Δ/σ, R̂, τ_int). With
# 100-200 samples, the high-temperature β have fewer than 50 effective samples, so `simulate`
# flags their error bars as unreliable; the values still agree with ED.
#
# Run from the package root (≈ 25 min on 2 BLAS threads, 2 of them compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_cylinder.jl
# Output: examples/output/metts_cylinder_heisenberg_3x4.dat,
# metts_cylinder_hubbard_2x3_{swaptebd,tebd,tdvp}.dat (METTS next to ED); the printed output of a
# run is in examples/output/metts_cylinder.txt.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

outdir = mkpath(joinpath(@__DIR__, "output"))

function run(label, method, model, ens, betas)
    println("\n", describe(model), ", ", describe(ens), "\n  ", describe(method))
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    met = simulate(method, model, betas; ensemble = ens)
    println("  evolver: ", met.meta["evolver"], " (", met.meta["evolver_rule"], ")\n  collapse cycle: ", met.meta["collapse"])
    metts_report(met, ed)
    println("  -> ", relpath(write_dat(joinpath(outdir, "metts_cylinder_$label.dat"), met; reference = ed)))
    flush(stdout)
    return met
end

# 1. Heisenberg 3 × 4 cylinder: TEBD -------------------------------------------------------------
run("heisenberg_3x4", METTS(nsamples = 200, dbeta = 0.1, seed = 1), Heisenberg(Cylinder(3, 4)), Canonical(Sz = 0),
    [0.5, 1.0, 2.0])

# 2. Hubbard 2 × 3 cylinder: SwapTEBD (auto), then TEBD and TDVP ---------------------------------
model = Hubbard(Cylinder(2, 3); U = 4.0)
ens = Canonical(Nup = 3, Ndn = 3)
method = METTS(nsamples = 100, dbeta = 0.25, seed = 1)
runs = [ev => run("hubbard_2x3_" * lowercase(ev), METTS(method; evolver = evolver), model, ens, [0.5, 1.0])
        for (ev, evolver) in (("SwapTEBD", :auto), ("TEBD", TEBD()), ("TDVP", TDVP()))]
println("\ntime per β = 0.5, 1 (the first includes compilation):")
for (ev, met) in runs
    @printf("  %-9s %s s\n", ev, join(round.(met.meta["time_s_beta"]; digits = 1), ", "))
end

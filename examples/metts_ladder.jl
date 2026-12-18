# METTS on two-leg ladders, `Cylinder(Lx, 2)` (for Ly = 2 the y direction is open), against exact
# diagonalization (ED).
#
# The lattice enters only through the Hamiltonian terms and the observables. Sites are numbered
# column by column, j = 2(x-1) + y, so a leg bond (x, y)–(x+1, y) spans 3 MPS sites and a TEBD
# gate is a d³ × d³ matrix: 8 × 8 for spins, 64 × 64 for electrons. Both are within the
# `evolver = :auto` rule (TEBD for gates up to 64 × 64, SwapTEBD above; `?metts_evolver`).
#
# 1. Heisenberg ladder 6 × 2 (12 sites), Sz = 0 (924 states), with the leg and rung spin
#    correlations ⟨S_i·S_j⟩ as extra observables, at β = 0.5, 1, 2.
# 2. Hubbard ladder 3 × 2 (6 sites), U = 4, N↑ = N↓ = 3 (400 states), at β = 0.5, 1, 2.
# Each is checked against ED with `metts_report` (value ± error bar, Δ/σ, R̂, τ_int). With 200
# samples (4 chains of 50), β = 0.5 and 1 have only 12-16 effective samples, and `simulate` flags
# their error bars as unreliable; the values still agree with ED.
#
# Run from the package root (≈ 11 min on 2 BLAS threads, 1.5 of them compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_ladder.jl
# Output: examples/output/metts_ladder_heisenberg_6x2.dat, metts_ladder_hubbard_3x2.dat
# (METTS next to ED); the printed output of a run is in examples/output/metts_ladder.txt.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

method = METTS(nsamples = 200, nchains = 4, dbeta = 0.1, seed = 1)
betas = [0.5, 1.0, 2.0]
outdir = mkpath(joinpath(@__DIR__, "output"))
println(describe(method))

function run(label, model, ens; observables = default_observables(model))
    println("\n", describe(model), ", ", describe(ens))
    ed = simulate(ExactDiag(), model, betas; ensemble = ens, observables)
    met = simulate(method, model, betas; ensemble = ens, observables)
    println("  evolver: ", met.meta["evolver"], " (", met.meta["evolver_rule"], ")\n  collapse cycle: ", met.meta["collapse"])
    metts_report(met, ed)
    println("  -> ", relpath(write_dat(joinpath(outdir, "metts_ladder_$label.dat"), met; reference = ed)))
    flush(stdout)
    return met
end

# 1. Heisenberg ladder, with leg and rung correlations -------------------------------------------
lat = Cylinder(6, 2)
model = Heisenberg(lat)
SS = [("Sz", "Sz"), ("S+", "S-"), ("S-", "S+")]           # S_i·S_j = SᶻSᶻ + (S⁺S⁻ + S⁻S⁺)/2
obs = [default_observables(model);
    bond_average("ss_leg", SS, lattice_bonds(lat, :nn_x); coefs = [1.0, 0.5, 0.5]);
    bond_average("ss_rung", SS, lattice_bonds(lat, :nn_y); coefs = [1.0, 0.5, 0.5])]
run("heisenberg_6x2", model, Canonical(Sz = 0); observables = obs)

# 2. Hubbard ladder ------------------------------------------------------------------------------
run("hubbard_3x2", Hubbard(Cylinder(3, 2); U = 4.0), Canonical(Nup = 3, Ndn = 3))

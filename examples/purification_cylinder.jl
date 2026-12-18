# Purification on cylinders, `Cylinder(Lx, Ly)` with Ly ≥ 3 (periodic in y), vs exact
# diagonalization (ED).
#
# Sites are numbered column by column (j = Ly(x-1) + y). A bond along x spans Ly + 1 sites of the
# chain, so with the ancillas (P₁ A₁ P₂ A₂ …) a Trotter gate spans w = 2Ly + 1 MPS sites, and the
# MPS bond dimension needed grows exponentially with Ly (the cut through the cylinder crosses Ly
# bonds). `evolver = :auto` keeps TEBD while the largest gate has dimension d^w ≤ 128 (spins on
# Ly = 3: 2⁷ = 128) and takes SwapTEBD otherwise (electrons: 4⁷): two-site gates, with the sites
# of a long bond brought together by swap gates.
#
# 1. Heisenberg 4 × 3 cylinder (12 sites), Sz = 0: TEBD with 7-site gates. Case B2 of DESIGN.md §4
#    up to β = 2; see examples/purification_benchmarks.jl for β up to 8 with error estimates.
# 2. Hubbard 2 × 3 cylinder (6 sites), U = 4, N↑ = N↓ = 3 (half filling), β ≤ 1: SwapTEBD with
#    maxdim 400 and 800, and TDVP (Hamiltonian MPO, no Trotter error, slower per step) with
#    maxdim 400. Three x bonds × two spin species cross the cut between the two columns, so the
#    purified state needs χ ≫ 400 already at β = 1: these runs are truncation-limited, and the
#    error falls with maxdim. Doubling maxdim is the check: Σε is only a diagnostic, and TDVP's
#    Σε misses its projection error (≈ 10× below its actual error here).
#
# Run from the package root (≈ 6–7 min on 2 BLAS threads: part 1 ≈ 3.5 min, mostly compiling the
# 7-site TEBD gates; part 2: SwapTEBD ≈ 15 s per run, TDVP ≈ 2 min):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_cylinder.jl
# Output: examples/output/purification_cylinder_heisenberg_4x3.dat,
#         purification_cylinder_hubbard_2x3_{maxdim400,maxdim800,tdvp_maxdim400}.dat
#         (purification next to ED).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))

function print_table(pur, ed, cols)
    @printf("%5s |%s | %4s %8s %7s\n", "β", join([@sprintf(" %11s %11s %7s", "$c pur", "$c ED", "|Δ|") for c in cols]),
        "χ", "Σε", "time")
    for (i, β) in enumerate(pur.betas)
        @printf("%5.2f |%s | %4d %8.1e %6.1fs\n", β,
            join([@sprintf(" %11.7f %11.7f %7.1e", pur[c][i], ed[c][i], abs(pur[c][i] - ed[c][i])) for c in cols]),
            pur.meta["maxlinkdim"][i], pur.meta["truncerr"][i], pur.meta["elapsed_s"][i])
    end
    println("max |purif - ED| over β:", join([@sprintf("  %s %.1e", n, e) for (n, e) in compare(pur, ed)]))
    println("evolver ", pur.meta["evolver"], " (", pur.meta["evolver_rule"], ")")
end

# 1. Heisenberg 4 × 3 cylinder ----------------------------------------------------------------
model = Heisenberg(Cylinder(4, 3))
ens = Canonical(Sz = 0)
betas = [0.0, 0.25, 0.5, 1.0, 2.0]
pur = simulate(Purification(dbeta = 0.1, cutoff = 1.0e-11, maxdim = 256), model, betas; ensemble = ens)
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
write_dat(joinpath(OUTDIR, "purification_cylinder_heisenberg_4x3.dat"), pur; reference = ed)
println(describe(model), ", ", describe(ens))
print_table(pur, ed, ["energy", "specific_heat", "lnZ"])

# 2. Hubbard 2 × 3 cylinder --------------------------------------------------------------------
model = Hubbard(Cylinder(2, 3); U = 4.0)
ens = Canonical(Nup = 3, Ndn = 3)
betas = [0.0, 0.25, 0.5, 1.0]
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
println("\n", describe(model), ", ", describe(ens))
for (evolver, maxdim, tag) in ((:auto, 400, "maxdim400"), (:auto, 800, "maxdim800"), (TDVP(), 400, "tdvp_maxdim400"))
    res = simulate(Purification(dbeta = 0.1, cutoff = 1.0e-11, maxdim = maxdim, evolver = evolver), model, betas;
        ensemble = ens)
    write_dat(joinpath(OUTDIR, "purification_cylinder_hubbard_2x3_$tag.dat"), res; reference = ed)
    println("\nevolver = ", evolver, ", maxdim = ", maxdim)
    print_table(res, ed, ["energy", "docc", "specific_heat", "lnZ"])
    @printf("time %.1f s for %d steps\n", res.meta["time_s"], res.meta["nsteps"][end])
end
println("wrote purification_cylinder_*.dat in ", OUTDIR)

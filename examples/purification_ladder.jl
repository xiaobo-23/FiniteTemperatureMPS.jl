# Purification on two-leg ladders, `Cylinder(Lx, 2)` (for Ly = 2 the y direction is open: a
# ladder), vs exact diagonalization (ED).
#
# The lattice enters only through the Hamiltonian terms. Sites are numbered column by column
# (j = 2(x-1) + y), so a leg bond (x, y)–(x+1, y) spans 2 sites of the chain, and with the ancillas
# (P₁ A₁ P₂ A₂ …) a Trotter gate spans 5 MPS sites. `evolver = :auto` uses TEBD when such a gate
# has dimension d⁵ ≤ 128, i.e. for spins (2⁵ = 32), and SwapTEBD (two-site gates; the sites of a
# leg bond are brought together by swap gates) otherwise, e.g. for electrons (4⁵ = 1024).
#
# 1. Heisenberg ladder 6 × 2 (12 sites), Sz = 0, with the leg and rung spin correlations as
#    custom observables: TEBD.
# 2. Hubbard ladder 3 × 2 (6 sites), U = 4, N↑ = N↓ = 3: SwapTEBD. With d = 4 per site and per
#    ancilla the purified state needs much larger bond dimensions than the spin ladder: three
#    maxdim values show how the error follows the discarded weight Σε (which, for SwapTEBD,
#    includes the truncation of every swap). `TDVP()` gives errors of the same order at a given
#    maxdim (truncation-limited) but costs ≈ 17× more per step here.
# 3. Spinless fermions on the 6 × 2 ladder (V = 1, μ = 0.2), N = 6 and grand canonical: TEBD
#    with 5-site gates. A leg hop c†_j c_{j+2} has a Jordan–Wigner string through site j+1 (the
#    rung partner) and, in the purified MPS, through the ancillas A_j and A_{j+1}: the gates
#    must carry these signs (this case is not in the tests, which run ladders with TDVP and
#    SwapTEBD).
#
# Run from the package root (≈ 4 min on 2 BLAS threads, ≈ 1.5 min of it compilation):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_ladder.jl
# Output: examples/output/purification_ladder_heisenberg_6x2.dat,
#         purification_ladder_hubbard_3x2_maxdim<χ>.dat,
#         purification_ladder_spinless_6x2_{N6,gc}.dat (purification next to ED).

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

# 1. Heisenberg ladder --------------------------------------------------------------------------
lat = Cylinder(6, 2)
model = Heisenberg(lat)
ens = Canonical(Sz = 0)
SS = [("Sz", "Sz"), ("S+", "S-"), ("S-", "S+")]
obs = [default_observables(model);
    bond_average("ss_leg", SS, lattice_bonds(lat, :nn_x); coefs = [1.0, 0.5, 0.5]);
    bond_average("ss_rung", SS, lattice_bonds(lat, :nn_y); coefs = [1.0, 0.5, 0.5])]
betas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
pur = simulate(Purification(dbeta = 0.05, maxdim = 500), model, betas; ensemble = ens, observables = obs)
ed = simulate(ExactDiag(), model, betas; ensemble = ens, observables = obs)
write_dat(joinpath(OUTDIR, "purification_ladder_heisenberg_6x2.dat"), pur; reference = ed)
println(describe(model), ", ", describe(ens))
print_table(pur, ed, ["energy", "ss_leg", "ss_rung", "lnZ"])

# 2. Hubbard ladder -------------------------------------------------------------------------------
model = Hubbard(Cylinder(3, 2); U = 4.0)
ens = Canonical(Nup = 3, Ndn = 3)
betas = [0.25, 0.5, 1.0]
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
println("\n", describe(model), ", ", describe(ens))
for maxdim in (128, 256, 512)
    res = simulate(Purification(dbeta = 0.1, cutoff = 1.0e-10, maxdim = maxdim), model, betas; ensemble = ens)
    write_dat(joinpath(OUTDIR, "purification_ladder_hubbard_3x2_maxdim$maxdim.dat"), res; reference = ed)
    println("maxdim = $maxdim")
    print_table(res, ed, ["energy", "docc", "lnZ"])
end

# 3. Spinless fermions on the ladder: Jordan–Wigner strings inside the TEBD gates ------------------
model = SpinlessFermions(Cylinder(6, 2); V = 1.0, mu = 0.2)
betas = [0.5, 1.0, 2.0]
for (ens, tag) in ((Canonical(N = 6), "N6"), (GrandCanonical(), "gc"))
    res = simulate(Purification(dbeta = 0.1, maxdim = 256), model, betas; ensemble = ens)
    ref = simulate(ExactDiag(), model, betas; ensemble = ens)
    write_dat(joinpath(OUTDIR, "purification_ladder_spinless_6x2_$tag.dat"), res; reference = ref)
    println("\n", describe(model), ", ", describe(ens))
    print_table(res, ref, ["energy", "density", "kinetic", "lnZ"])
end
println("wrote purification_ladder_*.dat in ", OUTDIR)

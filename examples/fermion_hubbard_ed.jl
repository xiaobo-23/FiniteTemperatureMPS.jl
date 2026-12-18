# Thermodynamics of the half-filled Hubbard chain (L = 8, t = 1, U = 4) by exact diagonalization:
# canonical sector N↑ = N↓ = 4, and grand-canonical ensemble at μ = 0 (⟨n⟩ = 1 by particle–hole
# symmetry). The canonical numbers reproduce validated results of an earlier code
# (reference values included below; see test/test_fermion.jl).
#
# Run from the package root (≈ 20 s for the canonical sector, 4900 states; the grand-canonical
# ensemble diagonalizes all 81 (N↑, N↓) blocks, 65536 states: ≈ 2 min and 3 GB of memory):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/fermion_hubbard_ed.jl
# Output: examples/output/fermion_hubbard_L8_canonical.dat, fermion_hubbard_L8_grand.dat.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

model = HubbardChain(L = 8, t = 1.0, U = 4.0, mu = 0.0)
betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
outdir = mkpath(joinpath(@__DIR__, "output"))

can = simulate(ExactDiag(), model, betas; ensemble = Canonical(Nup = 4, Ndn = 4))
can.label = "can"
@printf("canonical N↑ = N↓ = 4: %d states, %.1f s\n", can.meta["nstates"], can.meta["time_s"])
gc = simulate(ExactDiag(), model, betas)
gc.label = "gc"
@printf("grand canonical, μ = 0: %d blocks, %d states, %.1f s\n", gc.meta["nblocks"], gc.meta["nstates"], gc.meta["time_s"])

write_dat(joinpath(outdir, "fermion_hubbard_L8_canonical.dat"), can)
write_dat(joinpath(outdir, "fermion_hubbard_L8_grand.dat"), gc; reference = can)

println("\n", describe(model))
@printf("%6s %7s | %10s %10s | %9s %9s | %9s %9s | %8s %8s | %8s %8s\n", "β", "T", "E/L can", "E/L gc",
    "docc can", "docc gc", "S·S can", "S·S gc", "S/L can", "S/L gc", "C/L can", "C/L gc")
for (i, β) in enumerate(betas)
    @printf("%6.2f %7.3f | %10.6f %10.6f | %9.6f %9.6f | %9.6f %9.6f | %8.5f %8.5f | %8.5f %8.5f\n", β, 1 / β,
        can["energy"][i], gc["energy"][i], can["docc"][i], gc["docc"][i], can["ss_nn"][i], gc["ss_nn"][i],
        can["entropy"][i], gc["entropy"][i], can["specific_heat"][i], gc["specific_heat"][i])
end
@printf("grand canonical: max |⟨n⟩ - 1| = %.1e\n", maximum(abs.(gc["density"] .- 1)))

# Validated numbers (E/L, docc, ss_nn, S/L, ln Z/L) from the original check_exact_L8_N4_4.dat.
ref = Dict(
    0.5 => [-0.87527533, 0.13282400, -0.05781069, 0.86534639, 1.30298405],
    1.0 => [-1.23757272, 0.08632131, -0.13400098, 0.60934721, 1.84691993],
    2.0 => [-1.43022902, 0.07915342, -0.25569909, 0.34466010, 3.20511814],
    4.0 => [-1.50715391, 0.08858596, -0.33717480, 0.13635691, 6.16497256],
    8.0 => [-1.52606740, 0.09159933, -0.35883901, 0.03733011, 12.24586930],
)
dev = maximum(maximum(abs.([can[n][i] for n in ("energy", "docc", "ss_nn", "entropy", "lnZ")] .- ref[β]))
    for (i, β) in enumerate(betas) if haskey(ref, β))
@printf("canonical vs check_exact_L8_N4_4.dat (8 decimals): max deviation %.1e\n", dev)
println("wrote ", joinpath(outdir, "fermion_hubbard_L8_canonical.dat"), " and fermion_hubbard_L8_grand.dat")

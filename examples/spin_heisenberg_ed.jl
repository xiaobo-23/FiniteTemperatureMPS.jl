# Thermodynamics of the spin-1/2 Heisenberg chain by exact diagonalization.
#
#     H = J Σ_j S_j·S_{j+1},   J = 1,   L = 10,   open boundaries
#
# in the grand-canonical ensemble (all 2^10 = 1024 states) and in the sector Sᶻ_tot = 0
# (C(10,5) = 252 states).
#
# The two ensembles differ at high temperature. At β = 0, S/L = ln 2 in the grand-canonical
# ensemble but ln(252)/10 in the sector, where also E/L = -J/(4L), because ⟨Sᶻ_i Sᶻ_j⟩ =
# -1/(4(L-1)) when Σ_j Sᶻ_j = 0. The singlet ground state lies in Sᶻ_tot = 0, so both ensembles
# agree at low temperature.
#
# Run from the package root (seconds after loading):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/spin_heisenberg_ed.jl
# Output: examples/output/spin_heisenberg_L10_ED_{gc,sz0}.dat, one row per β, columns per site:
# energy, sz, ss_nn, szsz_nn, specific_heat, entropy, lnZ (see `HeisenbergChain`).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

model = HeisenbergChain(L = 10, J = 1.0, Delta = 1.0)
betas = [0.0:0.1:2.0; 2.25:0.25:5.0; 6.0:1.0:20.0]
outdir = mkpath(joinpath(@__DIR__, "output"))

ensembles = ("gc" => GrandCanonical(), "sz0" => Canonical(Sz = 0))
results = Dict{String, ThermalData}()
for (tag, ens) in ensembles
    td = simulate(ExactDiag(), model, betas; ensemble = ens)
    results[tag] = td
    file = write_dat(joinpath(outdir, "spin_heisenberg_L10_ED_$tag.dat"), td)
    @printf("%-16s %4d states, E0/L = %.10f, %.2f s -> %s\n", describe(ens), td.meta["nstates"],
        td.meta["E0"] / nsites(model), td.meta["time_s"], relpath(file))
end

gc, sz0 = results["gc"], results["sz0"]
println("\n", describe(model), ", ED: grand canonical (GC) vs Sz_tot = 0")
@printf("%6s %11s %11s %9s %9s %9s %9s %11s %11s\n", "beta", "E/L GC", "E/L Sz=0", "C/L GC", "C/L Sz=0",
    "S/L GC", "S/L Sz=0", "S.S_nn GC", "S.S_nn Sz=0")
for β in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0)
    i = findfirst(b -> isapprox(b, β; atol = 1.0e-12), betas)
    @printf("%6.2f %11.7f %11.7f %9.5f %9.5f %9.5f %9.5f %11.7f %11.7f\n", β,
        gc["energy"][i], sz0["energy"][i], gc["specific_heat"][i], sz0["specific_heat"][i],
        gc["entropy"][i], sz0["entropy"][i], gc["ss_nn"][i], sz0["ss_nn"][i])
end

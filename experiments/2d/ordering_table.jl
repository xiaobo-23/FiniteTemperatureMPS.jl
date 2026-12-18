# Figures of merit of MPS orderings of cylinders (the table in docs/2D_ROADMAP.md, §3).
#
#     cd finite_temperature
#     julia --project=. experiments/2d/ordering_table.jl
#
# For each lattice and ordering it prints, for the nearest-neighbour bonds:
#   max_cut / mean_cut  bonds of H crossing an MPS cut (area law: sets the entanglement and χ),
#   max_range           longest bond along the MPS (TEBD gate: range + 1 sites physical,
#                       2 range + 1 with purification ancillas),
#   swaps               Σ_bonds 2(range - 1), swap gates per sweep without reuse (SwapTEBD),
#   D_H                 bond dimension of the Heisenberg MPO (what TDVP contracts with),
# and the TEBD window of the purification (2 max_range + 1 MPS sites). Takes a few seconds.

using FiniteTemperatureMPS
using ITensors, ITensorMPS, Printf

row_major(Lx, Ly) = [(x - 1) * Ly + y for y in 1:Ly for x in 1:Lx]

function mpo_dim(lat)
    model = Heisenberg(lat)
    sites = make_sites(sitetype(model), nsites(model), PhysicalLayout(); conserve = ["Sz"])
    return maxlinkdim(hamiltonian(model, sites))
end

function report(label, lat)
    c = ordering_cost(lat)
    @printf("| %-34s | %3d | %4d | %3d | %5.2f | %3d | %5d | %3d | %3d |\n", label, nsites(lat),
        length(lattice_bonds(lat, :nn)), c.max_cut, c.mean_cut, c.max_range, c.swaps, 2c.max_range + 1, mpo_dim(lat))
    flush(stdout)
end

println("| lattice, ordering | N | bonds | max cut | mean cut | max range | swaps | TEBD window (anc.) | D_H |")
println("|---|---|---|---|---|---|---|---|---|")
const LX = 8
for Ly in (2, 3, 4, 5, 6, 8)
    lat = Cylinder(LX, Ly)
    report("Cylinder($LX,$Ly) column-major", lat)
    Ly ≥ 3 && report("Cylinder($LX,$Ly) snake", reorder(lat, snake_order(lat)))
    Ly == 4 && report("Cylinder($LX,$Ly) row-major", reorder(lat, row_major(LX, Ly)))
    Ly == 4 && report("Cylinder($LX,$Ly) RCM", reorder(lat, rcm_order(lat)))
end
for Ly in (3, 4, 6)
    report("TriangularCylinder($LX,$Ly)", TriangularCylinder(LX, Ly))
end
for Ly in (4, 6)
    report("HoneycombCylinder($LX,$Ly)", HoneycombCylinder(LX, Ly))
end

# Exact diagonalization in the bit representation (src/ed/): fermion signs, and new models
# from bond lists.
#
# 1. A fermion sign by hand. A basis state is a bit string, bit j-1 = occupation of site j (for
#    "Electron" sites: bits 2(j-1) and 2(j-1)+1 for ↑ and ↓), and stands for the ordered product
#    c†_{j1} c†_{j2} … |0⟩ with j1 < j2 < …. Moving c†_i or c_i to its place passes the occupied
#    modes before it: sign (-1)^(number of occupied modes below i).
# 2. A Hubbard ring threaded by a magnetic flux φ (complex hopping, any geometry): the model is
#    written as a `BondModel` (bond list + couplings), works with every method, and is checked
#    against the exact free-fermion levels at U = 0 and against `ExactDiag` at U = 4.
#
# Run from the package root (≈ 1 min):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/ed_bondmodel.jl
# Output: examples/output/ed_bondmodel_flux_ring.dat (E0 as a function of the flux).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # the package and write_table

# --- 1. fermion signs ---------------------------------------------------------------------------
println("== c†_3 c_1 on 3 sites with 2 spinless fermions")
b = bit_basis("Fermion", 3, Canonical(N = 2))                # states 0b011, 0b101, 0b110
A = Matrix(bit_matrix(bit_operator([Term(1.0, "Cdag" => 3, "C" => 1)], "Fermion", 3), b))
for (j, s) in enumerate(b.states), (i, t) in enumerate(b.states)
    iszero(A[i, j]) && continue
    println("c†_3 c_1 |", string(s; base = 2, pad = 3), "⟩ = ", Int(A[i, j]), " |", string(t; base = 2, pad = 3), "⟩",
        "   (bits read right to left: site 1 is the last digit)")
end
# |011⟩ = c†_1 c†_2|0⟩: c_1 removes site 1 (no fermion below it), c†_3 passes the fermion on site 2:
# c†_3 c_1 c†_1 c†_2|0⟩ = c†_3 c†_2|0⟩ = -c†_2 c†_3|0⟩ = -|110⟩.

# --- 2. Hubbard ring with flux --------------------------------------------------------------------
# H = -t Σ_j (e^{iφ/L} c†_{j+1,σ} c_{jσ} + h.c.) + U Σ_j n_{j↑} n_{j↓}, sites j + 1 mod L.
# The `hopping` entry (i, j, a) is a c†_i c_j + conj(a) c†_j c_i for both spins.
ring(L, U, φ; t = 1.0) = BondModel("Electron", L; hopping = [(mod1(j + 1, L), j, -t * cis(φ / L)) for j in 1:L],
    hubbard = [(j, U) for j in 1:L], name = "flux ring", params = (; t, U, phi = φ),
    observables = [site_average("docc", "Nupdn", L)])

L, N = 6, 3                                   # Nup = Ndn = 3 (half filling)
ens = Canonical(Nup = N, Ndn = N)
# U = 0: single-particle levels ε_n = -2t cos((2πn - φ)/L), n = 0 … L-1; fill the N lowest per spin
free_E0(φ) = 2 * sum(sort([-2cos((2π * n - φ) / L) for n in 0:(L - 1)])[1:N])
phis = collect(range(0, 2π; length = 9))
E0free, E0lanczos, E0U4 = Float64[], Float64[], Float64[]
for φ in phis
    push!(E0free, free_E0(φ))
    push!(E0lanczos, lanczos_ground_state(ring(L, 0.0, φ), ens).energy)
    push!(E0U4, lanczos_ground_state(ring(L, 4.0, φ), ens).energy)
end
println("\n== Hubbard ring L = $L, Nup = Ndn = $N, ground-state energy vs flux φ")
@printf("%8s %16s %16s %10s %16s\n", "φ/2π", "E0 U=0 Lanczos", "E0 U=0 exact", "|diff|", "E0 U=4 Lanczos")
for (k, φ) in enumerate(phis)
    @printf("%8.4f %16.12f %16.12f %10.1e %16.12f\n", φ / 2π, E0lanczos[k], E0free[k], abs(E0lanczos[k] - E0free[k]), E0U4[k])
end
println("E0(φ) is periodic with period 2π (one flux quantum) and even in φ. For L = 6 at half filling")
println("(N = 3 per spin, odd) the U = 0 ground state is non-degenerate at φ = 0, and the levels")
println("cross at φ = π; U suppresses the flux dependence (charge stiffness).")
file = write_table(joinpath(@__DIR__, "output", "ed_bondmodel_flux_ring.dat"),
    ["phi", "E0_U0_lanczos", "E0_U0_exact", "E0_U4_lanczos"], [phis, E0lanczos, E0free, E0U4];
    comments = ["Hubbard ring L = $L with flux phi, Nup = Ndn = $N, t = 1 (examples/ed_bondmodel.jl)"])
println("-> ", relpath(file, normpath(joinpath(@__DIR__, ".."))))

# thermodynamics: the bit ED (BitED) and ExactDiag (which reads the BondModel as Terms through
# `hamiltonian_terms(m) = bit_terms(m.H)`) agree; both handle the complex Hamiltonian
m = ring(L, 4.0, π / 3)
betas = [0.5, 1.0, 2.0, 4.0]
a = simulate(BitED(), m, betas; ensemble = ens)
e = simulate(ExactDiag(), m, betas; ensemble = ens)
println("\n== ring with U = 4, φ = π/3: BitED vs ExactDiag")
@printf("%6s %16s %16s %14s %14s\n", "β", "E/L BitED", "E/L ExactDiag", "docc BitED", "C/L BitED")
for (i, β) in enumerate(betas)
    @printf("%6.2f %16.12f %16.12f %14.10f %14.10f\n", β, a["energy"][i], e["energy"][i], a["docc"][i], a["specific_heat"][i])
end
@printf("max |BitED - ExactDiag| over all columns: %.1e\n", maximum(maximum(abs, a[n] .- e[n]) for n in e.names))

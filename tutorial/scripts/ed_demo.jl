# Exact diagonalization (ED) demo for ed_tutorial.tex: Hilbert-space sizes, symmetry blocks,
# Jordan–Wigner signs, the finite-temperature Lanczos method (FTLM) and its error bars.
# Julia standard library only (bit-string basis states, dense or sparse matrices):
#
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --startup-file=no scripts/ed_demo.jl   # ~1 min
#
# Output (also written to scripts/output/ed_demo.txt):
#   [1] dimensions and memory: chains of spins 1/2 and Hubbard chains, full space vs largest block
#   [2] dense diagonalization times (Heisenberg chain, Sz = 0 block), extrapolated with D^3
#   [3] Jordan–Wigner: the 3-site ring with 2 fermions by hand; spinless fermions on a 4x3 cylinder
#   [4] FTLM vs full ED (Heisenberg chain L = 14, Sz = 0, D = 3432): values, error bars, coverage
#   [5] FTLM beyond dense ED (Heisenberg chain L = 20, Sz = 0, D = 184756): cost and error bars
#
# Conventions: bit k-1 of the integer x is site k (1 = up spin or occupied site). Spin model:
# H = J Σ_<ij> S_i·S_j. Fermions: H = -t Σ_<ij> (c†_i c_j + h.c.), sites ordered 1..L as in the MPS.
include("common.jl")
using SparseArrays

const out, save = tee("ed_demo")

# ----------------------------------------------------------------------------------------------
# Bit-string bases and Hamiltonians

"All L-bit integers with n set bits (a particle-number or S^z block), in increasing order."
block_states(L, n) = [x for x in 0:(2^L - 1) if count_ones(x) == n]

"Heisenberg H = J Σ S_i·S_j on `bonds` in the block `states` (sparse, real symmetric)."
function heisenberg_block(states, bonds; J = 1.0)
    index = Dict(x => k for (k, x) in enumerate(states))
    I, K, V = Int[], Int[], Float64[]
    for (k, x) in enumerate(states)
        diag = 0.0
        for (i, j) in bonds
            bi, bj = (x >> (i - 1)) & 1, (x >> (j - 1)) & 1
            diag += J * (bi == bj ? 0.25 : -0.25)                  # Sz_i Sz_j
            if bi != bj                                             # (S+_i S-_j + h.c.)/2 flips both
                y = x ⊻ (1 << (i - 1)) ⊻ (1 << (j - 1))
                push!(I, index[y]); push!(K, k); push!(V, J / 2)
            end
        end
        push!(I, k); push!(K, k); push!(V, diag)
    end
    return sparse(I, K, V, length(states), length(states))
end

"""
Sign of c†_i c_j on the basis state x (n_j = 1, n_i = 0): the Jordan–Wigner strings of the two
operators cancel on the sites before min(i, j) and leave (-1)^(number of particles strictly
between i and j). `strings = false` drops the sign (hard-core bosons instead of fermions).
"""
function hop_sign(x, i, j; strings = true)
    strings || return 1.0
    lo, hi = minmax(i, j)
    between = (x >> lo) & ((1 << (hi - lo - 1)) - 1)              # bits lo+1 .. hi-1 (sites)
    return iseven(count_ones(between)) ? 1.0 : -1.0
end

"H = -t Σ (c†_i c_j + h.c.) on `bonds` in the block `states` (dense)."
function hopping_block(states, bonds; t = 1.0, strings = true)
    index = Dict(x => k for (k, x) in enumerate(states))
    H = zeros(length(states), length(states))
    for (k, x) in enumerate(states), (i, j) in bonds, (a, b) in ((i, j), (j, i))
        # c†_a c_b: needs n_b = 1, n_a = 0
        ((x >> (b - 1)) & 1 == 1 && (x >> (a - 1)) & 1 == 0) || continue
        y = x ⊻ (1 << (a - 1)) ⊻ (1 << (b - 1))
        H[index[y], k] += -t * hop_sign(x, a, b; strings)
    end
    return H
end

chain_bonds(L) = [(i, i + 1) for i in 1:(L - 1)]

"Bonds of an Lx x Ly cylinder (periodic in y), sites j = (x-1) Ly + y as in the package."
function cylinder_bonds(Lx, Ly)
    site(x, y) = (x - 1) * Ly + y
    bonds = Tuple{Int, Int}[]
    for x in 1:Lx, y in 1:Ly
        x < Lx && push!(bonds, (site(x, y), site(x + 1, y)))                  # along x: range Ly
        (y < Ly || Ly > 2) && push!(bonds, minmax(site(x, y), site(x, mod1(y + 1, Ly))))  # around y
    end
    return bonds
end

"Per-site energy, specific heat and entropy of the spectrum E at inverse temperature β."
function thermal(E, beta, L)
    E0 = minimum(E)
    w = exp.(-beta .* (E .- E0))
    Z = sum(w)
    e1 = sum(E .* w) / Z
    e2 = sum(E .^ 2 .* w) / Z
    lnZ = log(Z) - beta * E0
    return (e = e1 / L, c = beta^2 * (e2 - e1^2) / L, s = (lnZ + beta * e1) / L, deff = Z)
end

# ----------------------------------------------------------------------------------------------
# FTLM

"""
Lanczos from the normalized vector v (full reorthogonalization, M steps). Returns the Ritz values
ε_k and the weights w_k = |⟨v|ψ_k⟩|² of the Ritz vectors in v.
"""
function lanczos_weights(H, v, M)
    D = length(v)
    M = min(M, D)
    Q = zeros(D, M)
    a, b = zeros(M), zeros(M)
    Q[:, 1] = v
    m = M
    for j in 1:M
        q, Qj = view(Q, :, j), view(Q, :, 1:j)
        w = H * q
        a[j] = dot(q, w)
        w .-= Qj * (Qj' * w)                                         # full reorthogonalization (twice)
        w .-= Qj * (Qj' * w)
        j == M && break
        b[j] = norm(w)
        if b[j] < 1.0e-12                                            # invariant subspace found
            m = j
            break
        end
        Q[:, j + 1] = w ./ b[j]
    end
    F = eigen(SymTridiagonal(a[1:m], b[1:(m - 1)]))
    return F.values, abs2.(F.vectors[1, :])
end

"""
FTLM estimates from R random vectors: per vector r and β the sums z_r = Σ_k w_k e^{-β(ε_k-Eref)},
e_r = Σ_k w_k ε_k e^{…}, q_r = Σ_k w_k ε_k² e^{…}. Thermal averages are ratios of sums over r;
error bars from the jackknife over the random vectors.
"""
function ftlm(H, L, betas; R = 20, M = 60, rng = MersenneTwister(1))
    D = size(H, 1)
    runs = [begin
        v = randn(rng, D)
        lanczos_weights(H, v ./ norm(v), M)
    end for _ in 1:R]
    Eref = minimum(minimum(first(r)) for r in runs)
    results = []
    for beta in betas
        z = [sum(w .* exp.(-beta .* (e .- Eref))) for (e, w) in runs]
        ez = [sum(w .* e .* exp.(-beta .* (e .- Eref))) for (e, w) in runs]
        qz = [sum(w .* e .^ 2 .* exp.(-beta .* (e .- Eref))) for (e, w) in runs]
        function est(idx)
            Z, E1, E2 = sum(z[idx]), sum(ez[idx]) / sum(z[idx]), sum(qz[idx]) / sum(z[idx])
            lnZ = log(D * Z / length(idx)) - beta * Eref
            return [E1 / L, beta^2 * (E2 - E1^2) / L, (lnZ + beta * E1) / L]
        end
        full = est(1:R)
        jk = [est([i for i in 1:R if i != r]) for r in 1:R]
        jm = sum(jk) / R
        σ = sqrt.((R - 1) / R .* sum((x .- jm) .^ 2 for x in jk))
        push!(results, (beta = beta, e = full[1], c = full[2], s = full[3], de = σ[1], dc = σ[2], ds = σ[3]))
    end
    return results
end

# ----------------------------------------------------------------------------------------------
function section1()
out("[1] Dimensions and memory (8 bytes per real number)")
out("    spin-1/2 chain of L sites: full space 2^L, largest block Sz = 0: binomial(L, L/2)")
out(@sprintf("    %4s %12s %12s %14s %14s", "L", "2^L", "D(Sz=0)", "dense H [GB]", "vector [MB]"))
for L in (12, 16, 18, 20, 24, 28, 32)
    D = binomial(L, L ÷ 2)
    out(@sprintf("    %4d %12d %12d %14.3g %14.3g", L, 2^L, D, 8 * D^2 / 1e9, 8 * D / 1e6))
end
out("    Hubbard chain of L sites: full space 4^L, largest block Nup = Ndn = L/2: binomial(L, L/2)^2")
out(@sprintf("    %4s %14s %12s %14s %14s", "L", "4^L", "D(block)", "dense H [GB]", "vector [MB]"))
for L in (8, 10, 12, 14, 16)
    D = binomial(L, L ÷ 2)^2
    out(@sprintf("    %4d %14d %12d %14.3g %14.3g", L, 4^L, D, 8 * D^2 / 1e9, 8 * D / 1e6))
end
out("    (dense diagonalization with eigenvectors stores two D x D matrices)")
end

# ----------------------------------------------------------------------------------------------
function section2()
out("\n[2] Dense diagonalization of the Heisenberg chain, Sz = 0 block (OPENBLAS_NUM_THREADS = ",
    get(ENV, "OPENBLAS_NUM_THREADS", "default"), ")")
eigen(Symmetric(rand(50, 50)))                                       # compile
times = Dict{Int, Float64}()
for L in (10, 12, 14)
    states = block_states(L, L ÷ 2)
    H = Matrix(heisenberg_block(states, chain_bonds(L)))
    t = @elapsed eigen(Symmetric(H))
    times[length(states)] = t
    out(@sprintf("    L = %2d  D = %5d  eigen (values and vectors): %7.3f s   memory 2 x 8 D^2 = %6.3f GB",
        L, length(states), t, 2 * 8 * length(states)^2 / 1e9))
end
t14 = times[3432]
for (L, D) in ((16, 12870), (18, 48620), (20, 184756))
    out(@sprintf("    L = %2d  D = %6d  extrapolated t ~ t(3432) (D/3432)^3 = %9.3g s (%6.3g h)  memory %8.3g GB",
        L, D, t14 * (D / 3432)^3, t14 * (D / 3432)^3 / 3600, 2 * 8 * D^2 / 1e9))
end
L = 12
Hfull = zeros(2^L, 2^L)
tblocks = 0.0
for n in 0:L
    s = block_states(L, n)
    Hb = Matrix(heisenberg_block(s, chain_bonds(L)))
    tblocks += @elapsed eigen(Symmetric(Hb))
    for (a, x) in enumerate(s), (b, y) in enumerate(s)
        Hfull[x + 1, y + 1] = Hb[a, b]
    end
end
tfull = @elapsed eigen(Symmetric(Hfull))
out(@sprintf("    L = 12, all 13 Sz blocks: %.3f s; the full 4096 x 4096 matrix at once: %.3f s (factor %.0f)",
    tblocks, tfull, tfull / tblocks))
end

# ----------------------------------------------------------------------------------------------
function section3()
out("\n[3] Jordan–Wigner signs")
out("    c_j = (prod_{k<j} (-1)^{n_k}) a_j, so c†_i c_j (i < j) on a basis state gives (-1)^(particles between i and j)")
out("    3-site ring, 2 fermions, H = -t (c†1 c2 + c†2 c3 + c†3 c1 + h.c.), t = 1; basis |n1 n2 n3>: |110>, |101>, |011>")
states3 = [0b011, 0b101, 0b110]                                        # bits: site 1 = lowest
label3(x) = join(string((x >> (k - 1)) & 1) for k in 1:3)
ring3 = [(1, 2), (2, 3), (1, 3)]
for strings in (true, false)
    H = hopping_block(states3, ring3; strings)
    out("    ", strings ? "with the strings (fermions):" : "without the strings (hard-core bosons):")
    for (k, x) in enumerate(states3)
        out("      <", label3(x), "| H = [", join((@sprintf("%5.1f", H[k, m]) for m in 1:3), " "), " ]")
    end
    out("      eigenvalues: ", join((@sprintf("%.4f", e) for e in eigvals(Symmetric(H))), ", "))
end
eps3 = eigvals(Symmetric(-[0.0 1 1; 1 0 1; 1 1 0]))
out("    single-particle energies -2t cos(2 pi k/3): ", join((@sprintf("%.4f", e) for e in eps3), ", "),
    "; two fermions: sums of two different levels: ",
    join((@sprintf("%.4f", eps3[a] + eps3[b]) for a in 1:3 for b in (a + 1):3), ", "))

Lx, Ly, N = 4, 3, 6
bonds = cylinder_bonds(Lx, Ly)
out(@sprintf("    spinless fermions on a %dx%d cylinder (periodic y), N = %d, t = 1: %d bonds, MPS ranges %s",
    Lx, Ly, N, length(bonds), join(sort(unique(abs(j - i) for (i, j) in bonds)), ", ")))
h1 = zeros(Lx * Ly, Lx * Ly)
for (i, j) in bonds
    h1[i, j] = h1[j, i] = -1.0
end
eps = sort(eigvals(Symmetric(h1)))
states = block_states(Lx * Ly, N)
Ef = eigvals(Symmetric(hopping_block(states, bonds; strings = true)))
Eb = eigvals(Symmetric(hopping_block(states, bonds; strings = false)))
out(@sprintf("    D = %d; ground energy: sum of the %d lowest levels %.10f", length(states), N, sum(eps[1:N])))
out(@sprintf("      ED with the strings %.10f (difference %.1e); without the strings %.10f", minimum(Ef),
    abs(minimum(Ef) - sum(eps[1:N])), minimum(Eb)))
# thermal energy per site at beta = 1 in the canonical ensemble: exact from the free-fermion levels
# (sum over all N-subsets of the levels) vs ED
subsets = block_states(Lx * Ly, N)
Efree = [sum(eps[k] for k in 1:(Lx * Ly) if (x >> (k - 1)) & 1 == 1) for x in subsets]
for beta in (1.0, 4.0)
    out(@sprintf("      beta = %.0f: energy per site free fermions %.10f, ED with strings %.10f, without %.10f", beta,
        thermal(Efree, beta, Lx * Ly).e, thermal(Ef, beta, Lx * Ly).e, thermal(Eb, beta, Lx * Ly).e))
end
end

# ----------------------------------------------------------------------------------------------
function section4()
out("\n[4] FTLM vs full ED: Heisenberg chain L = 14, Sz = 0 block")
L = 14
states = block_states(L, L ÷ 2)
H = heisenberg_block(states, chain_bonds(L))
D = length(states)
tED = @elapsed (Eex = eigvals(Symmetric(Matrix(H))))
betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
exact = [thermal(Eex, b, L) for b in betas]
out(@sprintf("    D = %d, ground energy per site %.8f, full ED (eigenvalues only) %.2f s", D, minimum(Eex) / L, tED))
out("    D_eff = Tr e^{-beta (H - E0)}: the number of states that contribute at beta")
M = 60
covers = Dict{Int, Vector{Bool}}()
for R in (10, 100)
    tF = @elapsed (res = ftlm(H, L, betas; R, M, rng = MersenneTwister(7)))
    out(@sprintf("    R = %d random vectors, M = %d Lanczos steps (%.2f s)", R, M, tF))
    out(@sprintf("    %6s %9s %12s %12s %10s %6s %10s %10s %10s %6s", "beta", "D_eff", "E/L exact", "E/L FTLM", "error bar",
        "z_E", "C/L exact", "C/L FTLM", "error bar", "z_C"))
    hits = Bool[]
    for (k, r) in enumerate(res)
        ex = exact[k]
        zE, zC = (r.e - ex.e) / r.de, (r.c - ex.c) / r.dc
        push!(hits, abs(zE) < 2, abs(zC) < 2, abs((r.s - ex.s) / r.ds) < 2)
        out(@sprintf("    %6.2f %9.3g %12.8f %12.8f %10.2e %6.2f %10.6f %10.6f %10.2e %6.2f", r.beta, ex.deff, ex.e, r.e,
            r.de, zE, ex.c, r.c, r.dc, zC))
    end
    covers[R] = hits
    out(@sprintf("    within 2 sigma: %d of %d (beta, column) points (columns E, C, S)", count(hits), length(hits)))
end
out("    expected relative error ~ 1/sqrt(R D_eff): large D_eff (high T) gives tiny error bars;")
out("    at very low T the ground state dominates both sums and E -> E0 exactly; the worst T is in between")
end

# ----------------------------------------------------------------------------------------------
function section5()
M = 60
out("\n[5] FTLM beyond dense ED: Heisenberg chain L = 20, Sz = 0 block")
L = 20
tb = @elapsed begin
    states = block_states(L, L ÷ 2)
    H = heisenberg_block(states, chain_bonds(L))
end
D = length(states)
v = randn(MersenneTwister(1), D)
H * v
tmv = @elapsed for _ in 1:10
    H * v
end
out(@sprintf("    D = %d, nonzeros %d, build %.2f s, one H*v %.4f s, sparse H %.0f MB, one vector %.1f MB",
    D, nnz(H), tb, tmv / 10, (12 * nnz(H)) / 1e6, 8 * D / 1e6))
betas20 = [0.5, 1.0, 2.0, 4.0]
R = 20
tF = @elapsed (res = ftlm(H, L, betas20; R, M, rng = MersenneTwister(11)))
out(@sprintf("    R = %d, M = %d: %.1f s (Lanczos basis %d x %d = %.0f MB)", R, M, tF, D, M, 8 * D * M / 1e6))
for r in res
    out(@sprintf("    beta = %4.1f: E/L = %.6f +- %.1e   C/L = %.5f +- %.1e   S/L = %.5f +- %.1e", r.beta, r.e, r.de,
        r.c, r.dc, r.s, r.ds))
end
out("    dense ED of this block would need 2 x 8 D^2 = ", @sprintf("%.0f GB", 2 * 8 * D^2 / 1e9))
end

section1()
section2()
section3()
section4()
section5()
save()

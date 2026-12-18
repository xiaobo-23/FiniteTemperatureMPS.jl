# Shared dense-matrix helpers for the tutorial scripts (Julia standard library only).
#
# Spin-1/2 chain with L sites. Basis index x = 1 + sum_k s_k 2^(k-1), with s_k = 0 for up and 1 for down,
# so site 1 is the fastest index (kron(B, A) puts A on the lower site).
# Heisenberg chain, open boundaries:
#     H = J sum_j [ (S+_j S-_{j+1} + S-_j S+_{j+1})/2 + Delta Sz_j Sz_{j+1} ] - h sum_j Sz_j
using LinearAlgebra, Printf, Random, Statistics

const SP = [0.0 1.0; 0.0 0.0]     # S^+ = |up><dn|
const SM = [0.0 0.0; 1.0 0.0]     # S^-
const SZ = [0.5 0.0; 0.0 -0.5]
const SX = [0.0 0.5; 0.5 0.0]
const ID2 = [1.0 0.0; 0.0 1.0]

eye(n) = Matrix{Float64}(I, n, n)

"Operator `op` (on n consecutive sites k, ..., k+n-1) embedded in an L-site chain."
function embed(op::AbstractMatrix, k::Int, L::Int)
    n = round(Int, log2(size(op, 1)))
    T = eltype(op)
    return kron(Matrix{T}(I, 2^(L - k - n + 1), 2^(L - k - n + 1)), op, Matrix{T}(I, 2^(k - 1), 2^(k - 1)))
end

"Bond term on (k, k+1) as a 4x4 matrix; the field of a site is shared between its bonds (weights wl, wr)."
function heisenberg_bond(; J = 1.0, Delta = 1.0, h = 0.0, wl = 0.5, wr = 0.5)
    return J * (0.5 * (kron(SM, SP) + kron(SP, SM)) + Delta * kron(SZ, SZ)) -
        h * (wl * kron(ID2, SZ) + wr * kron(SZ, ID2))
end

"The L-1 bond terms h_k of an open chain, with H = sum_k h_k."
bond_terms(L; kw...) =
    [heisenberg_bond(; kw..., wl = (k == 1 ? 1.0 : 0.5), wr = (k == L - 1 ? 1.0 : 0.5)) for k in 1:(L - 1)]

heisenberg(L; kw...) = sum(embed(hb, k, L) for (k, hb) in enumerate(bond_terms(L; kw...)))

"Total S^z of basis state x (1-based index)."
sz(x, L) = L / 2 - count_ones(x - 1)

"Indices of the basis states with total S^z = m."
sector(L, m) = [x for x in 1:(2^L) if sz(x, L) == m]

"Neel state up,dn,up,dn,... as a basis index."
neel(L) = 1 + sum(2^(k - 1) for k in 2:2:L)

"Thermodynamics of the spectrum E at inverse temperature beta: (E, S, ln Z), not per site."
function thermo(E, beta)
    E0 = minimum(E)
    w = exp.(-beta .* (E .- E0))
    Zs = sum(w)
    Eav = sum(E .* w) / Zs
    lnZ = log(Zs) - beta * E0
    return Eav, lnZ + beta * Eav, lnZ
end

"exp(-tau (H - E0)) from an eigendecomposition (E, V) of H (shifted by the ground energy E0, to avoid overflow)."
expH(E, V, tau) = V * Diagonal(exp.(-tau .* (E .- minimum(E)))) * V'

"Squared Schmidt values (normalized) of a bipartite pure state given as a matrix (left, right)."
function schmidt_probs(M::AbstractMatrix)
    p = svdvals(M) .^ 2
    return p ./ sum(p)
end

"Von Neumann entropy -sum p ln p."
vn_entropy(p) = -sum(x -> x > 0 ? x * log(x) : 0.0, p)

"Smallest bond dimension whose discarded weight (sum of the dropped p) is <= cutoff (ITensors convention)."
function chi_needed(p, cutoff)
    ps = sort(p; rev = true)
    chi, tail = length(ps), 0.0
    while chi > 1 && tail + ps[chi] <= cutoff
        tail += ps[chi]
        chi -= 1
    end
    return chi
end

"""
Squared Schmidt values of a purified state across the bond A_l | P_(l+1) of the interleaved MPS
P1 A1 P2 A2 ... . `Psi` is the 2^L x 2^L matrix Psi[x, a] (physical x, ancilla a).
"""
function purification_cut(Psi::AbstractMatrix, L::Int, l::Int)
    P4 = reshape(Psi, 2^l, 2^(L - l), 2^l, 2^(L - l))       # (x_left, x_right, a_left, a_right)
    return schmidt_probs(reshape(permutedims(P4, (1, 3, 2, 4)), 4^l, 4^(L - l)))
end

"Squared Schmidt values of a pure chain state psi (length 2^L) across the bond l | l+1."
chain_cut(psi::AbstractVector, L::Int, l::Int) = schmidt_probs(reshape(psi, 2^l, 2^(L - l)))

"""
Apply a two-site gate g (4x4, on sites k, k+1) to every column of the 2^L x m matrix M.
Same result as embed(g, k, L) * M, without building the 2^L x 2^L matrix.
"""
function apply_gate(M::AbstractMatrix, g::AbstractMatrix, k::Int, L::Int)
    m = size(M, 2)
    A, C = 2^(k - 1), 2^(L - k - 1) * m
    T = permutedims(reshape(M, A, 4, C), (2, 1, 3))           # (4, A, C)
    T = reshape(g * reshape(T, 4, A * C), 4, A, C)
    return reshape(permutedims(T, (2, 1, 3)), 2^L, m)
end

"""
    out, save = tee("name")

`out(args...)` prints a line to stdout and records it; `save()` writes the record to output/name.txt.
"""
function tee(name::String)
    io = IOBuffer()
    out(args...) = (s = string(args...); println(s); println(io, s); flush(stdout); nothing)
    save() = begin
        mkpath(joinpath(@__DIR__, "output"))
        write(joinpath(@__DIR__, "output", name * ".txt"), String(take!(io)))
    end
    return out, save
end

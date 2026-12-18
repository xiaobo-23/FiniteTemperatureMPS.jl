# Shared test helpers. Every test file starts with
#
#     include(joinpath(@__DIR__, "common.jl"))
#
# which loads the active project and defines small reference models as `GenericModel`s plus exact
# free-fermion formulas. Method tests use these, so they do not depend on the concrete model
# types in src/models/. `runtests.jl` includes every test file in its own module, so helper
# names in different test files cannot clash.

using Test, LinearAlgebra, Random, Printf
using ITensors, ITensorMPS
using FiniteTemperatureMPS
if haskey(ENV, "FTMPS_BLAS_THREADS")
    LinearAlgebra.BLAS.set_num_threads(parse(Int, ENV["FTMPS_BLAS_THREADS"]))
end

const SS_PAIRS = [("Sz", "Sz"), ("S+", "S-"), ("S-", "S+")]
const SS_COEFS = [1.0, 0.5, 0.5]

"""XXZ chain `J Σ (SˣSˣ + SʸSʸ + Δ SᶻSᶻ) - h Σ Sᶻ`, open boundaries, conserving Sz."""
function ref_xxz(L; J = 1.0, Delta = 1.0, h = 0.0)
    terms = Term[]
    for j in 1:(L - 1)
        push!(terms, Term(J * Delta, "Sz" => j, "Sz" => j + 1))
        push!(terms, Term(J / 2, "S+" => j, "S-" => j + 1))
        push!(terms, Term(J / 2, "S-" => j, "S+" => j + 1))
    end
    h == 0 || append!(terms, [Term(-h, "Sz" => j) for j in 1:L])
    obs = [bond_average("ss_nn", SS_PAIRS, L; coefs = SS_COEFS), site_average("sz", "Sz", L)]
    return GenericModel("S=1/2", L, terms; conserved = ["Sz"], name = "ref_xxz",
        params = (J = J, Delta = Delta, h = h), observables = obs)
end

"""Transverse-field Ising chain `-J Σ SᶻSᶻ - hx Σ Sˣ`, open boundaries, no conserved quantity."""
function ref_tfim(L; J = 1.0, hx = 0.7)
    terms = [Term(-J, "Sz" => j, "Sz" => j + 1) for j in 1:(L - 1)]
    append!(terms, [Term(-hx, "Sx" => j) for j in 1:L])
    obs = [site_average("sx", "Sx", L), bond_average("zz_nn", [("Sz", "Sz")], L)]
    return GenericModel("S=1/2", L, terms; name = "ref_tfim", params = (J = J, hx = hx), observables = obs)
end

"""
Hubbard chain `-t Σ_{jσ} (c†_{jσ}c_{j+1σ} + h.c.) + U Σ (n↑-½)(n↓-½) - μ Σ (n-1)`, open
boundaries, conserving (Nup, Ndn), in the convention of `Hubbard`."""
function ref_hubbard(L; t = 1.0, U = 4.0, mu = 0.0)
    terms = Term[]
    for j in 1:(L - 1), σ in ("up", "dn")
        push!(terms, Term(-t, "Cdag$σ" => j, "C$σ" => j + 1))
        push!(terms, Term(-t, "Cdag$σ" => j + 1, "C$σ" => j))
    end
    for j in 1:L
        push!(terms, Term(U, "Nupdn" => j))
        push!(terms, Term(-(U / 2 + mu), "Ntot" => j))
        push!(terms, Term(U / 4 + mu, "Id" => j))
    end
    obs = [site_average("docc", "Nupdn", L), site_average("density", "Ntot", L),
        bond_average("ss_nn", SS_PAIRS, L; coefs = SS_COEFS)]
    return GenericModel("Electron", L, terms; conserved = ["Nup", "Ndn"], name = "ref_hubbard",
        params = (t = t, U = U, mu = mu), observables = obs)
end

"""
Spinless fermions `-t Σ (c†_j c_{j+1} + h.c.) - t2 Σ (c†_j c_{j+2} + h.c.) + V Σ n_j n_{j+1} - μ Σ n`,
open boundaries, conserving N. `t2 ≠ 0` puts Jordan–Wigner strings inside 3-site windows."""
function ref_spinless(L; t = 1.0, t2 = 0.0, V = 0.0, mu = 0.0)
    terms = Term[]
    for j in 1:(L - 1)
        push!(terms, Term(-t, "Cdag" => j, "C" => j + 1))
        push!(terms, Term(-t, "Cdag" => j + 1, "C" => j))
        V == 0 || push!(terms, Term(V, "N" => j, "N" => j + 1))
    end
    if t2 != 0
        for j in 1:(L - 2)
            push!(terms, Term(-t2, "Cdag" => j, "C" => j + 2))
            push!(terms, Term(-t2, "Cdag" => j + 2, "C" => j))
        end
    end
    mu == 0 || append!(terms, [Term(-mu, "N" => j) for j in 1:L])
    obs = [site_average("density", "N", L), correlator("cdagc_1_$L", "Cdag", 1, "C", L)]
    return GenericModel("Fermion", L, terms; conserved = ["N"], name = "ref_spinless",
        params = (t = t, t2 = t2, V = V, mu = mu), observables = obs)
end

"""
    free_fermion_G(L, β; t = 1.0, mu = 0.0) -> Matrix

Grand-canonical `G[i,j] = ⟨c†_i c_j⟩` of `-t Σ (c†_j c_{j+1} + h.c.) - μ Σ n` on an open chain:
`Σ_k φ_k(i) φ_k(j) f(ε_k)`, `φ_k(x) = √(2/(L+1)) sin(πkx/(L+1))`, `ε_k = -2t cos(πk/(L+1)) - μ`."""
function free_fermion_G(L, β; t = 1.0, mu = 0.0)
    k = 1:L
    ε = -2t .* cos.(π .* k ./ (L + 1)) .- mu
    φ = [sqrt(2 / (L + 1)) * sin(π * kk * x / (L + 1)) for x in 1:L, kk in k]
    f = 1 ./ (exp.(β .* ε) .+ 1)
    return φ * Diagonal(f) * φ'
end

"""Dense vector of an MPS in the order of `sector_states(st, L, (;))` (site 1 slowest)."""
function dense_vector(psi::MPS)
    T = psi[1]
    ITensors.@disable_warn_order for k in 2:length(psi)       # small systems only
        T *= psi[k]
    end
    s = siteinds(psi)
    # vec is column-major (first index fastest), so put site L first to make it the fastest
    return vec(Array(T, reverse(s)...))
end

"""Dense matrix of an MPO in the ED order of `sector_states(st, L, (;))` (site 1 slowest)."""
function dense_matrix(W::MPO)
    T = W[1]
    ITensors.@disable_warn_order for k in 2:length(W)         # 2L site indices: small L only
        T *= W[k]
    end
    s = reverse([noprime(siteind(W, k; plev = 0)) for k in 1:length(W)])
    n = prod(dim.(s))
    return reshape(Array(T, prime.(s)..., s...), n, n)
end

# Exact reference values for non-interacting fermions (Wick's theorem) and the transverse-field
# Ising chain (Jordan–Wigner free fermions), at any size.
#
# Free fermions, grand canonical
# ------------------------------
# For H = Σ_s Σ_ij h^s_ij c†_{is} c_{js} + const (species s: spin ↑/↓ or spinless), e^{-βH} is a
# Gaussian operator: every thermal expectation value of a product of ladder operators follows from
# the one-particle correlations, by Wick's theorem,
#
#     ⟨c†_p c_q⟩ = G_qp,   ⟨c_p c†_q⟩ = δ_pq - G_pq,   ⟨c c⟩ = ⟨c† c†⟩ = 0,   G = (e^{βh} + 1)^{-1},
#     ⟨a_1 a_2 ⋯ a_2n⟩ = Pf[A],   A_ij = ⟨a_i a_j⟩ (i < j)          (Pf: Pfaffian).
#
# Observables are taken from their `Term`s through the bit ED's own operator definitions
# (`bit_operator`): every monomial in the mode operators n_m, c†_m, c_m is split by species (each
# exchange of two ladder operators of different species gives a sign -1, all modes anticommute),
# and the species factors are evaluated separately (e^{-βH} factorizes over species).
#
# Free fermions, canonical
# ------------------------
# The projector onto N particles of one species is P_N = (1/P) Σ_m e^{iθ_m (N̂ - N)} with
# θ_m = 2π(m + δ)/P, P = L + 1 (δ = 0 for odd P, ½ for even P, which keeps θ_m away from π).
# Each e^{iθN̂} e^{-βH} is again Gaussian, with occupations f_k(θ) = 1/(e^{βε_k - iθ} + 1), so
#
#     ⟨X⟩_N = Σ_m w_m ⟨X⟩_θm,    w_m ∝ e^{-iθ_m N} Π_k (1 + e^{iθ_m - βε_k}),   Σ_m w_m = 1,
#
# where ⟨X⟩_θ is Wick's theorem with G(θ) = U diag(f(θ)) U†. Levels are measured from a μ' between
# ε_N and ε_{N+1}, and the N lowest factors are written as e^{iθ-βε'}(1 + e^{-iθ+βε'}), so that
# every factor has modulus ≤ 2 (no overflow at any β, no cancellation for a gapped Fermi level).
# Energy, specific heat, entropy and ln Z come from `free_fermion_thermodynamics`.
#
# Transverse-field Ising chain (open)
# -----------------------------------
# H = -J Σ Sᶻ_i Sᶻ_{i+1} - h Σ Sˣ_i (S = σ/2) maps by Jordan–Wigner to free fermions:
# H = Σ_k σ_k (2η†_k η_k - 1), with σ_k the singular values of the L × L bidiagonal matrix B,
# B_ii = h/2, B_{i,i+1} = J/4. Hence ln Z = Σ_k ln(2 cosh βσ_k), E = -Σ_k σ_k tanh βσ_k, and by
# Hellmann–Feynman (dσ_k = u_kᵀ dB v_k) ⟨Σ Sˣ⟩ = Σ_k tanh(βσ_k) u_k·v_k/2 and
# ⟨Σ SᶻSᶻ⟩ = Σ_k tanh(βσ_k) Σ_i u_{k,i} v_{k,i+1}/4.

# Pfaffian of a small antisymmetric matrix (expansion along the first row).
function _pfaffian(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    n == 0 && return one(T)
    isodd(n) && return zero(T)
    s = zero(T)
    for j in 2:n
        iszero(A[1, j]) && continue
        rest = [k for k in 2:n if k != j]
        s += (iseven(j) ? 1 : -1) * A[1, j] * _pfaffian(A[rest, rest])
    end
    return s
end

# Wick expectation of the ladder operators `ops` = [(dagger, site), …] (product order) of one
# species with ⟨c†_p c_q⟩ = G[q, p].
function _wick(ops, G::AbstractMatrix{T}) where {T}
    n = length(ops)
    n == 0 && return one(T)
    count(first, ops) * 2 == n || return zero(T)        # particle number of the species changes
    A = zeros(T, n, n)
    for i in 1:n, j in (i + 1):n
        (di, p), (dj, q) = ops[i], ops[j]
        a = di && !dj ? G[q, p] : (!di && dj ? (p == q ? one(T) : zero(T)) - G[p, q] : zero(T))
        A[i, j], A[j, i] = a, -a
    end
    return _pfaffian(A)
end

# Ladder operators of a bit monomial, split by species: (sign, [ops of species 1, ops of 2, …]).
function _species_ladders(st::AbstractString, mono::_Monomial)
    seq = Tuple{Bool, Int}[]                         # (dagger, mode)
    for (kind, m) in mono
        kind == _OP_N ? append!(seq, ((true, m), (false, m))) : push!(seq, (kind == _OP_RAISE, m))
    end
    species(m) = st == "Electron" ? 1 + (m & 1) : 1
    site(m) = st == "Electron" ? m ÷ 2 + 1 : m + 1
    # sign of the stable sort by species: one -1 per pair (later species before earlier species)
    inversions = 0
    for i in eachindex(seq), j in (i + 1):length(seq)
        species(seq[i][2]) > species(seq[j][2]) && (inversions += 1)
    end
    parts = [[(d, site(m)) for (d, m) in seq if species(m) == s] for s in 1:_nspecies(st)]
    return (isodd(inversions) ? -1 : 1), parts
end

# Weights w_m and correlation matrices G(θ_m) of the N-particle projection of one species with
# levels ε (ascending) and eigenvectors U, or [(1, G)] if N === nothing (grand canonical).
function _ff_ensemble(ε, U, N, β)
    L = length(ε)
    if N === nothing
        f = _ff_fermi.(β .* ε)
        return [(1.0 + 0im, ComplexF64.(U * Diagonal(f) * U'))]
    end
    μ = N == 0 ? ε[1] - 1 : N == L ? ε[L] + 1 : (ε[N] + ε[N + 1]) / 2
    e = ε .- μ
    P = L + 1
    δ = iseven(P) ? 0.5 : 0.0
    θs = [2π * (m + δ) / P for m in 0:(P - 1)]
    logw = ComplexF64[]
    Gs = Matrix{ComplexF64}[]
    for θ in θs
        lw = 0.0 + 0im
        f = zeros(ComplexF64, L)
        for k in 1:L
            if k ≤ N                         # 1 + e^{iθ-βe} = e^{iθ-βe}(1 + y), |y| ≤ 1
                y = exp(-im * θ + β * e[k])
                lw += log(1 + y)
                f[k] = 1 / (1 + y)
            else
                x = exp(im * θ - β * e[k])
                lw += log(1 + x)
                f[k] = x / (1 + x)
            end
        end
        push!(logw, lw)
        push!(Gs, U * Diagonal(f) * U')
    end
    w = exp.(logw .- maximum(real, logw))
    w ./= sum(w)
    return collect(zip(w, Gs))
end

"""
    free_fermion_reference(model, betas; ensemble = GrandCanonical(),
                           observables = default_observables(model)) -> ThermalData

Exact thermal averages of a non-interacting fermion model (e.g. `Hubbard` with `U = V = 0`,
`SpinlessFermions` with `V = 0`, any one-body `GenericModel`) at any size: all observables by
Wick's theorem from the one-particle correlations, including two-body observables such as the
double occupancy or `ss_nn`, in the grand-canonical ensemble or with fixed particle numbers per
species (`Canonical(N = …)`, `Canonical(Nup = …, Ndn = …)`, by projection; see the comments at
the top of `src/ed/free_fermions.jl`). `energy`, `specific_heat`, `entropy` and `lnZ` are taken
from [`free_fermion_thermodynamics`](@ref); the Wick value of the energy is checked against it.

Columns (label `"exact"`): `energy`, the observables, `specific_heat`, `entropy`, `lnZ` (all
per site, as for [`ExactDiag`](@ref)). Observables are read through the bit ED's operator
definitions ([`bit_operator`](@ref)), so every operator known there is allowed.

# Example
```julia
m = Hubbard(Cylinder(8, 4); U = 0.0)
ff = free_fermion_reference(m, [1.0, 4.0]; ensemble = Canonical(Nup = 16, Ndn = 16))
ff["docc"], ff["ss_nn"]
```
"""
function free_fermion_reference(
        model::AbstractModel, betas;
        ensemble = GrandCanonical(), observables = default_observables(model)
    )
    t0 = time()
    st, L = sitetype(model), nsites(model)
    st in ("Fermion", "Electron") || throw(ArgumentError(
        "free_fermion_reference needs Fermion or Electron sites, got \"$st\""))
    ensemble isa AbstractEnsemble && check_ensemble(model, ensemble)
    bs = check_betas(betas)
    form = _free_fermion_form(model)
    Ns = _ff_species_numbers(ensemble, form.species, L)
    thermo = free_fermion_thermodynamics(model, bs; ensemble)
    obs = measurement_list(model, observables)
    # per observable: (sign, species parts, coefficient) of every monomial
    monos = [
        [(_species_ladders(st, m)..., c) for (m, c) in _poly(bit_operator(o.terms, st, L))]
            for o in obs
    ]
    eig = [eigen(Hermitian(Matrix(h))) for h in form.h]
    vals = [zeros(length(bs)) for _ in obs]
    for (ib, β) in enumerate(bs)
        ens = [_ff_ensemble(F.values, F.vectors, N, β) for (F, N) in zip(eig, Ns)]
        for (k, ms) in enumerate(monos)
            v = 0.0 + 0im
            for (sign, parts, c) in ms
                x = c * sign
                for (s, part) in enumerate(parts)
                    x *= isempty(part) ? 1 : sum(w * _wick(part, G) for (w, G) in ens[s])
                end
                v += x
            end
            vals[k][ib] = real(v)
        end
    end
    td = ThermalData("exact", bs)
    for (o, v) in zip(obs, vals)
        setcolumn!(td, o.name, v)
    end
    if haskey(td, "energy")
        δ = maximum(abs, td["energy"] .- thermo["energy"])
        δ ≤ 1.0e-8 * max(1.0, maximum(abs, thermo["energy"])) ||
            @warn "free_fermion_reference: Wick energy differs from " *
            "free_fermion_thermodynamics by $δ"
    end
    for n in ("specific_heat", "entropy", "lnZ")
        setcolumn!(td, n, thermo[n])
    end
    td.meta["model"] = describe(model)
    td.meta["ensemble"] = thermo.meta["ensemble"]
    td.meta["method"] = "free fermions (Wick's theorem; canonical by particle-number projection)"
    td.meta["L"] = L
    td.meta["E0"] = thermo.meta["E0"]
    td.meta["time_s"] = time() - t0
    return td
end

"""
    tfim_free_fermion_thermodynamics(model::TransverseFieldIsing, betas) -> ThermalData

Exact grand-canonical thermodynamics of the open transverse-field Ising chain
`H = -J Σ Sᶻ_i Sᶻ_{i+1} - hx Σ Sˣ_i` (`hz = 0`, `Chain(L)` with open boundaries, any `L`) from
its Jordan–Wigner free-fermion solution: `H = Σ_k σ_k (2η†_k η_k - 1)` with `σ_k` the singular
values of the bidiagonal matrix `B_ii = hx/2`, `B_{i,i+1} = J/4`.

Columns (label `"exact"`, per site): `energy`, `sx` (⟨Sˣ⟩), `szsz_nn` (bond average of
⟨SᶻSᶻ⟩), `sz` (= 0 by the Z₂ symmetry), `specific_heat`, `entropy`, `lnZ`.

# Example
```julia
m = TransverseFieldIsing(Chain(12); hx = 0.5)
ff = tfim_free_fermion_thermodynamics(m, [1.0, 8.0])
ed = simulate(ExactDiag(), m, [1.0, 8.0])        # agrees to ~1e-14
```
"""
function tfim_free_fermion_thermodynamics end

function tfim_free_fermion_thermodynamics(m::TransverseFieldIsing, betas)
    lat = lattice(m)
    (lat isa Chain && !lat.periodic) ||
        throw(ArgumentError("tfim_free_fermion_thermodynamics needs an open Chain"))
    iszero(m.hz) || throw(ArgumentError("tfim_free_fermion_thermodynamics needs hz = 0"))
    t0 = time()
    bs = check_betas(betas)
    L = nsites(m)
    B = Bidiagonal(fill(m.hx / 2, L), fill(m.J / 4, L - 1), :U)
    F = svd(Matrix(B))
    σ = F.S
    dσdh = [dot(F.U[:, k], F.V[:, k]) / 2 for k in 1:L]          # ∂σ_k/∂hx
    dσdJ = [sum(F.U[i, k] * F.V[i + 1, k] for i in 1:(L - 1); init = 0.0) / 4 for k in 1:L]
    names = ("energy", "sx", "szsz_nn", "sz", "specific_heat", "entropy", "lnZ")
    cols = Dict(n => Float64[] for n in names)
    for β in bs
        th = tanh.(β .* σ)
        lnZ = sum(x -> abs(x) + log1p(exp(-2abs(x))), β .* σ)      # Σ ln(2 cosh βσ)
        E = -sum(σ .* th)
        push!(cols["energy"], E / L)
        push!(cols["sx"], sum(th .* dσdh) / L)
        push!(cols["szsz_nn"], L > 1 ? sum(th .* dσdJ) / (L - 1) : 0.0)
        push!(cols["sz"], 0.0)
        push!(cols["specific_heat"], β^2 * sum(σ .^ 2 .* (1 .- th .^ 2)) / L)
        push!(cols["entropy"], (lnZ + β * E) / L)
        push!(cols["lnZ"], lnZ / L)
    end
    td = ThermalData("exact", bs)
    for n in names
        setcolumn!(td, n, cols[n])
    end
    merge!(td.meta, Dict{String, Any}(
        "model" => describe(m), "ensemble" => "grand canonical",
        "method" => "free fermions (Jordan-Wigner, open chain)", "L" => L, "E0" => -sum(σ),
        "time_s" => time() - t0
    ))
    return td
end

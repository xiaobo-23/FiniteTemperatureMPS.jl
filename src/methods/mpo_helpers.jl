# Sector and MPO helpers for XTRG (xtrg.jl) and Typicality (typicality.jl).
#
# Both methods use the core's sector counting and site indices. XTRG squares a density MPO;
# Typicality evolves independent random MPS. They share the charge checks and ln D below;
# only XTRG needs the projector, bilayer traces and spectral bounds.
#
# * Quantum numbers: which conserved charges can be used as ITensors QNs (every Hamiltonian and
#   observable term must conserve them).
# * The sector projector Π of a canonical ensemble as an exact MPO, built from the
#   charge-counting automaton of the core (`sector_prefix_charges`).
# * Tr(M₁ M₂ ⋯ Mₙ) for MPOs, contracted exactly (bilayer expectation values of XTRG).
# * Rigorous bounds on the spectrum of H from its term windows (Weyl's inequality), which set
#   the order of the Taylor series of XTRG.
#
# Every name here is private (prefix `_oth_`).

# ---------------------------------------------------------------------------------------------
# Quantum numbers
# ---------------------------------------------------------------------------------------------

# Charge change (units of 1/2) of the local operator `op`, or `nothing` if it is not definite
# (e.g. "Sx" changes Sz by ±1).
function _oth_op_charge(st::AbstractString, names::Vector{String}, op::AbstractString)
    M = local_matrix(st, op)
    Q = local_charges(st, names)
    Δ = nothing
    for a in axes(M, 1), b in axes(M, 2)
        abs(M[a, b]) > 1.0e-12 || continue
        δ = Q[a, :] .- Q[b, :]
        if Δ === nothing
            Δ = δ
        elseif Δ != δ
            return nothing
        end
    end
    return something(Δ, zeros(Int, length(names)))
end

# First term that does not conserve all charges `names`, or `nothing`.
function _oth_nonconserving_term(st::AbstractString, names::Vector{String}, terms)
    isempty(names) && return nothing
    for t in terms
        total = zeros(Int, length(names))
        for (op, _) in operators(t)
            δ = _oth_op_charge(st, names, op)
            δ === nothing && return t
            total .+= δ
        end
        all(iszero, total) || return t
    end
    return nothing
end

# The conserved quantities of `model` to use as ITensors quantum numbers: all of them, unless a
# Hamiltonian or observable term breaks them (then none, with a warning) or `conserve_qns` is
# false. `label` (the method name) prefixes the warnings.
function _oth_conserved_names(
        model::AbstractModel, obs::AbstractVector{Observable}, conserve_qns::Bool,
        label::AbstractString
    )
    conserve_qns || return String[]
    st = sitetype(model)
    names = String[string(n) for n in conserved_quantities(model)]
    isempty(names) && return names
    bad = _oth_nonconserving_term(st, names, hamiltonian_terms(model))
    if bad !== nothing
        @warn("$label: Hamiltonian term $bad does not conserve $names; " *
              "running without quantum numbers")
        return String[]
    end
    for o in obs
        bad = _oth_nonconserving_term(st, names, o.terms)
        if bad !== nothing
            @warn("$label: observable \"$(o.name)\" (term $bad) does not conserve $names; " *
                  "running without quantum numbers")
            return String[]
        end
    end
    return names
end

# ln D, D = dimension of the traced space (d^L or the sector dimension).
_oth_log_dimension(st::AbstractString, L::Integer, sec::NamedTuple) =
    isempty(sec) ? L * log(local_dim(st)) : log(sector_dimension(st, L, sec))

# ---------------------------------------------------------------------------------------------
# Sector projector as an MPO
# ---------------------------------------------------------------------------------------------

# Π = Σ_{x ∈ sector} |x⟩⟨x| as an exact MPO on `sites` (prime levels 1 = row, 0 = column).
#
# Π is diagonal in the product basis, and x belongs to the sector iff the partial charges
# q_j = Σ_{i ≤ j} q(x_i) follow an allowed path of the charge-counting automaton (core
# `sector_prefix_charges`: P[j+1] lists the partial charges after site j that can still be
# completed to the target). The bond after site j therefore carries the partial charge, and
#
#     Π_j[q, q'](s', s) = δ_{s' s} δ_{q', q + q(s)},    q ∈ P[j], q' ∈ P[j+1].
#
# The bond dimension is the number of partial charges (≤ L + 1 per conserved quantity). Every
# tensor is diagonal in the site index, so its QN flux is zero and every link has QN zero: Π
# is a valid QN MPO for any QN sites, conserving the sector charges or not.
function _oth_projector_mpo(sites::AbstractVector{<:Index}, st::AbstractString, sec::NamedTuple)
    L = length(sites)
    counter = SectorCounter(st, L, sec)
    sector_dimension(counter) > 0 || throw(ArgumentError("empty sector $sec"))
    P = sector_prefix_charges(counter)
    Q = counter.charges
    useqn = hasqns(sites[1])
    links = map(1:(L - 1)) do j
        dim = length(P[j + 1])
        useqn ? Index(QN() => dim; tags = "Link,l=$j") : Index(dim; tags = "Link,l=$j")
    end
    W = MPO(L)
    for j in 1:L
        right = Dict(q => b for (b, q) in enumerate(P[j + 1]))
        is = Index[]
        j > 1 && push!(is, dag(links[j - 1]))
        push!(is, prime(sites[j]), dag(sites[j]))
        j < L && push!(is, links[j])
        T = ITensor(Float64, is...)
        for (a, q) in enumerate(P[j]), x in axes(Q, 1)
            b = get(right, q .+ Q[x, :], 0)
            b == 0 && continue
            iv = Pair{<:Index, Int}[prime(sites[j]) => x, dag(sites[j]) => x]
            j > 1 && push!(iv, dag(links[j - 1]) => a)
            j < L && push!(iv, links[j] => b)
            T[iv...] = 1.0
        end
        W[j] = T
    end
    return W
end

# Π (canonical) or the identity (grand canonical), normalized to ‖·‖_F = 1, i.e. divided by √D.
function _oth_normalized_projector(
        sites::AbstractVector{<:Index}, st::AbstractString, sec::NamedTuple
    )
    W = isempty(sec) ? MPO(sites, "Id") : _oth_projector_mpo(sites, st, sec)
    L = length(sites)
    lnD = _oth_log_dimension(st, L, sec)
    f = exp(-lnD / (2L))                   # spread 1/√D evenly over the tensors
    for j in 1:L
        W[j] = f * W[j]
    end
    return W
end

# ---------------------------------------------------------------------------------------------
# Traces of MPO products
# ---------------------------------------------------------------------------------------------

# A† for an MPO A with site prime levels 1 (row) and 0 (column): swap row and column, conjugate.
_oth_adjoint(A::MPO) = dag(swapprime(A, 0 => 1; tags = "Site"))

"""
    _oth_trace_product(M₁, M₂, …, Mₙ) -> Number

`Tr(M₁ M₂ ⋯ Mₙ)` for MPOs on the same sites (prime level 1 = row, 0 = column), contracted
exactly from left to right. Each copy gets fresh link indices; the site index between factors
`i` and `i+1` gets prime level `1000 + i`. The environment carries one link of every factor,
so the cost per site is about `Πᵢ Dᵢ · max(Dᵢ) · d²` (e.g. `D³ w d²` for `Tr(A† O A)`).
"""
function _oth_trace_product(Ms::MPO...)
    n = length(Ms)
    n == 1 && return tr(Ms[1])
    N = length(Ms[1])
    all(M -> length(M) == N, Ms) || throw(DimensionMismatch("MPOs of different lengths"))
    copies = map(1:n) do i
        M = sim(linkinds, Ms[i])
        M = replaceprime(M, 0 => 1000 + mod(i, n); tags = "Site")    # column of factor i
        replaceprime(M, 1 => 1000 + i - 1; tags = "Site")            # row of factor i
    end
    env = ITensor(1.0)
    for k in 1:N, i in 1:n
        env *= copies[i][k]
    end
    return scalar(env)
end

# ---------------------------------------------------------------------------------------------
# Spectral bounds
# ---------------------------------------------------------------------------------------------

"""
    _oth_spectral_bounds(sitetype, L, terms; maxwindow = 1024) -> (Emin, Emax)

Rigorous bounds `Emin ≤ λ_min(H)`, `λ_max(H) ≤ Emax` for `H = Σ terms`. The terms are grouped into
the windows of [`term_windows`](@ref) (terms sharing their leftmost site); each window operator
`h_w` (Jordan–Wigner strings included) is diagonalized exactly, and by Weyl's inequality
`Σ_w λ_min(h_w) ≤ λ_min(H)` and `λ_max(H) ≤ Σ_w λ_max(h_w)`. Windows larger than `maxwindow`
states use `±Σ |c| Π ‖op‖` instead. The bounds are tight up to the frustration between windows.
"""
function _oth_spectral_bounds(
        st::AbstractString, L::Integer, terms::AbstractVector{Term}; maxwindow::Integer = 1024
    )
    sites = siteinds(st, L)
    d = local_dim(st)
    lo, hi = 0.0, 0.0
    for (window, ts) in term_windows(terms)
        n = length(window)
        if Float64(d)^n ≤ maxwindow
            h = window_operator(ts, sites, window)
            s = sites[window]
            M = reshape(Array(h, prime.(s)..., s...), d^n, d^n)
            ev = eigvals(Hermitian((M + M') / 2))
            lo += first(ev)
            hi += last(ev)
        else
            # Window too large to diagonalize: ‖h_w‖ ≤ Σ_t |c_t| Π_op ‖op‖.
            normbound = sum(
                abs(t.coef) * prod(opnorm(local_matrix(st, op)) for (op, _) in operators(t))
                for t in ts
            )
            lo -= normbound
            hi += normbound
        end
    end
    return lo, hi
end

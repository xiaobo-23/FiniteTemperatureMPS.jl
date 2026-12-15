# Swap-gate TEBD: second-order Trotter evolution with two-site gates, for cylinders and other
# lattices whose bonds are long-ranged along the MPS.
#
# Plain TEBD (`TEBD()` in src/core/evolution.jl) builds one gate per window of terms; a bond of
# MPS range r then needs a gate on r + 1 sites (2r + 1 with purification ancillas), a matrix of
# dimension d^(r+1). On a cylinder r ≈ Ly, so the gates grow exponentially with the width.
#
# SwapTEBD instead makes every gate act on two neighbouring MPS sites:
#
#   1. group the terms by the set of sites they act on (one group per bond; one-site terms join
#      the first group that contains their site): H = Σ_g h_g;
#   2. second-order (Strang) splitting over the groups, as in `trotter_gates`:
#      e^{-τH} ≈ e^{-τh₁/2} ⋯ e^{-τh_{n-1}/2} e^{-τh_n} e^{-τh_{n-1}/2} ⋯ e^{-τh₁/2};
#   3. to apply e^{-τ' h_g} on sites (a, b) that are far apart, move site a along the MPS until it
#      is next to b, exchanging it with one neighbour at a time ("swap gates": contract two MPS
#      tensors, exchange their site indices, split them again by SVD), apply the two-site gate,
#      and move a back. With `carry = true` (default) a site that the next gate needs again (the
#      bonds (a, b₁), (a, b₂), … of one site are consecutive in the Trotter order) is moved on
#      directly instead of being moved back and out again.
#
# Fermions. Exchanging two fermionic modes a, b in the Jordan–Wigner ordering multiplies the
# amplitudes by (-1)^{n_a n_b} (n = parity of the site), so every swap applies the diagonal sign
#     (1 + F_a + F_b - F_a F_b) / 2,   F = (-1)^n = op("F"),
# which works for any site type ("Fermion", "Electron", "tJ"; QN or not; spin sites have F = 1).
# Each gate is built by OpSum on its own sites in their original order, so the Jordan–Wigner
# strings of the sites in between are accounted for by the swap signs. The signs are only
# needed if some term contains fermionic operators; terms must be parity-even. (ITensorMPS's
# `movesites`/`swapbondsites` apply such a sign only for QN sites that carry the fermion parity,
# not for plain "Fermion"/"Electron" sites, which is why the swaps are written out here.)
#
# Cost. A step does Σ_gates 2(r - 1) swaps (fewer with `carry`), each an SVD of a (χd) × (dχ)
# matrix, plus one two-site update per gate: O(n_swaps · χ³ d³) with gates of fixed size d² × d²
# whatever the width. `info.nswaps` reports the count; `ordering_cost(lat).swaps` estimates it
# for a lattice. The truncation of every SVD (swaps included) is added to `info.truncerr`.

"""
    SwapTEBD(; carry = true)

Second-order Trotter evolution with two-site gates only: terms are grouped by the sites they act
on (one gate per bond), and sites that are far apart along the MPS are brought next to each
other by swap gates and moved back afterwards. The Trotter error is `O(τ²)` for the thermal
state, as for [`TEBD`](@ref).

Use it where plain TEBD gates get too large: cylinders (bond range ≈ `Ly`, so `TEBD()` gates
span `Ly + 1` MPS sites, or `2Ly + 1` with purification ancillas), next-nearest-neighbour terms,
periodic chains. Gates stay `d² × d²`; the cost is the swaps, `≈ 2(r - 1)` per bond of MPS
range `r`, each an SVD (see `info.nswaps`, and [`ordering_cost`](@ref) for an estimate).

- Fermions: every swap of two sites applies the sign `(-1)^{n_a n_b}` (fermionic swap gate),
  for QN and non-QN sites alike. Terms must contain an even number of fermionic operators.
  ITensors' automatic fermion system (`ITensors.enable_auto_fermion()`) must be off (the
  default).
- Layouts: works with any injective `sitemap` (the ancilla layout of purification included);
  ancillas are swapped like any other site.
- `carry = true`: consecutive gates that share their first site reuse its displacement instead
  of moving it back and out again (same result, fewer swaps); `carry = false` moves every site
  back right after its gate.

`evolve_step` returns `info = (; truncerr, nswaps)`: the discarded weight summed over every SVD
of the step (swaps included) and the number of swaps.

```julia
lat   = TriangularCylinder(6, 4)
model = Heisenberg(lat)
sites = make_sites("S=1/2", nsites(lat), AncillaLayout(); conserve = ["Sz"])
prop  = propagator(SwapTEBD(), hamiltonian_terms(model), sites; tau = 0.05,
                   sitemap = sitemap(AncillaLayout()))
psi, lognorm, info = evolve_step(prop, psi; cutoff = 1e-10, maxdim = 400)
```
"""
struct SwapTEBD <: AbstractEvolver
    carry::Bool
end
SwapTEBD(; carry::Bool = true) = SwapTEBD(carry)

"""
    SwapTEBDPropagator

Gates of one [`SwapTEBD`](@ref) step: `support[k]` are the MPS sites (increasing) of gate
`gates[k]`, in the order of application.
"""
struct SwapTEBDPropagator <: AbstractPropagator
    support::Vector{Vector{Int}}
    gates::Vector{ITensor}
    sites::Vector{Index}
    tau::Number
    fermionic::Bool
    carry::Bool
    signs::Dict{Tuple{Index, Index}, ITensor}     # cache of fermionic swap signs
end

function propagator(
        ev::SwapTEBD, terms::AbstractVector{Term}, sites; tau::Number, sitemap = identity
    )
    isempty(terms) && throw(ArgumentError("no terms"))
    fermionic = _fermionic_terms(terms, sites, sitemap)
    fermionic && ITensors.using_auto_fermion() && throw(ArgumentError(
        "SwapTEBD applies fermionic swap signs itself; disable ITensors' auto-fermion system"))
    groups = _swap_groups(terms, sitemap)
    herm = tau isa Real
    hs = [_group_operator(ts, sites, pos, sitemap) for (pos, ts) in groups]
    n = length(groups)
    half = ITensor[exp(-(tau / 2) * h; ishermitian = herm) for h in hs[1:(n - 1)]]
    mid = exp(-tau * hs[n]; ishermitian = herm)
    support = first.(groups)
    return SwapTEBDPropagator([support[1:(n - 1)]; [support[n]]; reverse(support[1:(n - 1)])],
        ITensor[half; mid; reverse(half)], collect(Index, sites), tau, fermionic, ev.carry,
        Dict{Tuple{Index, Index}, ITensor}())
end

function evolve_step(
        p::SwapTEBDPropagator, psi::MPS;
        cutoff = 1.0e-12, maxdim = 1000, mindim = 1, normalize = true
    )
    length(psi) == length(p.sites) && all(j -> hasind(psi[j], p.sites[j]), eachindex(p.sites)) ||
        throw(ArgumentError("SwapTEBD: the MPS does not have the site indices of the propagator"))
    sw = _SwapSweep(copy(psi), p, (; cutoff, maxdim, mindim))
    for (js, G) in zip(p.support, p.gates)
        _apply_gate!(sw, js, G)
    end
    _send_home!(sw)
    psi = sw.psi
    info = (; truncerr = sw.truncerr, nswaps = sw.nswaps)
    normalize || return psi, 0.0, info
    ln = lognorm(psi)
    normalize!(psi)
    return psi, ln, info
end

Base.show(io::IO, e::SwapTEBD) = print(io, e.carry ? "SwapTEBD()" : "SwapTEBD(carry=false)")

# ---------------------------------------------------------------------------------------------
# Building the gates
# ---------------------------------------------------------------------------------------------

# Whether any term contains fermionic operators (then swaps need signs); every term must contain
# an even number of them.
function _fermionic_terms(terms, sites, sitemap)
    fermionic = false
    for t in terms
        nf = count(o -> has_fermion_string(first(o), sites[sitemap(last(o))]), t.ops)
        isodd(nf) && throw(ArgumentError(
            "SwapTEBD: term $t has an odd number of fermionic operators"))
        fermionic |= nf > 0
    end
    return fermionic
end

# Groups of terms with the same set of MPS sites, ordered by (first site, last site). One-site
# terms join the first group containing their site, or form their own group.
function _swap_groups(terms, sitemap)
    multi = Dict{Vector{Int}, Vector{Term}}()
    single = Dict{Int, Vector{Term}}()
    for t in terms
        pos = sort!(unique([sitemap(j) for (_, j) in t.ops]))
        if length(pos) == 1
            push!(get!(single, pos[1], Term[]), t)
        else
            push!(get!(multi, pos, Term[]), t)
        end
    end
    order(ks) = sort!(collect(ks); by = p -> (first(p), last(p), p))
    keys_multi = order(keys(multi))
    for p in sort!(collect(keys(single)))
        k = findfirst(key -> p in key, keys_multi)
        if k === nothing
            multi[[p]] = single[p]
        else
            append!(multi[keys_multi[k]], single[p])
        end
    end
    return [(p, multi[p]) for p in order(keys(multi))]
end

# Σ terms as one ITensor on the MPS sites `pos` (in this order), without the sites in between:
# the swap signs stand for their Jordan–Wigner strings.
function _group_operator(ts, sites, pos, sitemap)
    loc = Dict(p => k for (k, p) in enumerate(pos))
    W = to_mpo(ts, sites[pos]; sitemap = j -> loc[sitemap(j)])
    h = W[1]
    for k in 2:length(W)
        h *= W[k]
    end
    return h
end

# ---------------------------------------------------------------------------------------------
# Applying them: one step moves sites around and always restores the original order
# ---------------------------------------------------------------------------------------------

# State of one step. Sites are labelled by their original MPS position; `site_at[p]` is the
# site now at position p and `pos[j]` the position of site j. At most one site is displaced
# between gates (`carried`, 0 if none), and it holds the orthogonality center.
mutable struct _SwapSweep
    psi::MPS
    sites::Vector{Index}
    site_at::Vector{Int}
    pos::Vector{Int}
    carried::Int
    prop::SwapTEBDPropagator
    kw::NamedTuple
    truncerr::Float64
    nswaps::Int
end
_SwapSweep(psi::MPS, p::SwapTEBDPropagator, kw) =
    _SwapSweep(psi, p.sites, collect(1:length(psi)), collect(1:length(psi)), 0, p, kw, 0.0, 0)

# (-1)^{n_a n_b} = (1 + F_a + F_b - F_a F_b)/2 on the site indices a, b.
function _swap_sign!(cache, a::Index, b::Index)
    return get!(cache, (a, b)) do
        Ia, Ib, Fa, Fb = op("Id", a), op("Id", b), op("F", a), op("F", b)
        (Ia * Ib + Fa * Ib + Ia * Fb - Fa * Fb) / 2
    end
end

# Exchange the sites at positions b and b+1 (the orthogonality center must be at one of them)
# and leave the center at position b (`center = :left`) or b+1 (`:right`).
function _swap!(sw::_SwapSweep, b::Int, center::Symbol)
    psi = sw.psi
    l, r = sw.site_at[b], sw.site_at[b + 1]
    phi = psi[b] * psi[b + 1]
    sw.prop.fermionic && (phi = product(_swap_sign!(sw.prop.signs, sw.sites[l], sw.sites[r]), phi))
    lt = tags(linkind(psi, b))
    linds = b > 1 ? (linkind(psi, b - 1), sw.sites[r]) : (sw.sites[r],)
    U, S, V, spec = svd(phi, linds...; sw.kw..., lefttags = lt, righttags = lt)
    if center === :right
        psi[b], psi[b + 1] = U, S * V
    else
        psi[b], psi[b + 1] = U * S, V
    end
    c = center === :right ? b + 1 : b
    ITensorMPS.set_ortho_lims!(psi, c:c)
    sw.truncerr += spec.truncerr
    sw.nswaps += 1
    sw.site_at[b], sw.site_at[b + 1] = r, l
    sw.pos[r], sw.pos[l] = b, b + 1
    return nothing
end

# Move site a, one swap at a time, until it sits immediately left of site b.
function _move_left_of!(sw::_SwapSweep, a::Int, b::Int)
    orthogonalize!(sw.psi, sw.pos[a])
    while sw.pos[a] < sw.pos[b] - 1
        _swap!(sw, sw.pos[a], :right)
    end
    while sw.pos[a] > sw.pos[b]
        _swap!(sw, sw.pos[a] - 1, :left)
    end
    return nothing
end

# Move site a back to its original position.
function _send_home!(sw::_SwapSweep, a::Int)
    orthogonalize!(sw.psi, sw.pos[a])
    while sw.pos[a] < a
        _swap!(sw, sw.pos[a], :right)
    end
    while sw.pos[a] > a
        _swap!(sw, sw.pos[a] - 1, :left)
    end
    return nothing
end

# Move the carried site (if any) back home.
function _send_home!(sw::_SwapSweep)
    sw.carried == 0 || _send_home!(sw, sw.carried)
    sw.carried = 0
    return nothing
end

# Two-site gate G on the neighbouring positions p, p+1 (center at p); the center stays at p.
function _apply_pair!(sw::_SwapSweep, p::Int, G::ITensor)
    psi = sw.psi
    phi = product(G, psi[p] * psi[p + 1])
    sa = sw.sites[sw.site_at[p]]
    linds = p > 1 ? (linkind(psi, p - 1), sa) : (sa,)
    lt = tags(linkind(psi, p))
    U, S, V, spec = svd(phi, linds...; sw.kw..., lefttags = lt, righttags = lt)
    psi[p], psi[p + 1] = U * S, V
    ITensorMPS.set_ortho_lims!(psi, p:p)
    sw.truncerr += spec.truncerr
    return nothing
end

function _apply_gate!(sw::_SwapSweep, js::Vector{Int}, G::ITensor)
    psi = sw.psi
    k = length(js)
    if k == 2
        a, b = js
        sw.carried == a || _send_home!(sw)
        sw.carried = a
        _move_left_of!(sw, a, b)
        _apply_pair!(sw, sw.pos[a], G)
        sw.prop.carry || _send_home!(sw)
    elseif k == 1
        _send_home!(sw)
        j = js[1]
        orthogonalize!(psi, j)
        psi[j] = product(G, psi[j])
    else
        # k-site group: make the sites contiguous (keeping their order), apply, move them back
        _send_home!(sw)
        for m in (k - 1):-1:1
            _move_left_of!(sw, js[m], js[m + 1])
        end
        block = sw.pos[js[1]]:sw.pos[js[k]]
        phi = psi[first(block)]
        for q in (first(block) + 1):last(block)
            phi *= psi[q]
        end
        phi = product(G, phi)
        before = norm(phi)
        setindex!(psi, phi, block; orthocenter = first(block), sw.kw...)
        sw.truncerr += max(0.0, 1 - (norm(psi[first(block)]) / before)^2)
        for m in 1:(k - 1)
            _send_home!(sw, js[m])
        end
    end
    return nothing
end

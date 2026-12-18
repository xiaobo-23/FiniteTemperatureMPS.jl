# Exact β = 0 MPS: one path per allowed configuration, with its ancilla copy fixed by f.
# `infinite_temperature_mps` assembles the tensors and checks their norm² against the sector
# dimension D. See Eq. (5) and “The β = 0 state” in ../purification.jl for the construction.

# The ancilla map f: a permutation of the local states, with q(f(s)) = q(s) for the `keep`
# charges and q(s) + q(f(s)) = constant for the `flip` charges. States are grouped by their
# charges, and each group is matched with its partner group in order. `nothing` if impossible.
function _purif_ancilla_map(st::AbstractString, keep::Vector{String}, flip::Vector{String})
    d = local_dim(st)
    isempty(flip) && return collect(1:d)
    Qk = local_charges(st, keep)
    Qf = local_charges(st, flip)
    c = [minimum(Qf[:, k]) + maximum(Qf[:, k]) for k in axes(Qf, 2)]
    groups = Dict{Tuple{Vector{Int}, Vector{Int}}, Vector{Int}}()
    for s in 1:d
        push!(get!(groups, (Qk[s, :], Qf[s, :]), Int[]), s)
    end
    f = zeros(Int, d)
    for ((qk, qf), g) in groups
        partner = get(groups, (qk, c .- qf), nothing)
        (partner === nothing || length(partner) != length(g)) && return nothing
        f[g] .= partner
    end
    return f
end

# Transitions (left label, local state, right label) of the charge-counting automaton of the
# copy state, for the 2L MPS sites P₁ A₁ P₂ A₂ … P_L A_L.
function _purif_copy_transitions(st::AbstractString, L::Integer, sec::NamedTuple, f::Vector{Int})
    counter = SectorCounter(st, L, sec)
    P = sector_prefix_charges(counter)
    Q = counter.charges
    trans = Vector{Vector{Tuple{Any, Int, Any}}}(undef, 2L)
    for j in 1:L
        allowed = Set(P[j + 1])
        tp, ta = Tuple{Any, Int, Any}[], Tuple{Any, Int, Any}[]
        for c in P[j], s in axes(Q, 1)
            c2 = c .+ Q[s, :]
            c2 in allowed || continue
            push!(tp, (c, s, (c, s)))
            push!(ta, ((c, s), f[s], c2))
        end
        trans[2j - 1], trans[2j] = tp, ta
    end
    return trans
end

# MPS Σ_paths |s₁ s₂ … s_N⟩ of an automaton: `trans[k]` lists the transitions
# (left label, state s_k, right label), and all nonzero elements are 1. The labels are arbitrary
# hashable, sortable objects; site 1 has a single left label, and site N a single right label.
# With QN sites, the QN of a bond state is the sum of the site QNs along any path that reaches it
# (`productMPS` convention: link k = dag(Index(accumulated QN of sites 1:k))). Returns `nothing`
# if that sum depends on the path, i.e. if the state has no definite QN.
function _purif_automaton_mps(sites::AbstractVector{<:Index}, trans)
    N = length(sites)
    useqn = ITensors.hasqns(sites[1])
    qleft = Dict{Any, ITensors.QN}(first(trans[1])[1] => ITensors.QN())
    posleft = Dict{Any, Int}(first(trans[1])[1] => 1)
    linkleft = nothing
    tensors = ITensor[]
    for k in 1:N
        qright = Dict{Any, ITensors.QN}()
        for (a, s, b) in trans[k]
            q = qleft[a] + (useqn ? ITensors.qn(sites[k] => s) : ITensors.QN())
            old = get(qright, b, nothing)
            if old === nothing
                qright[b] = q
            elseif old != q
                return nothing
            end
        end
        if k < N
            labels = sort!(collect(keys(qright)); by = b -> (qright[b], b))
            posright = Dict{Any, Int}(b => i for (i, b) in enumerate(labels))
            if useqn
                blocks = Pair{ITensors.QN, Int}[]
                for b in labels
                    if !isempty(blocks) && first(blocks[end]) == qright[b]
                        blocks[end] = qright[b] => last(blocks[end]) + 1
                    else
                        push!(blocks, qright[b] => 1)
                    end
                end
                linkright = dag(Index(blocks; tags = "Link,l=$k"))
            else
                linkright = Index(length(labels); tags = "Link,l=$k")
            end
        else
            length(qright) == 1 || error("automaton has $(length(qright)) final states")
            linkright, posright = nothing, nothing
        end
        left = linkleft === nothing ? nothing : dag(linkleft)
        T = ITensor(Float64, filter(!isnothing, [left, sites[k], linkright])...)
        for (a, s, b) in trans[k]
            iv = Pair{<:Index, Int}[sites[k] => s]
            linkleft === nothing || push!(iv, dag(linkleft) => posleft[a])
            linkright === nothing || push!(iv, linkright => posright[b])
            T[iv...] = 1.0
        end
        push!(tensors, T)
        qleft, posleft, linkleft = qright, posright, linkright
    end
    return MPS(tensors)
end

_purif_log_dimension(st::AbstractString, L::Integer, sec::NamedTuple) =
    isempty(sec) ? L * log(local_dim(st)) : log(sector_dimension(st, L, sec))

# Site indices P₁ A₁ P₂ A₂ … with the charges `cons` (local diagonal operators) as quantum numbers
# (values: charges in units of 1/2, `local_charges`). P sites carry them under their own names. On
# A sites, the free (flipped) charges share these names, so their conserved total is P + A, and
# the charges fixed by the sector (`keep`, copied by f) get a separate name, so that the physical
# sector is conserved on its own and no truncation or round-off can leak out of it.
# One copied charge c is called "c_A"; several are packed into one name (e.g.
# "NupNdn_A" = q↑ + (2L+1) q↓ in half units, a mixed-radix code that fixes each total, also on
# every part of the chain) because ITensors QNs hold at most 4 names, and comparing a QN with all
# 4 slots filled to a shorter one throws (ITensors 0.9), which OpSum → MPO does. Returns
# `nothing` if the names do not fit in 3 slots.
function _purif_sites(st::AbstractString, L::Integer, cons::Vector{String}, keep::Vector{String})
    layout = AncillaLayout()
    sites = make_sites(st, L, layout)       # dense indices with the site-type tags
    isempty(cons) && return sites
    length(cons) + !isempty(keep) ≤ _PURIF_MAX_QN_NAMES || return nothing
    Q = local_charges(st, cons)
    shared = filter(!in(keep), cons)
    pnames, pvals = cons, Q
    anames, avals = shared, Q[:, indexin(shared, cons)]
    if !isempty(keep)
        K = Q[:, indexin(keep, cons)]
        # mixed radix: the total of charge k takes at most L (max - min) + 1 values
        radices = [L * (maximum(K[:, k]) - minimum(K[:, k])) + 1 for k in 1:(size(K, 2) - 1)]
        weights = cumprod([1; radices])
        anames = [anames; join(keep) * "_A"]
        avals = hcat(avals, K * weights)
    end
    # one block of dimension 1 per local state a
    stateqn(names, vals, a) = ITensors.QN([(n, vals[a, k]) for (k, n) in enumerate(names)]...)
    qnindex(s, names, vals) =
        Index([stateqn(names, vals, a) => 1 for a in axes(vals, 1)]; tags = ITensors.tags(s))
    isphys = falses(length(sites))
    isphys[[physical_site(layout, j) for j in 1:L]] .= true
    return [
        isphys[k] ? qnindex(s, pnames, pvals) : qnindex(s, anames, avals)
            for (k, s) in enumerate(sites)
    ]
end

# Distinct QN names per site index: ITensors QNs have 4 slots, but QN comparisons fail when one
# side has all 4 filled (see `_purif_sites`), so at most 3.
const _PURIF_MAX_QN_NAMES = 3

"""
    infinite_temperature_mps(sitetype, L, ensemble = GrandCanonical(); conserve = String[])
        -> (; psi, sites, lnD, conserve, ancilla_map)

The β = 0 purification

    |ψ₀⟩ = D^{-1/2} Σ_{x∈S} |x⟩_P ⊗ |f(x)⟩_A

on `2L` MPS sites in the [`AncillaLayout`](@ref) (P₁ A₁ P₂ A₂ …). Here:
- `S` is the set of configurations of `ensemble`: all `d^L` of them for `GrandCanonical()`, or
  the sector for `Canonical(...)`, and `D = |S|`;
- `f` is a permutation of the `d` local states, applied site by site.

Then `Tr_A |ψ₀⟩⟨ψ₀| = Π/D` for every `f`, where `Π` is the projector onto the ensemble. The
state depends only on the site type, `L` and the ensemble, not on the lattice.

`conserve` lists the charges to use as quantum numbers (local diagonal operator names, e.g.
`["Nup", "Ndn"]`; QN values are the charges in units of 1/2). `f` is chosen so that they are
definite in `|ψ₀⟩`:
- charges fixed by the sector are copied: `f(s)` has the charge of `s` (canonical: `f = id`,
  `|ψ₀⟩ ∝ Π_sector ⊗_j Σ_s |s⟩_P|s⟩_A`). On the ancillas they have their own QN name (`"N_A"`;
  several copied charges are packed into one name such as `"NupNdn_A"`), so the physical sector
  is conserved exactly by every later step, truncations included;
- free charges are flipped: `q(s) + q(f(s))` is constant, and P and A share the QN name. In the
  grand-canonical ensemble of the standard site types this gives `f(s) = d+1-s`, the
  particle–hole or spin-flip partner (`|ψ₀⟩ = ⊗_j d^{-1/2} Σ_s |s⟩_P|s̄⟩_A`).
If no such `f` exists for the site type, only the fixed charges are conserved, with a warning.
If the names do not fit in an ITensors QN (at most 3 here), P and A share all names, with a
warning: the sector is then protected only as P + A (see `src/methods/purification.jl`).

The MPS is exact, built from the charge-counting automaton of the sector, with minimal bond
dimensions (`d` and `1` alternating in the grand-canonical case). It is checked against
`D = sector_dimension(sitetype, L, ensemble)`, then normalized.

Returns a NamedTuple:
- `psi::MPS`: the normalized state;
- `sites`: its site indices, tagged `"P"` and `"A"`, with the QNs described above;
- `lnD`: `ln D`;
- `conserve`: the charges actually used as quantum numbers (empty if none);
- `ancilla_map`: `f` as a vector; `f[s]` is the ancilla state paired with physical state `s`.

# Example
```julia
b = infinite_temperature_mps("Electron", 4, Canonical(Nup = 2, Ndn = 2); conserve = ["Nup", "Ndn"])
exp(b.lnD), b.ancilla_map      # (36.0, [1, 2, 3, 4]): binomial(4, 2)², copy
g = infinite_temperature_mps("S=1/2", 6; conserve = ["Sz"])
g.ancilla_map, linkdims(g.psi) # ([2, 1], [2, 1, 2, 1, …]): spin flip, product of pairs
```
"""
function infinite_temperature_mps(
        st::AbstractString, L::Integer, ensemble::AbstractEnsemble = GrandCanonical();
        conserve = String[]
    )
    st = String(st)
    L ≥ 1 || throw(ArgumentError("need L ≥ 1, got $L"))
    sec = sector(ensemble)
    D = sector_dimension(st, L, ensemble)
    D > 0 || throw(ArgumentError("empty sector $(describe(ensemble)) for L = $L $st sites"))
    fixed = String[string(k) for k in keys(sec)]
    req = unique(String[string(n) for n in conserve])
    keep = filter(in(fixed), req)
    flip = filter(!in(fixed), req)
    f = _purif_ancilla_map(st, keep, flip)
    cons = req
    if f === nothing
        @warn "Purification: no ancilla map makes $(flip) definite for site type $st; " *
            "conserving only $(keep)"
        f, cons = collect(1:local_dim(st)), keep
    end
    trans = _purif_copy_transitions(st, L, sec, f)
    sites = _purif_sites(st, L, cons, keep)
    if sites === nothing
        @warn "Purification: $(cons) and the ancilla copy of $(keep) need more than " *
            "$_PURIF_MAX_QN_NAMES QN names; the sector is protected only as P + A"
        sites = make_sites(st, L, AncillaLayout(); conserve = cons)
    end
    psi = _purif_automaton_mps(sites, trans)
    if psi === nothing
        @warn "Purification: the β = 0 state of $st has no definite quantum numbers; " *
            "running without them"
        sites = make_sites(st, L, AncillaLayout())
        psi = _purif_automaton_mps(sites, trans)
    end
    lnD = _purif_log_dimension(st, L, sec)
    isapprox(2 * lognorm(psi), lnD; atol = 1.0e-8) ||
        error("β = 0 state has norm² = exp($(2 * lognorm(psi))), expected D = exp($lnD)")
    normalize!(psi)
    used = ITensors.hasqns(sites[1]) ? cons : String[]
    return (psi = psi, sites = sites, lnD = lnD, conserve = used, ancilla_map = f)
end

# Product states as bit strings, symmetry sectors and blocks for the independent ED.
#
# Modes and bits
# --------------
# A product state of L sites is one integer `s::UInt64`. Every site carries one or two *modes*;
# bit m (0-based) of `s` is the occupation n_m ∈ {0, 1} of mode m:
#
# | site type   | modes of site j (1-based)            | bit = 1 means     | ITensors state index |
# |:------------|:-------------------------------------|:------------------|:---------------------|
# | `"S=1/2"`   | m = j - 1                            | spin up (Sᶻ = +½) | a = 2 - n            |
# | `"Fermion"` | m = j - 1                            | occupied          | a = 1 + n            |
# | `"Electron"`| m = 2(j-1) (↑) and m = 2(j-1) + 1 (↓) | occupied          | a = 1 + n↑ + 2n↓     |
#
# (ITensors orders the Electron states Emp, Up, Dn, UpDn and the S=1/2 states Up, Dn.)
#
# Fermion order
# -------------
# For fermions the bit string stands for the state with the creation operators in increasing
# mode order,
#
#     |s⟩ = (c†_0)^{n_0} (c†_1)^{n_1} ⋯ (c†_{M-1})^{n_{M-1}} |0⟩,
#
# so moving c†_m or c_m to its place passes the occupied modes below m:
#
#     c†_m |s⟩ = (-1)^{N_<m(s)} |s + 2^m⟩  if n_m = 0,
#     c_m  |s⟩ = (-1)^{N_<m(s)} |s - 2^m⟩  if n_m = 1,
#
# with N_<m(s) = popcount(s & (2^m - 1)) the number of occupied modes below m. This is the
# Jordan–Wigner representation c_m = (∏_{k<m} (-1)^{n_k}) a_m. ITensors/OpSum and `ExactDiag`
# write it per site: the string ∏_{k<j} F_k over the sites before j and, on an Electron site,
# the local sign (-1)^{n↑_j} in "Cdn"/"Cdagdn" (|UpDn⟩ = c†↑ c†↓|0⟩); together these are
# exactly (-1)^{N_<m}. Spins have no signs (hard-core bosons): S⁺_j sets bit j-1 with amplitude 1.
#
# Worked example (three spinless-fermion modes, states written |n_0, n_1, n_2⟩):
#     |1,1,0⟩ = c†_0 c†_1 |0⟩. The hopping c†_2 c_0 acts right to left:
#     c_0  |1,1,0⟩ = (+1) |0,1,0⟩                      no occupied mode below 0
#     c†_2 |0,1,0⟩ = (-1)^{n_0 + n_1} |0,1,1⟩ = -|0,1,1⟩   the particle passes mode 1
# so ⟨0,1,1| c†_2 c_0 |1,1,0⟩ = -1, while ⟨0,0,1| c†_2 c_0 |1,0,0⟩ = +1.
# One Electron site (modes ↑ = 0, ↓ = 1): c†_↓ |Up⟩ = c†_↓ c†_↑ |0⟩ = -c†_↑ c†_↓ |0⟩ = -|UpDn⟩;
# the bit rule gives (-1)^{n_0} = -1, and ITensors has ⟨UpDn|Cdagdn|Up⟩ = -1.
#
# Sectors and blocks
# ------------------
# Conserved charges are particle numbers of *species* (sets of modes): one species for "S=1/2"
# (the up spins) and "Fermion", two for "Electron" (↑ = even bits, ↓ = odd bits). In units of
# 1/2, as everywhere in the package, with k the species particle numbers:
#
#     S=1/2:    "Sz" = 2k - L
#     Fermion:  "N"  = 2k
#     Electron: "Nup" = 2k↑,  "Ndn" = 2k↓,  "Ntot" = 2(k↑ + k↓),  "Sz" = k↑ - k↓
#
# A block is the set of states with fixed values of all conserved charges of the model. Its
# states are generated directly as combinations (Gosper's hack), without scanning all 2^M
# integers, and stored sorted, so that the index of a state is found by binary search.

const _BIT_SITETYPES = ("S=1/2", "Fermion", "Electron")

function _check_bit_sitetype(st::AbstractString)
    st in _BIT_SITETYPES || throw(ArgumentError(
        "bit ED supports the site types $(join(_BIT_SITETYPES, ", ")); got \"$st\""))
    return String(st)
end

_modes_per_site(st::AbstractString) = st == "Electron" ? 2 : 1
_nmodes(st::AbstractString, L::Integer) = _modes_per_site(st) * L
_nspecies(st::AbstractString) = st == "Electron" ? 2 : 1
_fermionic_modes(st::AbstractString) = st != "S=1/2"

# Mode (0-based bit position) of site j (1-based) and species σ (1 = ↑, 2 = ↓ for Electron).
_mode(st::AbstractString, j::Integer, σ::Integer = 1) =
    st == "Electron" ? 2(j - 1) + (σ - 1) : j - 1

# (-1)^{N_<m(s)}: the fermion sign of a creation or annihilation operator on mode m in state s.
_fermion_sign(s::UInt64, m::Int) = isodd(count_ones(s & ((UInt64(1) << m) - UInt64(1)))) ? -1 : 1

const _BIT_CHARGES = Dict(
    "S=1/2" => ("Sz",),
    "Fermion" => ("N",),
    "Electron" => ("Nup", "Ndn", "Ntot", "Sz"),
)

# Charge `name` (units of 1/2) of the states with species particle numbers `k`.
function _bit_charge(st::AbstractString, L::Integer, name::AbstractString, k)
    if st == "S=1/2" && name == "Sz"
        return 2k[1] - L
    elseif st == "Fermion" && name == "N"
        return 2k[1]
    elseif st == "Electron"
        name == "Nup" && return 2k[1]
        name == "Ndn" && return 2k[2]
        name == "Ntot" && return 2(k[1] + k[2])
        name == "Sz" && return k[1] - k[2]
    end
    throw(ArgumentError("bit ED: no conserved quantity \"$name\" for site type \"$st\"; " *
        "available: $(join(_BIT_CHARGES[st], ", "))"))
end

"""
    BitBasis

A list of product states stored as bit strings (`UInt64`, sorted ascending), for the independent
bit-representation ED (`src/ed/`). Bit `m` of a state is the occupation of mode `m`: site `j` is
bit `j-1` for `"S=1/2"` (1 = up) and `"Fermion"` (1 = occupied), bits `2(j-1)` (↑) and
`2(j-1)+1` (↓) for `"Electron"`. Fermion states are `(c†_0)^{n_0} (c†_1)^{n_1} ⋯ |0⟩`, so
`c_m` and `c†_m` carry the sign `(-1)^{(number of occupied modes below m)}`; see the comments
at the top of `src/ed/bit_basis.jl`.

Fields: `sitetype`, `L` (number of sites), `states::Vector{UInt64}`, `charges` (the conserved
charges shared by all states, `name => value` in units of 1/2; empty for a union of blocks).

Build with [`bit_blocks`](@ref) (one basis per symmetry block) or [`bit_basis`](@ref) (all
states of an ensemble). Use `length(b)`, `b.states[i]`, [`bit_index`](@ref)`(b, s)`,
[`bit_config`](@ref)`(b, s)`.

# Example
```julia
b = bit_basis(HeisenbergChain(L = 4), Canonical(Sz = 0))
length(b)                     # 6
bit_config(b, b.states[1])    # [1, 1, 2, 2]: bits 0b0011 = sites 1, 2 up (Up = 1, Dn = 2)
```
"""
struct BitBasis
    sitetype::String
    L::Int
    states::Vector{UInt64}
    charges::Vector{Pair{String, Int}}
    function BitBasis(
            st::AbstractString, L::Integer, states::Vector{UInt64}, charges = Pair{String, Int}[]
        )
        _check_bit_sitetype(st)
        issorted(states) || throw(ArgumentError("BitBasis states must be sorted"))
        return new(String(st), Int(L), states, collect(Pair{String, Int}, charges))
    end
end
Base.length(b::BitBasis) = length(b.states)
function Base.show(io::IO, b::BitBasis)
    charges = isempty(b.charges) ? "" :
        ", " * join(("$k = $(v // 2)" for (k, v) in b.charges), ", ")
    print(io, "BitBasis(\"", b.sitetype, "\", L = ", b.L, ", ", length(b), " states", charges, ")")
    return nothing
end

"""
    bit_index(basis, s) -> Int

Position of the bit string `s` in `basis` (binary search), or 0 if `s` is not in the basis.
"""
function bit_index(b::BitBasis, s::UInt64)
    i = searchsortedfirst(b.states, s)
    return (i ≤ length(b.states) && @inbounds(b.states[i]) == s) ? i : 0
end

"""
    bit_state(sitetype, config) -> UInt64

The bit string of the product state `config` (vector of ITensors local state indices, as in
[`EDBasis`](@ref)). Inverse of [`bit_config`](@ref).

# Example
```julia
bit_state("Electron", [4, 1])    # 0b0011: site 1 doubly occupied (bits 0 = ↑, 1 = ↓)
```
"""
function bit_state(st::AbstractString, config::AbstractVector{<:Integer})
    _check_bit_sitetype(st)
    s = UInt64(0)
    for (j, a) in enumerate(config)
        if st == "S=1/2"
            a in (1, 2) || throw(ArgumentError("S=1/2 state index $a ∉ 1:2"))
            a == 1 && (s |= UInt64(1) << _mode(st, j))
        elseif st == "Fermion"
            a in (1, 2) || throw(ArgumentError("Fermion state index $a ∉ 1:2"))
            a == 2 && (s |= UInt64(1) << _mode(st, j))
        else
            a in 1:4 || throw(ArgumentError("Electron state index $a ∉ 1:4"))
            isodd(a - 1) && (s |= UInt64(1) << _mode(st, j, 1))
            (a - 1) ≥ 2 && (s |= UInt64(1) << _mode(st, j, 2))
        end
    end
    return s
end

"""
    bit_config(sitetype, L, s) -> Vector{Int}
    bit_config(basis, s) -> Vector{Int}

ITensors local state indices of the bit string `s`, the inverse of [`bit_state`](@ref); maps
bit-ED states to `ExactDiag`'s [`EDBasis`](@ref) configurations.
"""
function bit_config(st::AbstractString, L::Integer, s::UInt64)
    _check_bit_sitetype(st)
    out = Vector{Int}(undef, L)
    for j in 1:L
        if st == "S=1/2"
            out[j] = 2 - Int((s >> _mode(st, j)) & 1)
        elseif st == "Fermion"
            out[j] = 1 + Int((s >> _mode(st, j)) & 1)
        else
            out[j] = 1 + Int((s >> _mode(st, j, 1)) & 1) + 2 * Int((s >> _mode(st, j, 2)) & 1)
        end
    end
    return out
end
bit_config(b::BitBasis, s::UInt64) = bit_config(b.sitetype, b.L, s)

# All n-bit integers with k bits set, in increasing order (Gosper's hack: the next larger integer
# with the same number of set bits is ((((x + c) ⊻ x) >> 2) ÷ c) | (x + c), with c = x & -x).
function _combinations(n::Integer, k::Integer)
    0 ≤ k ≤ n || return UInt64[]
    out = Vector{UInt64}(undef, binomial(n, k))
    x = k == 0 ? UInt64(0) : (UInt64(1) << k) - UInt64(1)
    for i in eachindex(out)
        out[i] = x
        i == length(out) && break
        c = x & (~x + UInt64(1))
        r = x + c
        x = (((r ⊻ x) >> 2) ÷ c) | r
    end
    return out
end

# Spread the bits of x onto even (offset 0) or odd (offset 1) positions: bit i -> bit 2i + offset.
function _spread_bits(x::UInt64, offset::Int)
    y = UInt64(0)
    i = 0
    while x != 0
        (x & 1) == 1 && (y |= UInt64(1) << (2i + offset))
        x >>= 1
        i += 1
    end
    return y
end

# Sorted states whose species particle numbers are one of the tuples in `ks`.
function _states_with_numbers(st::AbstractString, L::Integer, ks)
    out = UInt64[]
    for k in ks
        if _nspecies(st) == 1
            append!(out, _combinations(L, k[1]))
        else
            ups = [_spread_bits(x, 0) for x in _combinations(L, k[1])]
            dns = [_spread_bits(x, 1) for x in _combinations(L, k[2])]
            sizehint!(out, length(out) + length(ups) * length(dns))
            for d in dns, u in ups
                push!(out, u | d)
            end
        end
    end
    return sort!(out)
end

# Sector constraints `name => value` (units of 1/2) of an ensemble or NamedTuple.
_bit_targets(e::AbstractEnsemble) = _bit_targets(sector(e))
_bit_targets(nt::NamedTuple) = [String(k) => _half_units(v) for (k, v) in pairs(nt)]

"""
    bit_blocks(sitetype, L, ensemble, conserved; maxstates = 10^9) -> Vector{BitBasis}
    bit_blocks(model, ensemble; maxstates = 10^9) -> Vector{BitBasis}

The symmetry blocks of the states of `ensemble` (`GrandCanonical()`, `Canonical(Sz = 0)`, or a
`NamedTuple` such as `(Nup = 2, Ndn = 2)`): one [`BitBasis`](@ref) per value of the charges
`conserved` (for a model: `conserved_quantities(model)`), sorted by these values. With no
conserved charges there is a single block. Sector values are totals (Sz in units of ħ), as in
[`Canonical`](@ref); available charges: S=1/2: `Sz`; Fermion: `N`; Electron: `Nup`, `Ndn`,
`Ntot`, `Sz`.

# Example
```julia
bs = bit_blocks(HubbardChain(L = 4), GrandCanonical())   # 25 blocks (Nup, Ndn) = (0, 0) … (4, 4)
sum(length, bs)                                           # 256
```
"""
function bit_blocks(
        st::AbstractString, L::Integer, ens, conserved::AbstractVector{<:AbstractString};
        maxstates::Integer = 10^9
    )
    _check_bit_sitetype(st)
    _nmodes(st, L) ≤ 64 || throw(ArgumentError("bit ED: $(_nmodes(st, L)) modes > 64"))
    targets = _bit_targets(ens)
    groups = Dict{Vector{Int}, Vector{NTuple{_nspecies(st), Int}}}()
    for k in Iterators.product(ntuple(_ -> 0:L, _nspecies(st))...)
        all(_bit_charge(st, L, n, k) == q for (n, q) in targets) || continue
        push!(get!(groups, [_bit_charge(st, L, n, k) for n in conserved], valtype(groups)()), k)
    end
    isempty(groups) && throw(ArgumentError("bit ED: the sector $(ens) is empty"))
    D = sum(k -> prod(binomial(L, ki) for ki in k), Iterators.flatten(values(groups)))
    D ≤ maxstates || throw(ArgumentError("bit ED: $D states > maxstates = $maxstates"))
    return [
        BitBasis(st, L, _states_with_numbers(st, L, groups[q]),
            [String(n) => c for (n, c) in zip(conserved, q)])
            for q in sort!(collect(keys(groups)))
    ]
end

"""
    bit_basis(sitetype, L, ensemble; maxstates = 10^9) -> BitBasis
    bit_basis(model, ensemble; maxstates = 10^9) -> BitBasis

All states of `ensemble` in one [`BitBasis`](@ref), sorted: the union of the
[`bit_blocks`](@ref). This is the basis of [`bit_hamiltonian`](@ref)`(model, ensemble)`.
"""
bit_basis(st::AbstractString, L::Integer, ens; maxstates::Integer = 10^9) =
    only(bit_blocks(st, L, ens, String[]; maxstates))

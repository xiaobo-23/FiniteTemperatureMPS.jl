# Local Hilbert spaces, symmetry sectors, quantum-number conservation and MPS site layouts.
#
# Charges are handled generically: a conserved quantity is a *local diagonal operator* (an
# ITensors op name such as "Sz", "Nup", "N"), and its value in a product state is the sum of
# its local eigenvalues. Internally all charges are stored as integers in units of 1/2
# (2 × eigenvalue), which covers spins and fermion numbers.

const _REF_INDEX = Dict{String, Index{Int}}()
const _LOCAL_MATRIX = Dict{Tuple{String, String}, Matrix{ComplexF64}}()
const _FERMIONIC = Dict{Tuple{String, String}, Bool}()

"""
    reference_index(sitetype) -> Index

A cached site index (without quantum numbers) of `sitetype`, used for local matrices.
"""
reference_index(st::AbstractString) = get!(() -> siteind(String(st)), _REF_INDEX, String(st))

"""
    local_dim(sitetype) -> Int

Local Hilbert-space dimension `d`.
"""
local_dim(st::AbstractString) = dim(reference_index(st))

"""
    local_matrix(sitetype, opname) -> Matrix{ComplexF64}

The `d × d` matrix `M[a, b] = ⟨a|O|b⟩` of the ITensors operator `opname`, in the ITensors basis
order of `sitetype` (e.g. Emp, Up, Dn, UpDn for "Electron"). Fermionic operators are the local
parts only, i.e. without Jordan–Wigner strings.
"""
function local_matrix(st::AbstractString, name::AbstractString)
    return get!(_LOCAL_MATRIX, (String(st), String(name))) do
        s = reference_index(st)
        Matrix{ComplexF64}(array(op(String(name), s), prime(s), s))
    end
end

"""
    is_fermionic(sitetype, opname) -> Bool

Whether `opname` needs a Jordan–Wigner string, i.e. is odd under fermion parity.
"""
function is_fermionic(st::AbstractString, name::AbstractString)
    return get!(_FERMIONIC, (String(st), String(name))) do
        has_fermion_string(String(name), reference_index(st))
    end
end

"""
    local_diagonal(sitetype, opname) -> Vector{Float64}

Eigenvalues of a diagonal local operator (e.g. `"Sz"`, `"Nup"`) on the basis states. Throws if
the operator is not diagonal in the ITensors basis.
"""
function local_diagonal(st::AbstractString, name::AbstractString)
    M = local_matrix(st, name)
    D = Diagonal(diag(M))
    norm(M - D) < 1.0e-12 ||
        throw(ArgumentError("operator $name is not diagonal for site type $st"))
    all(x -> abs(imag(x)) < 1.0e-12, diag(M)) ||
        throw(ArgumentError("operator $name is not Hermitian"))
    return real(diag(M))
end

function _half_units(x::Real)
    q = 2x
    isapprox(q, round(q); atol = 1.0e-9) ||
        throw(ArgumentError("charge $x is not a multiple of 1/2"))
    return round(Int, q)
end

"""
    local_charges(sitetype, names) -> Matrix{Int}

`Q[a, k] = 2 × ⟨a|names[k]|a⟩` for each basis state `a`: the local charges in units of 1/2.
"""
function local_charges(st::AbstractString, names::AbstractVector{<:AbstractString})
    d = local_dim(st)
    Q = zeros(Int, d, length(names))
    for (k, name) in enumerate(names)
        Q[:, k] .= _half_units.(local_diagonal(st, name))
    end
    return Q
end

"""
    configuration_charges(sitetype, names, config) -> Vector{Int}

Total charges (units of 1/2) of the product state `config` (vector of local state indices).
"""
function configuration_charges(st::AbstractString, names, config::AbstractVector{<:Integer})
    Q = local_charges(st, names)
    return vec(sum(Q[config, :]; dims = 1))
end

# ---------------------------------------------------------------------------------------------
# Sector counting, sampling and enumeration
# ---------------------------------------------------------------------------------------------

"""
    SectorCounter(sitetype, L, sector::NamedTuple)

Dynamic-programming table for the configurations of `L` sites with fixed totals `sector`.
`suffix[j][q]` is the number of configurations of sites `j:L` with total charge `q`, in units of
1/2; `suffix[L+1] = {0 => 1}`. It powers [`sector_dimension`](@ref),
[`random_sector_state`](@ref), [`sector_states`](@ref) and [`sector_prefix_charges`](@ref).
Counts are `Float64`, so they are exact for dimensions below 2⁵³.
"""
struct SectorCounter
    sitetype::String
    L::Int
    names::Vector{String}
    charges::Matrix{Int}
    target::Vector{Int}
    suffix::Vector{Dict{Vector{Int}, Float64}}
end

function SectorCounter(st::AbstractString, L::Integer, sector::NamedTuple)
    names = String[string(k) for k in keys(sector)]
    target = Int[_half_units(v) for v in values(sector)]
    Q = local_charges(st, names)
    d = size(Q, 1)
    suffix = [Dict{Vector{Int}, Float64}() for _ in 1:(L + 1)]
    suffix[L + 1][zeros(Int, length(names))] = 1.0
    for j in L:-1:1, (q, n) in suffix[j + 1], a in 1:d
        q2 = q .+ Q[a, :]
        suffix[j][q2] = get(suffix[j], q2, 0.0) + n
    end
    return SectorCounter(String(st), Int(L), names, Q, target, suffix)
end

_completions(c::SectorCounter, j::Int, q::Vector{Int}) = get(c.suffix[j], c.target .- q, 0.0)

"""
    sector_dimension(sitetype, L, sector) -> Float64

Number of product states of `L` sites with totals `sector`. `(;)` gives `d^L`.
"""
sector_dimension(st::AbstractString, L::Integer, sector::NamedTuple) =
    isempty(sector) ? Float64(local_dim(st))^L : sector_dimension(SectorCounter(st, L, sector))
sector_dimension(c::SectorCounter) = _completions(c, 1, zeros(Int, length(c.names)))

sector_dimension(st::AbstractString, L::Integer, ::GrandCanonical) = sector_dimension(st, L, (;))
sector_dimension(st::AbstractString, L::Integer, e::Canonical) = sector_dimension(st, L, e.sector)

"""
    random_sector_state([rng], sitetype, L, sector_or_ensemble) -> Vector{Int}

A product state drawn uniformly from all configurations in the sector, or from all `d^L`
configurations for `(;)` or `GrandCanonical()`. Entries are local state indices, usable as
`MPS(sites, state)`.
"""
random_sector_state(st::AbstractString, L::Integer, sec) =
    random_sector_state(Random.default_rng(), st, L, sec)
random_sector_state(rng::AbstractRNG, st::AbstractString, L::Integer, e::AbstractEnsemble) =
    random_sector_state(rng, st, L, sector(e))
function random_sector_state(rng::AbstractRNG, st::AbstractString, L::Integer, sec::NamedTuple)
    d = local_dim(st)
    isempty(sec) && return rand(rng, 1:d, L)
    c = SectorCounter(st, L, sec)
    sector_dimension(c) > 0 || throw(ArgumentError("empty sector $sec for L=$L $st sites"))
    q = zeros(Int, length(c.names))
    state = zeros(Int, L)
    for j in 1:L
        w = [_completions(c, j + 1, q .+ c.charges[a, :]) for a in 1:d]
        r = rand(rng) * sum(w)
        a = something(findfirst(≥(r), cumsum(w)), findlast(>(0), w))
        state[j] = a
        q .+= c.charges[a, :]
    end
    return state
end

"""
    sector_states(sitetype, L, sector_or_ensemble) -> Vector{Vector{Int}}

All product states in the sector, in lexicographic order of local state indices (site 1 slowest).
`(;)` or `GrandCanonical()` gives all `d^L` states.
"""
sector_states(st::AbstractString, L::Integer, e::AbstractEnsemble) = sector_states(st, L, sector(e))
function sector_states(st::AbstractString, L::Integer, sec::NamedTuple)
    c = SectorCounter(st, L, sec)
    d = size(c.charges, 1)
    out = Vector{Int}[]
    config = zeros(Int, L)
    function rec(j, q)
        if j > L
            push!(out, copy(config))
            return
        end
        for a in 1:d
            q2 = q .+ c.charges[a, :]
            if _completions(c, j + 1, q2) > 0
                config[j] = a
                rec(j + 1, q2)
            end
        end
    end
    rec(1, zeros(Int, length(c.names)))
    return out
end

"""
    sector_prefix_charges(c::SectorCounter) -> Vector{Vector{Vector{Int}}}

`P[j+1]` lists the partial charges `q` of sites `1:j` (units of 1/2), `j = 0:L`, that occur in at
least one configuration of the sector. These are the bond states of the charge-counting automaton
that builds sector-projected states as MPS (e.g. the canonical β = 0 purification).
"""
function sector_prefix_charges(c::SectorCounter)
    d = size(c.charges, 1)
    P = [Vector{Int}[] for _ in 0:c.L]
    push!(P[1], zeros(Int, length(c.names)))
    for j in 1:c.L
        seen = Set{Vector{Int}}()
        for q in P[j], a in 1:d
            q2 = q .+ c.charges[a, :]
            if _completions(c, j + 1, q2) > 0 && !(q2 in seen)
                push!(seen, q2)
                push!(P[j + 1], q2)
            end
        end
    end
    return P
end

# ---------------------------------------------------------------------------------------------
# Quantum-number conservation
# ---------------------------------------------------------------------------------------------

"""
    qn_conserve_kwargs(sitetype, names) -> NamedTuple

Keyword arguments for `siteinds(sitetype, n; kwargs...)`. The resulting ITensors quantum numbers
are functions of the conserved totals `names` (e.g. `["Nup", "Ndn"]`), so every state with
definite values of `names` is a valid QN MPS. Returns `(conserve_qns = false,)` when nothing can
be conserved.

Rules are given for these site types:
- `"S=1/2"` and `"S=1"`: `"Sz"`;
- `"Electron"`: `"Nup"`, `"Ndn"`, `"Ntot"`, `"Sz"`;
- `"Fermion"`: `"N"`.

Add a rule for a new site type with
```julia
FiniteTemperatureMPS.qn_conserve_kwargs(::SiteType"MySite", names::Set{String}) = (...)
```
"""
qn_conserve_kwargs(st::AbstractString, names) =
    qn_conserve_kwargs(SiteType(String(st)), Set{String}(String.(collect(names))))

function qn_conserve_kwargs(st::SiteType, names::Set{String})
    isempty(names) && return (conserve_qns = false,)
    @warn "No quantum-number rule for site type $(st); running without QN conservation" maxlog = 1
    return (conserve_qns = false,)
end

# Known site type that cannot conserve the requested names: still correct (H conserves them), just
# without block sparsity, so warn once instead of failing.
function _no_qn_rule(st, names)
    isempty(names) ||
        @warn "ITensors $(st) sites cannot conserve $(sort!(collect(names))) as QNs; running " *
        "without QN conservation (results are unchanged, but slower)" maxlog = 1
    return (conserve_qns = false,)
end

qn_conserve_kwargs(st::Union{SiteType"S=1/2", SiteType"S=1"}, names::Set{String}) =
    "Sz" in names ? (conserve_sz = true,) : _no_qn_rule(st, names)

qn_conserve_kwargs(st::SiteType"Fermion", names::Set{String}) =
    "N" in names ? (conserve_nf = true,) : _no_qn_rule(st, names)

function qn_conserve_kwargs(st::SiteType"Electron", names::Set{String})
    both = "Nup" in names && "Ndn" in names
    nf = both || "Ntot" in names
    sz = both || "Sz" in names
    nf && sz && return (conserve_qns = true,)
    nf && return (conserve_nf = true, conserve_sz = false, conserve_nfparity = false)
    sz && return (conserve_sz = true, conserve_nf = false)   # Sz and fermion parity
    return _no_qn_rule(st, names)
end

# ---------------------------------------------------------------------------------------------
# MPS layouts
# ---------------------------------------------------------------------------------------------

"""
    AbstractLayout

How physical (and auxiliary) sites are placed on the MPS:
- [`PhysicalLayout`](@ref): MPS site `j` is physical site `j`.
- [`AncillaLayout`](@ref): interleaved `P₁ A₁ P₂ A₂ …`; physical site `j` is MPS site `2j-1`,
  and its ancilla is MPS site `2j`.

A new layout (e.g. ancillas at the end, or a vectorized density matrix for Lindblad dynamics)
implements `nmpssites(layout, L)`, `physical_site(layout, j)` and, if it has ancillas,
`ancilla_site(layout, j)`.
"""
abstract type AbstractLayout end

"""
    PhysicalLayout()

MPS site `j` = physical site `j`. Used by METTS.
"""
struct PhysicalLayout <: AbstractLayout end

"""
    AncillaLayout()

Interleaved `P₁ A₁ P₂ A₂ …`: physical site `j` ↦ MPS site `2j-1`, ancilla `j` ↦ MPS site `2j`.
Used by purification.
"""
struct AncillaLayout <: AbstractLayout end

"""
    nmpssites(layout, L) -> Int

Number of MPS sites for `L` physical sites.
"""
nmpssites(::PhysicalLayout, L::Integer) = L
nmpssites(::AncillaLayout, L::Integer) = 2L

"""
    physical_site(layout, j) -> Int

MPS site of physical site `j`.
"""
physical_site(::PhysicalLayout, j::Integer) = j
physical_site(::AncillaLayout, j::Integer) = 2j - 1

"""
    ancilla_site(layout, j) -> Int

MPS site of the ancilla of physical site `j`.
"""
ancilla_site(::AncillaLayout, j::Integer) = 2j

"""
    sitemap(layout) -> Function

`j -> physical_site(layout, j)`, the `sitemap` keyword of [`to_opsum`](@ref) and friends.
"""
sitemap(layout::AbstractLayout) = j -> physical_site(layout, j)

"""
    make_sites(sitetype, L, layout = PhysicalLayout(); conserve = String[]) -> Vector{Index}

MPS site indices for `L` physical sites in `layout`. Quantum numbers follow
[`qn_conserve_kwargs`](@ref)`(sitetype, conserve)`. In the `AncillaLayout`, physical sites carry
the extra tag `"P"` and ancillas the tag `"A"`. Ancillas are of the same site type, so Jordan–Wigner
strings pass through them consistently.
"""
function make_sites(
        st::AbstractString, L::Integer, layout::AbstractLayout = PhysicalLayout();
        conserve = String[]
    )
    s = siteinds(String(st), nmpssites(layout, L); qn_conserve_kwargs(st, conserve)...)
    if layout isa AncillaLayout
        for j in 1:L
            s[physical_site(layout, j)] = addtags(s[physical_site(layout, j)], "P")
            s[ancilla_site(layout, j)] = addtags(s[ancilla_site(layout, j)], "A")
        end
    end
    return s
end

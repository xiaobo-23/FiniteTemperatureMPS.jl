# Models for the bit ED: Hamiltonians from bond lists, built-in models, sparse block matrices.
#
# Two ways to get the `BitOperator` of a Hamiltonian:
#
# 1. From a *bond description* (`bit_operator(sitetype, L; exchange, hopping, …)`, or the model
#    type `BondModel`): lists of bonds and couplings, written into operators with the bit ED's own
#    local operators. The built-in models (`Heisenberg` with S = 1/2, `TransverseFieldIsing`,
#    `Hubbard`, `SpinlessFermions`) are translated into such descriptions from their *parameters*
#    and lattice bonds, i.e. without `hamiltonian_terms`. Comparing with `ExactDiag`, which uses
#    `hamiltonian_terms` and the ITensors operator matrices, therefore tests the models' terms and
#    the Jordan–Wigner conventions at the same time.
# 2. From `Term`s (`bit_operator(hamiltonian_terms(model), …)`), the fallback for all other
#    models (e.g. `GenericModel`).
#
# Conventions of the bond description (no hidden signs or factors):
#
#     exchange  (i, j, J)        J S_i·S_j
#               (i, j, Jxy, Jz)  Jxy (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + Jz Sᶻ_i Sᶻ_j
#     xfield    (j, a)           a Sˣ_j          zfield (j, a)   a Sᶻ_j
#     hopping   (i, j, a)        a c†_i c_j + conj(a) c†_j c_i   (for each spin on Electron sites)
#     density   (i, j, V)        V n_i n_j       (n = n↑ + n↓ on Electron sites)
#     potential (j, ε)           ε n_j           hubbard (j, U)  U n_j↑ n_j↓
#     constant  c                c · 1           terms           any extra `Term`s
#
# Example: the Hubbard model H = -t Σ (c†c + h.c.) + U Σ (n↑ - ½)(n↓ - ½) - μ Σ (n - 1) is
# hopping (i, j, -t), hubbard (j, U), potential (j, -U/2 - μ), constant L (U/4 + μ).

# ---------------------------------------------------------------------------------------------
# Bond description -> BitOperator
# ---------------------------------------------------------------------------------------------

function _check_sites(L, kind, i, j...)
    all(s -> 1 ≤ s ≤ L, (i, j...)) ||
        throw(ArgumentError("$kind: site out of 1:$L in $((i, j...))"))
    isempty(j) || i != only(j) || throw(ArgumentError(
        "$kind: the two sites of a bond must differ, got ($i, $(only(j)))"))
    return nothing
end

_scaled(p::_Poly, c) = _Poly([m => c * x for (m, x) in p])

# Number operator of a site (total density for Electron sites).
_density_name(st) = st == "Electron" ? "Ntot" : st == "Fermion" ? "N" :
    throw(ArgumentError("density/potential terms need Fermion or Electron sites, got \"$st\""))

"""
    bit_operator(sitetype, L; exchange = [], xfield = [], zfield = [], hopping = [], density = [],
                 potential = [], hubbard = [], constant = 0, terms = Term[]) -> BitOperator

A Hamiltonian from lists of bonds and couplings (sites `1:L`, any geometry):

| keyword     | entries            | operator                                          |
|:------------|:-------------------|:--------------------------------------------------|
| `exchange`  | `(i, j, J)`        | `J S_i·S_j`                                       |
|             | `(i, j, Jxy, Jz)`  | `Jxy (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + Jz Sᶻ_i Sᶻ_j`      |
| `xfield`    | `(j, a)`           | `a Sˣ_j`                                          |
| `zfield`    | `(j, a)`           | `a Sᶻ_j`                                          |
| `hopping`   | `(i, j, a)`        | `a c†_i c_j + conj(a) c†_j c_i` (each spin)       |
| `density`   | `(i, j, V)`        | `V n_i n_j`                                       |
| `potential` | `(j, ε)`           | `ε n_j`                                           |
| `hubbard`   | `(j, U)`           | `U n_{j↑} n_{j↓}`                                 |
| `constant`  | `c`                | `c`                                               |
| `terms`     | `Term`s            | their sum                                         |

Spin operators are `S = σ/2` (on `"Electron"` sites: the electron spin, `S⁺ = c†↑ c↓`);
`n = n↑ + n↓` on `"Electron"` sites. Coefficients are used as written: the hopping `-t` of a
tight-binding model is `a = -t`. Site types: `"S=1/2"` (exchange, fields), `"Fermion"`
(hopping, density, potential), `"Electron"` (all but `xfield`/`zfield`, which are spin fields).

# Example
```julia
L = 6
bonds = [(j, mod1(j + 1, L)) for j in 1:L]                    # a ring
H = bit_operator("S=1/2", L; exchange = [(i, j, 1.0) for (i, j) in bonds])
bit_operator("Electron", 4; hopping = [(j, j + 1, -1.0) for j in 1:3],
             hubbard = [(j, 8.0) for j in 1:4])
```
See also [`BondModel`](@ref), which wraps the same description into a model usable by every
method.
"""
function bit_operator(
        st::AbstractString, L::Integer;
        exchange = (), xfield = (), zfield = (), hopping = (), density = (), potential = (),
        hubbard = (), constant::Number = 0, terms::AbstractVector{Term} = Term[]
    )
    _check_bit_sitetype(st)
    lp(name, j) = _local_poly(st, name, j)
    poly = _Poly()
    iszero(constant) || push!(poly, _Monomial() => ComplexF64(constant))
    for e in exchange
        st in ("S=1/2", "Electron") ||
            throw(ArgumentError("exchange needs S=1/2 or Electron sites"))
        length(e) in (3, 4) ||
            throw(ArgumentError("exchange entries are (i, j, J) or (i, j, Jxy, Jz), got $e"))
        i, j = e[1], e[2]
        _check_sites(L, "exchange", i, j)
        Jxy, Jz = length(e) == 3 ? (e[3], e[3]) : (e[3], e[4])
        append!(poly, _scaled(_poly_mul(lp("Sz", i), lp("Sz", j)), Jz))
        append!(poly, _scaled(_poly_mul(lp("S+", i), lp("S-", j)), Jxy / 2))
        append!(poly, _scaled(_poly_mul(lp("S-", i), lp("S+", j)), Jxy / 2))
    end
    for (field, name) in ((xfield, "Sx"), (zfield, "Sz")), (j, a) in field
        st in ("S=1/2", "Electron") ||
            throw(ArgumentError("spin fields need S=1/2 or Electron sites"))
        _check_sites(L, "field", j)
        append!(poly, _scaled(lp(name, j), a))
    end
    species = st == "Electron" ? (("Cdagup", "Cup"), ("Cdagdn", "Cdn")) : (("Cdag", "C"),)
    for (i, j, a) in hopping
        st == "S=1/2" && throw(ArgumentError("hopping needs Fermion or Electron sites"))
        _check_sites(L, "hopping", i, j)
        for (cdag, c) in species
            append!(poly, _scaled(_poly_mul(lp(cdag, i), lp(c, j)), a))
            append!(poly, _scaled(_poly_mul(lp(cdag, j), lp(c, i)), conj(a)))
        end
    end
    for (i, j, V) in density
        _check_sites(L, "density", i, j)
        append!(poly, _scaled(_poly_mul(lp(_density_name(st), i), lp(_density_name(st), j)), V))
    end
    for (j, ε) in potential
        _check_sites(L, "potential", j)
        append!(poly, _scaled(lp(_density_name(st), j), ε))
    end
    for (j, U) in hubbard
        st == "Electron" || throw(ArgumentError("hubbard needs Electron sites"))
        _check_sites(L, "hubbard", j)
        append!(poly, _scaled(lp("Nupdn", j), U))
    end
    isempty(terms) || append!(poly, _poly(bit_operator(terms, st, L)))
    return _bit_operator(st, L, poly)
end

# ---------------------------------------------------------------------------------------------
# Built-in models as bond descriptions
# ---------------------------------------------------------------------------------------------

"""
    bit_operator(model) -> BitOperator

The Hamiltonian of `model` for the bit ED. The built-in models are written from their
parameters and lattice bonds as bond descriptions (see `bit_operator(sitetype, L; …)`), so
they do not use `hamiltonian_terms` (this is what makes the comparison with `ExactDiag` an
independent check):

- `Heisenberg` (S = 1/2): `exchange` `(i, j, J, ΔJ)` on `:nn` bonds, `(i, j, J2, ΔJ2)` on `:nnn`
  bonds, `zfield` `(j, -h)`;
- `TransverseFieldIsing`: `exchange` `(i, j, 0, -J)`, `xfield` `(j, -hx)`, `zfield` `(j, -hz)`;
- `Hubbard`: `hopping` `(i, j, -t)` (`:nn`) and `(i, j, -t2)` (`:nnn`), `hubbard` `(j, U)`,
  `potential` `(j, -U/2 - μ)`, `constant` `L(U/4 + μ)`, and for `V ≠ 0` `density` `(i, j, V)`,
  `potential` `-V` on both sites and `constant` `V` per bond;
- `SpinlessFermions`: `hopping` `(i, j, -t)`, `(i, j, -t2)`, `density` `(i, j, V)`, `potential`
  `(j, -μ)`;
- [`BondModel`](@ref): its stored operator;
- any other model: `bit_operator(hamiltonian_terms(model), sitetype(model), nsites(model))`.
"""
bit_operator(m::AbstractModel) = bit_operator(hamiltonian_terms(m), sitetype(m), nsites(m))

_bonds(lat, kind) = [(b.s1, b.s2) for b in lattice_bonds(lat, kind)]

function bit_operator(m::Heisenberg)
    m.S == 1 // 2 || throw(ArgumentError(
        "bit ED supports Heisenberg with S = 1/2 only, got S = $(m.S); use ExactDiag"))
    L = nsites(m)
    exchange = [(i, j, m.J, m.Delta * m.J) for (i, j) in _bonds(m.lattice, :nn)]
    iszero(m.J2) || append!(exchange,
        [(i, j, m.J2, m.Delta * m.J2) for (i, j) in _bonds(m.lattice, :nnn)])
    return bit_operator("S=1/2", L; exchange, zfield = [(j, -m.h) for j in 1:L])
end

function bit_operator(m::TransverseFieldIsing)
    L = nsites(m)
    exchange = [(i, j, 0.0, -m.J) for (i, j) in _bonds(m.lattice, :nn)]
    return bit_operator("S=1/2", L; exchange,
        xfield = [(j, -m.hx) for j in 1:L], zfield = [(j, -m.hz) for j in 1:L])
end

function bit_operator(m::Hubbard)
    L, nn = nsites(m), _bonds(m.lattice, :nn)
    hopping = [(i, j, -m.t) for (i, j) in nn]
    iszero(m.t2) || append!(hopping, [(i, j, -m.t2) for (i, j) in _bonds(m.lattice, :nnn)])
    potential = [(j, -m.U / 2 - m.mu) for j in 1:L]
    constant = L * (m.U / 4 + m.mu)
    density = Tuple{Int, Int, Float64}[]
    if !iszero(m.V)                  # V (n_i - 1)(n_j - 1) = V n_i n_j - V n_i - V n_j + V
        for (i, j) in nn
            push!(density, (i, j, m.V))
            push!(potential, (i, -m.V), (j, -m.V))
            constant += m.V
        end
    end
    return bit_operator("Electron", L;
        hopping, hubbard = [(j, m.U) for j in 1:L], potential, density, constant)
end

function bit_operator(m::SpinlessFermions)
    L, nn = nsites(m), _bonds(m.lattice, :nn)
    hopping = [(i, j, -m.t) for (i, j) in nn]
    iszero(m.t2) || append!(hopping, [(i, j, -m.t2) for (i, j) in _bonds(m.lattice, :nnn)])
    return bit_operator("Fermion", L; hopping, density = [(i, j, m.V) for (i, j) in nn],
        potential = [(j, -m.mu) for j in 1:L])
end

# ---------------------------------------------------------------------------------------------
# BondModel: a model from a bond description
# ---------------------------------------------------------------------------------------------

"""
    BondModel(sitetype, L; exchange, xfield, zfield, hopping, density, potential, hubbard,
              constant, terms, conserved = :auto, observables = Observable[],
              name = "BondModel", params = (;), lattice = nothing)

A model given by lists of bonds and couplings (the keywords of
[`bit_operator`](@ref)`(sitetype, L; …)`): any geometry, e.g. bonds that a lattice type does
not provide. It is an ordinary [`AbstractModel`](@ref): `hamiltonian_terms` lists the same
operator as `Term`s (generated from the bit representation, with `"ProjUp"` for `n` on spins),
so `ExactDiag`, the MPS methods, [`BitED`](@ref) and [`FTLM`](@ref) all run on it.

- `conserved = :auto` detects the conserved charges from the operator: `["Sz"]` (S=1/2),
  `["N"]` (Fermion), `["Nup", "Ndn"]`, `["Ntot"]` or `["Sz"]` (Electron), or none.
- `lattice` only records the geometry (`nothing`: an open chain).

# Example
```julia
# Heisenberg ladder with rung coupling 0.5 and leg coupling 1 (sites 2x - 1, 2x on rung x)
Lx = 4
legs  = [(2x - 1 + a, 2x + 1 + a, 1.0) for x in 1:Lx-1 for a in 0:1]
rungs = [(2x - 1, 2x, 0.5) for x in 1:Lx]
m = BondModel("S=1/2", 2Lx; exchange = [legs; rungs], name = "ladder")
simulate(ExactDiag(), m, [1.0]; ensemble = Canonical(Sz = 0))
```
"""
struct BondModel <: AbstractModel
    name::String
    sitetype::String
    L::Int
    H::BitOperator
    conserved::Vector{String}
    observables::Vector{Observable}
    params::NamedTuple
    lattice::Union{Nothing, AbstractLattice}
end

function BondModel(
        st::AbstractString, L::Integer;
        conserved = :auto, observables = Observable[], name = "BondModel", params = (;),
        lattice::Union{Nothing, AbstractLattice} = nothing, kwargs...
    )
    H = bit_operator(st, L; kwargs...)
    lattice === nothing || nsites(lattice) == L || throw(ArgumentError(
        "BondModel: lattice $(describe(lattice)) has $(nsites(lattice)) sites, not L = $L"))
    cons = conserved === :auto ? _detect_conserved(H) : String.(conserved)
    return BondModel(
        String(name), String(st), Int(L), H, cons, collect(Observable, observables), params,
        lattice
    )
end

nsites(m::BondModel) = m.L
sitetype(m::BondModel) = m.sitetype
conserved_quantities(m::BondModel) = m.conserved
default_observables(m::BondModel) = m.observables
model_params(m::BondModel) = m.params
model_name(m::BondModel) = m.name
lattice(m::BondModel) = m.lattice === nothing ? Chain(m.L) : m.lattice
hamiltonian_terms(m::BondModel) = bit_terms(m.H)
bit_operator(m::BondModel) = m.H

# Net change of the particle number of each species by the monomial `ops`.
function _species_change(st::AbstractString, ops::_Monomial)
    d = zeros(Int, _nspecies(st))
    for (kind, m) in ops
        σ = st == "Electron" ? 1 + (m & 1) : 1
        kind == _OP_RAISE && (d[σ] += 1)
        kind == _OP_LOWER && (d[σ] -= 1)
    end
    return d
end

function _detect_conserved(op::BitOperator)
    st = op.sitetype
    changes = [_species_change(st, t.ops) for t in op.offdiagonal]
    if st == "Electron"
        all(d -> d == [0, 0], changes) && return ["Nup", "Ndn"]
        all(d -> sum(d) == 0, changes) && return ["Ntot"]
        all(d -> d[1] == d[2], changes) && return ["Sz"]
        return String[]
    end
    all(d -> d == [0], changes) || return String[]
    return st == "S=1/2" ? ["Sz"] : ["N"]
end

# ITensors name of the elementary operator `kind` on mode m, and its site.
function _elementary_name(st::AbstractString, kind::UInt8, m::Int)
    j = st == "Electron" ? m ÷ 2 + 1 : m + 1
    σ = st == "Electron" ? (iseven(m) ? "up" : "dn") : ""
    names = st == "S=1/2" ? ("ProjUp", "S+", "S-") : st == "Fermion" ? ("N", "Cdag", "C") :
        ("N" * σ, "Cdag" * σ, "C" * σ)
    return names[kind] => j
end

"""
    bit_terms(op::BitOperator) -> Vector{Term}

`op` as a list of [`Term`](@ref)s with ITensors operator names (S=1/2: `ProjUp`, `S+`, `S-`;
Fermion: `N`, `Cdag`, `C`; Electron: `Nup`, `Ndn`, `Nupdn`, `Cdagup`, `Cup`, `Cdagdn`, `Cdn`;
constant: `Id`), e.g. to run MPS methods or `ExactDiag` on a [`BondModel`](@ref).
"""
function bit_terms(op::BitOperator)
    st = op.sitetype
    terms = Term[]
    iszero(op.constant) || push!(terms, Term(op.constant, "Id" => 1))
    for (mask, c) in op.diagonal
        modes = [m for m in 0:63 if (mask >> m) & 1 == 1]
        ops = Pair{String, Int}[]
        for m in modes
            if st == "Electron" && isodd(m) && (m - 1) in modes
                ops[end] = "Nupdn" => m ÷ 2 + 1           # n↑ n↓ on the same site
            else
                push!(ops, _elementary_name(st, _OP_N, m))
            end
        end
        push!(terms, Term(c, ops))
    end
    for t in op.offdiagonal
        push!(terms, Term(t.coef, [_elementary_name(st, k, m) for (k, m) in t.ops]))
    end
    return terms
end

# ---------------------------------------------------------------------------------------------
# Blocks and Hamiltonian matrices of a model
# ---------------------------------------------------------------------------------------------

function bit_blocks(m::AbstractModel, ens; maxstates::Integer = 10^9)
    ens isa AbstractEnsemble && check_ensemble(m, ens)
    return bit_blocks(sitetype(m), nsites(m), ens, conserved_quantities(m); maxstates)
end

function bit_basis(m::AbstractModel, ens; maxstates::Integer = 10^9)
    ens isa AbstractEnsemble && check_ensemble(m, ens)
    return bit_basis(sitetype(m), nsites(m), ens; maxstates)
end

"""
    bit_hamiltonian(model, ensemble_or_sector) -> SparseMatrixCSC
    bit_hamiltonian(model, basis::BitBasis) -> SparseMatrixCSC
    bit_hamiltonian(H::BitOperator, basis::BitBasis) -> SparseMatrixCSC

Sparse Hamiltonian matrix of `model` from the independent bit representation
([`bit_operator`](@ref)`(model)`), in a [`BitBasis`](@ref): the states of an ensemble
(`Canonical(Sz = 0)`, `GrandCanonical()`, or a `NamedTuple`), sorted as in
[`bit_basis`](@ref), or one block from [`bit_blocks`](@ref). `Float64` when all couplings are
real. Throws if `H` leaves the basis or is not Hermitian.

# Example
```julia
m = HubbardChain(L = 8, U = 4.0)
H = bit_hamiltonian(m, Canonical(Nup = 4, Ndn = 4))      # 4900 × 4900, sparse
E0 = first(lanczos_ground_state(H))                      # -12.2358069991 (= ExactDiag)
```
"""
bit_hamiltonian(m::AbstractModel, b::BitBasis) = bit_hamiltonian(bit_operator(m), b)
bit_hamiltonian(m::AbstractModel, ens) = bit_hamiltonian(m, bit_basis(m, ens))
function bit_hamiltonian(op::BitOperator, b::BitBasis)
    H = bit_matrix(op, b; strict = true)
    _is_hermitian(H) || throw(ArgumentError("bit ED: the Hamiltonian is not Hermitian"))
    return H
end

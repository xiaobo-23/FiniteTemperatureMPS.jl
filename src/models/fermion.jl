# Fermion models on any lattice (chains, ladders, cylinders; see src/core/lattices.jl), and exact
# free-fermion thermodynamics.
#
# Models (`⟨ij⟩` = `lattice_bonds(lat, :nn)`, `⟨⟨ij⟩⟩` = `lattice_bonds(lat, :nnn)`):
#
#   Hubbard            site type "Electron", conserves (Nup, Ndn)
#       H = -t Σ_{⟨ij⟩σ} (c†_{iσ} c_{jσ} + h.c.) - t2 Σ_{⟨⟨ij⟩⟩σ} (c†_{iσ} c_{jσ} + h.c.)
#           + U Σ_j (n_{j↑} - ½)(n_{j↓} - ½) - μ Σ_j (n_j - 1) + V Σ_{⟨ij⟩} (n_i - 1)(n_j - 1)
#   SpinlessFermions   site type "Fermion", conserves N
#       H = -t Σ_⟨ij⟩ (c†_i c_j + h.c.) - t2 Σ_⟨⟨ij⟩⟩ (c†_i c_j + h.c.)
#           + V Σ_⟨ij⟩ n_i n_j - μ Σ_j n_j
#
# On chains they are `HubbardChain(; L, periodic, …)` and `SpinlessFermionChain(; L, periodic, …)`,
# aliases of `Hubbard{Chain}` and `SpinlessFermions{Chain}`:
#
#     HubbardChain(L = 8, U = 4.0)                  # open chain (the default)
#     Hubbard(Cylinder(8, 2); U = 4.0)              # two-leg ladder
#     Hubbard(Cylinder(8, 4); U = 8.0, t2 = -0.2)   # t-t'-U model on a width-4 cylinder
#
# Jordan–Wigner strings are automatic. Terms are written with plain fermion operators, e.g.
# `Term(-t, "Cdagup" => i, "Cup" => j)` for any i, j, so bonds of any range (cylinder bonds along x,
# wrap bonds of a ring) need no special care. `OpSum` inserts the strings for the MPS methods, on
# every MPS site in between (ancillas included), and `operator_matrix` does the same for exact
# diagonalization. Never add "F" factors by hand.
#
# Free fermions. Any one-body Hamiltonian H = Σ_s Σ_ij h_ij c†_{is} c_{js} + const, with species
# s = 1 (spinless) or s = ↑, ↓ (U = 0 Hubbard), has exact thermodynamics at any size:
# - `free_fermion_thermodynamics` computes them in the grand-canonical ensemble (Fermi factors) or
#   at fixed particle numbers (a stable recursion over the levels; see its docstring);
# - `hopping_matrix(model)` reads `h` from the terms of any model whose Hamiltonian is one-body.
# This is the exact reference for the MPS methods beyond ED sizes (chains with L = 20–1000, and
# cylinders such as 16 × 4).
#
# Adding a fermion model (longer-range hopping, t-J, Anderson impurity, Hubbard with fields):
# 1. Define `struct MyModel{Lat <: AbstractLattice} <: AbstractModel` with a `lattice` field and a
#    constructor `MyModel(lattice; couplings...)`.
# 2. Implement `nsites`, `lattice`, `sitetype` ("Electron", "Fermion", "tJ", …) and
#    `hamiltonian_terms`. Build the terms from `lattice_bonds(lat, kind)` with the helpers below;
#    they take arbitrary site pairs (i, j):
#    - `_fermion_hopping`: hopping;
#    - `_fermion_density_density`: density–density interactions;
#    - `_hubbard_onsite`: the Hubbard on-site term;
#    - `_electron_exchange`: Heisenberg exchange S_i·S_j.
# 3. Implement `conserved_quantities` (["Nup", "Ndn"], ["N"], …), `default_observables` and
#    `model_params`.
# 4. Test against `ExactDiag`; at zero interaction, also against `free_fermion_thermodynamics(model,
#    …)`, which works with no extra code for any one-body model of "Fermion" or "Electron" sites.

export Hubbard, HubbardChain, SpinlessFermions, SpinlessFermionChain
export hopping_matrix, free_fermion_thermodynamics

# ---------------------------------------------------------------------------------------------
# Term helpers, shared by all fermion models
# ---------------------------------------------------------------------------------------------

# -t c†_{iσ} c_{jσ} - conj(t) c†_{jσ} c_{iσ} for every species suffix σ: ("",) for "Fermion" sites,
# ("up", "dn") for "Electron" (or "tJ") sites. Any pair (i, j); a complex t is a Peierls phase.
function _fermion_hopping(t::Number, i::Integer, j::Integer, species = ("",))
    terms = Term[]
    for σ in species
        push!(terms, Term(-t, "Cdag$σ" => i, "C$σ" => j))
        push!(terms, Term(-conj(t), "Cdag$σ" => j, "C$σ" => i))
    end
    return terms
end

# Hopping -t (c†_i c_j + h.c.) on every bond of a list.
_fermion_hopping(t::Number, bonds::AbstractVector{LatticeBond}, species = ("",)) =
    reduce(vcat, [_fermion_hopping(t, b.s1, b.s2, species) for b in bonds]; init = Term[])

# V (n_i - shift)(n_j - shift) with the number operator `nop` ("N", "Ntot", …), expanded into
# products of local operators.
function _fermion_density_density(
        V::Real, i::Integer, j::Integer, nop::AbstractString; shift::Real = 0
    )
    terms = [Term(V, nop => i, nop => j)]
    if shift != 0
        push!(terms, Term(-V * shift, nop => i), Term(-V * shift, nop => j),
            Term(V * shift^2, "Id" => i))
    end
    return terms
end

# U (n_{j↑} - ½)(n_{j↓} - ½) - μ (n_j - 1) = U n_{j↑} n_{j↓} - (U/2 + μ) n_j + (U/4 + μ).
_hubbard_onsite(U::Real, mu::Real, j::Integer) =
    [Term(U, "Nupdn" => j), Term(-(U / 2 + mu), "Ntot" => j), Term(U / 4 + mu, "Id" => j)]

# J S_i·S_j = J [Sᶻ_i Sᶻ_j + ½ (S⁺_i S⁻_j + S⁻_i S⁺_j)] with the spin operators of "Electron"
# (or "tJ") sites.
_electron_exchange(J::Real, i::Integer, j::Integer) = [
    Term(J, "Sz" => i, "Sz" => j), Term(J / 2, "S+" => i, "S-" => j),
    Term(J / 2, "S-" => i, "S+" => j),
]

# ---------------------------------------------------------------------------------------------
# Hubbard model
# ---------------------------------------------------------------------------------------------

"""
    Hubbard(lattice; t = 1.0, U = 4.0, mu = 0.0, V = 0.0, t2 = 0.0)
    HubbardChain(; L = 8, periodic = false, t = 1.0, U = 4.0, mu = 0.0, V = 0.0, t2 = 0.0)

Fermi–Hubbard model on a lattice ([`Chain`](@ref), [`Cylinder`](@ref), …), in the
particle–hole symmetric convention

    H = -t  Σ_{⟨ij⟩σ}  (c†_{iσ} c_{jσ} + h.c.) - t2 Σ_{⟨⟨ij⟩⟩σ} (c†_{iσ} c_{jσ} + h.c.)
        + U Σ_j (n_{j↑} - ½)(n_{j↓} - ½) - μ Σ_j (n_j - 1) + V Σ_{⟨ij⟩} (n_i - 1)(n_j - 1),

with `n_j = n_{j↑} + n_{j↓}`, `⟨ij⟩ = lattice_bonds(lattice, :nn)` and
`⟨⟨ij⟩⟩ = lattice_bonds(lattice, :nnn)`. The next-nearest-neighbour hopping `t2` (`t'` of the
t-t'-U model; the diagonals of a square cylinder) and the nearest-neighbour interaction `V`
(extended Hubbard model) are optional. `HubbardChain(; L, periodic, …)` is
`Hubbard(Chain(L; periodic); …)`, the type alias `Hubbard{Chain}`.

Conventions:
- `μ = 0` and `t2 = 0` on a bipartite lattice (chain, even-width or open-y cylinder, ladder) is
  half filling: the model is particle–hole symmetric, and ⟨n_j⟩ = 1 at every temperature in the
  grand-canonical ensemble. `t2 ≠ 0` and odd circumferences (frustrated hopping) break this. In
  a canonical sector, `μ` only adds `-μ (N - L)` to the energy.
- Atomic energies (`t = t2 = V = 0`): Emp `U/4 + μ`, Up and Dn `-U/4`, UpDn `U/4 - μ`.
- Site type `"Electron"`, with local states Emp, Up, Dn, UpDn. `conserved_quantities` is
  `["Nup", "Ndn"]`: use `GrandCanonical()`, `Canonical(Nup = 4, Ndn = 4)` or a subset such as
  `Canonical(Nup = 4)`.

Terms (Jordan–Wigner strings are added automatically):
- hopping: `-t "Cdagσ"(i) "Cσ"(j)` and its Hermitian conjugate, for σ = up, dn, on every bond;
- on site: `U "Nupdn" - (U/2 + μ) "Ntot" + (U/4 + μ) "Id"`;
- if `V ≠ 0`: `V "Ntot"(i) "Ntot"(j) - V "Ntot"(i) - V "Ntot"(j) + V "Id"` on every bond.

Default observables (all conserve N↑ and N↓; `N_b` = number of nearest-neighbour bonds):

| name        | definition                                                              |
|:----------- |:----------------------------------------------------------------------- |
| `"docc"`    | (1/L) Σ_j ⟨n_{j↑} n_{j↓}⟩                                                |
| `"density"` | (1/L) Σ_j ⟨n_j⟩                                                          |
| `"ss_nn"`   | (1/N_b) Σ_⟨ij⟩ ⟨S_i·S_j⟩, with S·S = SᶻSᶻ + ½(S⁺S⁻ + S⁻S⁺)               |
| `"nn_nn"`   | (1/N_b) Σ_⟨ij⟩ ⟨n_i n_j⟩                                                 |
| `"kinetic"` | (1/L) ⟨H_t⟩, with H_t the hopping part of H (`t` and `t2`)               |

At `U = V = 0` the model is free: see [`hopping_matrix`](@ref) and
[`free_fermion_thermodynamics`](@ref).

# Example
```julia
m  = HubbardChain(L = 8, t = 1.0, U = 4.0)
ed = simulate(ExactDiag(), m, [0.5, 1.0, 2.0]; ensemble = Canonical(Nup = 4, Ndn = 4))
ed["energy"], ed["docc"], ed["ss_nn"]       # E/L = -0.87527533 at β = 0.5

Hubbard(Cylinder(4, 2); U = 4.0)            # 4 × 2 ladder, 8 sites
```
"""
struct Hubbard{Lat <: AbstractLattice} <: AbstractModel
    lattice::Lat
    t::Float64
    U::Float64
    mu::Float64
    V::Float64
    t2::Float64
    function Hubbard(lattice::AbstractLattice;
            t::Real = 1.0, U::Real = 4.0, mu::Real = 0.0, V::Real = 0.0, t2::Real = 0.0
        )
        return new{typeof(lattice)}(lattice, t, U, mu, V, t2)
    end
end

"""
    HubbardChain

`Hubbard{Chain}`: the [`Hubbard`](@ref) model on a chain,
`HubbardChain(; L = 8, periodic = false, couplings...)`.
"""
const HubbardChain = Hubbard{Chain}
HubbardChain(; L::Integer = 8, periodic::Bool = false, kwargs...) =
    Hubbard(Chain(L; periodic); kwargs...)

nsites(m::Hubbard) = nsites(m.lattice)
lattice(m::Hubbard) = m.lattice
sitetype(::Hubbard) = "Electron"
conserved_quantities(::Hubbard) = ["Nup", "Ndn"]
model_name(m::Hubbard) = _lattice_model_name("Hubbard", m.lattice)
model_params(m::Hubbard) =
    (; _lattice_params(m.lattice)..., t = m.t, U = m.U, mu = m.mu, V = m.V, t2 = m.t2)

function _hubbard_kinetic(m::Hubbard)
    terms = _fermion_hopping(m.t, lattice_bonds(m.lattice, :nn), ("up", "dn"))
    iszero(m.t2) ||
        append!(terms, _fermion_hopping(m.t2, lattice_bonds(m.lattice, :nnn), ("up", "dn")))
    return terms
end

function hamiltonian_terms(m::Hubbard)
    terms = _hubbard_kinetic(m)
    if m.V != 0
        for b in lattice_bonds(m.lattice, :nn)
            append!(terms, _fermion_density_density(m.V, b.s1, b.s2, "Ntot"; shift = 1))
        end
    end
    for j in 1:nsites(m)
        append!(terms, _hubbard_onsite(m.U, m.mu, j))
    end
    return terms
end

function default_observables(m::Hubbard)
    L, nn = nsites(m), lattice_bonds(m.lattice, :nn)
    ss = reduce(vcat, [_electron_exchange(1 / length(nn), b.s1, b.s2) for b in nn])
    return [
        site_average("docc", "Nupdn", L),
        site_average("density", "Ntot", L),
        Observable("ss_nn", ss),
        bond_average("nn_nn", [("Ntot", "Ntot")], nn),
        Observable("kinetic", (1 / L) .* _hubbard_kinetic(m)),
    ]
end

# ---------------------------------------------------------------------------------------------
# Spinless fermions (t-V model)
# ---------------------------------------------------------------------------------------------

"""
    SpinlessFermions(lattice; t = 1.0, V = 0.0, mu = 0.0, t2 = 0.0)
    SpinlessFermionChain(; L = 10, periodic = false, t = 1.0, V = 0.0, mu = 0.0, t2 = 0.0)

Spinless fermions (t-V model) on a lattice, with optional next-nearest-neighbour hopping:

    H = -t Σ_⟨ij⟩ (c†_i c_j + h.c.) - t2 Σ_⟨⟨ij⟩⟩ (c†_i c_j + h.c.) + V Σ_⟨ij⟩ n_i n_j - μ Σ_j n_j,

with `⟨ij⟩ = lattice_bonds(lattice, :nn)`, `⟨⟨ij⟩⟩ = lattice_bonds(lattice, :nnn)`.
`SpinlessFermionChain(; L, periodic, …)` is `SpinlessFermions(Chain(L; periodic); …)`, the type
alias `SpinlessFermions{Chain}`; on the open chain the sums run over `(j, j+1)` and `(j, j+2)`.

Conventions:
- The interaction is the plain `V n_i n_j`, not the particle–hole symmetric form
  `V (n_i - ½)(n_j - ½)`. Hence half filling is at `μ = 0` only for `V = 0` (bipartite lattice,
  `t2 = 0`). For `V ≠ 0` the bulk is half filled at `μ = zV/2`, with `z` the coordination
  (`μ = V` on a chain).
- `t2 ≠ 0` breaks the particle–hole symmetry and makes the hopping range 2 on a chain: the
  Jordan–Wigner string on the middle site is added automatically.
- Site type `"Fermion"`, with local states Emp, Occ. `conserved_quantities` is `["N"]`: use
  `GrandCanonical()` or `Canonical(N = …)`.
- Zero couplings `V`, `t2`, `mu` add no terms, so `t2 = 0` keeps nearest-neighbour Trotter windows.

Default observables (all conserve N; `N_b` = number of nearest-neighbour bonds):

| name        | definition                                                                     |
|:----------- |:------------------------------------------------------------------------------ |
| `"density"` | (1/L) Σ_j ⟨n_j⟩                                                                 |
| `"nn_nn"`   | (1/N_b) Σ_⟨ij⟩ ⟨n_i n_j⟩                                                        |
| `"kinetic"` | (1/L) ⟨H_t⟩, with H_t the hopping part of H (`t` and `t2`)                      |

At `V = 0` the model is free: see [`hopping_matrix`](@ref) and
[`free_fermion_thermodynamics`](@ref).

# Example
```julia
m  = SpinlessFermionChain(L = 10, t = 1.0, V = 2.0, mu = 2.0)
ed = simulate(ExactDiag(), m, [1.0, 2.0]; ensemble = Canonical(N = 5))
ed["energy"], ed["nn_nn"]

SpinlessFermions(Cylinder(4, 3); V = 2.0)   # 4 × 3 cylinder, 12 sites
```
"""
struct SpinlessFermions{Lat <: AbstractLattice} <: AbstractModel
    lattice::Lat
    t::Float64
    V::Float64
    mu::Float64
    t2::Float64
    function SpinlessFermions(lattice::AbstractLattice;
            t::Real = 1.0, V::Real = 0.0, mu::Real = 0.0, t2::Real = 0.0
        )
        return new{typeof(lattice)}(lattice, t, V, mu, t2)
    end
end

"""
    SpinlessFermionChain

`SpinlessFermions{Chain}`: the [`SpinlessFermions`](@ref) model on a chain,
`SpinlessFermionChain(; L = 10, periodic = false, couplings...)`.
"""
const SpinlessFermionChain = SpinlessFermions{Chain}
SpinlessFermionChain(; L::Integer = 10, periodic::Bool = false, kwargs...) =
    SpinlessFermions(Chain(L; periodic); kwargs...)

nsites(m::SpinlessFermions) = nsites(m.lattice)
lattice(m::SpinlessFermions) = m.lattice
sitetype(::SpinlessFermions) = "Fermion"
conserved_quantities(::SpinlessFermions) = ["N"]
model_name(m::SpinlessFermions) = m.lattice isa Chain ? "SpinlessFermionChain" : "SpinlessFermions"
model_params(m::SpinlessFermions) =
    (; _lattice_params(m.lattice)..., t = m.t, V = m.V, mu = m.mu, t2 = m.t2)

function _spinless_kinetic(m::SpinlessFermions)
    terms = _fermion_hopping(m.t, lattice_bonds(m.lattice, :nn))
    iszero(m.t2) || append!(terms, _fermion_hopping(m.t2, lattice_bonds(m.lattice, :nnn)))
    return terms
end

function hamiltonian_terms(m::SpinlessFermions)
    terms = _spinless_kinetic(m)
    if m.V != 0
        for b in lattice_bonds(m.lattice, :nn)
            append!(terms, _fermion_density_density(m.V, b.s1, b.s2, "N"))
        end
    end
    m.mu == 0 || append!(terms, [Term(-m.mu, "N" => j) for j in 1:nsites(m)])
    return terms
end

function default_observables(m::SpinlessFermions)
    L = nsites(m)
    return [
        site_average("density", "N", L),
        bond_average("nn_nn", [("N", "N")], lattice_bonds(m.lattice, :nn)),
        Observable("kinetic", (1 / L) .* _spinless_kinetic(m)),
    ]
end

# ---------------------------------------------------------------------------------------------
# One-body form of a model: H = Σ_s Σ_ij h[s]_ij c†_{is} c_{js} + constant
# ---------------------------------------------------------------------------------------------

# Species of a fermionic site type: suffixes of the ITensors operator names ("Cdag" * σ, "C" * σ)
# and the conserved quantities that count them ("N" * σ).
function _fermion_species(st::AbstractString)
    st == "Fermion" && return [""]
    st == "Electron" && return ["up", "dn"]
    throw(ArgumentError("free fermions need site type \"Fermion\" or \"Electron\", got \"$st\""))
end

# Diagonal one-body operators: weight of each species in the operator, e.g. Ntot = n↑ + n↓.
function _fermion_number_weights(st::AbstractString, name::AbstractString)
    st == "Fermion" && name == "N" && return [1.0]
    if st == "Electron"
        name == "Nup" && return [1.0, 0.0]
        name == "Ndn" && return [0.0, 1.0]
        name == "Ntot" && return [1.0, 1.0]
        name == "Sz" && return [0.5, -0.5]
    end
    return nothing
end

# ("Cdagup" on Electron sites) -> (species 1, creation = true); nothing for other operators.
function _fermion_ladder(species, name::AbstractString)
    for (s, σ) in enumerate(species)
        name == "Cdag$σ" && return (s, true)
        name == "C$σ" && return (s, false)
    end
    return nothing
end

_not_one_body(t::Term) = ArgumentError(
    "term $t is not a one-body (hopping or potential) term, so the model is not free; " *
        "free-fermion results need zero interactions (e.g. U = 0, V = 0)")

"""
    _free_fermion_form(model) -> (h, constant, species)

One-body form `H = Σ_s Σ_ij h[s]_ij c†_{is} c_{js} + constant` of `model`, read from its terms:
- one species per entry of `species` (`["N"]` for "Fermion" sites, `["Nup", "Ndn"]` for
  "Electron" sites), named by the conserved quantity that counts it;
- recognized terms: `c†_i c_j`, `c_i c†_j` (= δ_ij - c†_j c_i), number operators ("N", "Nup",
  "Ndn", "Ntot", "Sz") and "Id";
- every other term, e.g. "Nupdn" or `n_i n_j`, with a nonzero coefficient throws an
  `ArgumentError`.
"""
function _free_fermion_form(model::AbstractModel)
    st, L = sitetype(model), nsites(model)
    sp = _fermion_species(st)
    h = [zeros(ComplexF64, L, L) for _ in sp]
    constant = zero(ComplexF64)
    for term in hamiltonian_terms(model)
        c = term.coef
        iszero(c) && continue
        ops = filter(o -> first(o) != "Id", operators(term))
        if isempty(ops)
            constant += c
        elseif length(ops) == 1
            name, j = only(ops)
            w = _fermion_number_weights(st, name)
            w === nothing && throw(_not_one_body(term))
            for s in eachindex(sp)
                h[s][j, j] += c * w[s]
            end
        elseif length(ops) == 2
            (a, i), (b, j) = ops
            la, lb = _fermion_ladder(sp, a), _fermion_ladder(sp, b)
            (la === nothing || lb === nothing || la[1] != lb[1] || la[2] == lb[2]) &&
                throw(_not_one_body(term))
            s = la[1]
            if la[2]                    # c†_i c_j
                h[s][i, j] += c
            else                        # c_i c†_j = δ_ij - c†_j c_i
                h[s][j, i] -= c
                i == j && (constant += c)
            end
        else
            throw(_not_one_body(term))
        end
    end
    for hs in h
        norm(hs - hs') ≤ 1.0e-12 * max(1.0, norm(hs)) ||
            throw(ArgumentError("the one-body matrix of $(model_name(model)) is not Hermitian"))
    end
    abs(imag(constant)) ≤ 1.0e-12 * max(1.0, abs(constant)) ||
        throw(ArgumentError("the constant of $(model_name(model)) is not real"))
    hout = all(hs -> all(x -> iszero(imag(x)), hs), h) ? [real(hs) for hs in h] : h
    return (h = hout, constant = real(constant), species = ["N" * σ for σ in sp])
end

"""
    hopping_matrix(model) -> Matrix

The one-species single-particle matrix `h` of a non-interacting fermion model,

    H = Σ_σ Σ_{ij} h_ij c†_{iσ} c_{jσ} + E_c,

read from `hamiltonian_terms(model)`. It works for any model of `"Fermion"` or `"Electron"`
sites whose terms are all one-body, e.g. `HubbardChain` with `U = V = 0`,
`SpinlessFermionChain` with `V = 0`, or a `GenericModel` of hoppings and potentials.

- Off-diagonal entries are hoppings (`-t` on nearest-neighbour bonds, `-t2` at distance 2). The
  diagonal holds the potentials, including the chemical potential `-μ`. The result is a real
  `Matrix{Float64}` unless some hopping is complex.
- The constant `E_c` (from `"Id"` terms) is **not** part of `h`: `E_c = μL` for `HubbardChain`
  (from `-μ Σ_j (n_j - 1)`) and `0` for `SpinlessFermionChain`.
  [`free_fermion_thermodynamics`](@ref)`(model, …)` adds it automatically. With a matrix, pass it
  as `constant = E_c`.
- For two species, both must have the same `h` (no Zeeman field); otherwise use
  `free_fermion_thermodynamics(model, …)`, which handles species-dependent matrices.
- Throws an `ArgumentError` if the model is interacting (`U ≠ 0`, `V ≠ 0`, …).

# Example
```julia
m = HubbardChain(L = 4, U = 0.0, mu = 0.3)
h = hopping_matrix(m)    # [-0.3 -1 0 0; -1 -0.3 -1 0; 0 -1 -0.3 -1; 0 0 -1 -0.3]
td = free_fermion_thermodynamics(h, [1.0]; nspecies = 2, constant = 0.3 * 4)
```
"""
function hopping_matrix(model::AbstractModel)
    hs = _free_fermion_form(model).h
    all(h -> isapprox(h, hs[1]; rtol = 1.0e-13, atol = 1.0e-14), hs) || throw(ArgumentError(
        "the species of $(model_name(model)) have different one-body matrices; " *
            "use free_fermion_thermodynamics(model, betas; ensemble)"))
    return hs[1]
end

# ---------------------------------------------------------------------------------------------
# Exact free-fermion thermodynamics
# ---------------------------------------------------------------------------------------------

# Fermi factor 1/(eˣ + 1) and ln(1 + eˣ), without overflow.
_ff_fermi(x::Float64) = x > 0 ? exp(-x) / (1 + exp(-x)) : 1 / (1 + exp(x))
_ff_log1pexp(x::Float64) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

# Single-particle energies (ascending) of a Hermitian matrix.
function _ff_levels(h::AbstractMatrix)
    size(h, 1) == size(h, 2) || throw(DimensionMismatch("h must be square, got size $(size(h))"))
    H = Matrix(h)
    norm(H - H') ≤ 1.0e-12 * max(1.0, norm(H)) || throw(ArgumentError("h is not Hermitian"))
    return eigvals(Hermitian(H))
end

# Grand canonical, one species with levels ε: ln Z = Σ ln(1 + e^{-βε}), E = Σ ε f,
# Var H = Σ ε² f (1 - f), S = Σ [-f ln f - (1 - f) ln(1 - f)], ⟨N⟩ = Σ f, with f = 1/(e^{βε} + 1).
function _ff_grand_canonical(ε::AbstractVector{Float64}, β::Float64)
    lnZ = E = var = S = N = 0.0
    for e in ε
        x = β * e
        f, g = _ff_fermi(x), _ff_fermi(-x)            # occupation and 1 - occupation
        lp, lm = _ff_log1pexp(-x), _ff_log1pexp(x)    # -ln g and -ln f
        lnZ += lp
        E += e * f
        var += e^2 * f * g
        S += f * lm + g * lp
        N += f
    end
    return (lnZ = lnZ, energy = E, variance = var, entropy = S, number = N)
end

# Canonical, one species with N particles in the levels ε (ascending): Z_N = e_N(x_1, …, x_L),
# x_k = e^{-β ε_k}, from e_n ← e_n + x_k e_{n-1} over the levels k. For each n we carry
#   lw[n+1] = ln e_n   (log space: no overflow at any β),
#   m[n+1], v[n+1]     the mean and variance of the energy of the configurations summed in e_n.
# Adding level k merges two groups: "k empty" (weight A, moments m_A, v_A) and "k occupied" (weight
# B = x_k e_{n-1}, mean m_{n-1} + ε_k, variance v_{n-1}). With p = B/(A + B) and d = m_B - m_A:
#   m = m_A + p d,   v = (1 - p) v_A + p v_B + p (1 - p) d².
# Every quantity is a convex combination of non-negative numbers: no cancellation (unlike the
# alternating Newton–Girard recursion), and E = -∂ ln Z/∂β, Var H = ∂² ln Z/∂β² are exact.
# Energies are measured from the N-particle ground state E0 (each level is shifted by E0/N), so
# the final ln Z' ≥ 0 and ⟨E'⟩ ≥ 0, and S = ln Z' + β⟨E'⟩ has no cancellation either.
# Entries that can no longer reach N particles are skipped.
function _ff_canonical(ε::AbstractVector{Float64}, N::Int, β::Float64)
    L = length(ε)
    0 ≤ N ≤ L || throw(ArgumentError("particle number $N outside 0:$L"))
    N == 0 && return (lnZ = 0.0, energy = 0.0, variance = 0.0, entropy = 0.0, number = 0.0)
    E0 = sum(view(ε, 1:N))
    a = E0 / N
    lw = fill(-Inf, N + 1)
    m = zeros(N + 1)
    v = zeros(N + 1)
    lw[1] = 0.0
    @inbounds for k in 1:L
        e = ε[k] - a
        lx = -β * e
        for n in min(k, N):-1:max(1, N - (L - k))
            la, lb = lw[n + 1], lw[n] + lx
            mb = m[n] + e
            if la == -Inf                     # first configuration with n particles
                lw[n + 1], m[n + 1], v[n + 1] = lb, mb, v[n]
            else
                p = la ≥ lb ? (r = exp(lb - la); r / (1 + r)) : 1 / (1 + exp(la - lb))
                d = mb - m[n + 1]
                v[n + 1] = (1 - p) * v[n + 1] + p * v[n] + p * (1 - p) * d^2
                m[n + 1] += p * d
                lw[n + 1] = max(la, lb) + log1p(exp(-abs(la - lb)))
            end
        end
    end
    lnZ′, E′ = lw[N + 1], m[N + 1]
    return (
        lnZ = lnZ′ - β * E0, energy = E′ + E0, variance = v[N + 1], entropy = lnZ′ + β * E′,
        number = Float64(N),
    )
end

# Particle number per species (`nothing`: grand canonical) from an ensemble specification.
_ff_species_numbers(::GrandCanonical, names, L) = Union{Nothing, Int}[nothing for _ in names]
_ff_species_numbers(nt::NamedTuple, names, L) = _ff_species_numbers(Canonical(nt), names, L)
function _ff_species_numbers(N::Integer, names, L)
    length(names) == 1 || throw(ArgumentError(
        "with $(length(names)) species give one particle number per species, e.g. " *
            "ensemble = $(Tuple(fill(N, length(names))))"))
    return _ff_species_numbers((N,), names, L)
end
function _ff_species_numbers(Ns::Union{Tuple, AbstractVector}, names, L)
    length(Ns) == length(names) || throw(ArgumentError(
        "got $(length(Ns)) particle numbers for $(length(names)) species"))
    out = Union{Nothing, Int}[]
    for n in Ns
        if n === nothing
            push!(out, nothing)
        elseif n isa Real && isinteger(n) && 0 ≤ n ≤ L
            push!(out, Int(n))
        else
            throw(ArgumentError("particle number $n is not an integer in 0:$L"))
        end
    end
    return out
end
function _ff_species_numbers(e::Canonical, names, L)
    out = Union{Nothing, Int}[nothing for _ in names]
    for (k, n) in pairs(sector(e))
        i = findfirst(==(string(k)), names)
        i === nothing && throw(ArgumentError(
            "sector quantity $k is not a species particle number; free fermions accept $(names)"))
        (isinteger(n) && 0 ≤ n ≤ L) || throw(ArgumentError("$k = $n is not an integer in 0:$L"))
        out[i] = Int(n)
    end
    return out
end
_ff_species_numbers(x, names, L) = throw(ArgumentError(
    "unsupported ensemble $(repr(x)): use GrandCanonical(), Canonical(…), an integer or a " *
        "tuple of particle numbers"))

function _ff_describe(names, Ns)
    all(isnothing, Ns) && return "grand canonical"
    fixed = ("$(names[s])=$(Ns[s])" for s in eachindex(Ns) if Ns[s] !== nothing)
    return "canonical " * join(fixed, " ")
end

# Thermodynamics of independent species with levels εs[s] and particle numbers Ns[s].
function _ff_thermal_data(εs, Ns, betas, constant::Real; meta = Dict{String, Any}())
    t0 = time()
    bs = check_betas(betas)
    L = length(first(εs))
    cols = Dict(n => Float64[] for n in ("energy", "density", "specific_heat", "entropy", "lnZ"))
    for β in bs
        lnZ, E, var, S, N = -β * constant, Float64(constant), 0.0, 0.0, 0.0
        for (ε, Nσ) in zip(εs, Ns)
            r = Nσ === nothing ? _ff_grand_canonical(ε, β) : _ff_canonical(ε, Nσ, β)
            lnZ += r.lnZ
            E += r.energy
            var += r.variance
            S += r.entropy
            N += r.number
        end
        push!(cols["energy"], E / L)
        push!(cols["density"], N / L)
        push!(cols["specific_heat"], β^2 * var / L)
        push!(cols["entropy"], S / L)
        push!(cols["lnZ"], lnZ / L)
    end
    td = ThermalData("exact", bs; meta)
    for n in ("energy", "density", "specific_heat", "entropy", "lnZ")
        setcolumn!(td, n, cols[n])
    end
    E0 = constant + sum(
        Nσ === nothing ? sum(min.(ε, 0.0)) : sum(view(ε, 1:Nσ); init = 0.0)
            for (ε, Nσ) in zip(εs, Ns)
    )
    merge!(td.meta, Dict{String, Any}("method" => "free fermions (exact)", "L" => L, "E0" => E0,
        "nspecies" => length(εs), "time_s" => time() - t0))
    return td
end

"""
    free_fermion_thermodynamics(h::AbstractMatrix, betas; ensemble = GrandCanonical(),
                                nspecies = 1, constant = 0.0) -> ThermalData
    free_fermion_thermodynamics(model::AbstractModel, betas;
                                ensemble = GrandCanonical()) -> ThermalData

Exact thermodynamics of non-interacting fermions,

    H = Σ_{s=1}^{nspecies} Σ_{ij} h_ij c†_{is} c_{js} + constant,

at the inverse temperatures `betas`, for any number of sites `L = size(h, 1)`. At `L = 1000` and
half filling, a canonical β point takes about 15 ms and a grand-canonical one microseconds, after
one diagonalization of `h`. This is the reference for the MPS methods beyond ED sizes.

Columns (label `"exact"`), all per site, with the same definitions as [`ExactDiag`](@ref):
- `"energy"`: ⟨H⟩/L;
- `"density"`: Σ_s ⟨N_s⟩/L;
- `"specific_heat"`: β²(⟨H²⟩ - ⟨H⟩²)/L;
- `"entropy"`: S/L, with S = ln Z + β⟨H⟩;
- `"lnZ"`: ln Z / L.

The result can be passed to [`compare`](@ref) and to `write_dat(…; reference)`. `meta["E0"]` is
the ground-state energy in the ensemble.

The model method reads `h`, the species and the constant from `hamiltonian_terms(model)` (see
[`hopping_matrix`](@ref)), so its result equals `simulate(ExactDiag(), model, betas; ensemble)`
up to rounding. It works for `HubbardChain` with `U = V = 0` (two species, constant `μL`),
`SpinlessFermionChain` with `V = 0`, and any other one-body model of "Fermion" or "Electron"
sites.

Ensembles: each species is either grand canonical or has a fixed particle number.
- `GrandCanonical()`: every species is grand canonical. The chemical potential belongs to `h`,
  as `-μ` on the diagonal.
- `Canonical(N = 5)` for one species, `Canonical(Nup = 4, Ndn = 4)` for two. A subset is allowed:
  `Canonical(Nup = 4)` leaves the down spins grand canonical.
- With a matrix: an integer `N` (one species), or a tuple `(N₁, N₂, …)` with one entry per
  species. Use `nothing` for a grand-canonical species.

Method. The single-particle energies ε_k are the eigenvalues of `h`.
- Grand canonical: ln Z = Σ_k ln(1 + e^{-βε_k}), E = Σ_k ε_k f_k and Var H = Σ_k ε_k² f_k(1 - f_k),
  with f_k = 1/(e^{βε_k} + 1).
- Canonical: Z_N = e_N(x_1, …, x_L) is the elementary symmetric polynomial of the Boltzmann
  factors x_k = e^{-βε_k}. It comes from the recursion e_n ← e_n + x_k e_{n-1} over the levels,
  run in log space. Each e_n also carries the mean and variance of the energy of the
  configurations it sums. Thus E = -∂ ln Z/∂β and Var H = ∂² ln Z/∂β² are analytic (no finite
  differences), and every update adds non-negative numbers: no cancellation, unlike the
  alternating Newton–Girard recursion.
- Energies are measured from the N-particle ground state, so ln Z, E and S stay accurate at any
  β (tested up to β = 10⁴ at L = 40).
- The cost is O(L·N) per β and species.

# Examples
```julia
m  = HubbardChain(L = 40, U = 0.0, mu = 0.2)
ff = free_fermion_thermodynamics(m, [1.0, 4.0]; ensemble = Canonical(Nup = 20, Ndn = 20))

# the same from the matrix; the constant μL comes from -μ Σ_j (n_j - 1)
h  = hopping_matrix(m)
ff = free_fermion_thermodynamics(h, [1.0, 4.0]; nspecies = 2, constant = 0.2 * 40,
                                 ensemble = (20, 20))

# grand-canonical spinless fermions with next-nearest-neighbour hopping
gc = free_fermion_thermodynamics(SpinlessFermionChain(L = 100, t2 = 0.3), 0.5:0.5:10)
```
"""
function free_fermion_thermodynamics(
        h::AbstractMatrix, betas;
        ensemble = GrandCanonical(), nspecies::Integer = 1, constant::Real = 0.0
    )
    nspecies ≥ 1 || throw(ArgumentError("nspecies must be ≥ 1"))
    ε = _ff_levels(h)
    L = length(ε)
    names = nspecies == 1 ? ["N"] : nspecies == 2 ? ["Nup", "Ndn"] : ["N$s" for s in 1:nspecies]
    Ns = _ff_species_numbers(ensemble, names, L)
    meta = Dict{String, Any}(
        "model" => "free fermions (L=$L, nspecies=$nspecies, constant=$constant)",
        "ensemble" => _ff_describe(names, Ns)
    )
    return _ff_thermal_data(fill(ε, nspecies), Ns, betas, constant; meta)
end

function free_fermion_thermodynamics(model::AbstractModel, betas; ensemble = GrandCanonical())
    ensemble isa AbstractEnsemble && check_ensemble(model, ensemble)
    form = _free_fermion_form(model)
    Ns = _ff_species_numbers(ensemble, form.species, nsites(model))
    meta = Dict{String, Any}(
        "model" => describe(model), "ensemble" => _ff_describe(form.species, Ns),
        "sitetype" => sitetype(model)
    )
    return _ff_thermal_data([_ff_levels(h) for h in form.h], Ns, betas, form.constant; meta)
end

# Spin models on any lattice (chains, ladders, cylinders; see src/core/lattices.jl).
#
#   Heisenberg            spin-S XXZ model (S = 1/2 or 1) with nearest-neighbour (J) and
#                         next-nearest-neighbour (J2) exchange and a longitudinal field h;
#                         conserves Sᶻ_tot.
#   TransverseFieldIsing  spin-1/2 Ising model in a transverse (hx) and a longitudinal (hz)
#                         field; no conserved quantity.
#
# On chains they are `HeisenbergChain(; L, periodic, …)` and `TransverseFieldIsingChain(; L, …)`,
# aliases of `Heisenberg{Chain}` and `TransverseFieldIsing{Chain}`:
#
#     HeisenbergChain(L = 10)                         # open chain (the default)
#     HeisenbergChain(L = 10, periodic = true)        # ring
#     Heisenberg(Cylinder(6, 4); J2 = 0.5)            # J1-J2 model on a 6 × 4 cylinder
#
# Conventions (as in the rest of the package, see DESIGN.md):
# - Spin operators are S, not Pauli matrices σ = 2S. They are the ITensors operators "Sz",
#   "S+", "S-" and "Sx" of the site types "S=1/2" and "S=1", with Sˣ = (S⁺ + S⁻)/2 and
#   Sʸ = (S⁺ - S⁻)/2i.
# - Couplings live on the bonds of the lattice: J on `lattice_bonds(lat, :nn)`, J2 on
#   `lattice_bonds(lat, :nnn)` (open chain: bonds (j, j+1) and (j, j+2)).
# - `_exchange_terms` writes exchange couplings with ladder operators, e.g.
#       S_i·S_j = Sᶻ_i Sᶻ_j + ½ (S⁺_i S⁻_j + S⁻_i S⁺_j).
#   Every term then changes Sᶻ_tot by a definite amount (zero for XXZ couplings). So when a
#   model conserves Sᶻ_tot, its Hamiltonian and observables are MPOs on quantum-number (QN)
#   conserving sites, which is what the MPS methods use.
# - A field enters as -h Σ_j Sᶻ_j, so h > 0 favours ⟨Sᶻ⟩ > 0.
# - Observables are per site ("sz", "sx") or per nearest-neighbour bond ("ss_nn", "szsz_nn");
#   see the docstrings.
#
# Adding a spin model:
# 1. define `struct MyModel{Lat <: AbstractLattice} <: AbstractModel` with a `lattice` field and
#    a constructor `MyModel(lattice; couplings...)` that validates its input;
# 2. implement `nsites`, `sitetype`, `lattice` and `hamiltonian_terms`, building the terms from
#    `lattice_bonds(lat, kind)` with `_exchange_terms` and `_field_terms` below;
# 3. if Sᶻ_tot is conserved, define `conserved_quantities(::MyModel) = ["Sz"]`; every term of H
#    and of every default observable must then conserve it;
# 4. define `default_observables` and `model_params`, and add tests to test/test_spin.jl that
#    compare `ExactDiag` with an exactly solvable limit.
# For example, the XYZ model. It has no U(1) symmetry for Jx ≠ Jy, hence no conserved quantity,
# and only `GrandCanonical()` applies:
#
#     struct XYZ{Lat <: AbstractLattice} <: AbstractModel
#         lattice::Lat; Jx::Float64; Jy::Float64; Jz::Float64
#     end
#     XYZ(lat::AbstractLattice; Jx = 1.0, Jy = 0.5, Jz = 0.2) = XYZ(lat, Jx, Jy, Jz)
#     nsites(m::XYZ) = nsites(m.lattice)
#     lattice(m::XYZ) = m.lattice
#     sitetype(::XYZ) = "S=1/2"
#     hamiltonian_terms(m::XYZ) = reduce(vcat,
#         [_exchange_terms(b.s1, b.s2, m.Jx, m.Jy, m.Jz) for b in lattice_bonds(m.lattice)])

export Heisenberg, HeisenbergChain, TransverseFieldIsing, TransverseFieldIsingChain

# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------

# Supported spins and their ITensors site types. A new spin needs a site type that defines
# "Sz", "S+", "S-" and "Sx", plus a `qn_conserve_kwargs` rule to conserve Sz.
const _SPIN_SITETYPES = Dict{Rational{Int}, String}(1 // 2 => "S=1/2", 1 // 1 => "S=1")

"""
    _spin(S) -> Rational{Int}

`S` as an exact rational if it is a supported spin (`1//2`, `0.5` or `1`); throws otherwise.
"""
function _spin(S::Real)
    for s in keys(_SPIN_SITETYPES)
        S == s && return s
    end
    throw(ArgumentError("unsupported spin S = $S; use S = 1//2 (or 0.5) or S = 1"))
end

"""
    _exchange_terms(i, j, Jx, Jy, Jz) -> Vector{Term}

Terms of the exchange coupling `Jx Sˣ_i Sˣ_j + Jy Sʸ_i Sʸ_j + Jz Sᶻ_i Sᶻ_j` between the sites
`i ≠ j`, for any spin `S`, written with ladder operators:

    Jz Sᶻ_i Sᶻ_j + (Jx + Jy)/4 (S⁺_i S⁻_j + S⁻_i S⁺_j) + (Jx - Jy)/4 (S⁺_i S⁺_j + S⁻_i S⁻_j)

The first two parts conserve Sᶻ_tot. The last one (XYZ anisotropy, `Jx ≠ Jy`) changes it by
±2. Zero couplings give no terms.
"""
function _exchange_terms(i::Integer, j::Integer, Jx::Real, Jy::Real, Jz::Real)
    i == j && throw(ArgumentError("an exchange coupling needs two different sites, got i = j = $i"))
    terms = Term[]
    iszero(Jz) || push!(terms, Term(Jz, "Sz" => i, "Sz" => j))
    a, b = (Jx + Jy) / 4, (Jx - Jy) / 4
    iszero(a) || push!(terms, Term(a, "S+" => i, "S-" => j), Term(a, "S-" => i, "S+" => j))
    iszero(b) || push!(terms, Term(b, "S+" => i, "S+" => j), Term(b, "S-" => i, "S-" => j))
    return terms
end

"""
    _field_terms(opname, coef, sites) -> Vector{Term}

`coef Σ_{j ∈ sites} O_j` for the local operator `opname`, e.g. `_field_terms("Sz", -h, 1:L)` for
`-h Σ_j Sᶻ_j`. A zero `coef` gives no terms.
"""
_field_terms(op::AbstractString, coef::Real, sites) =
    iszero(coef) ? Term[] : [Term(coef, op => j) for j in sites]

_check_nonzero(m::AbstractModel) =
    isempty(hamiltonian_terms(m)) ? throw(ArgumentError("$(describe(m)) has H = 0")) : m

# ---------------------------------------------------------------------------------------------
# Heisenberg (XXZ, J1-J2) model
# ---------------------------------------------------------------------------------------------

"""
    Heisenberg(lattice; J = 1.0, Delta = 1.0, h = 0.0, J2 = 0.0, S = 1//2)
    HeisenbergChain(; L = 10, periodic = false, J = 1.0, Delta = 1.0, h = 0.0, J2 = 0.0, S = 1//2)

Spin-`S` XXZ model on a lattice ([`Chain`](@ref), [`Cylinder`](@ref), …) with nearest-neighbour
(`J`) and next-nearest-neighbour (`J2`) exchange and a longitudinal field `h`:

    H = J  Σ_{⟨ij⟩}  [Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + Δ Sᶻ_i Sᶻ_j]
      + J2 Σ_{⟨⟨ij⟩⟩} [Sˣ_i Sˣ_j + Sʸ_i Sʸ_j + Δ Sᶻ_i Sᶻ_j]
      - h  Σ_j Sᶻ_j

with `⟨ij⟩ = lattice_bonds(lattice, :nn)` and `⟨⟨ij⟩⟩ = lattice_bonds(lattice, :nnn)`.
`HeisenbergChain(; L, periodic, …)` is `Heisenberg(Chain(L; periodic); …)`, the type alias
`Heisenberg{Chain}`. On the open chain (`L ≥ 2`):

    H = J  Σ_{j=1}^{L-1} [Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1} + Δ Sᶻ_j Sᶻ_{j+1}]
      + J2 Σ_{j=1}^{L-2} [Sˣ_j Sˣ_{j+2} + Sʸ_j Sʸ_{j+2} + Δ Sᶻ_j Sᶻ_{j+2}]
      - h  Σ_{j=1}^{L}   Sᶻ_j

- Spin operators `S`, not Pauli matrices. `S = 1//2` (or `0.5`) uses the ITensors site type
  `"S=1/2"`, and `S = 1` uses `"S=1"`. Other values throw.
- `J > 0` is antiferromagnetic. `Delta` is the Ising anisotropy of **both** `J` and `J2`:
  - `Delta = 1`: isotropic Heisenberg model, SU(2) symmetric at `h = 0`;
  - `Delta = 0`: XX model; on a chain, free fermions with hopping `J/2` and chemical potential
    `h` (Jordan–Wigner).
- `h > 0` favours up spins (⟨Sᶻ⟩ > 0).
- Open chain, `J2 = J/2`, `Delta = 1`, `S = 1/2`: the Majumdar–Ghosh point. For even `L` and
  `J > 0` the ground state is the dimer product of singlets on bonds (1,2), (3,4), …, with
  `E₀ = -3JL/8`.
- `J2` uses the `:nnn` bonds (the diagonals of a square cylinder): `Heisenberg(Cylinder(Lx, Ly);
  J2 = 0.5)` is the J1-J2 model; `J2 ≈ 0.5 J` is its frustrated regime.
- `Sᶻ_tot` is conserved: `conserved_quantities(model) == ["Sz"]`. `Canonical(Sz = M)` selects
  `Sᶻ_tot = M`, e.g. `M = 0` for an even number of sites, or `M = 1/2` for an odd number and
  `S = 1/2`. In a sector the field only adds the constant `-hM`.

Default observables (all conserve `Sᶻ_tot`; `N_b` = number of nearest-neighbour bonds):

| name        | definition                                      |
|:----------- |:----------------------------------------------- |
| `"sz"`      | `(1/L) Σ_j ⟨Sᶻ_j⟩`, magnetization per site      |
| `"ss_nn"`   | `(1/N_b) Σ_⟨ij⟩ ⟨S_i·S_j⟩`, per bond            |
| `"szsz_nn"` | `(1/N_b) Σ_⟨ij⟩ ⟨Sᶻ_i Sᶻ_j⟩`, per bond          |

At `Delta = 1` and `h = 0`, SU(2) symmetry gives `szsz_nn = ss_nn / 3` in the grand-canonical
ensemble.

# Examples
```julia
model = HeisenbergChain(L = 10)                               # S = 1/2, J = 1, Δ = 1
ed = simulate(ExactDiag(), model, [0.5, 1.0, 2.0]; ensemble = Canonical(Sz = 0))
ed["energy"], ed["ss_nn"], ed["specific_heat"]

HeisenbergChain(L = 10, Delta = 0.0, h = 0.3)   # XX chain in a field
HeisenbergChain(L = 12, J2 = 0.5)               # Majumdar–Ghosh point
HeisenbergChain(L = 8, S = 1)                   # spin-1 (Haldane) chain
HeisenbergChain(L = 10, periodic = true)        # ring
Heisenberg(Cylinder(4, 3))                      # 4 × 3 cylinder, 12 sites
Heisenberg(Cylinder(6, 2); J2 = 0.3)            # two-leg ladder with diagonal couplings
```
"""
struct Heisenberg{Lat <: AbstractLattice} <: AbstractModel
    lattice::Lat
    J::Float64
    Delta::Float64
    h::Float64
    J2::Float64
    S::Rational{Int}
    function Heisenberg(lattice::AbstractLattice;
            J::Real = 1.0, Delta::Real = 1.0, h::Real = 0.0, J2::Real = 0.0, S::Real = 1 // 2
        )
        return _check_nonzero(new{typeof(lattice)}(lattice, J, Delta, h, J2, _spin(S)))
    end
end

"""
    HeisenbergChain

`Heisenberg{Chain}`: the [`Heisenberg`](@ref) model on a chain,
`HeisenbergChain(; L = 10, periodic = false, couplings...)`.
"""
const HeisenbergChain = Heisenberg{Chain}
HeisenbergChain(; L::Integer = 10, periodic::Bool = false, kwargs...) =
    Heisenberg(Chain(L; periodic); kwargs...)

nsites(m::Heisenberg) = nsites(m.lattice)
lattice(m::Heisenberg) = m.lattice
sitetype(m::Heisenberg) = _SPIN_SITETYPES[m.S]
conserved_quantities(::Heisenberg) = ["Sz"]
model_name(m::Heisenberg) = _lattice_model_name("Heisenberg", m.lattice)
model_params(m::Heisenberg) = (; _lattice_params(m.lattice)...,
    J = m.J, Delta = m.Delta, h = m.h, J2 = m.J2, S = isinteger(m.S) ? Int(m.S) : m.S)

function hamiltonian_terms(m::Heisenberg)
    J, J2, Δ = m.J, m.J2, m.Delta
    terms = Term[]
    for b in lattice_bonds(m.lattice, :nn)
        append!(terms, _exchange_terms(b.s1, b.s2, J, J, Δ * J))
    end
    if !iszero(J2)
        for b in lattice_bonds(m.lattice, :nnn)
            append!(terms, _exchange_terms(b.s1, b.s2, J2, J2, Δ * J2))
        end
    end
    append!(terms, _field_terms("Sz", -m.h, 1:nsites(m)))
    return terms
end

function default_observables(m::Heisenberg)
    nn = lattice_bonds(m.lattice, :nn)
    return [
        site_average("sz", "Sz", nsites(m)),
        bond_average(
            "ss_nn", [("Sz", "Sz"), ("S+", "S-"), ("S-", "S+")], nn; coefs = [1.0, 0.5, 0.5]
        ),
        bond_average("szsz_nn", [("Sz", "Sz")], nn),
    ]
end

# ---------------------------------------------------------------------------------------------
# Transverse-field Ising model
# ---------------------------------------------------------------------------------------------

"""
    TransverseFieldIsing(lattice; J = 1.0, hx = 1.0, hz = 0.0)
    TransverseFieldIsingChain(; L = 10, periodic = false, J = 1.0, hx = 1.0, hz = 0.0)

Spin-1/2 Ising model on a lattice in a transverse field `hx` and a longitudinal field `hz`:

    H = -J Σ_{⟨ij⟩} Sᶻ_i Sᶻ_j - hx Σ_j Sˣ_j - hz Σ_j Sᶻ_j,      ⟨ij⟩ = lattice_bonds(lattice, :nn).

`TransverseFieldIsingChain(; L, periodic, …)` is `TransverseFieldIsing(Chain(L; periodic); …)`,
the type alias `TransverseFieldIsing{Chain}`.

- Spin operators `S = σ/2`. In Pauli matrices,

      H = -(J/4) Σ_⟨ij⟩ σᶻ_i σᶻ_j - (hx/2) Σ_j σˣ_j - (hz/2) Σ_j σᶻ_j,

  i.e. `J_Pauli = J/4` and `h_Pauli = hx/2`. At `hz = 0`, the infinite chain is critical at
  `J_Pauli = h_Pauli`, i.e. `hx = J/2`; the default `hx = J` is in the paramagnetic phase of the
  chain. (The square lattice is critical at `h_Pauli ≈ 3.044 J_Pauli`, i.e. `hx ≈ 1.52 J`.)
- `J > 0` is ferromagnetic.
- No conserved quantities: `conserved_quantities(model)` is empty. `Sᶻ_tot` is not conserved
  for `hx ≠ 0`, and the Z₂ parity `∏_j σˣ_j` (at `hz = 0`) is not a sum of local operators.
  Hence only `GrandCanonical()` applies, and the MPS methods run without quantum numbers.

Default observables (`N_b` = number of nearest-neighbour bonds):

| name        | definition                                     |
|:----------- |:---------------------------------------------- |
| `"sx"`      | `(1/L) Σ_j ⟨Sˣ_j⟩`                             |
| `"szsz_nn"` | `(1/N_b) Σ_⟨ij⟩ ⟨Sᶻ_i Sᶻ_j⟩`, per bond          |
| `"sz"`      | `(1/L) Σ_j ⟨Sᶻ_j⟩`; zero at `hz = 0`           |

Exact limits on the open chain (checked in test/test_spin.jl):
- `J = 0`, free spins: `E/L = -(hx/2) tanh(β hx/2)` at `hz = 0`;
- `hx = hz = 0`, classical chain: `Z = 2^L cosh(βJ/4)^(L-1)`;
- `hz = 0`, free fermions: `ln Z = Σ_k ln(2 cosh βσ_k)`, where the `σ_k` are the singular
  values of the `L × L` bidiagonal matrix with `hx/2` on the diagonal and `J/4` next to it.

# Example
```julia
model = TransverseFieldIsingChain(L = 10, J = 1.0, hx = 0.5)   # critical coupling
ed = simulate(ExactDiag(), model, [1.0, 2.0, 4.0])
ed["energy"], ed["sx"], ed["szsz_nn"]
TransverseFieldIsing(Cylinder(4, 3); hx = 1.5)                  # 4 × 3 cylinder
```
"""
struct TransverseFieldIsing{Lat <: AbstractLattice} <: AbstractModel
    lattice::Lat
    J::Float64
    hx::Float64
    hz::Float64
    function TransverseFieldIsing(lattice::AbstractLattice;
            J::Real = 1.0, hx::Real = 1.0, hz::Real = 0.0
        )
        return _check_nonzero(new{typeof(lattice)}(lattice, J, hx, hz))
    end
end

"""
    TransverseFieldIsingChain

`TransverseFieldIsing{Chain}`: the [`TransverseFieldIsing`](@ref) model on a chain,
`TransverseFieldIsingChain(; L = 10, periodic = false, couplings...)`.
"""
const TransverseFieldIsingChain = TransverseFieldIsing{Chain}
TransverseFieldIsingChain(; L::Integer = 10, periodic::Bool = false, kwargs...) =
    TransverseFieldIsing(Chain(L; periodic); kwargs...)

nsites(m::TransverseFieldIsing) = nsites(m.lattice)
lattice(m::TransverseFieldIsing) = m.lattice
sitetype(::TransverseFieldIsing) = "S=1/2"
conserved_quantities(::TransverseFieldIsing) = String[]
model_name(m::TransverseFieldIsing) = _lattice_model_name("TransverseFieldIsing", m.lattice)
model_params(m::TransverseFieldIsing) =
    (; _lattice_params(m.lattice)..., J = m.J, hx = m.hx, hz = m.hz)

function hamiltonian_terms(m::TransverseFieldIsing)
    terms = Term[]
    for b in lattice_bonds(m.lattice, :nn)
        append!(terms, _exchange_terms(b.s1, b.s2, 0, 0, -m.J))
    end
    append!(terms, _field_terms("Sx", -m.hx, 1:nsites(m)))
    append!(terms, _field_terms("Sz", -m.hz, 1:nsites(m)))
    return terms
end

function default_observables(m::TransverseFieldIsing)
    L = nsites(m)
    return [
        site_average("sx", "Sx", L),
        bond_average("szsz_nn", [("Sz", "Sz")], lattice_bonds(m.lattice, :nn)),
        site_average("sz", "Sz", L),
    ]
end

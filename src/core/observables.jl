# Observables: named scalar operators O = Σ_k terms[k], measured as ⟨O⟩ by every method. The
# energy per site is always measured, as the first column (`measurement_list`). MPS methods
# measure through MPOs built once per run (`ObservableMPOs`); ED builds matrices from the same
# terms (src/core/ed.jl).

"""
    Observable(name, terms::Vector{Term})

A named scalar observable `O = Σₖ terms[k]` on the physical sites. Every method reports
`⟨O⟩_β = Tr(O e^{-βH}) / Z`, real part only, in a column `name` of its [`ThermalData`](@ref).

Put any normalization (per site, per bond) into the term coefficients. The helper constructors
below do this:
- [`energy_observable`](@ref)
- [`site_average`](@ref)
- [`bond_average`](@ref)
- [`correlator`](@ref)

With quantum-number conserving MPS, every term must conserve the quantum numbers (e.g. use
`"S+" "S-"` pairs, not a lone `"Sx"`).
"""
struct Observable
    name::String
    terms::Vector{Term}
    function Observable(name::AbstractString, terms::AbstractVector{Term})
        isempty(terms) && throw(ArgumentError("observable $name has no terms"))
        return new(String(name), collect(terms))
    end
end

Base.show(io::IO, o::Observable) =
    print(io, "Observable(\"", o.name, "\", ", length(o.terms), " terms)")

"""
    site_average(name, opname, L) -> Observable

`(1/L) Σⱼ O_j` for the local operator `opname`, e.g. `site_average("docc", "Nupdn", L)`.
"""
site_average(name::AbstractString, opname::AbstractString, L::Integer) =
    Observable(name, [Term(1 / L, opname => j) for j in 1:L])

"""
    bond_average(name, pairs, bonds; coefs = ones) -> Observable
    bond_average(name, pairs, L::Integer; distance = 1, coefs = ones) -> Observable

Average over bonds, `(1/N_b) Σ_{(i,j) ∈ bonds} Σₖ coefs[k] A_k(i) B_k(j)`, with
`pairs = [(A₁, B₁), (A₂, B₂), …]`. `bonds` is a list of `LatticeBond`s (e.g.
`lattice_bonds(lat, :nn)`) or of site pairs `(i, j)`. The second form is the open chain,
bonds `(j, j + distance)`. Example: nearest-neighbour spin correlation `S_i·S_j` per bond:

```julia
bond_average("ss_nn", [("Sz", "Sz"), ("S+", "S-"), ("S-", "S+")], lattice_bonds(lat, :nn);
             coefs = [1, 0.5, 0.5])
```
"""
function bond_average(
        name::AbstractString, pairs, bonds::AbstractVector; coefs = ones(length(pairs))
    )
    nb = length(bonds)
    nb ≥ 1 || throw(ArgumentError("bond_average $name: no bonds"))
    terms = Term[]
    for bond in bonds, (k, (a, b)) in enumerate(pairs)
        i, j = _bond_sites(bond)
        push!(terms, Term(coefs[k] / nb, a => i, b => j))
    end
    return Observable(name, terms)
end

function bond_average(
        name::AbstractString, pairs, L::Integer; distance::Integer = 1, coefs = ones(length(pairs))
    )
    L > distance || throw(ArgumentError("need L > distance"))
    return bond_average(name, pairs, [(j, j + distance) for j in 1:(L - distance)]; coefs)
end

_bond_sites(b::LatticeBond) = (b.s1, b.s2)
_bond_sites(b::Tuple{Integer, Integer}) = b

"""
    correlator(name, opA, i, opB, j) -> Observable

`⟨A_i B_j⟩` for a single pair of sites (Jordan–Wigner strings are added automatically).
"""
correlator(name::AbstractString, a::AbstractString, i::Integer, b::AbstractString, j::Integer) =
    Observable(name, [Term(1.0, a => i, b => j)])

"""
    energy_observable(model) -> Observable

`H / L`: the energy per site, the column `"energy"` reported by every method.
"""
energy_observable(model) = Observable("energy", (1 / nsites(model)) .* hamiltonian_terms(model))

"""
    measurement_list(model, observables) -> Vector{Observable}

The observables a method measures: the energy per site first, then `observables`. An
observable named `"energy"` in `observables` replaces the default one.
"""
function measurement_list(model, observables)
    obs = Observable[o for o in observables]
    any(o -> o.name == "energy", obs) || pushfirst!(obs, energy_observable(model))
    length(unique(o.name for o in obs)) == length(obs) ||
        throw(ArgumentError("observable names must be unique: $(map(o -> o.name, obs))"))
    return obs
end

# ---------------------------------------------------------------------------------------------
# Measuring on MPS
# ---------------------------------------------------------------------------------------------

"""
    ObservableMPOs(observables, sites; sitemap = identity)

Observables converted once to MPOs on the MPS `sites`, with physical site `j` at MPS site
`sitemap(j)`. Use with [`measure`](@ref).
"""
struct ObservableMPOs
    names::Vector{String}
    mpos::Vector{MPO}
end
function ObservableMPOs(observables::AbstractVector{Observable}, sites; sitemap = identity)
    mpos = [to_mpo(o.terms, sites; sitemap) for o in observables]
    return ObservableMPOs([o.name for o in observables], mpos)
end

"""
    expectation(psi::MPS, W::MPO) -> Float64

`Re⟨ψ|W|ψ⟩ / ⟨ψ|ψ⟩`.
"""
expectation(psi::MPS, W::MPO) = real(inner(psi', W, psi) / inner(psi, psi))

"""
    measure(cache::ObservableMPOs, psi::MPS) -> Dict{String,Float64}

`⟨ψ|O|ψ⟩/⟨ψ|ψ⟩` (real part) for every observable in `cache`.
"""
function measure(cache::ObservableMPOs, psi::MPS)
    nrm2 = real(inner(psi, psi))
    return Dict(
        name => real(inner(psi', W, psi)) / nrm2 for (name, W) in zip(cache.names, cache.mpos)
    )
end

"""
    expectation_squared(psi::MPS, H::MPO) -> Float64

`⟨ψ|H²|ψ⟩/⟨ψ|ψ⟩ = ‖H|ψ⟩‖²/‖ψ‖²` for Hermitian `H`, contracted exactly (no truncation) from left
to right. Intermediates have `χ²w²` elements (`χ`: bond dimension of `ψ`, `w`: of `H`), fewer than
`inner(H, ψ, H, ψ)` needs. Used for the specific heat `β²(⟨H²⟩ - ⟨H⟩²)/L`.
"""
function expectation_squared(psi::MPS, H::MPO)
    env = ITensor(1.0)
    for k in eachindex(psi)
        env = env * psi[k]
        env = env * H[k]                     # s → s'
        env = env * prime(H[k])              # s' → s'', links of the second copy primed
        env = env * prime(dag(psi[k]), 2)
    end
    return real(scalar(env)) / real(inner(psi, psi))
end

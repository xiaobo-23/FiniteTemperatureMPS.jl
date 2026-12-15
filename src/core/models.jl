# The model interface. Every method talks to a model only through these functions.

"""
    AbstractModel

Supertype of all lattice models. A model is a Hamiltonian on `L` physical sites of one
ITensors site type. To add a model, subtype `AbstractModel` and implement the three
**required** methods:

| function                  | returns                                              |
|:------------------------- |:---------------------------------------------------- |
| `nsites(m)`               | number of physical sites `L`                         |
| `sitetype(m)`             | ITensors site type, e.g. `"S=1/2"`, `"Electron"`     |
| `hamiltonian_terms(m)`    | `Vector{Term}` with `H = Σ terms` on sites `1:L`     |

The **optional** methods have defaults:

| function                  | default        | meaning                                            |
|:------------------------- |:-------------- |:-------------------------------------------------- |
| `conserved_quantities(m)` | `String[]`     | local diagonal ops whose sums commute with `H`     |
| `default_observables(m)`  | `Observable[]` | measured in addition to the energy                 |
| `model_params(m)`         | `(;)`          | parameters printed in output headers               |
| `model_name(m)`           | type name      | name printed in output headers                     |
| `lattice(m)`              | `Chain(L)`     | positions and bonds ([`AbstractLattice`](@ref))    |

Lattice models (`Heisenberg`, `Hubbard`, …) build their terms from the bonds of their lattice,
`lattice_bonds(lattice(m), :nn)`, so one model definition covers chains, ladders and cylinders.

`conserved_quantities` lists a minimal independent set of ITensors operator names, for example:
- `["Sz"]` for the XXZ chain;
- `["Nup", "Ndn"]` for the Hubbard chain;
- `["N"]` for spinless fermions.

It is used for three things:
- symmetry blocks in exact diagonalization;
- validating the sectors of [`Canonical`](@ref) ensembles (keys must be among these names);
- quantum-number conservation in the MPS methods (see [`qn_conserve_kwargs`](@ref)).
"""
abstract type AbstractModel end

"""
    nsites(model) -> Int

Number of physical sites `L` (required).
"""
function nsites end

"""
    sitetype(model) -> String

ITensors site type of the physical sites, e.g. `"S=1/2"`, `"S=1"`, `"Electron"`, `"Fermion"`
(required).
"""
function sitetype end

"""
    hamiltonian_terms(model) -> Vector{Term}

The Hamiltonian `H = Σ terms` on physical sites `1:nsites(model)` (required).
"""
function hamiltonian_terms end

"""
    conserved_quantities(model) -> Vector{String}

Names of local diagonal operators whose sum over all sites commutes with `H` (optional; default
none). Example: `["Nup", "Ndn"]`. Exact diagonalization checks this claim.
"""
conserved_quantities(::AbstractModel) = String[]

"""
    default_observables(model) -> Vector{Observable}

Observables measured by default besides the energy (optional).
"""
default_observables(::AbstractModel) = Observable[]

"""
    model_params(model) -> NamedTuple

Model parameters for output headers and metadata (optional).
"""
model_params(::AbstractModel) = (;)

"""
    model_name(model) -> String

Short model name for output headers (optional; default: the type name).
"""
model_name(m::AbstractModel) = string(nameof(typeof(m)))

"""
    lattice(model) -> AbstractLattice

The lattice of the model (optional; default: an open [`Chain`](@ref) of `nsites(model)` sites).
Methods use it for geometry only (e.g. real-space correlation functions); the Hamiltonian is
always `hamiltonian_terms(model)`.
"""
lattice(m::AbstractModel) = Chain(nsites(m))

"""
    describe(model) -> String

One-line description, e.g. `"HubbardChain(L=8, t=1.0, U=4.0, mu=0.0)"`.
"""
function describe(m::AbstractModel)
    p = (; L = nsites(m), model_params(m)...)
    return model_name(m) * "(" * join(("$k=$v" for (k, v) in pairs(p)), ", ") * ")"
end

Base.show(io::IO, m::AbstractModel) = print(io, describe(m))

"""
    hamiltonian(model, sites; sitemap = identity) -> MPO

The Hamiltonian as an MPO on the MPS `sites`, with physical site `j` at MPS site `sitemap(j)`.
"""
hamiltonian(m::AbstractModel, sites; sitemap = identity) =
    to_mpo(hamiltonian_terms(m), sites; sitemap)

"""
    GenericModel(sitetype, L, terms; conserved = String[], observables = Observable[],
                 name = "GenericModel", params = (;), lattice = nothing)

A model defined directly by its list of terms. Use it for quick experiments and tests, or to
wrap a Hamiltonian that has no dedicated type yet. `lattice` (an [`AbstractLattice`](@ref) with
`L` sites) only records the geometry; `nothing` means an open chain.

```julia
L = 6
terms = [Term(1.0, "Sz" => j, "Sz" => j + 1) for j in 1:L-1]
append!(terms, [Term(0.5, "S+" => j, "S-" => j + 1) for j in 1:L-1])
append!(terms, [Term(0.5, "S-" => j, "S+" => j + 1) for j in 1:L-1])
m = GenericModel("S=1/2", L, terms; conserved = ["Sz"], name = "Heisenberg")
```
"""
struct GenericModel <: AbstractModel
    name::String
    sitetype::String
    L::Int
    terms::Vector{Term}
    conserved::Vector{String}
    observables::Vector{Observable}
    params::NamedTuple
    lattice::Union{Nothing, AbstractLattice}
    function GenericModel(
            sitetype::AbstractString, L::Integer, terms::AbstractVector{Term};
            conserved = String[], observables = Observable[], name = "GenericModel", params = (;),
            lattice::Union{Nothing, AbstractLattice} = nothing
        )
        check_terms(terms, L)
        lattice === nothing || nsites(lattice) == L || throw(ArgumentError(
            "GenericModel: lattice $(describe(lattice)) has $(nsites(lattice)) sites, not L = $L"))
        return new(String(name), String(sitetype), Int(L), collect(terms), String.(conserved),
            collect(Observable, observables), params, lattice)
    end
end

nsites(m::GenericModel) = m.L
sitetype(m::GenericModel) = m.sitetype
hamiltonian_terms(m::GenericModel) = m.terms
conserved_quantities(m::GenericModel) = m.conserved
default_observables(m::GenericModel) = m.observables
model_params(m::GenericModel) = m.params
model_name(m::GenericModel) = m.name
lattice(m::GenericModel) = m.lattice === nothing ? Chain(m.L) : m.lattice

# Operators as lists of `Term`s.
#
# A `Term` is the single, method-independent representation of operators in this package:
# Hamiltonians, observables and Trotter windows are all `Vector{Term}`. Every method turns terms
# into what it needs (an `OpSum`/`MPO` for MPS methods, a sparse matrix for exact diagonalization)
# through the functions in this file and in `ed.jl`. This is what makes the code generic: a new
# model only has to list its terms, and a new method only has to consume them.

"""
    Term(coef, ops::Pair{String,Int}...)
    Term(coef, ops::Vector{Pair{String,Int}})

One term `coef * O₁(j₁) * O₂(j₂) * ⋯` of an operator. The `Oₖ` are ITensors local operator names
for the model's site type (`"Sz"`, `"S+"`, `"Cdagup"`, `"Nupdn"`, …), and the `jₖ` are
**physical** sites `1:L`. The product is taken in the order written (the rightmost operator acts
first), the same convention as `OpSum`.

Write fermionic operators (`"C"`, `"Cdag"`, `"Cup"`, `"Cdagdn"`, …) **without** Jordan–Wigner
strings. The strings are added automatically:
- by `OpSum` for the MPS methods, on every MPS site in between, including ancillas;
- by [`operator_matrix`](@ref) for exact diagonalization.

# Examples
```julia
Term(-1.0, "Cdagup" => 1, "Cup" => 2)   # -c†_{1↑} c_{2↑}
Term(0.5, "S+" => 3, "S-" => 4)         # ½ S⁺₃ S⁻₄
Term(4.0, "Nupdn" => 2)                 # 4 n_{2↑} n_{2↓}
```
"""
struct Term
    coef::ComplexF64
    ops::Vector{Pair{String, Int}}
    function Term(coef::Number, ops::Vector{Pair{String, Int}})
        isempty(ops) && throw(ArgumentError(
            "a Term needs at least one operator; use \"Id\" for a constant"))
        all(j -> j ≥ 1, last.(ops)) || throw(ArgumentError("sites must be ≥ 1, got $(last.(ops))"))
        return new(ComplexF64(coef), ops)
    end
end
Term(coef::Number, ops::Pair{<:AbstractString, <:Integer}...) =
    Term(coef, Pair{String, Int}[String(first(o)) => Int(last(o)) for o in ops])
Term(coef::Number, ops::AbstractVector{<:Pair}) =
    Term(coef, Pair{String, Int}[String(first(o)) => Int(last(o)) for o in ops])

"""
    coefficient(t::Term)

Coefficient of `t`. Returns a `Float64` when it is real and a `ComplexF64` otherwise.
"""
coefficient(t::Term) = isreal(t.coef) ? real(t.coef) : t.coef

"""
    operators(t::Term) -> Vector{Pair{String,Int}}

The `opname => site` factors of `t`, in product order.
"""
operators(t::Term) = t.ops

"""
    support(t::Term) -> Vector{Int}

Sorted, distinct physical sites on which `t` acts.
"""
support(t::Term) = sort!(unique(last.(t.ops)))

Base.:*(a::Number, t::Term) = Term(a * t.coef, t.ops)
Base.:*(t::Term, a::Number) = a * t
Base.:-(t::Term) = Term(-t.coef, t.ops)

function Base.show(io::IO, t::Term)
    c = coefficient(t)
    print(io, c isa Real ? @sprintf("%+.6g", c) : "($c)")
    for (name, j) in t.ops
        print(io, " ", name, "(", j, ")")
    end
end

Base.:(==)(a::Term, b::Term) = a.coef == b.coef && a.ops == b.ops
Base.hash(t::Term, h::UInt) = hash(t.ops, hash(t.coef, h))

"""
    max_site(terms) -> Int

Largest physical site that appears in `terms`.
"""
max_site(terms::AbstractVector{Term}) = maximum(j for t in terms for (_, j) in t.ops; init = 0)

"""
    check_terms(terms, L)

Throw an `ArgumentError` if a term acts outside the physical sites `1:L`.
"""
function check_terms(terms::AbstractVector{Term}, L::Integer)
    for t in terms, (_, j) in t.ops
        1 ≤ j ≤ L || throw(ArgumentError("term $t acts on site $j outside 1:$L"))
    end
    return nothing
end

"""
    to_opsum(terms; sitemap = identity) -> OpSum

Convert `terms` to an ITensors `OpSum`. Physical site `j` becomes MPS site `sitemap(j)`, e.g.
`j -> 2j - 1` for the interleaved ancilla layout of purification (see [`AncillaLayout`](@ref)).
`MPO(to_opsum(terms; sitemap), sites)` then gives the operator on all MPS sites. Sites not hit
by `sitemap` get identities, or Jordan–Wigner strings where a fermionic term passes over them.
"""
function to_opsum(terms::AbstractVector{Term}; sitemap = identity)
    os = OpSum()
    for t in terms
        args = Any[coefficient(t)]
        for (name, j) in t.ops
            push!(args, name, sitemap(j))
        end
        os += Tuple(args)
    end
    return os
end

"""
    to_mpo(terms, sites; sitemap = identity) -> MPO

`MPO(to_opsum(terms; sitemap), sites)`.
"""
to_mpo(terms::AbstractVector{Term}, sites::AbstractVector{<:Index}; sitemap = identity) =
    MPO(to_opsum(terms; sitemap), sites)

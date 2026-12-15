# Statistical ensembles: `GrandCanonical` (trace over all states) and `Canonical` (trace over
# the states with fixed totals of conserved charges, e.g. Sᶻ_tot = 0). Each method decides how to
# restrict itself to a sector (QN-conserving MPS, symmetry blocks in ED, …); all of them first
# validate the model–ensemble pair with `check_ensemble`.

"""
    AbstractEnsemble

Supertype of statistical ensembles: [`GrandCanonical`](@ref) and [`Canonical`](@ref).
"""
abstract type AbstractEnsemble end

"""
    GrandCanonical()

Trace over the full Hilbert space: `Z = Tr e^{-βH}`. A chemical potential or magnetic field is
part of the model's Hamiltonian (e.g. the `-μ N` term), not of the ensemble.
"""
struct GrandCanonical <: AbstractEnsemble end

"""
    Canonical(; quantity = value, ...)
    Canonical(sector::NamedTuple)

Trace over one symmetry sector: `Z = Tr(Π e^{-βH})`, where `Π` projects onto the states with
`Σⱼ Q_j = value` for each `quantity = value`.

- Each `quantity` must be one of the model's [`conserved_quantities`](@ref), i.e. an ITensors
  operator name such as `"Sz"`, `"Nup"`, `"Ndn"` or `"N"`.
- Values are totals over the chain, e.g. `Canonical(Sz = 0)` for spins (`Sz = 1/2` for an odd
  number of spin-1/2 sites) and `Canonical(Nup = 4, Ndn = 4)` for electrons.
"""
struct Canonical{NT <: NamedTuple} <: AbstractEnsemble
    sector::NT
end
Canonical(; kwargs...) = Canonical(NamedTuple(kwargs))

"""
    sector(ensemble) -> NamedTuple

Sector of a `Canonical` ensemble; the empty `(;)` for `GrandCanonical`.
"""
sector(e::Canonical) = e.sector
sector(::GrandCanonical) = (;)

describe(::GrandCanonical) = "grand canonical"
describe(e::Canonical) = "canonical " * join(("$k=$v" for (k, v) in pairs(e.sector)), " ")
Base.show(io::IO, e::AbstractEnsemble) = print(io, describe(e))

"""
    check_ensemble(model, ensemble)

Throw an `ArgumentError` unless every sector quantity is conserved by `model` and the sector
contains at least one state.
"""
check_ensemble(::AbstractModel, ::GrandCanonical) = nothing
function check_ensemble(model::AbstractModel, e::Canonical)
    cq = conserved_quantities(model)
    for k in keys(e.sector)
        string(k) in cq || throw(ArgumentError(
            "sector quantity $k is not conserved by $(model_name(model)); conserved: $(cq)"))
    end
    sector_dimension(sitetype(model), nsites(model), e) > 0 || throw(ArgumentError(
        "the sector $(describe(e)) of $(nsites(model)) $(sitetype(model)) sites is empty"))
    return nothing
end

# The benchmark cases of DESIGN.md §4 as data, plus a family of cylinders of growing width.
#
#     case = benchmark_case("B5")
#     case.model, case.ensemble, case.betas, case.reference
#
# `reference` says where exact data come from:
#   :ED             exact diagonalization: data/reference/<id>.dat, or ExactDiag in the harness
#   :file           too large for the harness's ExactDiag: data/reference/<id>.dat only (B3 full
#                   ED; W3, W4 FTLM with error bars, see data/reference/README.md)
#   :free_fermions  free_fermion_thermodynamics (exact for U = 0, any size)
#   :cross_method   no exact data: the methods are compared with each other
# `known` holds values quoted in DESIGN.md; the harness checks the reference against them.

"""
    BenchmarkCase

One benchmark: a model on a lattice, an ensemble, the β grid and where the reference comes
from. Fields `id`, `title`, `model`, `ensemble`, `betas`, `reference`, `known`
(column → values at `known_betas`), `known_betas`."""
struct BenchmarkCase
    id::String
    title::String
    model::AbstractModel
    ensemble::AbstractEnsemble
    betas::Vector{Float64}
    reference::Symbol
    known::Dict{String, Vector{Float64}}
    known_betas::Vector{Float64}
end
BenchmarkCase(id, title, model, ensemble, reference; betas = DEFAULT_BETAS,
    known = Dict{String, Vector{Float64}}(), known_betas = Float64[]) =
    BenchmarkCase(id, title, model, ensemble, collect(Float64, betas), reference, known, known_betas)

const DEFAULT_BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
const WIDTH_LX = 6                       # length of the width family W1–W4
const WIDTH_BETAS = [0.5, 1.0, 2.0, 4.0]

"""    benchmark_cases() -> Vector{BenchmarkCase}

B1–B9 of DESIGN.md §4 (B8 split into B8 = grand canonical and B8c = canonical) and the width
family W1–W4: Heisenberg on 6 × Ly (Ly = 1 is the chain), `Sz = 0`; reference: full ED for
Ly ≤ 2, FTLM with error bars for Ly = 3, 4 (data/reference/W3.dat, W4.dat)."""
function benchmark_cases()
    cases = [
        BenchmarkCase("B1", "Heisenberg chain L=12, Sz=0",
            Heisenberg(Chain(12)), Canonical(Sz = 0), :ED),
        BenchmarkCase("B2", "Heisenberg 4x3 cylinder, Sz=0",
            Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0), :ED),
        BenchmarkCase("B3", "J1-J2 Heisenberg (J2=0.5) 4x4 cylinder, Sz=0",
            Heisenberg(Cylinder(4, 4); J2 = 0.5), Canonical(Sz = 0), :file),
        BenchmarkCase("B4", "transverse-field Ising chain L=12, hx=0.5",
            TransverseFieldIsing(Chain(12); hx = 0.5), GrandCanonical(), :ED),
        BenchmarkCase("B5", "Hubbard chain L=8, U=4, Nup=Ndn=4",
            Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4), :ED;
            known = Dict("energy" => [-0.87527533, -1.23757272, -1.43022902, -1.50715391, -1.52606740]),
            known_betas = [0.5, 1.0, 2.0, 4.0, 8.0]),
        BenchmarkCase("B6", "Hubbard 4x2 ladder, U=4, Nup=Ndn=4",
            Hubbard(Cylinder(4, 2); U = 4.0), Canonical(Nup = 4, Ndn = 4), :ED),
        BenchmarkCase("B7", "spinless fermions 4x3 cylinder, V=2, N=6",
            SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6), :ED),
        BenchmarkCase("B8", "free Hubbard (U=0) 8x4 cylinder, grand canonical",
            Hubbard(Cylinder(8, 4); U = 0.0), GrandCanonical(), :free_fermions),
        BenchmarkCase("B8c", "free Hubbard (U=0) 8x4 cylinder, Nup=Ndn=16",
            Hubbard(Cylinder(8, 4); U = 0.0), Canonical(Nup = 16, Ndn = 16), :free_fermions),
        BenchmarkCase("B9", "Heisenberg chain L=32, Sz=0",
            Heisenberg(Chain(32)), Canonical(Sz = 0), :cross_method),
    ]
    for Ly in 1:4
        lat = Ly == 1 ? Chain(WIDTH_LX) : Cylinder(WIDTH_LX, Ly)
        push!(cases, BenchmarkCase("W$Ly", "Heisenberg $(WIDTH_LX)x$Ly " * (Ly == 1 ? "chain" : Ly == 2 ? "ladder" : "cylinder") * ", Sz=0",
            Heisenberg(lat), Canonical(Sz = 0), Ly ≤ 2 ? :ED : :file; betas = WIDTH_BETAS))
    end
    return cases
end

"""    benchmark_case(id) -> BenchmarkCase"""
function benchmark_case(id::AbstractString)
    for c in benchmark_cases()
        lowercase(c.id) == lowercase(id) && return c
    end
    throw(ArgumentError("unknown case \"$id\"; known: " * join((c.id for c in benchmark_cases()), ", ")))
end

"""    case_width(case) -> Int

Circumference `Ly` of the case's lattice (1 for a chain)."""
case_width(c::BenchmarkCase) = (lat = lattice(c.model); lat isa Cylinder ? lat.Ly : 1)

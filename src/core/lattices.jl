# Lattices: where the physical sites sit in space, which pairs of sites are bonds, and in which
# order the sites appear along the MPS.
#
# Site j of a lattice is the j-th site of the MPS ("MPS path"). A lattice model (Heisenberg,
# Hubbard, …) builds its Hamiltonian from the bond lists `lattice_bonds(lat, :nn)` and
# `lattice_bonds(lat, :nnn)`, so the same model code runs on every lattice. The lattice fixes how
# far apart two coupled sites are along the MPS (`bond_range`), and that sets the cost of the MPS
# methods:
#
#   lattice           nn bonds along the MPS                 typical use
#   Chain(L)          range 1 (range L-1 for the periodic     1D chains
#                     wrap bond)
#   Cylinder(Lx, Ly)  range 1 (around), Ly (along),           quasi-1D: ladders (Ly = 2) and
#                     Ly - 1 (wrap around the circumference)   cylinders (Ly ≥ 3)
#
# Bonds are ITensorMPS `LatticeBond`s: sites `s1 < s2`, coordinates `(x1, y1)`, `(x2, y2)`, and the
# bond kind in `type` ("nn", "nnn"; cylinders refine nearest neighbours into "nn_x" along the
# cylinder and "nn_y" around it). Each pair of sites appears at most once per kind: periodic
# images that would connect the same pair twice (e.g. a circumference Ly = 2) are not doubled.
#
# Adding a lattice (triangular or honeycomb cylinder, ladder with different rungs, …): subtype
# `AbstractLattice` and implement `nsites`, `lattice_bonds(lat, kind::Symbol)`, `bond_kinds` and
# `site_coordinates`. Every lattice model and every method then works on it unchanged.

"""
    AbstractLattice

Supertype of lattices. A lattice numbers its sites `1:nsites(lat)` in MPS order and lists its
bonds. Interface:

| function                         | returns                                                    |
|:-------------------------------- |:---------------------------------------------------------- |
| `nsites(lat)`                    | number of sites                                            |
| `lattice_bonds(lat, kind = :nn)` | `Vector{LatticeBond}` of one kind, `s1 < s2`, sorted, unique |
| `bond_kinds(lat)`                | the kinds `lattice_bonds` accepts, e.g. `(:nn, :nnn)`      |
| `site_coordinates(lat)`          | `Vector{NTuple{2,Float64}}`: position `(x, y)` of each site |

Derived: [`bond_range`](@ref), [`coordination`](@ref).

Built in: [`Chain`](@ref) and [`Cylinder`](@ref).
"""
abstract type AbstractLattice end

"""
    lattice_bonds(lat, kind::Symbol = :nn) -> Vector{LatticeBond}

The bonds of one `kind` (see [`bond_kinds`](@ref)): `:nn` nearest neighbours, `:nnn` next-nearest
neighbours. Each bond `b` has sites `b.s1 < b.s2`, coordinates `(b.x1, b.y1)`, `(b.x2, b.y2)`
and its kind in `b.type`. Bonds are sorted by `(s1, s2)`; each pair of sites appears once.
"""
function lattice_bonds end

"""
    bond_kinds(lat) -> Tuple of Symbols

The bond kinds that [`lattice_bonds`](@ref) accepts for this lattice.
"""
function bond_kinds end

"""
    site_coordinates(lat) -> Vector{NTuple{2,Float64}}

Real-space position `(x, y)` of every site, in MPS order.
"""
function site_coordinates end

"""
    bond_range(lat, kind = :nn) -> Int

Largest MPS distance `s2 - s1` of a bond of this kind (0 if there is none). A bond of range `r`
couples MPS sites `r` apart: a Trotter gate on it spans `r + 1` sites (`2r + 1` with
purification ancillas), while an MPO handles any range at a cost that grows with the number of
bonds crossing each MPS cut.
"""
function bond_range(lat::AbstractLattice, kind::Symbol = :nn)
    bs = lattice_bonds(lat, kind)
    return isempty(bs) ? 0 : maximum(b -> b.s2 - b.s1, bs)
end

"""
    coordination(lat, kind = :nn) -> Vector{Int}

Number of bonds of this kind at every site (4 in the bulk of a cylinder with `Ly ≥ 3`).
"""
function coordination(lat::AbstractLattice, kind::Symbol = :nn)
    z = zeros(Int, nsites(lat))
    for b in lattice_bonds(lat, kind)
        z[b.s1] += 1
        z[b.s2] += 1
    end
    return z
end

Base.show(io::IO, lat::AbstractLattice) = print(io, describe(lat))

# Bond list from (site, site) pairs: orders each pair, drops self-pairs and duplicates (periodic
# images of the same pair), attaches coordinates and the kind label, sorts by (s1, s2).
function _make_bonds(pairs, coords::AbstractVector{NTuple{2, Float64}}, label::AbstractString)
    seen = Set{Tuple{Int, Int}}()
    bonds = LatticeBond[]
    for (i, j) in pairs
        i == j && continue
        a, b = minmax(i, j)
        (a, b) in seen && continue
        push!(seen, (a, b))
        (x1, y1), (x2, y2) = coords[a], coords[b]
        push!(bonds, LatticeBond(a, b, x1, y1, x2, y2, String(label)))
    end
    return sort!(bonds; by = b -> (b.s1, b.s2))
end

function _unknown_kind(lat::AbstractLattice, kind::Symbol)
    return ArgumentError("$(describe(lat)) has no bond kind :$kind; available: $(bond_kinds(lat))")
end

# ---------------------------------------------------------------------------------------------
# Chain
# ---------------------------------------------------------------------------------------------

"""
    Chain(L; periodic = false)

A chain of `L ≥ 2` sites at positions `(j, 0)`, numbered `j = 1…L` along the MPS.

- `:nn` bonds `(j, j+1)`, `:nnn` bonds `(j, j+2)`.
- `periodic = true` (needs `L ≥ 3`) adds the wrap bonds `(L, 1)` and, for `:nnn` (needs `L ≥ 5`),
  `(L-1, 1)` and `(L, 2)`. The wrap bonds have range `L-1` and `L-2` along the MPS, so with TEBD
  their gates span the whole chain; use an MPO-based evolver (`TDVP()`) for periodic chains.

```julia
lattice_bonds(Chain(4))                    # (1,2), (2,3), (3,4)
lattice_bonds(Chain(4; periodic = true))   # (1,2), (1,4), (2,3), (3,4)
```
"""
struct Chain <: AbstractLattice
    L::Int
    periodic::Bool
    function Chain(L::Integer; periodic::Bool = false)
        L ≥ 2 || throw(ArgumentError("a Chain needs L ≥ 2 sites, got L = $L"))
        periodic && L < 3 && throw(ArgumentError("a periodic Chain needs L ≥ 3, got L = $L"))
        return new(Int(L), periodic)
    end
end

nsites(c::Chain) = c.L
bond_kinds(::Chain) = (:nn, :nnn)
site_coordinates(c::Chain) = [(Float64(j), 0.0) for j in 1:c.L]
describe(c::Chain) = c.periodic ? "Chain(L=$(c.L), periodic)" : "Chain(L=$(c.L))"

function lattice_bonds(c::Chain, kind::Symbol = :nn)
    r = kind === :nn ? 1 : kind === :nnn ? 2 : throw(_unknown_kind(c, kind))
    L = c.L
    pairs = [(j, j + r) for j in 1:(L - r)]
    if c.periodic
        kind === :nnn && L < 5 && throw(ArgumentError(
            "next-nearest neighbours of a periodic chain need L ≥ 5, got L = $L"))
        append!(pairs, [(j, j + r - L) for j in (L - r + 1):L])
    end
    return _make_bonds(pairs, site_coordinates(c), string(kind))
end

# ---------------------------------------------------------------------------------------------
# Cylinder (square lattice, open along x, periodic around y)
# ---------------------------------------------------------------------------------------------

"""
    Cylinder(Lx, Ly; periodic_y = true)

Square lattice of `Lx × Ly` sites: length `Lx ≥ 1` along the open direction `x`, circumference
`Ly ≥ 2` around the periodic direction `y`. Site `(x, y)` is MPS site

    j = (x - 1) * Ly + y        (column by column, y fastest; see `site_index`, `site_xy`)

Bonds:
- `:nn_x` along the cylinder, `(x, y)–(x+1, y)`: MPS range `Ly`;
- `:nn_y` around it, `(x, y)–(x, y+1)` and, if periodic, the wrap `(x, Ly)–(x, 1)`: range 1 and
  `Ly - 1`;
- `:nn` = `:nn_x` ∪ `:nn_y`, the nearest neighbours (coordination 4 in the bulk for `Ly ≥ 3`);
- `:nnn` the diagonals `(x, y)–(x+1, y±1)` (y wrapped around if periodic).

`Ly = 2` is the two-leg ladder: `periodic_y` is then ignored, because the wrap bond would
duplicate the rung. `periodic_y = false` with `Ly ≥ 3` gives an open strip.

```julia
lat = Cylinder(4, 3)                 # 12 sites, 9 + 12 nearest-neighbour bonds
lattice_bonds(lat, :nn_y)            # the 3-site rings around the cylinder
bond_range(lat)                      # 3 = Ly
Heisenberg(lat; J2 = 0.5)            # J1-J2 model on the cylinder
```
"""
struct Cylinder <: AbstractLattice
    Lx::Int
    Ly::Int
    periodic_y::Bool
    function Cylinder(Lx::Integer, Ly::Integer; periodic_y::Bool = true)
        Lx ≥ 1 || throw(ArgumentError("a Cylinder needs Lx ≥ 1, got Lx = $Lx"))
        Ly ≥ 2 ||
            throw(ArgumentError("a Cylinder needs Ly ≥ 2 (use Chain for Ly = 1), got Ly = $Ly"))
        Lx * Ly ≥ 2 || throw(ArgumentError("a Cylinder needs at least 2 sites"))
        return new(Int(Lx), Int(Ly), periodic_y && Ly ≥ 3)
    end
end

nsites(c::Cylinder) = c.Lx * c.Ly
bond_kinds(::Cylinder) = (:nn, :nnn, :nn_x, :nn_y)
function describe(c::Cylinder)
    c.Ly == 2 && return "Ladder(Lx=$(c.Lx), Ly=2)"
    return c.periodic_y ? "Cylinder(Lx=$(c.Lx), Ly=$(c.Ly))" :
        "Strip(Lx=$(c.Lx), Ly=$(c.Ly), open y)"
end

"""
    site_index(c::Cylinder, x, y) -> Int

MPS site of the lattice site `(x, y)`, `j = (x - 1) Ly + y`. `y` is taken modulo `Ly` if the
cylinder is periodic.
"""
function site_index(c::Cylinder, x::Integer, y::Integer)
    c.periodic_y && (y = mod1(y, c.Ly))
    (1 ≤ x ≤ c.Lx && 1 ≤ y ≤ c.Ly) || throw(BoundsError(c, (x, y)))
    return (x - 1) * c.Ly + y
end

"""
    site_xy(c::Cylinder, j) -> (x, y)

Lattice coordinates of MPS site `j` (inverse of [`site_index`](@ref)).
"""
site_xy(c::Cylinder, j::Integer) = (div(j - 1, c.Ly) + 1, mod(j - 1, c.Ly) + 1)

site_coordinates(c::Cylinder) = [Float64.(site_xy(c, j)) for j in 1:nsites(c)]

function lattice_bonds(c::Cylinder, kind::Symbol = :nn)
    coords = site_coordinates(c)
    Lx, Ly = c.Lx, c.Ly
    # y neighbour of y at offset dy, or nothing if it falls off an open edge
    yshift(y, dy) = c.periodic_y ? mod1(y + dy, Ly) : (1 ≤ y + dy ≤ Ly ? y + dy : nothing)
    if kind === :nn_x
        pairs = [(site_index(c, x, y), site_index(c, x + 1, y)) for x in 1:(Lx - 1) for y in 1:Ly]
    elseif kind === :nn_y
        pairs = Tuple{Int, Int}[]
        for x in 1:Lx, y in 1:Ly
            y2 = yshift(y, 1)
            y2 === nothing || push!(pairs, (site_index(c, x, y), site_index(c, x, y2)))
        end
    elseif kind === :nn
        return sort!(vcat(lattice_bonds(c, :nn_x), lattice_bonds(c, :nn_y)); by = b -> (b.s1, b.s2))
    elseif kind === :nnn
        pairs = Tuple{Int, Int}[]
        for x in 1:(Lx - 1), y in 1:Ly, dy in (1, -1)
            y2 = yshift(y, dy)
            y2 === nothing || push!(pairs, (site_index(c, x, y), site_index(c, x + 1, y2)))
        end
    else
        throw(_unknown_kind(c, kind))
    end
    return _make_bonds(pairs, coords, string(kind))
end

# ---------------------------------------------------------------------------------------------
# Helpers for models defined on a lattice
# ---------------------------------------------------------------------------------------------

# Output names of lattice models: on an open or periodic chain they keep the chain names
# ("HeisenbergChain(L=10, J=1.0, …)"); on other lattices the lattice is listed
# ("Heisenberg(L=12, lattice=Cylinder(Lx=4, Ly=3), J=1.0, …)").
_lattice_model_name(base::AbstractString, lat::AbstractLattice) =
    lat isa Chain ? base * "Chain" : String(base)
_lattice_params(c::Chain) = c.periodic ? (periodic = true,) : (;)
_lattice_params(lat::AbstractLattice) = (lattice = describe(lat),)

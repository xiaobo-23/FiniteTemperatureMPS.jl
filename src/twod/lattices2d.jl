# Lattices beyond the square cylinder: triangular and honeycomb cylinders, and a generic lattice
# defined by site coordinates and bond lists.
#
# Every lattice here implements the `AbstractLattice` interface of src/core/lattices.jl
# (`nsites`, `lattice_bonds`, `bond_kinds`, `site_coordinates`, `describe`), so every lattice
# model (Heisenberg, TransverseFieldIsing, Hubbard, SpinlessFermions, …) and every method runs on
# them unchanged:
#
#     Heisenberg(TriangularCylinder(6, 3))          # J1 model on a YC3 triangular cylinder
#     Hubbard(HoneycombCylinder(4, 4); U = 4.0)     # honeycomb Hubbard model, 16 sites
#
# Like `Cylinder`, the cylinders are open along x (length Lx) and periodic around y
# (circumference Ly), and they number the sites column by column (MPS site j = (x-1) Ly + y).
# Column-by-column ordering cuts Ly + O(1) bonds at every MPS cut, the minimum for a cylinder
# (see `cut_bonds` in ordering.jl); the price is a bond range ≈ Ly along the MPS. That range is
# what makes plain TEBD expensive on wide cylinders and what `SwapTEBD` (src/core/swaptebd.jl)
# and `TDVP()` avoid.
#
# `GenericLattice` takes any list of coordinates and bonds; it is also what `reorder` (a new MPS
# ordering of an existing lattice) returns.

# ---------------------------------------------------------------------------------------------
# Triangular cylinder
# ---------------------------------------------------------------------------------------------

"""
    TriangularCylinder(Lx, Ly; periodic_y = true)

Triangular lattice on a cylinder: `Lx ≥ 1` columns along the open direction `x`, `Ly ≥ 2` sites
around the periodic direction `y` ("YC" orientation: one of the three bond directions runs around
the circumference). It is the square [`Cylinder`](@ref) plus one diagonal `(x, y)–(x+1, y+1)` per
plaquette; site `(x, y)` is MPS site

    j = (x - 1) * Ly + y        (column by column, y fastest; see `site_index`, `site_xy`)

Lattice coordinates, sketched for `Lx = 3`, `Ly = 3`:

```
    y=3   3 ─── 6 ─── 9        periodic in y: wrap bonds 3–1, 6–4, 9–7 (around the
          │   ╱ │   ╱ │        cylinder) and wrap diagonals 3–4, 6–7
    y=2   2 ─── 5 ─── 8
          │   ╱ │   ╱ │
    y=1   1 ─── 4 ─── 7
         x=1   x=2   x=3
```

In real space (bond length 1) the sketch is sheared: site `(x, y)` sits at
`(x - 1) a₁ + (y - 1) a₂` with `a₁ = (√3/2, -1/2)` and `a₂ = (0, 1)` (`site_coordinates`), so
that all six neighbours are at distance 1.

Bond kinds (MPS ranges in brackets):
- `:nn_y` around the cylinder, `(x, y)–(x, y+1)` and, if periodic, the wrap `(x, Ly)–(x, 1)`
  [1, and `Ly - 1`];
- `:nn_x` along the cylinder, `(x, y)–(x+1, y)` [`Ly`];
- `:nn_d` the diagonals `(x, y)–(x+1, y+1)` (`y + 1` wrapped if periodic) [`Ly + 1`, and 1];
- `:nn` = `:nn_x` ∪ `:nn_y` ∪ `:nn_d`: coordination 6 in the bulk (for `Ly ≥ 3`);
- `:nnn` next-nearest neighbours (distance √3): `(x, y)–(x+2, y+1)`, `(x+1, y+2)`, `(x+1, y-1)`.

Boundary conditions: `Ly = 2` is the zigzag (triangular) ladder, open in `y` (a wrap would
double the rungs). `periodic_y = false` with `Ly ≥ 3` gives an open strip. As everywhere in
this package, a pair of sites is listed at most once per kind: for `Ly = 3` the next-nearest
neighbours `(x+1, y+2)` and `(x+1, y-1)` are the same site, and that pair counts once.

```julia
lat = TriangularCylinder(6, 3)        # 18 sites, 3·6·3 - 2·3 = 48 nearest-neighbour bonds
coordination(lat)                     # 6 in the bulk, 4 on the two open edges
bond_range(lat)                       # Ly + 1 = 4
Heisenberg(lat; J2 = 0.1)             # J1-J2 model
```
"""
struct TriangularCylinder <: AbstractLattice
    Lx::Int
    Ly::Int
    periodic_y::Bool
    function TriangularCylinder(Lx::Integer, Ly::Integer; periodic_y::Bool = true)
        Lx ≥ 1 || throw(ArgumentError("a TriangularCylinder needs Lx ≥ 1, got Lx = $Lx"))
        Ly ≥ 2 || throw(ArgumentError(
            "a TriangularCylinder needs Ly ≥ 2 (use Chain for Ly = 1), got Ly = $Ly"))
        return new(Int(Lx), Int(Ly), periodic_y && Ly ≥ 3)
    end
end

nsites(c::TriangularCylinder) = c.Lx * c.Ly
bond_kinds(::TriangularCylinder) = (:nn, :nnn, :nn_x, :nn_y, :nn_d)
function describe(c::TriangularCylinder)
    c.Ly == 2 && return "TriangularLadder(Lx=$(c.Lx), Ly=2)"
    return c.periodic_y ? "TriangularCylinder(Lx=$(c.Lx), Ly=$(c.Ly))" :
        "TriangularStrip(Lx=$(c.Lx), Ly=$(c.Ly), open y)"
end

# ---------------------------------------------------------------------------------------------
# Honeycomb cylinder
# ---------------------------------------------------------------------------------------------

"""
    HoneycombCylinder(Lx, Ly; periodic_y = true)

Honeycomb lattice on a cylinder made of `Lx ≥ 1` zigzag chains ("columns") of `Ly ≥ 2` sites
each. Each column runs around the periodic direction `y`; neighbouring columns are joined by
horizontal bonds, so the two open ends of the cylinder are zigzag edges. A ring of `Ly` sites
holds `Ly/2` unit cells: periodic `y` needs an even `Ly ≥ 4`. Site `(x, y)` is MPS site

    j = (x - 1) * Ly + y        (column by column, y fastest; see `site_index`, `site_xy`)

Real space (bond length 1), sketched for `Lx = 3`, `Ly = 4`:

```
    y=4   4              8 ────── 12
           ╲            ╱            ╲
    y=3     3 ────── 7                11       periodic in y: wrap bonds
           ╱            ╲            ╱         4–1, 8–5, 12–9
    y=2   2              6 ────── 10
           ╲            ╱            ╲
    y=1     1 ────── 5                9
```

Site `(x, y)` sits at `X = 3(x-1)/2 + (x + y even ? 1/2 : 0)`, `Y = (y - 1)√3/2`.

Bond kinds (MPS ranges in brackets):
- `:nn_y` the zigzag bonds of a column, `(x, y)–(x, y+1)` and, if periodic, `(x, Ly)–(x, 1)`
  [1, and `Ly - 1`];
- `:nn_x` the horizontal bonds `(x, y)–(x+1, y)` for even `x + y` [`Ly`];
- `:nn` = `:nn_x` ∪ `:nn_y`: coordination 3 in the bulk, 2 at the zigzag edges;
- `:nnn` next-nearest neighbours (distance √3, same sublattice): `(x, y)–(x, y+2)` and
  `(x, y)–(x+1, y±1)`.

The lattice is bipartite: the sublattice of site `(x, y)` is `iseven(x + y)` (the sites with a
horizontal bond to the right). `Ly = 2` (two-site columns) is open in `y`, which makes the
lattice a single open chain (2–1–3–4–6–5–7–8…: every site has coordination ≤ 2);
`periodic_y = false` gives a strip with armchair edges at `y = 1` and `y = Ly`.

```julia
lat = HoneycombCylinder(4, 4)         # 16 sites, 16 + 6 = 22 nearest-neighbour bonds
coordination(lat)                     # 3 in the bulk, 2 on the zigzag edges
Hubbard(lat; U = 4.0)                 # honeycomb Hubbard model
```
"""
struct HoneycombCylinder <: AbstractLattice
    Lx::Int
    Ly::Int
    periodic_y::Bool
    function HoneycombCylinder(Lx::Integer, Ly::Integer; periodic_y::Bool = true)
        Lx ≥ 1 || throw(ArgumentError("a HoneycombCylinder needs Lx ≥ 1, got Lx = $Lx"))
        Ly ≥ 2 || throw(ArgumentError("a HoneycombCylinder needs Ly ≥ 2, got Ly = $Ly"))
        periodic = periodic_y && Ly ≥ 3
        periodic && isodd(Ly) && throw(ArgumentError(
            "a periodic HoneycombCylinder needs an even Ly (Ly/2 unit cells around), " *
                "got Ly = $Ly; use periodic_y = false for an open strip"))
        return new(Int(Lx), Int(Ly), periodic)
    end
end

nsites(c::HoneycombCylinder) = c.Lx * c.Ly
bond_kinds(::HoneycombCylinder) = (:nn, :nnn, :nn_x, :nn_y)
function describe(c::HoneycombCylinder)
    return c.periodic_y ? "HoneycombCylinder(Lx=$(c.Lx), Ly=$(c.Ly))" :
        "HoneycombStrip(Lx=$(c.Lx), Ly=$(c.Ly), open y)"
end

# ---------------------------------------------------------------------------------------------
# Shared code of the column-by-column cylinders
# ---------------------------------------------------------------------------------------------

const _ColumnLattice = Union{TriangularCylinder, HoneycombCylinder}

function site_index(c::_ColumnLattice, x::Integer, y::Integer)
    c.periodic_y && (y = mod1(y, c.Ly))
    (1 ≤ x ≤ c.Lx && 1 ≤ y ≤ c.Ly) || throw(BoundsError(c, (x, y)))
    return (x - 1) * c.Ly + y
end

site_xy(c::_ColumnLattice, j::Integer) = (div(j - 1, c.Ly) + 1, mod(j - 1, c.Ly) + 1)

function site_coordinates(c::TriangularCylinder)
    return [((x - 1) * sqrt(3) / 2, (y - 1) - (x - 1) / 2)
        for j in 1:nsites(c) for (x, y) in (site_xy(c, j),)]
end

function site_coordinates(c::HoneycombCylinder)
    return [(1.5 * (x - 1) + (iseven(x + y) ? 0.5 : 0.0), (y - 1) * sqrt(3) / 2)
        for j in 1:nsites(c) for (x, y) in (site_xy(c, j),)]
end

# Site pairs (x, y)–(x + dx, y + dy) for every (dx, dy) in `offsets`, with dx ≥ 0. Pairs that
# leave the lattice (open ends in x, open edges in y) are dropped; y wraps if periodic.
# `keep(x, y)` selects the starting sites.
function _offset_pairs(c::_ColumnLattice, offsets; keep = (x, y) -> true)
    pairs = Tuple{Int, Int}[]
    for x in 1:c.Lx, y in 1:c.Ly, (dx, dy) in offsets
        keep(x, y) || continue
        x2, y2 = x + dx, y + dy
        1 ≤ x2 ≤ c.Lx || continue
        c.periodic_y || 1 ≤ y2 ≤ c.Ly || continue
        push!(pairs, (site_index(c, x, y), site_index(c, x2, y2)))
    end
    return pairs
end

_sorted_union(bonds...) = sort!(vcat(bonds...); by = b -> (b.s1, b.s2))

function lattice_bonds(c::TriangularCylinder, kind::Symbol = :nn)
    kind === :nn && return _sorted_union(
        lattice_bonds(c, :nn_x), lattice_bonds(c, :nn_y), lattice_bonds(c, :nn_d)
    )
    offsets = kind === :nn_x ? ((1, 0),) :
        kind === :nn_y ? ((0, 1),) :
        kind === :nn_d ? ((1, 1),) :
        kind === :nnn ? ((2, 1), (1, 2), (1, -1)) : throw(_unknown_kind(c, kind))
    return _make_bonds(_offset_pairs(c, offsets), site_coordinates(c), string(kind))
end

function lattice_bonds(c::HoneycombCylinder, kind::Symbol = :nn)
    kind === :nn && return _sorted_union(lattice_bonds(c, :nn_x), lattice_bonds(c, :nn_y))
    pairs = kind === :nn_x ? _offset_pairs(c, ((1, 0),); keep = (x, y) -> iseven(x + y)) :
        kind === :nn_y ? _offset_pairs(c, ((0, 1),)) :
        kind === :nnn ? _offset_pairs(c, ((0, 2), (1, 1), (1, -1))) : throw(_unknown_kind(c, kind))
    return _make_bonds(pairs, site_coordinates(c), string(kind))
end

# ---------------------------------------------------------------------------------------------
# Generic lattice
# ---------------------------------------------------------------------------------------------

"""
    GenericLattice(coords; nn = pairs, [kind = pairs, …], name = "GenericLattice")

A lattice given by the positions `coords[j] = (x, y)` of its sites, in MPS order, and one list
of site pairs `(i, j)` per bond kind (keywords; `nn` is required since every lattice model uses
it). Pairs are ordered, deduplicated and sorted as for the built-in lattices; a pair may also be
given as a `LatticeBond`, whose `type` label is kept.

Use it for clusters and geometries without a dedicated type (kagome strips, open flakes,
lattices with impurities); [`reorder`](@ref) returns one, too.

```julia
# a 4-site ring with a diagonal: nearest neighbours around, the diagonal as kind :d
lat = GenericLattice([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
                     nn = [(1, 2), (2, 3), (3, 4), (4, 1)], d = [(1, 3)], name = "plaquette")
lattice_bonds(lat, :d)     # one bond (1, 3) of type "d"
```
"""
struct GenericLattice <: AbstractLattice
    coords::Vector{NTuple{2, Float64}}
    kinds::Vector{Symbol}
    bonds::Vector{Vector{LatticeBond}}
    name::String
    function GenericLattice(
            coords::Vector{NTuple{2, Float64}}, kinds::Vector{Symbol},
            bonds::Vector{Vector{LatticeBond}}, name::AbstractString
        )
        N = length(coords)
        N ≥ 1 || throw(ArgumentError("a GenericLattice needs at least one site"))
        length(kinds) == length(bonds) && allunique(kinds) ||
            throw(ArgumentError("GenericLattice: one bond list per distinct kind needed"))
        :nn in kinds || throw(ArgumentError("GenericLattice: the bond kind :nn is required"))
        for bs in bonds, b in bs
            1 ≤ b.s1 < b.s2 ≤ N || throw(ArgumentError(
                "GenericLattice: bond ($(b.s1), $(b.s2)) outside 1:$N or not ordered"))
        end
        return new(coords, kinds, bonds, String(name))
    end
end

function GenericLattice(coords::AbstractVector; name::AbstractString = "GenericLattice", bonds...)
    xy = NTuple{2, Float64}[(Float64(c[1]), Float64(c[2])) for c in coords]
    kinds = Symbol[k for k in keys(bonds)]
    lists = Vector{LatticeBond}[_generic_bonds(bonds[k], xy, string(k)) for k in kinds]
    return GenericLattice(xy, kinds, lists, name)
end

function _generic_bonds(pairs, xy, label)
    ps = [(Int(p[1]), Int(p[2])) for p in pairs]
    all(p -> all(in(1:length(xy)), p), ps) || throw(ArgumentError(
        "GenericLattice: a pair of kind $label lies outside the sites 1:$(length(xy))"))
    return _make_bonds(ps, xy, label)
end
function _generic_bonds(bonds::AbstractVector{<:LatticeBond}, xy, label)
    out = [b.s1 < b.s2 ? b : LatticeBond(b.s2, b.s1, b.x2, b.y2, b.x1, b.y1, b.type) for b in bonds]
    any(b -> b.s1 == b.s2, out) && throw(ArgumentError("GenericLattice: self-bond in kind $label"))
    allunique((b.s1, b.s2) for b in out) ||
        throw(ArgumentError("GenericLattice: repeated pair in kind $label"))
    return sort!(out; by = b -> (b.s1, b.s2))
end

nsites(g::GenericLattice) = length(g.coords)
bond_kinds(g::GenericLattice) = Tuple(g.kinds)
site_coordinates(g::GenericLattice) = copy(g.coords)
describe(g::GenericLattice) = g.name

function lattice_bonds(g::GenericLattice, kind::Symbol = :nn)
    k = findfirst(==(kind), g.kinds)
    k === nothing && throw(_unknown_kind(g, kind))
    return copy(g.bonds[k])
end

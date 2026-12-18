# MPS orderings of 2D lattices: how many bonds cross each MPS cut, how far apart coupled sites
# are along the MPS, and tools to change the ordering.
#
# Why the ordering matters. An MPS (or a purification, or an MPO) for a lattice is a 1D object:
# the lattice is cut into a left part A = {1, …, b} and a right part B = {b+1, …, N} at every bond
# b of the MPS. The bonds of H crossing that cut set how much correlation the thermal state
# carries across it. Wolf, Verstraete, Hastings & Cirac (PRL 100, 070502 (2008)) showed that the
# mutual information of the Gibbs state obeys an area law,
#
#     I(A:B) ≤ 2β ‖H_∂‖ ≤ 2β · (number of crossing bonds) · (largest bond norm),
#
# where H_∂ is the sum of the terms acting on both A and B. The purification |ψ(β)⟩ needs a
# Schmidt rank (the MPS bond dimension χ) with ln χ ≳ S_AB ≥ I(A:B)/2 at that cut, so the
# number of crossing bonds, `cut_bonds(lat)`, is the geometric part of the cost: on a cylinder of
# circumference Ly every cut crosses ≈ Ly bonds and χ needed for a fixed accuracy grows
# exponentially with Ly (measured in experiments/2d/, discussed in docs/2D_ROADMAP.md). The
# bound is loose at low T (I saturates at the ground-state entanglement), but the scaling with
# the cut is the point: no ordering of a 2D lattice avoids cuts of length ∝ width.
#
# The second figure of merit is the range of the bonds along the MPS (`bond_range`): plain TEBD
# needs gates spanning range + 1 MPS sites (2·range + 1 with purification ancillas), SwapTEBD
# needs 2(range - 1) swaps per bond, and the MPO bond dimension of H (TDVP) grows with the number
# of bonds crossing each cut. The column-by-column ordering of `Cylinder`, `TriangularCylinder`
# and `HoneycombCylinder` minimizes the cuts (Ly or Ly + 2); other orderings trade cuts for
# ranges. `ordering_cost` summarizes both; `reorder` applies a new ordering to any lattice.

_kind_list(kinds::Symbol) = (kinds,)
_kind_list(kinds) = Tuple(kinds)

"""
    cut_bonds(lat, kinds = :nn) -> Vector{Int}

Number of bonds crossing each MPS cut: entry `b` (for `b = 1, …, nsites(lat) - 1`) counts the
bonds `(s1, s2)` of the given kind(s) with `s1 ≤ b < s2`, i.e. the terms of `H` that couple the
sites `1:b` to `b+1:N`. `kinds` is a bond kind or a collection of kinds, e.g. `(:nn, :nnn)`.

The thermal mutual information between the two sides of cut `b` is at most
`2β · cut_bonds(lat)[b] · ‖h_bond‖` (area law), which is why the bond dimension needed by the
MPS methods grows with the cut (see the header of src/twod/ordering.jl).

```julia
cut_bonds(Chain(6))                        # [1, 1, 1, 1, 1]
cut_bonds(Chain(6; periodic = true))       # [2, 2, 2, 2, 2]
cut_bonds(Cylinder(3, 4))                  # [3, 4, 5, 4, 6, 6, 6, 4, 5, 4, 3]: Ly = 4
                                           # between columns (b = 4, 8), up to Ly + 2
                                           # inside a column (wrap bond + 2 y-bonds)
```
"""
function cut_bonds(lat::AbstractLattice, kinds = :nn)
    N = nsites(lat)
    cuts = zeros(Int, max(N - 1, 0))
    for kind in _kind_list(kinds), b in lattice_bonds(lat, kind)
        cuts[b.s1:(b.s2 - 1)] .+= 1
    end
    return cuts
end

"""
    ordering_cost(lat; kinds = :nn) -> NamedTuple

Figures of merit of the MPS ordering of `lat` for the bonds of the given kind(s):

| field        | meaning                                                                 |
|:------------ |:----------------------------------------------------------------------- |
| `max_cut`    | largest [`cut_bonds`](@ref): sets the entanglement, hence χ             |
| `mean_cut`   | mean number of bonds crossing a cut                                     |
| `max_range`  | largest MPS distance of a bond: a TEBD gate spans `max_range + 1` sites |
| `mean_range` | mean MPS distance of a bond                                             |
| `swaps`      | `Σ_bonds 2(range - 1)`: swaps to apply every bond once with swap gates  |

`swaps` counts every bond separately, without reusing moves (see [`SwapTEBD`](@ref)).

```julia
ordering_cost(Chain(10; periodic = true)).max_range                              # 9
ordering_cost(reorder(Chain(10; periodic = true), folded_order(10))).max_range   # 2
```
"""
function ordering_cost(lat::AbstractLattice; kinds = :nn)
    cuts = cut_bonds(lat, kinds)
    ranges = [b.s2 - b.s1 for kind in _kind_list(kinds) for b in lattice_bonds(lat, kind)]
    return (;
        max_cut = maximum(cuts; init = 0), mean_cut = isempty(cuts) ? 0.0 : mean(cuts),
        max_range = maximum(ranges; init = 0), mean_range = isempty(ranges) ? 0.0 : mean(ranges),
        swaps = sum(r -> 2 * (r - 1), ranges; init = 0),
    )
end

"""
    reorder(lat, perm; name = describe(lat) * " reordered") -> GenericLattice

The same lattice with a new MPS ordering: site `k` of the result is site `perm[k]` of `lat`
(so `perm` lists the old sites in their new MPS order). Coordinates and all bond kinds are
carried over (a kind that `lat` cannot build, such as `:nnn` of a short periodic chain, is
dropped); bond labels (`b.type`) are kept.

Results of a model on the reordered lattice refer to the new site numbers. Bond and site
averages, energies and thermodynamics are unchanged (tested); the cost of the MPS methods is
not.

```julia
lat  = Chain(8; periodic = true)
lat2 = reorder(lat, folded_order(8))     # sites 1, 8, 2, 7, 3, 6, 4, 5 along the MPS
bond_range(lat), bond_range(lat2)        # (7, 2): short gates for TEBD
```
"""
function reorder(
        lat::AbstractLattice, perm::AbstractVector{<:Integer};
        name::AbstractString = describe(lat) * " reordered"
    )
    N = nsites(lat)
    length(perm) == N && isperm(perm) ||
        throw(ArgumentError("reorder: perm must be a permutation of 1:$N"))
    newsite = invperm(perm)                # old site → new site
    kinds, lists = Symbol[], Vector{LatticeBond}[]
    for kind in bond_kinds(lat)
        bs = try
            lattice_bonds(lat, kind)
        catch err
            err isa ArgumentError || rethrow()
            continue
        end
        push!(kinds, kind)
        push!(lists, sort!([_relabel(b, newsite) for b in bs]; by = b -> (b.s1, b.s2)))
    end
    return GenericLattice(site_coordinates(lat)[perm], kinds, lists, name)
end

function _relabel(b::LatticeBond, newsite::AbstractVector{Int})
    i, j = newsite[b.s1], newsite[b.s2]
    return i < j ? LatticeBond(i, j, b.x1, b.y1, b.x2, b.y2, b.type) :
        LatticeBond(j, i, b.x2, b.y2, b.x1, b.y1, b.type)
end

"""
    snake_order(Lx, Ly) -> Vector{Int}
    snake_order(lat)    -> Vector{Int}       # Cylinder, TriangularCylinder, HoneycombCylinder

Boustrophedon ordering of a column-by-column lattice: odd columns bottom to top, even columns
top to bottom, so consecutive columns are joined by a range-1 bond. Use with
[`reorder`](@ref). On periodic cylinders it does not reduce the cuts (any column-by-column
ordering crosses the same number of bonds) and lengthens some bonds; it helps open strips
whose couplings are mostly along y.
"""
snake_order(Lx::Integer, Ly::Integer) =
    [(x - 1) * Ly + y for x in 1:Lx for y in (isodd(x) ? (1:Ly) : (Ly:-1:1))]
snake_order(lat::Union{Cylinder, TriangularCylinder, HoneycombCylinder}) =
    snake_order(lat.Lx, lat.Ly)

"""
    folded_order(n) -> Vector{Int}

The ordering `1, n, 2, n-1, 3, …` of a ring of `n` sites: neighbours on the ring are at most 2
apart along the MPS, and every cut still crosses only 2 bonds. With [`reorder`](@ref) it turns
a periodic chain (wrap bond of range `n - 1`) into a lattice that `TEBD()` handles with 3-site
gates.
"""
folded_order(n::Integer) = [isodd(k) ? (k + 1) ÷ 2 : n + 1 - k ÷ 2 for k in 1:n]

"""
    rcm_order(lat, kinds = :nn) -> Vector{Int}

Reverse Cuthill–McKee ordering of the bond graph: a breadth-first numbering from a
pseudo-peripheral site, reversed. It keeps coupled sites close along the MPS (small bond range,
hence short TEBD gates and few swaps), and for elongated clusters it finds the short direction
by itself. Use with [`reorder`](@ref); compare with [`ordering_cost`](@ref). It does not try
to minimize the cuts.
"""
function rcm_order(lat::AbstractLattice, kinds = :nn)
    N = nsites(lat)
    adj = [Int[] for _ in 1:N]
    for kind in _kind_list(kinds), b in lattice_bonds(lat, kind)
        push!(adj[b.s1], b.s2)
        push!(adj[b.s2], b.s1)
    end
    foreach(a -> unique!(sort!(a)), adj)
    deg = length.(adj)
    order = Int[]
    seen = falses(N)
    while length(order) < N
        root = _pseudo_peripheral(adj, deg, argmin(j -> (seen[j], deg[j], j), 1:N))
        seen[root] = true
        head = length(order) + 1
        push!(order, root)
        while head ≤ length(order)            # breadth-first, low-degree neighbours first
            for k in sort(filter(k -> !seen[k], adj[order[head]]); by = k -> (deg[k], k))
                seen[k] = true
                push!(order, k)
            end
            head += 1
        end
    end
    return reverse!(order)
end

# Pseudo-peripheral node of the connected component of `root` (George & Liu): jump to a
# low-degree site of the last breadth-first level until the eccentricity stops growing.
function _pseudo_peripheral(adj, deg, root)
    level = _bfs_levels(adj, root)
    while true
        ecc = maximum(level[level .≥ 0])
        far = [k for k in eachindex(level) if level[k] == ecc]
        cand = far[argmin([(deg[k], k) for k in far])]
        newlevel = _bfs_levels(adj, cand)
        maximum(newlevel[newlevel .≥ 0]) > ecc || return root
        root, level = cand, newlevel
    end
end

function _bfs_levels(adj, root)
    level = fill(-1, length(adj))
    level[root] = 0
    queue = [root]
    head = 1
    while head ≤ length(queue)
        j = queue[head]
        head += 1
        for k in adj[j]
            level[k] < 0 || continue
            level[k] = level[j] + 1
            push!(queue, k)
        end
    end
    return level
end

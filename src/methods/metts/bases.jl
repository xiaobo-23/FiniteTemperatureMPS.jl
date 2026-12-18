# Collapse bases, product states and the collapse of a METTS chain. Part of src/methods/metts.jl;
# its header explains why any orthonormal product basis is valid (section 2) and which cycles of
# bases are ergodic (section 4).

# ---------------------------------------------------------------------------------------------
# Collapse bases
# ---------------------------------------------------------------------------------------------

"""
    CollapseBasis

Supertype of the product bases into which [`METTS`](@ref) collapses. A basis splits the chain
into consecutive blocks of sites ([`collapse_blocks`](@ref); single sites by default) and gives
every block an orthonormal basis: the columns of the unitary [`basis_matrix`](@ref), in the
ITensors basis of the site type. The basis states of the chain are products of block states.

Built in:
- [`ZBasis`](@ref): the computational basis, `U = I`.
- [`FourierBasis`](@ref): single-site Fourier ("generalized x") basis, optionally restricted to
  local states of equal charges.
- [`PairBasis`](@ref): two-site blocks, Fourier transformed within states of equal total charges
  (e.g. singlet and triplets). Used, alternating with z, for canonical ensembles.
- [`EigenBasis`](@ref): eigenbasis of a local Hermitian operator, e.g. `EigenBasis("Sx")`.
- [`CustomBasis`](@ref): any single-site unitary matrix.

Any orthonormal product basis gives a valid METTS estimator (see `src/methods/metts.jl`). To add
a single-site basis, subtype `CollapseBasis` and implement `basis_matrix(b::MyBasis, s::Index)`.
For blocks, implement `collapse_blocks(b::MyBasis, L)` and `basis_matrix(b::MyBasis,
sites::AbstractVector{<:Index})` instead. Return real matrices when possible, which keeps real MPS
real.

```julia
struct HadamardOnUpBasis <: CollapseBasis end    # Electron: mix only Emp and Up
FiniteTemperatureMPS.basis_matrix(::HadamardOnUpBasis, s::Index) =
    [1 1 0 0; 1 -1 0 0; 0 0 √2 0; 0 0 0 √2] / √2
```
"""
abstract type CollapseBasis end

"""
    ZBasis()

The computational basis of the site type, `U = I`: `Up`/`Dn` for spins, occupation states
(`Emp`, `Up`, `Dn`, `UpDn`) for `"Electron"`. Collapses in it keep every charge that is diagonal
in this basis.

```julia
x, psi = collapse(rng, phi, ZBasis())
```
"""
struct ZBasis <: CollapseBasis end

"""
    FourierBasis(; within = String[], real = true)

Single-site Fourier ("generalized x") basis. The local state `n` is `|ñ⟩ = Σₐ F[a, n] |a⟩`, with
equal weights `|F[a, n]|² = 1/m` on the `m` states of its group.

- `within = String[]`: a single group of all `d` local states. With charge names, e.g.
  `within = ["Nup"]`, the groups are the local states with equal values of these charges. The
  basis then keeps those charges and mixes the others. For `"Electron"` with `within = ["Nup"]`,
  the groups are `{Emp, Dn}` and `{Up, UpDn}`: collapses change Ndn but not Nup.
- `real = true`: groups of size `m = 2ᵏ` use the real Walsh–Hadamard matrix (the Fourier
  transform of the group ℤ₂ᵏ), which keeps real MPS real. Other sizes, and `real = false`, use the
  discrete Fourier transform `F[a, n] = e^{2πi(a-1)(n-1)/m}/√m`, which is complex for `m ≥ 3`.

For `"S=1/2"` both give the Sx eigenbasis `(|↑⟩ ± |↓⟩)/√2`. This is the x basis of the
grand-canonical collapse.

```julia
basis_matrix(FourierBasis(), "Electron")                   # 4×4 Hadamard / 2
basis_matrix(FourierBasis(within = ["Nup"]), "Electron")   # 2×2 blocks
```
"""
struct FourierBasis <: CollapseBasis
    within::Vector{String}
    real::Bool
end
FourierBasis(; within = String[], real::Bool = true) =
    FourierBasis(String[string(q) for q in within], real)

"""
    PairBasis(; within = String[], offset = 0, real = true)

Two-site collapse basis (a symmetric Fourier block basis, Binder & Barthel, PRB 95, 195148
(2017)). The blocks are the site pairs `(1, 2), (3, 4), …` for `offset = 0` and `(2, 3), (4, 5), …`
for `offset = 1`; sites left over at the ends are single-site blocks. On every block, the
product states are grouped by equal *total* values of the `within` charges, and each group is
Fourier transformed as in [`FourierBasis`](@ref). The basis states keep the `within` charges of
every block and superpose all configurations compatible with them. Basis state `n` of a block
belongs to the group of block configuration `n` (first site slowest), so it has the same `within`
charges. Examples:
- `"S=1/2"`, `within = ["Sz"]`: `|↑↑⟩`, `(|↑↓⟩ + |↓↑⟩)/√2`, `(|↑↓⟩ - |↓↑⟩)/√2`, `|↓↓⟩`.
- `"Electron"`, `within = ["Nup", "Ndn"]`: groups of 1, 2 or 4 states, so the basis is real.

In the default collapse of canonical ensembles (`collapse = :auto`), every second collapse is a
pair collapse with `within` = the sector's charges, with offsets 0 and 1 in turn. It keeps the
sector and, unlike z collapses, moves the chain at any temperature. A z-only chain stays in its
product state `|i⟩` with probability `≈ 1 - (β/2)² Var_i(H)`, so it is slow at high temperature.

**Pairs on ladders and cylinders.** The pairs are neighbours in the MPS order (site
`j = (x - 1)Ly + y` of a [`Cylinder`](@ref)), not lattice bonds. Any pairing is a valid
orthonormal product basis, so detailed balance holds for every choice; what the pairing affects
is only how fast the chain moves. MPS neighbours are the natural choice: a pair is sampled from
one contraction of two adjacent MPS tensors, while a pair of distant MPS sites would need the
whole block in between. The pairings with offsets 0 and 1 together connect every site to the next
one along the MPS path, which visits all sites, so alternating them can move a charge from any
site to any other: the cycle is ergodic within the sector. On a cylinder most pairs are rungs
(`y, y + 1` in a column); the pairs that join the top of column `x` to the bottom of column
`x + 1` are not bonds of the lattice, but they are still legitimate moves.

```julia
collapse_blocks(PairBasis(offset = 1), 5)                        # [1:1, 2:3, 4:5]
basis_matrix(PairBasis(within = ["Sz"]), siteinds("S=1/2", 2))   # 4×4, rows ↑↑, ↑↓, ↓↑, ↓↓
```
"""
struct PairBasis <: CollapseBasis
    within::Vector{String}
    offset::Int
    real::Bool
    function PairBasis(within::Vector{String}, offset::Integer, real::Bool)
        offset in (0, 1) || throw(ArgumentError("PairBasis offset must be 0 or 1, got $offset"))
        return new(within, Int(offset), real)
    end
end
PairBasis(; within = String[], offset::Integer = 0, real::Bool = true) =
    PairBasis(String[string(q) for q in within], offset, real)

"""
    EigenBasis(opname)

Eigenbasis of the local Hermitian operator `opname`, in increasing order of eigenvalues, e.g.
`EigenBasis("Sx")` for spins. Degenerate eigenvectors are an arbitrary orthonormal set.

```julia
basis_matrix(EigenBasis("Sx"), "S=1")      # Sx eigenstates of a spin 1
```
"""
struct EigenBasis <: CollapseBasis
    op::String
end
EigenBasis(op::AbstractString) = EigenBasis(String(op))

"""
    CustomBasis(U::AbstractMatrix; name = "custom")

The single-site basis of the columns of the unitary `d × d` matrix `U`, in the ITensors basis of
the site type. It is stored as a real matrix when `U` is real.

```julia
θ = π / 8
CustomBasis([cos(θ) -sin(θ); sin(θ) cos(θ)]; name = "rotated")   # S=1/2, rotated about y
```
"""
struct CustomBasis{T <: Union{Float64, ComplexF64}} <: CollapseBasis
    U::Matrix{T}
    name::String
end
function CustomBasis(U::AbstractMatrix{<:Number}; name::AbstractString = "custom")
    size(U, 1) == size(U, 2) ||
        throw(DimensionMismatch("CustomBasis needs a square matrix, got $(size(U))"))
    norm(U' * U - I) < 1.0e-10 || throw(ArgumentError("CustomBasis: the matrix is not unitary"))
    return CustomBasis(_realify(Matrix{ComplexF64}(U)), String(name))
end

Base.show(io::IO, ::ZBasis) = print(io, "ZBasis()")
function _show_args(io::IO, name::String, args::Vector{String})
    return print(io, name, "(", join(args, ", "), ")")
end
function Base.show(io::IO, b::FourierBasis)
    args = String[]
    isempty(b.within) || push!(args, "within = " * repr(b.within))
    b.real || push!(args, "real = false")
    return _show_args(io, "FourierBasis", args)
end
function Base.show(io::IO, b::PairBasis)
    args = String[]
    isempty(b.within) || push!(args, "within = " * repr(b.within))
    b.offset == 0 || push!(args, "offset = $(b.offset)")
    b.real || push!(args, "real = false")
    return _show_args(io, "PairBasis", args)
end
Base.show(io::IO, b::EigenBasis) = print(io, "EigenBasis(", repr(b.op), ")")
Base.show(io::IO, b::CustomBasis) =
    print(io, "CustomBasis(", repr(b.name), ", ", size(b.U, 1), "×", size(b.U, 2), ")")

# Bases with equal parameters are equal (the default `==` compares vector fields by identity).
Base.:(==)(a::B, b::B) where {B <: CollapseBasis} =
    all(f -> getfield(a, f) == getfield(b, f), fieldnames(B))
Base.hash(b::B, h::UInt) where {B <: CollapseBasis} =
    foldl((h, f) -> hash(getfield(b, f), h), fieldnames(B); init = hash(B, h))

"""
    collapse_blocks(basis::CollapseBasis, L) -> Vector{UnitRange{Int}}

The consecutive blocks of sites on which `basis` acts, a partition of `1:L`. Single sites
`[1:1, 2:2, …]` by default; pairs for [`PairBasis`](@ref). [`collapse`](@ref) returns one basis
state index per block.

```julia
collapse_blocks(PairBasis(), 5)     # [1:2, 3:4, 5:5]
```
"""
collapse_blocks(::CollapseBasis, L::Integer) = [j:j for j in 1:L]
function collapse_blocks(b::PairBasis, L::Integer)
    blocks = b.offset == 1 && L ≥ 1 ? UnitRange{Int}[1:1] : UnitRange{Int}[]
    j = b.offset + 1
    while j ≤ L
        push!(blocks, j:min(j + 1, L))
        j += 2
    end
    return blocks
end

"""
    basis_matrix(basis::CollapseBasis, s::Index) -> Matrix
    basis_matrix(basis::CollapseBasis, sites::AbstractVector{<:Index}) -> Matrix
    basis_matrix(basis::CollapseBasis, sitetype::AbstractString) -> Matrix

The unitary `U` whose column `n` is the basis state `n` of a site (or of a block of `sites`),
`U[a, n] = ⟨a|ñ⟩`. Rows are the ITensors basis states of the site type (e.g. `Emp, Up, Dn, UpDn`
for `"Electron"`), or for a block their products, with the first site slowest. Returns a
`Matrix{Float64}` when real, else a `Matrix{ComplexF64}`. Implement this function for a new
[`CollapseBasis`](@ref).

```julia
basis_matrix(FourierBasis(), "S=1/2")    # [1 1; 1 -1] / √2
```
"""
basis_matrix(b::CollapseBasis, st::AbstractString) = basis_matrix(b, reference_index(st))
function basis_matrix(b::CollapseBasis, ss::AbstractVector{<:Index})
    length(ss) == 1 || throw(ArgumentError("$b has no blocks of $(length(ss)) sites"))
    return basis_matrix(b, only(ss))
end
basis_matrix(::ZBasis, s::Index) = Matrix{Float64}(I, dim(s), dim(s))
basis_matrix(b::FourierBasis, s::Index) = _fourier_block([s], b.within, b.real)
basis_matrix(b::PairBasis, s::Index) = _fourier_block([s], b.within, b.real)
basis_matrix(b::PairBasis, ss::AbstractVector{<:Index}) = _fourier_block(ss, b.within, b.real)
function basis_matrix(b::EigenBasis, s::Index)
    M = _realify(_local_op_matrix(s, b.op))
    norm(M - M') < 1.0e-12 ||
        throw(ArgumentError("EigenBasis: operator $(b.op) is not Hermitian"))
    return _realify(eigen(M isa Matrix{Float64} ? Symmetric(M) : Hermitian(M)).vectors)
end
function basis_matrix(b::CustomBasis, s::Index)
    size(b.U, 1) == dim(s) || throw(DimensionMismatch(
        "$b is $(size(b.U, 1))-dimensional, the site $s has dimension $(dim(s))"))
    return b.U
end

# `U` as a real matrix if its imaginary parts are negligible, else as a complex one.
_realify(U::AbstractMatrix) =
    all(x -> abs(imag(x)) < 1.0e-14, U) ? Matrix{Float64}(real.(U)) : Matrix{ComplexF64}(U)

# Product states of a block of sites with local dimensions `dims`, first site slowest.
_block_configs(dims) =
    [collect(reverse(Tuple(c))) for c in vec(CartesianIndices(Tuple(reverse(collect(dims)))))]

# Fourier transform within groups of block states with equal total `within` charges.
function _fourier_block(ss::AbstractVector{<:Index}, within::Vector{String}, realtransform::Bool)
    configs = _block_configs(dim.(ss))
    vals = [[_local_values(s, q) for s in ss] for q in within]
    labels = [[sum(v[i][c[i]] for i in eachindex(ss)) for v in vals] for c in configs]
    U = zeros(ComplexF64, length(configs), length(configs))
    for l in unique(labels)
        g = findall(==(l), labels)
        U[g, g] = _fourier_matrix(length(g), realtransform)
    end
    return _realify(U)
end

function _fourier_matrix(m::Int, realtransform::Bool)
    if realtransform && ispow2(m)
        H = ones(1, 1)
        while size(H, 1) < m
            H = [H H; H -H]
        end
        return H ./ sqrt(m)
    end
    return [cis(2π * (a - 1) * (n - 1) / m) for a in 1:m, n in 1:m] ./ sqrt(m)
end

function _local_op_matrix(s::Index, name::AbstractString)
    s0 = removeqns(s)
    return Matrix{ComplexF64}(array(op(String(name), s0), prime(s0), s0))
end

function _local_values(s::Index, name::AbstractString)
    M = _local_op_matrix(s, name)
    norm(M - Diagonal(diag(M))) < 1.0e-12 ||
        throw(ArgumentError("operator $name is not diagonal on $s"))
    return real(diag(M))
end

# Total charge of each block state, from the local values v of the charge.
_block_charge(v::AbstractVector, configs) = [sum(v[a] for a in c) for c in configs]

# Every basis state (column of U) has a definite value of the charge q.
_keeps_charge(U::AbstractMatrix, q::AbstractVector; tol = 1.0e-12) =
    all(n -> (v = q[abs.(U[:, n]) .> tol]; all(==(first(v)), v)), axes(U, 2))

# q is locally an affine function of the charges `cols`, so its total is fixed with theirs.
function _determined(q::AbstractVector, cols::AbstractVector)
    A = hcat(ones(length(q)), cols...)
    return norm(A * (A \ q) - q) < 1.0e-9
end

function _check_blocks(blocks::AbstractVector{<:AbstractUnitRange}, L::Integer, b::CollapseBasis)
    notpartition() = ArgumentError(
        "collapse_blocks($b, $L) is not a partition of 1:$L into consecutive blocks")
    j = 1
    for blk in blocks
        (first(blk) == j && length(blk) ≥ 1) || throw(notpartition())
        j = last(blk) + 1
    end
    j == L + 1 || throw(notpartition())
    return nothing
end

# `METTS` can validate the keyword before it knows the ensemble. Only `collapse_cycle` can
# turn a preset into concrete bases and check which charges those bases preserve.
function _collapse_spec(spec)
    spec isa Symbol && spec in (:auto, :pairs, :z) && return spec
    spec isa CollapseBasis && return CollapseBasis[spec]
    if spec isa AbstractVector && !isempty(spec) && all(b -> b isa CollapseBasis, spec)
        return CollapseBasis[spec...]
    end
    throw(ArgumentError("collapse must be :auto, :pairs, :z, a CollapseBasis or a vector " *
        "of them; got $(repr(spec))"))
end

"""
    collapse_cycle(collapse, model, ensemble) -> Vector{CollapseBasis}
    collapse_cycle(method::METTS, model, ensemble)

The collapse bases of a METTS chain, used in turn: collapse number `k = 1, 2, …` uses
`cycle[mod1(k, end)]`, after a computational-basis initial state. `collapse` is a keyword value
of [`METTS`](@ref):
- `:auto`:
  - `GrandCanonical()`: `[FourierBasis(), ZBasis()]`, the x and z bases of Stoudenmire & White.
  - `Canonical`: `[PairBasis(within = fixed), ZBasis(), PairBasis(within = fixed, offset = 1),
    ZBasis()]`, where `fixed` are the sector's charges: every second collapse is a symmetric pair
    collapse (Binder & Barthel), with alternating pairings. Pair collapses keep the sector, mix the
    free charges if the sector fixes only some, and move the chain at any temperature; z
    collapses have the smallest variance at low temperature.
- `:pairs`: pair collapses only,
  `[PairBasis(within = fixed), PairBasis(within = fixed, offset = 1)]`; in canonical ensembles
  about twice as efficient as `:auto` at high temperature (`β ≲ 2` for the Heisenberg chain) and
  worse at low temperature (see the header of `src/methods/metts.jl`). In the grand-canonical
  ensemble (`fixed` empty) the pair states of `S = 1/2` are products of x states.
- `:z`: `[ZBasis()]`, the plain canonical METTS (slow at high temperature, see
  [`PairBasis`](@ref)).
- a `CollapseBasis`, or a vector of them, e.g. `[FourierBasis(), ZBasis()]`.

Throws an `ArgumentError` if
- a basis state superposes configurations with different values of a charge the sector fixes,
  so the chain would leave the sector;
- or no basis changes a conserved charge that the ensemble does not fix, so the chain would be
  stuck in the charge sector of its initial state.

A free charge is skipped if it is an affine function of the fixed ones, e.g. `Ntot` when `Nup` and
`Ndn` are fixed.

```julia
collapse_cycle(:auto, model, Canonical(Nup = 2))
# [PairBasis(within = ["Nup"]), ZBasis(), PairBasis(within = ["Nup"], offset = 1), ZBasis()]
```
"""
function collapse_cycle(spec, model::AbstractModel, ensemble::AbstractEnsemble)
    check_ensemble(model, ensemble)
    st, L = sitetype(model), nsites(model)
    fixed = String[string(k) for k in keys(sector(ensemble))]
    vfixed = [local_diagonal(st, q) for q in fixed]
    # fixed by the sector, directly or as an affine function of the fixed charges
    isfixed(q) = q in fixed || _determined(local_diagonal(st, q), vfixed)
    free = [q for q in conserved_quantities(model) if !isfixed(q)]
    pairs0, pairs1 = PairBasis(within = fixed), PairBasis(within = fixed, offset = 1)
    spec = _collapse_spec(spec)
    cycle = if spec === :auto
        ensemble isa Canonical ? CollapseBasis[pairs0, ZBasis(), pairs1, ZBasis()] :
            CollapseBasis[FourierBasis(), ZBasis()]
    elseif spec === :pairs
        CollapseBasis[pairs0, pairs1]
    elseif spec === :z
        CollapseBasis[ZBasis()]
    else
        spec
    end
    sites = make_sites(st, L)
    mixed = falses(length(free))
    for b in cycle
        blocks = collapse_blocks(b, L)
        _check_blocks(blocks, L, b)
        for blk in blocks
            ss = sites[blk]
            U = basis_matrix(b, ss)
            configs = _block_configs(dim.(ss))
            D = length(configs)
            size(U) == (D, D) && norm(U' * U - I) < 1.0e-10 ||
                throw(ArgumentError("basis_matrix($b) is not a $D×$D unitary on sites $blk"))
            for (q, v) in zip(fixed, vfixed)
                _keeps_charge(U, _block_charge(v, configs)) || throw(ArgumentError(
                    "collapse basis $b superposes states with different $q, so the chain " *
                    "would leave the sector ($(describe(ensemble))). Use bases that keep $q, " *
                    "e.g. PairBasis(within = $(repr(fixed)))."))
            end
            for (k, q) in enumerate(free)
                mixed[k] |= !_keeps_charge(U, _block_charge(local_diagonal(st, q), configs))
            end
        end
    end
    for (k, q) in enumerate(free)
        mixed[k] || throw(ArgumentError(
            "no collapse basis in $cycle changes $q, which is conserved by " *
            "$(model_name(model)) but not fixed by the ensemble ($(describe(ensemble))): the " *
            "chain would stay in the $q sector of its initial state and sample the wrong " *
            "ensemble. Use collapse = :auto, or add " *
            (isempty(fixed) ? "FourierBasis()." : "PairBasis(within = $(repr(fixed)))."))
        )
    end
    return cycle
end

# ---------------------------------------------------------------------------------------------
# Product states and the collapse
# ---------------------------------------------------------------------------------------------

# A basis resolved on concrete site indices. kets[b][n] is basis state n of block b (an ITensor
# on the block's site indices). reps[b][n] is a computational configuration of the block in the
# support of that state; with QN sites all configurations of the support have its flux, which
# keeps the link fluxes of product states consistent. trivial[b][n]: the state is reps[b][n].
struct _ResolvedBasis
    basis::CollapseBasis
    blocks::Vector{UnitRange{Int}}
    kets::Vector{Vector{ITensor}}
    reps::Vector{Vector{Vector{Int}}}
    trivial::Vector{Vector{Bool}}
    elt::Type
end

function _resolve(basis::CollapseBasis, sites::AbstractVector{<:Index})
    L = length(sites)
    blocks = collapse_blocks(basis, L)
    _check_blocks(blocks, L, basis)
    kets, reps, trivial = Vector{ITensor}[], Vector{Vector{Int}}[], Vector{Bool}[]
    elt = Float64
    for blk in blocks
        ss = sites[blk]
        U = basis_matrix(basis, ss)
        configs = _block_configs(dim.(ss))
        D = length(configs)
        size(U) == (D, D) || throw(DimensionMismatch(
            "basis_matrix($basis) has size $(size(U)) on sites $blk of dimension $D"))
        T = eltype(U) <: Real ? Float64 : ComplexF64
        elt = promote_type(elt, T)
        ks, rs, ts = ITensor[], Vector{Int}[], Bool[]
        for n in 1:D
            supp = findall(r -> abs(U[r, n]) > 1.0e-14, 1:D)
            isempty(supp) && throw(ArgumentError("basis_matrix($basis) has a zero column"))
            if any(hasqns, ss)
                f = flux(onehot((ss .=> configs[supp[1]])...))
                all(r -> flux(onehot((ss .=> configs[r])...)) == f, supp) || throw(ArgumentError(
                    "basis state $n of $basis on sites $blk mixes quantum-number sectors; " *
                    "use sites without quantum numbers"))
            end
            push!(ks, sum(T(U[r, n]) * onehot(T, (ss .=> configs[r])...) for r in supp))
            push!(rs, configs[supp[1]])
            push!(ts, length(supp) == 1 && U[supp[1], n] == 1)
        end
        push!(kets, ks)
        push!(reps, rs)
        push!(trivial, ts)
    end
    return _ResolvedBasis(basis, blocks, kets, reps, trivial, elt)
end

# Build the computational product state of the representative configurations, then replace each
# nontrivial block by its basis state: contract the block, swap the configuration for the ket and
# split the block back into MPS tensors by SVD.
function _product_state(
        rb::_ResolvedBasis, sites::AbstractVector{<:Index}, config::AbstractVector{<:Integer}
    )
    length(config) == length(rb.blocks) || throw(DimensionMismatch(
        "$(length(config)) states for the $(length(rb.blocks)) blocks of $(rb.basis)"))
    z = reduce(vcat, [rb.reps[b][config[b]] for b in eachindex(rb.blocks)])
    all(b -> rb.trivial[b][config[b]], eachindex(rb.blocks)) && return MPS(collect(sites), z)
    psi = MPS(rb.elt, collect(sites), z)
    for (b, blk) in enumerate(rb.blocks)
        rb.trivial[b][config[b]] && continue
        ket = rb.kets[b][config[b]]
        if length(blk) == 1
            j = only(blk)
            psi[j] = psi[j] * dag(onehot(rb.elt, sites[j] => z[j])) * ket
            continue
        end
        left = first(blk) == 1 ? nothing : linkind(psi, first(blk) - 1)
        T = psi[first(blk)]
        for j in blk[2:end]
            T *= psi[j]
        end
        T = T * dag(onehot(rb.elt, (sites[blk] .=> z[blk])...)) * ket
        for j in blk[1:(end - 1)]
            linds = left === nothing ? (sites[j],) : (left, sites[j])
            U, S, V = svd(T, linds...; cutoff = 1.0e-15, lefttags = "Link,l=$j")
            psi[j] = U
            T = S * V
            left = commonind(U, S)
        end
        psi[last(blk)] = T
    end
    return psi
end

"""
    product_state(sites, config, basis = ZBasis()) -> MPS

The product state with block `b` of `basis` (see [`collapse_blocks`](@ref)) in its basis state
`config[b]`, i.e. column `config[b]` of [`basis_matrix`](@ref). For single-site bases `config`
has one entry per site, and `product_state(sites, config)` is `MPS(sites, config)`. Works with QN
sites if every basis state has a definite quantum number.

```julia
sites = siteinds("S=1/2", 4)
psi = product_state(sites, [1, 2, 1, 2], FourierBasis())         # |+ - + -⟩ in the Sx basis
psi = product_state(sites, [3, 1], PairBasis(within = ["Sz"]))   # singlet on (1, 2), ↑↑ on (3, 4)
```
"""
product_state(
    sites::AbstractVector{<:Index}, config::AbstractVector{<:Integer},
    basis::CollapseBasis = ZBasis()
) = _product_state(_resolve(basis, sites), sites, config)

# Index n drawn with probability p[n]/Σp. The fallback return catches a draw beyond the last
# cumulative sum through rounding.
function _draw(rng::AbstractRNG, p::AbstractVector{<:Real})
    tot = sum(p)
    tot > 0 || throw(ArgumentError("cannot collapse a state of zero norm"))
    r = rand(rng) * tot
    c = 0.0
    for (n, pn) in enumerate(p)
        c += pn
        r < c && return n
    end
    return findlast(>(0), p)
end

# Sequential sampling of the block states with probability |⟨n₁n₂…|ψ⟩|²/⟨ψ|ψ⟩. With the
# orthogonality center at site 1, A is the amplitude of the remaining sites, conditioned on the
# states already drawn for the blocks to the left (normalized).
function _sample_config(rng::AbstractRNG, psi::MPS, rb::_ResolvedBasis)
    ψ = orthogonalize(psi, 1)
    config = Vector{Int}(undef, length(rb.blocks))
    A = ITensor()
    for (b, blk) in enumerate(rb.blocks)
        T = b == 1 ? ψ[first(blk)] : A * ψ[first(blk)]
        for j in blk[2:end]
            T *= ψ[j]
        end
        # The right-hand tensors are isometries, so these norms already sum over the unseen tail.
        proj = [T * dag(k) for k in rb.kets[b]]
        p = [norm(P)^2 for P in proj]
        n = _draw(rng, p)
        config[b] = n
        A = proj[n] / sqrt(p[n])
    end
    return config
end

function _collapse(rng::AbstractRNG, psi::MPS, rb::_ResolvedBasis)
    config = _sample_config(rng, psi, rb)
    return config, _product_state(rb, siteinds(psi), config)
end

"""
    collapse([rng], psi::MPS, basis::CollapseBasis = ZBasis()) -> (config, state)
    collapse(rng, psi::MPS, s::MettsSampler, k) -> (config, state)

Draw a basis state of `basis` with the Born probability `|⟨config|ψ⟩|²/⟨ψ|ψ⟩`. Sampling is
sequential from site 1, block by block, on a copy of `psi` with orthogonality center 1, so `psi`
need not be normalized. Returns
- `config::Vector{Int}`: one basis state index per block (per site for single-site bases); for
  `ZBasis()` these are ITensors state indices, usable as `MPS(sites, config)`;
- `state::MPS`: the normalized product state, `product_state(siteinds(psi), config, basis)`.

This is the METTS collapse. A rotated single-site basis amounts to applying `U†` on every site
and sampling in the computational basis. The second form is collapse number `k` of a METTS chain,
in the basis `s.cycle[mod1(k, end)]` of a [`MettsSampler`](@ref).

```julia
rng = MersenneTwister(1)
config, state = collapse(rng, phi, FourierBasis())
```
"""
collapse(rng::AbstractRNG, psi::MPS, basis::CollapseBasis = ZBasis()) =
    _collapse(rng, psi, _resolve(basis, siteinds(psi)))
collapse(psi::MPS, basis::CollapseBasis = ZBasis()) = collapse(Random.default_rng(), psi, basis)

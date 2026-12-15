# Exact diagonalization (ED): the reference every method is tested against.
#
# What is computed
# ----------------
# Thermal averages over an ensemble (all d^L product states, or the states of a sector such as
# Sᶻ_tot = 0), exactly, from the full spectrum H|n⟩ = E_n|n⟩:
#
#     Z = Σ_n e^{-βE_n},      ⟨O⟩_β = (1/Z) Σ_n e^{-βE_n} ⟨n|O|n⟩.
#
# Symmetry blocks
# ---------------
# If H conserves the charges Q_k = Σ_j q_k(j) listed by `conserved_quantities(model)` (Sᶻ_tot,
# N↑, N↓, …), it is block diagonal in the product basis grouped by the values of all Q_k. Every
# block b is diagonalized on its own: the cost is Σ_b D_b³ instead of D³. Since e^{-βH} is block
# diagonal too, only the diagonal blocks O_bb of an observable contribute,
#
#     Tr(O e^{-βH}) = Σ_b Tr(O_bb e^{-βH_b}),
#
# so matrix elements of O between blocks (e.g. Sˣ when Sᶻ_tot is conserved) can be dropped
# without error. `diagonalize` reports them with a warning, because such observables cannot be
# measured by MPS methods that conserve quantum numbers.
#
# Matrix elements
# ---------------
# Built from the model's `Term`s with the ITensors local operator matrices (`local_matrix`) and
# Jordan–Wigner strings: a fermionic operator on site j picks up ∏_{k<j} F_k, with F the local
# fermion parity ("F"), evaluated on the state it acts on. These are the conventions of `OpSum`,
# so ED and MPO agree element by element (test/test_core.jl). `src/ed/` checks them
# independently with explicit bit operations (`bit_hamiltonian`).
#
# Memory
# ------
# One block at a time: the dense H_b (real whenever all its elements are real) is overwritten by
# LAPACK, which returns the eigenvectors (D_b² numbers); the diagonal elements ⟨n|O|n⟩ of every
# observable are then computed in chunks of eigenvectors and the eigenvectors are dropped. Kept
# are the energies and ⟨n|O|n⟩ (`EDSpectrum`). Peak memory ≈ 2 × 8 D_max² bytes (real H) for the
# largest block, plus ≈ 1 GB for Julia and ITensors: 1.2 GB in total for the Hubbard chain L = 8
# (D_max = 4900) and 3.9 GB for D_max = 12 870 (J1–J2 Heisenberg 4 × 4 cylinder, Sᶻ = 0), measured
# with Sys.maxrss (1 GB = 2³⁰ bytes).

"""
    ExactDiag(; maxstates = 300_000, maxblock = 8_000)

Full exact diagonalization in the product basis, one symmetry block at a time. Blocks are
labelled by the values of all [`conserved_quantities`](@ref)`(model)`; the canonical ensemble
keeps the blocks of its sector (all of them if the sector fixes only some charges, e.g.
`Canonical(Nup = 4)` for Hubbard).

- `maxstates`: bound on the total number of states (ensemble dimension).
- `maxblock`: bound on the dimension of a single (dense) block; the cost grows as D³ (time)
  and D² (memory). The 12 870 states of the J1–J2 4 × 4 cylinder (Sᶻ = 0, benchmark B3) take
  7.6 minutes and 3.9 GB in total with 2 BLAS threads; a block of 8 000 states ≈ 2 minutes
  and 2 GB.

`simulate(ExactDiag(), model, betas; ensemble, observables)` returns a [`ThermalData`](@ref)
labelled `"ED"` with the columns `"energy"`, the observables, `"specific_heat"`, `"entropy"`,
`"lnZ"` (all per site, see [`thermal_averages`](@ref)), and the `meta` keys

| key | meaning |
|:----|:--------|
| `"model"`, `"ensemble"`, `"method"`, `"L"`, `"sitetype"` | [`standard_meta`](@ref) |
| `"nstates"` | number of states in the ensemble (sum of the block dimensions) |
| `"nblocks"` | number of symmetry blocks |
| `"maxblockdim"` | dimension of the largest block |
| `"E0"` | lowest energy in the ensemble (total, not per site) |
| `"time_s"` | wall time in seconds |

Observables with matrix elements between blocks trigger a warning (see [`diagonalize`](@ref)).

# Example
```julia
ed = simulate(ExactDiag(), HeisenbergChain(L = 12), [1.0, 4.0]; ensemble = Canonical(Sz = 0))
ed["energy"], ed.meta["E0"]
simulate(ExactDiag(maxblock = 13_000), Heisenberg(Cylinder(4, 4); J2 = 0.5), [1.0];
         ensemble = Canonical(Sz = 0))         # dense block of 12 870 states
```
"""
struct ExactDiag <: ThermalMethod
    maxstates::Int
    maxblock::Int
end
ExactDiag(; maxstates::Integer = 300_000, maxblock::Integer = 8_000) =
    ExactDiag(maxstates, maxblock)
method_label(::ExactDiag) = "ED"

"""
    EDBasis(sitetype, states)

An ordered list of product states (vectors of local state indices `1:d`, ITensors order) with a
lookup table `index[state] -> position`. `length(basis)` is the number of states.
"""
struct EDBasis
    sitetype::String
    states::Vector{Vector{Int}}
    index::Dict{Vector{Int}, Int}
end
EDBasis(st::AbstractString, states::Vector{Vector{Int}}) =
    EDBasis(String(st), states, Dict(x => i for (i, x) in enumerate(states)))
Base.length(b::EDBasis) = length(b.states)

# A term prepared for repeated application: its factors in the order they act (rightmost
# first), each as (site, local matrix, needs a Jordan–Wigner string).
struct _EDTerm
    coef::ComplexF64
    factors::Vector{Tuple{Int, Matrix{ComplexF64}, Bool}}
end
_EDTerm(st::AbstractString, t::Term) = _EDTerm(
    t.coef,
    [(j, local_matrix(st, name), is_fermionic(st, name)) for (name, j) in Iterators.reverse(t.ops)]
)

# Local parity F[a] = ±1 of the basis states, if some factor is fermionic.
_parity_diagonal(st::AbstractString, ts::AbstractVector{_EDTerm}) =
    any(t -> any(f -> f[3], t.factors), ts) ? local_diagonal(st, "F") : ones(local_dim(st))

# Calls `emit(c, amp)` for every product state `c` in `t|config⟩ = Σ amp |c⟩`, by recursion over
# the factors (the k-th acting one at level k). `c` is a work buffer, modified in place and
# restored: copy it in `emit` if it must be kept. Nothing is allocated, which makes building the
# matrices fast.
function _foreach_image(
        emit, t::_EDTerm, F::AbstractVector{Float64}, c::Vector{Int}, amp::ComplexF64, k::Int = 1
    )
    if k > length(t.factors)
        emit(c, amp)
        return nothing
    end
    j, M, fermionic = t.factors[k]
    sgn = fermionic ? prod(F[c[i]] for i in 1:(j - 1); init = 1.0) : 1.0   # Jordan–Wigner string
    b = c[j]
    for a in axes(M, 1)
        m = M[a, b]
        iszero(m) && continue
        c[j] = a
        _foreach_image(emit, t, F, c, amp * m * sgn, k + 1)
    end
    c[j] = b
    return nothing
end

"""
    operator_matrix(terms, basis::EDBasis; strict = false) -> SparseMatrixCSC{ComplexF64}

Matrix of `Σ terms` in `basis` (Jordan–Wigner representation). Elements that leave the basis
are dropped, or throw an error if `strict = true`. Dropping is exact for thermal averages within
symmetry blocks, since the density matrix is block diagonal.
"""
operator_matrix(terms::AbstractVector{Term}, basis::EDBasis; strict::Bool = false) =
    first(_operator_matrix(terms, basis; strict))

# The matrix and the number of dropped elements (those leaving the basis).
function _operator_matrix(terms::AbstractVector{Term}, basis::EDBasis; strict::Bool = false)
    ts = [_EDTerm(basis.sitetype, t) for t in terms]
    F = _parity_diagonal(basis.sitetype, ts)
    I, J, V = Int[], Int[], ComplexF64[]
    dropped = Ref(0)
    c = Int[]
    for (col, x) in enumerate(basis.states), (k, t) in enumerate(ts)
        copyto!(resize!(c, length(x)), x)
        _foreach_image(t, F, c, t.coef) do y, amp
            abs(amp) < 1.0e-14 && return
            row = get(basis.index, y, 0)
            if row == 0
                strict && throw(ArgumentError("term $(terms[k]) maps out of the symmetry " *
                    "block; check conserved_quantities of the model"))
                dropped[] += 1
                return
            end
            push!(I, row)
            push!(J, col)
            push!(V, amp)
        end
    end
    n = length(basis)
    return sparse(I, J, V, n, n), dropped[]
end

# Real copy of a matrix whose elements are all real (|imag| < 1e-14), else the matrix itself.
_real_if_possible(A::AbstractMatrix{<:Real}) = A
_real_if_possible(A::SparseMatrixCSC{<:Complex}) =
    all(x -> abs(imag(x)) < 1.0e-14, nonzeros(A)) ? real(A) : A

"""
    ed_blocks(model, ensemble; maxstates = 300_000) -> Vector{EDBasis}

Product-state bases of the symmetry blocks of `model` within `ensemble`, sorted by their charges
(the values of all `conserved_quantities(model)`, in units of 1/2).
"""
function ed_blocks(model::AbstractModel, ens::AbstractEnsemble; maxstates::Integer = 300_000)
    check_ensemble(model, ens)
    st, L = sitetype(model), nsites(model)
    D = sector_dimension(st, L, ens)
    D ≤ maxstates || throw(ArgumentError("ED: $D states > maxstates = $maxstates; raise " *
        "maxstates, or use a smaller system or a Canonical sector"))
    D > 0 || throw(ArgumentError("ED: the sector $(sector(ens)) is empty"))
    states = sector_states(st, L, ens)
    Q = local_charges(st, conserved_quantities(model))
    groups = Dict{Vector{Int}, Vector{Vector{Int}}}()
    for x in states
        push!(get!(groups, vec(sum(Q[x, :]; dims = 1)), Vector{Int}[]), x)
    end
    return [EDBasis(st, groups[q]) for q in sort!(collect(keys(groups)))]
end

"""
    EDSpectrum

Result of [`diagonalize`](@ref). Fields, one entry per symmetry block `b`:
- `blocks[b]::EDBasis`: the product states of the block;
- `energies[b]::Vector{Float64}`: its eigenvalues (ascending);
- `vectors`: `vectors[b]` the eigenvectors (columns), or `nothing` if they were not kept
  (`diagonalize(…; vectors = false)`, as in `simulate`);
- `observables::Vector{Observable}`: the observables evaluated during the diagonalization;
- `expectations[k][b]::Vector{Float64}`: `⟨n|O_k|n⟩` (real part) for every eigenstate `n` of
  block `b` and observable `observables[k]`.

[`thermal_averages`](@ref) needs `energies` and, for each observable, either its stored
`expectations` or the `vectors`.
"""
struct EDSpectrum
    blocks::Vector{EDBasis}
    energies::Vector{Vector{Float64}}
    vectors::Union{Nothing, Vector{Matrix}}
    observables::Vector{Observable}
    expectations::Vector{Vector{Vector{Float64}}}
end
EDSpectrum(blocks, energies, vectors) =
    EDSpectrum(blocks, energies, vectors, Observable[], Vector{Vector{Float64}}[])

"""
    diagonalize(model, ensemble; maxstates = 300_000, maxblock = 8_000,
                observables = Observable[], vectors = true, offblock = :warn) -> EDSpectrum

Full diagonalization of `H` in every symmetry block of `ensemble` (dense LAPACK, real arithmetic
whenever `H` is real). Throws if `H` is not Hermitian or does not conserve the declared
quantities.

- `observables`: their eigenstate expectation values `⟨n|O|n⟩` are computed block by block and
  stored in the result, so that [`thermal_averages`](@ref) does not need the eigenvectors.
- `vectors = false` drops the eigenvectors after each block: memory is then set by the largest
  block (≈ 16 D_max² bytes) instead of Σ_b D_b² numbers. `simulate(ExactDiag(), …)` does this.
- `offblock`: what to do when an observable has matrix elements between different blocks or
  out of the ensemble's sector. They are always dropped, which is exact for thermal averages
  (`e^{-βH}` is block diagonal), but such an observable cannot be measured by MPS methods with
  conserved quantum numbers. `:warn` (default) warns once per call, `:error` throws, `:ignore`.

# Example
```julia
spec = diagonalize(HeisenbergChain(L = 8), Canonical(Sz = 0))
minimum(minimum, spec.energies)                 # ground-state energy in the sector
```
"""
function diagonalize(
        model::AbstractModel, ens::AbstractEnsemble;
        maxstates::Integer = 300_000, maxblock::Integer = 8_000,
        observables::AbstractVector{Observable} = Observable[], vectors::Bool = true,
        offblock::Symbol = :warn
    )
    offblock in (:warn, :error, :ignore) ||
        throw(ArgumentError("offblock must be :warn, :error or :ignore, got :$offblock"))
    blocks = ed_blocks(model, ens; maxstates)
    for b in blocks
        length(b) ≤ maxblock || throw(ArgumentError("ED: block of dimension $(length(b)) > " *
            "maxblock = $maxblock; raise maxblock (cost ∝ D³ time, D² memory) or use a " *
            "smaller sector"))
    end
    terms = hamiltonian_terms(model)
    obs = collect(Observable, observables)
    Es = Vector{Float64}[]
    Vs = vectors ? Matrix[] : nothing
    X = [Vector{Float64}[] for _ in obs]
    dropped = zeros(Int, length(obs))
    for b in blocks
        F = _block_eigen(terms, b)
        push!(Es, F.values)
        for (k, o) in enumerate(obs)
            O, nd = _operator_matrix(o.terms, b)
            dropped[k] += nd
            nd > 0 && offblock == :error && throw(ArgumentError(_offblock_message([o.name])))
            push!(X[k], _diagonal_elements(O, F.vectors))
        end
        vectors && push!(Vs, F.vectors)
    end
    if offblock == :warn && any(>(0), dropped)
        @warn _offblock_message([o.name for (o, n) in zip(obs, dropped) if n > 0])
    end
    return EDSpectrum(blocks, Es, Vs, obs, X)
end

_offblock_message(names) = "ED: observable(s) $(join(names, ", ")) have matrix elements " *
    "between different symmetry blocks (or out of the ensemble's sector). They are dropped, " *
    "which is exact for thermal averages: H conserves the block charges, so e^{-βH} is block " *
    "diagonal and only the diagonal blocks of O contribute (e.g. ⟨Sx⟩ = 0 when Sz_tot is " *
    "conserved). MPS methods that conserve quantum numbers cannot measure such observables."

# Eigen-decomposition of the Hamiltonian in one block. The dense matrix is real when possible and
# is overwritten by LAPACK (eigen!), so the peak memory is two D × D matrices.
function _block_eigen(terms::AbstractVector{Term}, b::EDBasis)
    Hs = _real_if_possible(operator_matrix(terms, b; strict = true))
    norm(Hs - Hs') ≤ 1.0e-10 * max(1.0, norm(Hs)) ||
        throw(ArgumentError("the Hamiltonian is not Hermitian"))
    H = Matrix(Hs)
    return eltype(H) <: Real ? eigen!(Symmetric(H)) : eigen!(Hermitian(H))
end

# d[n] = Re ⟨v_n|O|v_n⟩ for the columns v_n of V, computed `chunk` columns at a time (O V for all
# columns at once would need another D × D matrix).
function _diagonal_elements(O::SparseMatrixCSC, V::AbstractMatrix; chunk::Integer = 128)
    A = _real_if_possible(O)
    n = size(V, 2)
    d = Vector{Float64}(undef, n)
    W = Matrix{promote_type(eltype(A), eltype(V))}(undef, size(V, 1), min(chunk, n))
    for cols in Iterators.partition(1:n, chunk)
        Wc = view(W, :, 1:length(cols))
        mul!(Wc, A, view(V, :, cols))
        for (i, c) in enumerate(cols)
            d[c] = real(dot(view(V, :, c), view(Wc, :, i)))
        end
    end
    return d
end

"""
    eigen_expectations(spec, observable) -> Vector{Float64}

`⟨n|O|n⟩` for every eigenstate, concatenated over blocks in the order of `spec.blocks`: the
stored values if `observable` was passed to [`diagonalize`](@ref), otherwise computed from the
eigenvectors (an `ArgumentError` if these were not kept).
"""
function eigen_expectations(spec::EDSpectrum, o::Observable)
    k = findfirst(s -> s.name == o.name && s.terms == o.terms, spec.observables)
    k === nothing || return reduce(vcat, spec.expectations[k])
    spec.vectors === nothing && throw(ArgumentError(
        "observable $(o.name) was not passed to diagonalize and the eigenvectors were not kept; " *
            "use diagonalize(model, ensemble; observables = [...]) or vectors = true"))
    out = Float64[]
    for (b, V) in zip(spec.blocks, spec.vectors)
        append!(out, _diagonal_elements(operator_matrix(o.terms, b), V))
    end
    return out
end

"""
    thermal_averages(spec, betas, observables, L; label = "ED") -> ThermalData

Thermal averages from the spectrum `spec` (see [`EDSpectrum`](@ref)); `L` is the number of
sites. Energies are shifted by the lowest one before exponentiating, so any β is safe.

Columns:
- each observable (`"energy"` = E/L comes from [`measurement_list`](@ref));
- `"specific_heat"`: β²(⟨H²⟩ - ⟨H⟩²)/L;
- `"entropy"`: S/L, with S = ln Z + β⟨H⟩;
- `"lnZ"`: ln Z / L.
"""
function thermal_averages(
        spec::EDSpectrum, betas, observables::AbstractVector{Observable}, L::Integer; label = "ED"
    )
    energies = reduce(vcat, spec.energies)
    diagonals = [(o.name, eigen_expectations(spec, o)) for o in observables]
    return _thermal_columns(energies, diagonals, betas, L; label)
end

# ThermalData from all energies `E` of the ensemble and, for each observable, `(name, d)` with
# d[n] = ⟨n|O|n⟩ in the same order as E. Shared with the bit ED (`src/ed/`).
function _thermal_columns(E::AbstractVector{<:Real}, od, betas, L::Integer; label = "ED")
    E0 = minimum(E)
    td = ThermalData(label, betas)
    cols = Dict(n => Float64[] for n in ["specific_heat", "entropy", "lnZ", first.(od)...])
    for β in td.betas
        w = exp.(-β .* (E .- E0))
        z = sum(w)
        p = w ./ z
        Eavg = dot(p, E)
        lnZ = -β * E0 + log(z)
        push!(cols["specific_heat"], β^2 * dot(p, (E .- Eavg) .^ 2) / L)
        push!(cols["entropy"], (lnZ + β * Eavg) / L)
        push!(cols["lnZ"], lnZ / L)
        for (n, v) in od
            push!(cols[n], dot(p, v))
        end
    end
    for n in [first.(od); "specific_heat"; "entropy"; "lnZ"]
        setcolumn!(td, n, cols[n])
    end
    return td
end

function simulate(
        method::ExactDiag, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t0 = time()
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    spec = diagonalize(model, ensemble; method.maxstates, method.maxblock, observables = obs,
        vectors = false)
    td = thermal_averages(spec, bs, obs, nsites(model); label = method_label(method))
    merge!(td.meta, standard_meta(method, model, ensemble))
    td.meta["nstates"] = sum(length, spec.blocks)
    td.meta["nblocks"] = length(spec.blocks)
    td.meta["maxblockdim"] = maximum(length, spec.blocks)
    td.meta["E0"] = minimum(minimum, spec.energies)
    td.meta["time_s"] = time() - t0
    return td
end

# Lanczos: Krylov bases of Hermitian matrices, and the ground state.
#
# Starting from a normalized vector v₁, the Lanczos recursion
#
#     β_j v_{j+1} = H v_j - α_j v_j - β_{j-1} v_{j-1},     α_j = ⟨v_j|H|v_j⟩,  β_j = ‖…‖,
#
# builds an orthonormal basis V = [v₁ … v_M] of the Krylov space span{v₁, Hv₁, …, H^{M-1}v₁} in
# which H is the real symmetric tridiagonal matrix T = V†HV (α on the diagonal, β next to it).
# Its eigenvalues (Ritz values) approximate the extremal eigenvalues of H after a few dozen steps,
# and f(H) v₁ ≈ V f(T) e₁ for smooth f (e.g. e^{-βH/2} v₁ in `ftlm.jl`).
#
# In floating point the v_j lose orthogonality once Ritz values converge ("ghost" copies of
# eigenvalues). We keep all vectors and re-orthogonalize every new one against all previous ones
# (classical Gram–Schmidt, repeated once if the first pass removed a large part of the vector:
# the DGKS criterion ‖w_after‖ < ‖w_before‖/√2): the cost is O(M² D) per run besides the M
# products H v, and the basis stays orthonormal to machine precision. If β_j vanishes, the Krylov
# space is invariant and the recursion stops early with exact results.
#
# The ground state uses explicit restarts: after M steps the lowest Ritz vector becomes the new
# v₁, until the residual ‖Hψ - Eψ‖ is below `tol`. Vectors in `orthogonal_to` are projected out at
# every step (deflation), which gives excited states one by one.

"""
    _lanczos!(V, H, Q; maxdim) -> (α, β)

Lanczos recursion with full re-orthogonalization, starting from the normalized vector `V[:, 1]`
and writing the basis into the columns of `V` (`D` rows, at least `maxdim` columns).
Vectors in the columns of `Q` (orthonormal) are projected out at every step. Returns the
diagonal `α` (length m ≤ maxdim) and off-diagonal `β` (length m - 1) of the tridiagonal matrix;
`m < maxdim` if an invariant subspace was found.
"""
function _lanczos!(V::AbstractMatrix, H, Q::AbstractMatrix; maxdim::Integer)
    D = size(V, 1)
    m = min(maxdim, D - size(Q, 2))
    α, β = Float64[], Float64[]
    w = similar(V, D)
    c = similar(V, m)
    for j in 1:m
        vj = view(V, :, j)
        mul!(w, H, vj)
        a = real(dot(vj, w))
        push!(α, a)
        j == m && break
        axpy!(-a, vj, w)
        j > 1 && axpy!(-β[j - 1], view(V, :, j - 1), w)
        scale = abs(a) + (j > 1 ? β[j - 1] : 0.0)
        b = norm(w)
        for _ in 1:2                                   # full re-orthogonalization
            Vj, cj = view(V, :, 1:j), view(c, 1:j)
            mul!(cj, Vj', w)
            mul!(w, Vj, cj, -1, 1)
            if size(Q, 2) > 0
                cq = Q' * w
                mul!(w, Q, cq, -1, 1)
            end
            bprev, b = b, norm(w)
            b ≥ bprev / sqrt(2) && break               # no cancellation: one pass is enough (DGKS)
        end
        b ≤ 1.0e-12 * max(scale, 1.0e-300) && break     # invariant subspace: T is exact
        push!(β, b)
        view(V, :, j + 1) .= w ./ b
    end
    return α, β
end

_orthonormal_columns(::Type{T}, D, ::Tuple{}) where {T} = zeros(T, D, 0)
_orthonormal_columns(::Type{T}, D, Q::AbstractMatrix) where {T} = Matrix{T}(Q)
_orthonormal_columns(::Type{T}, D, qs::AbstractVector{<:AbstractVector}) where {T} =
    isempty(qs) ? zeros(T, D, 0) : reduce(hcat, [Vector{T}(q) for q in qs])

"""
    lanczos_ground_state(H; krylovdim = 60, tol = 1e-10, maxrestarts = 200, v0 = nothing,
                         seed = 1234, orthogonal_to = ()) -> NamedTuple
    lanczos_ground_state(model, ensemble; kwargs...) -> NamedTuple

Lowest eigenvalue and eigenvector of the Hermitian matrix `H` (dense or sparse) by restarted
Lanczos with full re-orthogonalization. `H` only needs `mul!(y, H, x)` and `size`.

- `krylovdim`: Lanczos steps per restart (memory: `krylovdim + 1` vectors);
- `tol`: convergence when the residual `‖Hψ - Eψ‖ ≤ tol · max(1, |E|)`;
- `v0`: start vector (default: random, `MersenneTwister(seed)`);
- `orthogonal_to`: orthonormal vectors (a vector of vectors or the columns of a matrix) to
  project out, e.g. lower eigenvectors to get the next state.

Returns `(energy, vector, residual, converged, matvecs, restarts)`, so that
`E, ψ = lanczos_ground_state(H)` works.

The second form diagonalizes `bit_hamiltonian(model, block)` in every symmetry block of
`ensemble` and returns the lowest state, with the extra field `basis` (the [`BitBasis`](@ref)
of `vector`).

# Example
```julia
E, ψ = lanczos_ground_state(HeisenbergChain(L = 20), Canonical(Sz = 0))   # E = -8.6824733344
gs = lanczos_ground_state(Heisenberg(Cylinder(4, 4); J2 = 0.5), Canonical(Sz = 0))
gs.energy, gs.residual, length(gs.basis)                                   # dim 12870
```
"""
function lanczos_ground_state(
        H; krylovdim::Integer = 60, tol::Real = 1.0e-10, maxrestarts::Integer = 200, v0 = nothing,
        seed::Integer = 1234, orthogonal_to = ()
    )
    D = size(H, 1)
    size(H, 2) == D || throw(DimensionMismatch("H must be square"))
    T = (eltype(H) <: Real && (v0 === nothing || eltype(v0) <: Real)) ? Float64 : ComplexF64
    Q = _orthonormal_columns(T, D, orthogonal_to)
    size(Q, 2) < D || throw(ArgumentError("no vector is orthogonal to all of orthogonal_to"))
    M = max(2, min(krylovdim, D - size(Q, 2)))
    return _lanczos_ground_state!(zeros(T, D, M + 1), H, Q; tol, maxrestarts, v0, seed)
end

# The restarted Lanczos of `lanczos_ground_state` in the workspace V (D × (M + 1), M Lanczos steps
# per restart; reused by FTLM for its exact low states), orthogonal to the columns of Q.
function _lanczos_ground_state!(
        V::AbstractMatrix, H, Q::AbstractMatrix;
        tol::Real, maxrestarts::Integer, v0, seed::Integer
    )
    D, T = size(V, 1), eltype(V)
    M = size(V, 2) - 1                                 # `_lanczos!` stops at D - size(Q, 2) steps
    v = view(V, :, 1)
    if v0 === nothing
        rng = MersenneTwister(seed)
        v .= T <: Real ? randn(rng, D) : randn(rng, ComplexF64, D)
    else
        length(v0) == D || throw(DimensionMismatch("v0 has length $(length(v0)), H has size $D"))
        v .= v0
    end
    size(Q, 2) > 0 && mul!(v, Q, Q' * v, -1, 1)
    norm(v) > 0 || throw(ArgumentError("the start vector is zero after projection"))
    v ./= norm(v)
    E, ψ, res, matvecs = NaN, zeros(T, D), Inf, 0
    Hψ = similar(ψ)
    for restart in 0:maxrestarts
        α, β = _lanczos!(V, H, Q; maxdim = M)
        matvecs += length(α)
        F = eigen(SymTridiagonal(α, β))
        E = F.values[1]
        mul!(ψ, view(V, :, 1:length(α)), F.vectors[:, 1])
        ψ ./= norm(ψ)
        mul!(Hψ, H, ψ)
        matvecs += 1
        res = norm(Hψ .- E .* ψ)
        if res ≤ tol * max(1.0, abs(E))
            return (
                energy = E, vector = ψ, residual = res, converged = true, matvecs,
                restarts = restart,
            )
        end
        V[:, 1] .= ψ
    end
    @warn "lanczos_ground_state: not converged after $maxrestarts restarts (residual $res)"
    return (
        energy = E, vector = ψ, residual = res, converged = false, matvecs,
        restarts = maxrestarts,
    )
end

function lanczos_ground_state(model::AbstractModel, ens; kwargs...)
    op = bit_operator(model)
    best = nothing
    for b in bit_blocks(model, ens)
        H = bit_hamiltonian(op, b)
        r = length(b) ≤ 200 ? _dense_ground_state(H) : lanczos_ground_state(H; kwargs...)
        (best === nothing || r.energy < best.energy) && (best = (; r..., basis = b))
    end
    return best
end

# Small blocks: dense diagonalization (Lanczos restarts are pointless there).
function _dense_ground_state(H)
    F = eigen(Hermitian(Matrix(H)))
    ψ = F.vectors[:, 1]
    return (
        energy = F.values[1], vector = ψ, residual = norm(H * ψ - F.values[1] * ψ),
        converged = true, matvecs = 0, restarts = 0,
    )
end

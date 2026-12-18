# Full exact diagonalization with the bit representation: `BitED`.
#
# Same physics as `ExactDiag` (src/core/ed.jl): Z = Σ_n e^{-βE_n} and ⟨O⟩ = Σ_n e^{-βE_n}⟨n|O|n⟩/Z
# from the complete spectrum of every symmetry block, but all matrices come from the independent
# bit code (`bit_operator`, `bit_matrix`): the Hamiltonian from the model's parameters and
# bonds, the observables from their `Term`s with the bit ED's own local operators. Agreement of
# `BitED` and `ExactDiag` to machine precision is the independent check of the model terms and of
# the Jordan–Wigner conventions (test/test_ed.jl).
#
# Memory: one dense block at a time (the eigenvectors are dropped after the observables'
# diagonal elements ⟨n|O|n⟩ are computed): ≈ 16 D_max² bytes.

"""
    BitED(; maxstates = 10^7, maxblock = 13_000)

Full exact diagonalization, one symmetry block at a time, with the matrices of the independent
bit-representation code ([`bit_hamiltonian`](@ref), [`bit_operator`](@ref)) instead of
[`operator_matrix`](@ref). Use it to cross-check [`ExactDiag`](@ref); results agree to machine
precision.

- `maxstates`: bound on the number of states of the ensemble;
- `maxblock`: bound on the dimension of one dense block (12 870 states take ≈ 8 min and
  4 GB with 2 BLAS threads).

`simulate(BitED(), model, betas; ensemble, observables)` returns a [`ThermalData`](@ref)
labelled `"bitED"` with the same columns and `meta` keys as `ExactDiag` (`"nstates"`,
`"nblocks"`, `"maxblockdim"`, `"E0"`, `"time_s"`). Supported site types: `"S=1/2"`,
`"Fermion"`, `"Electron"`.

# Example
```julia
m = Hubbard(Cylinder(3, 2); U = 4.0, t2 = 0.3)
a = simulate(BitED(), m, [1.0, 4.0]; ensemble = Canonical(Nup = 3, Ndn = 3))
b = simulate(ExactDiag(), m, [1.0, 4.0]; ensemble = Canonical(Nup = 3, Ndn = 3))
maximum(abs, a["docc"] - b["docc"])          # ~1e-15
```
"""
struct BitED <: ThermalMethod
    maxstates::Int
    maxblock::Int
end
BitED(; maxstates::Integer = 10^7, maxblock::Integer = 13_000) = BitED(maxstates, maxblock)
method_label(::BitED) = "bitED"

# Is `o` the default energy observable H/L of `model`? Its ⟨n|o|n⟩ is then E_n/L.
_is_energy_observable(o::Observable, model) =
    o.name == "energy" && o.terms == energy_observable(model).terms

# Observable `op` in block `b`: a vector (the diagonal) if `op` is diagonal, else a sparse matrix;
# and the number of matrix elements leaving the block.
function _block_observable(op::BitOperator, b::BitBasis)
    A, dropped = _bit_matrix(op, b)
    isempty(op.offdiagonal) && return real(Vector(diag(A))), dropped
    return A, dropped
end

# Re ⟨v_n|O|v_n⟩ for the columns v_n of V (O diagonal, given as a vector, or sparse).
function _eigen_diagonal(O::AbstractVector, V::AbstractMatrix)
    d = zeros(size(V, 2))
    for n in axes(V, 2)
        s = 0.0
        @inbounds for i in axes(V, 1)
            s += O[i] * abs2(V[i, n])
        end
        d[n] = s
    end
    return d
end
_eigen_diagonal(O::SparseMatrixCSC, V::AbstractMatrix) = _diagonal_elements(O, V)

# Full spectrum of one block and ⟨n|O_k|n⟩ (nothing = energy observable, E_n / L).
function _exact_block(H::SparseMatrixCSC, Os, L::Integer)
    A = Matrix(H)
    F = eltype(A) <: Real ? eigen!(Symmetric(A)) : eigen!(Hermitian(A))
    d = [O === nothing ? F.values ./ L : _eigen_diagonal(O, F.vectors) for O in Os]
    return F.values, d
end

# Observable operators of the bit ED (nothing for the energy observable).
_bit_observables(model, obs) = [
    _is_energy_observable(o, model) ? nothing :
        bit_operator(o.terms, sitetype(model), nsites(model)) for o in obs
]

# The observables `ops` (from `_bit_observables`) in block `b`, as diagonals or sparse matrices
# (nothing stays nothing). Adds the number of matrix elements that leave the block to `dropped`.
function _block_observables!(dropped::Vector{Int}, ops, b::BitBasis)
    Os = Any[]
    for (k, op) in enumerate(ops)
        if op === nothing
            push!(Os, nothing)
        else
            O, nd = _block_observable(op, b)
            dropped[k] += nd
            push!(Os, O)
        end
    end
    return Os
end

function _warn_offblock(obs, dropped, offblock::Symbol)
    names = [o.name for (o, n) in zip(obs, dropped) if n > 0]
    isempty(names) && return nothing
    offblock == :error && throw(ArgumentError(_offblock_message(names)))
    offblock == :warn && @warn _offblock_message(names)
    return nothing
end

function simulate(
        method::BitED, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t0 = time()
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    L = nsites(model)
    blocks = bit_blocks(model, ensemble; maxstates = method.maxstates)
    for b in blocks
        length(b) ≤ method.maxblock || throw(ArgumentError(
            "BitED: block of dimension $(length(b)) > maxblock = $(method.maxblock); raise " *
                "maxblock (dense: 16 D² bytes, ∝ D³ time), use a smaller sector, or use FTLM"))
    end
    Hop, Oops = bit_operator(model), _bit_observables(model, obs)
    E = Float64[]
    od = [(o.name, Float64[]) for o in obs]
    dropped = zeros(Int, length(obs))
    for b in blocks
        Os = _block_observables!(dropped, Oops, b)
        Eb, db = _exact_block(bit_hamiltonian(Hop, b), Os, L)
        append!(E, Eb)
        foreach((x, y) -> append!(x[2], y), od, db)
    end
    _warn_offblock(obs, dropped, :warn)
    td = _thermal_columns(E, od, bs, L; label = method_label(method))
    merge!(td.meta, standard_meta(method, model, ensemble))
    td.meta["nstates"] = length(E)
    td.meta["nblocks"] = length(blocks)
    td.meta["maxblockdim"] = maximum(length, blocks)
    td.meta["E0"] = minimum(E)
    td.meta["time_s"] = time() - t0
    return td
end

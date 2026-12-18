# Operators on bit strings: sums of products of mode operators, and their sparse matrices.
#
# Every operator of the supported site types is a polynomial in three *elementary* operators
# per mode m (see `bit_basis.jl` for modes and the fermion order):
#
#     N_m      the occupation n_m (diagonal),
#     RAISE_m  sets bit m:   c†_m for fermions, S⁺ (σ⁺) for spins,
#     LOWER_m  clears bit m: c_m for fermions,  S⁻ (σ⁻) for spins.
#
# A `BitOperator` is `constant + Σ_k coef_k N-products + Σ_k coef_k (products with RAISE/LOWER)`.
# Applying a product to a basis state takes its factors right to left; RAISE/LOWER on fermion
# modes multiply by (-1)^{number of occupied modes below m} of the state they act on, which is
# all there is to fermion signs. The local operators are defined here from scratch (they do not
# use the ITensors matrices); for example on an "Electron" site j with modes u = 2(j-1),
# d = 2(j-1)+1:
#
#     "Cup" = LOWER_u,  "Cdagdn" = RAISE_d,  "Nupdn" = N_u N_d,  "Sz" = (N_u - N_d)/2,
#     "S+" = c†_↑ c_↓ = RAISE_u LOWER_d,      "F" = (1 - 2N_u)(1 - 2N_d).
#
# For spins, "Sz" = N - 1/2 and "Sx" = (RAISE + LOWER)/2, with bit = 1 meaning up. Products of
# `Term` factors are expanded into such monomials (`bit_operator(terms, sitetype, L)`), so any
# model given as a list of `Term`s can be checked against `ExactDiag`.

const _OP_N = 0x01
const _OP_RAISE = 0x02
const _OP_LOWER = 0x03

# A monomial: factors (kind, mode) in product order (the last one acts first).
const _Monomial = Vector{Tuple{UInt8, Int}}

"""
    BitTerm(coef, ops)

`coef × op₁ op₂ ⋯` with `ops::Vector{Tuple{UInt8,Int}}` = `(kind, mode)` factors in product
order (the last acts first); `kind` is `0x01` (N), `0x02` (RAISE: c† or S⁺) or `0x03` (LOWER:
c or S⁻). Building block of [`BitOperator`](@ref).
"""
struct BitTerm
    coef::ComplexF64
    ops::_Monomial
end

"""
    BitOperator

An operator on the bit strings of `L` sites of type `sitetype`:

    constant + Σ_k diagonal[k].coef ∏_{m ∈ mask_k} n_m + Σ_k offdiagonal[k] (a BitTerm),

Fields: `sitetype`, `L`, `constant::ComplexF64`, `diagonal::Vector{Tuple{UInt64,ComplexF64}}`
(`(mask, coef)`: the product of the occupations of the modes in `mask`),
`offdiagonal::Vector{BitTerm}` (products containing RAISE or LOWER factors).

Build with [`bit_operator`](@ref) (from `Term`s, from a model, or from a bond description) and
turn it into a sparse matrix with [`bit_matrix`](@ref). Operators can be added and scaled:
`A + B`, `2.0 * A`.
"""
struct BitOperator
    sitetype::String
    L::Int
    constant::ComplexF64
    diagonal::Vector{Tuple{UInt64, ComplexF64}}
    offdiagonal::Vector{BitTerm}
end

function Base.show(io::IO, op::BitOperator)
    constant = iszero(op.constant) ? "" : ", constant $(_real_or_complex(op.constant))"
    print(io, "BitOperator(\"", op.sitetype, "\", L = ", op.L, ", ", length(op.diagonal),
        " diagonal + ", length(op.offdiagonal), " off-diagonal terms", constant, ")")
    return nothing
end

_real_or_complex(c::Complex) = iszero(imag(c)) ? real(c) : c

"""
    isreal(op::BitOperator)

True if all coefficients of `op` are real; its matrices are then `Float64`.
"""
Base.isreal(op::BitOperator) = iszero(imag(op.constant)) &&
    all(t -> iszero(imag(t[2])), op.diagonal) && all(t -> iszero(imag(t.coef)), op.offdiagonal)

# ---------------------------------------------------------------------------------------------
# Polynomials in the elementary operators, and the local operators
# ---------------------------------------------------------------------------------------------

# A polynomial is a list of monomial => coefficient.
const _Poly = Vector{Pair{_Monomial, ComplexF64}}

function _poly_mul(a::_Poly, b::_Poly)
    out = _Poly()
    sizehint!(out, length(a) * length(b))
    for (ma, ca) in a, (mb, cb) in b
        push!(out, vcat(ma, mb) => ca * cb)
    end
    return out
end

const _LOCAL_OPS = Dict(
    "S=1/2" => ["Id", "Sz", "S+", "S-", "Sx", "Sy", "X", "Y", "Z", "ProjUp", "ProjDn"],
    "Fermion" => ["Id", "N", "C", "Cdag", "F"],
    "Electron" => ["Id", "Nup", "Ndn", "Ntot", "Nupdn", "Cup", "Cdagup", "Cdn", "Cdagdn",
        "Sz", "S+", "S-", "Sx", "Sy", "F", "Fup", "Fdn"],
)

# The local operator `name` on site j as a polynomial in the elementary mode operators.
# Spin operators use S = σ/2; "Sy" = (S⁺ - S⁻)/(2i).
function _local_poly(st::AbstractString, name::AbstractString, j::Integer)
    one = _Monomial()
    n(σ = 1) = [(_OP_N, _mode(st, j, σ))]
    up(σ = 1) = [(_OP_RAISE, _mode(st, j, σ))]
    dn(σ = 1) = [(_OP_LOWER, _mode(st, j, σ))]
    P(xs...) = _Poly([m => ComplexF64(c) for (m, c) in xs])
    name == "Id" && return P((one, 1))
    if st == "S=1/2"
        name == "Sz" && return P((n(), 1), (one, -1 / 2))
        name in ("S+", "Splus") && return P((up(), 1))
        name in ("S-", "Sminus") && return P((dn(), 1))
        name == "Sx" && return P((up(), 1 / 2), (dn(), 1 / 2))
        name == "Sy" && return P((up(), -im / 2), (dn(), im / 2))
        name == "X" && return P((up(), 1), (dn(), 1))
        name == "Y" && return P((up(), -im), (dn(), im))
        name == "Z" && return P((n(), 2), (one, -1))
        name == "ProjUp" && return P((n(), 1))
        name == "ProjDn" && return P((one, 1), (n(), -1))
    elseif st == "Fermion"
        name == "N" && return P((n(), 1))
        name == "C" && return P((dn(), 1))
        name == "Cdag" && return P((up(), 1))
        name == "F" && return P((one, 1), (n(), -2))
    elseif st == "Electron"
        name == "Nup" && return P((n(1), 1))
        name == "Ndn" && return P((n(2), 1))
        name == "Ntot" && return P((n(1), 1), (n(2), 1))
        name == "Nupdn" && return P((vcat(n(1), n(2)), 1))
        name == "Cup" && return P((dn(1), 1))
        name == "Cdagup" && return P((up(1), 1))
        name == "Cdn" && return P((dn(2), 1))
        name == "Cdagdn" && return P((up(2), 1))
        name == "Sz" && return P((n(1), 1 / 2), (n(2), -1 / 2))
        splus, sminus = vcat(up(1), dn(2)), vcat(up(2), dn(1))        # c†↑c↓ and c†↓c↑
        name == "S+" && return P((splus, 1))
        name == "S-" && return P((sminus, 1))
        name == "Sx" && return P((splus, 1 / 2), (sminus, 1 / 2))
        name == "Sy" && return P((splus, -im / 2), (sminus, im / 2))
        name == "Fup" && return P((one, 1), (n(1), -2))
        name == "Fdn" && return P((one, 1), (n(2), -2))
        name == "F" && return P((one, 1), (n(1), -2), (n(2), -2), (vcat(n(1), n(2)), 4))
    end
    throw(ArgumentError("bit ED: unknown operator \"$name\" for site type \"$st\"; " *
        "known: $(join(get(_LOCAL_OPS, st, String[]), ", "))"))
end

# Collect a polynomial into a BitOperator: merge equal monomials, write products of N factors as
# masks, drop zero coefficients.
function _bit_operator(st::AbstractString, L::Integer, poly::_Poly)
    constant = zero(ComplexF64)
    diag = Dict{UInt64, ComplexF64}()
    offd = Dict{_Monomial, ComplexF64}()
    for (m, c) in poly
        iszero(c) && continue
        if all(f -> f[1] == _OP_N, m)
            mask = UInt64(0)
            for (_, mode) in m
                mask |= UInt64(1) << mode
            end
            if mask == 0
                constant += c
            else
                diag[mask] = get(diag, mask, zero(ComplexF64)) + c
            end
        else
            offd[m] = get(offd, m, zero(ComplexF64)) + c
        end
    end
    diagonal = sort!([(k, v) for (k, v) in diag if !iszero(v)]; by = first)
    offdiagonal = sort!([BitTerm(v, k) for (k, v) in offd if !iszero(v)]; by = t -> t.ops)
    return BitOperator(String(st), Int(L), constant, diagonal, offdiagonal)
end

# The polynomial of a BitOperator (inverse of `_bit_operator`); diagonal masks are expanded into
# products of n_m.
function _poly(op::BitOperator)
    p = _Poly()
    iszero(op.constant) || push!(p, _Monomial() => op.constant)
    for (mask, c) in op.diagonal
        push!(p, [(_OP_N, m) for m in 0:63 if (mask >> m) & 1 == 1] => c)
    end
    append!(p, [t.ops => t.coef for t in op.offdiagonal])
    return p
end

function _check_same_space(a::BitOperator, b::BitOperator)
    (a.sitetype == b.sitetype && a.L == b.L) ||
        throw(ArgumentError("operators on different spaces: $(a.sitetype), L = $(a.L) and " *
            "$(b.sitetype), L = $(b.L)"))
end
function Base.:+(a::BitOperator, b::BitOperator)
    _check_same_space(a, b)
    return _bit_operator(a.sitetype, a.L, vcat(_poly(a), _poly(b)))
end
Base.:*(c::Number, a::BitOperator) =
    _bit_operator(a.sitetype, a.L, [m => c * x for (m, x) in _poly(a)])
Base.:*(a::BitOperator, c::Number) = c * a

"""
    bit_operator(terms::AbstractVector{Term}, sitetype, L) -> BitOperator
    bit_operator(o::Observable, sitetype, L) -> BitOperator

The operator `Σ terms` written with the bit-ED's own definitions of the local operators (not the
ITensors matrices). Products are expanded in the order written, fermionic factors as mode
operators with their signs (the Jordan–Wigner strings of `Term` are implicit, as in `OpSum`).

Known operators: S=1/2: `Id Sz S+ S- Sx Sy X Y Z ProjUp ProjDn`; Fermion: `Id N C Cdag F`;
Electron: `Id Nup Ndn Ntot Nupdn Cup Cdagup Cdn Cdagdn Sz S+ S- Sx Sy F Fup Fdn`. Others throw.

# Example
```julia
op = bit_operator([Term(-1.0, "Cdag" => 1, "C" => 3)], "Fermion", 3)   # -c†_1 c_3
b = bit_basis("Fermion", 3, Canonical(N = 2))     # states 0b011, 0b101, 0b110 (bit j-1 = site j)
Matrix(bit_matrix(op, b))
# only ⟨011|(-c†_1 c_3)|110⟩ = +1: c_3 passes the particle on site 2 (sign -1)
```
"""
function bit_operator(terms::AbstractVector{Term}, st::AbstractString, L::Integer)
    _check_bit_sitetype(st)
    poly = _Poly()
    for t in terms
        any(o -> !(1 ≤ last(o) ≤ L), t.ops) &&
            throw(ArgumentError("term $t acts outside sites 1:$L"))
        p = _Poly([_Monomial() => t.coef])
        for (name, j) in t.ops
            p = _poly_mul(p, _local_poly(st, name, j))
        end
        append!(poly, p)
    end
    return _bit_operator(st, L, poly)
end
bit_operator(o::Observable, st::AbstractString, L::Integer) = bit_operator(o.terms, st, L)

# ---------------------------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------------------------

# Apply the monomial `ops` (product order: the last factor acts first) to the state s. Returns
# (image, sign) with sign = 0 if the state is annihilated.
@inline function _apply_monomial(ops::_Monomial, fermionic::Bool, s::UInt64)
    sign = 1
    @inbounds for k in length(ops):-1:1
        kind, m = ops[k]
        bit = UInt64(1) << m
        occupied = (s & bit) != 0
        if kind == _OP_N
            occupied || return (s, 0)
        elseif kind == _OP_RAISE
            occupied && return (s, 0)
            fermionic && (sign *= _fermion_sign(s, m))
            s |= bit
        else
            occupied || return (s, 0)
            fermionic && (sign *= _fermion_sign(s, m))
            s &= ~bit
        end
    end
    return (s, sign)
end

# Sort the column entries (rows, vals) by row, add up duplicates and drop zeros; appends to the
# CSC arrays. Insertion sort: a column has few entries.
function _append_column!(rowval, nzval, rows::Vector{Int}, vals::Vector)
    for i in 2:length(rows)
        r, v = rows[i], vals[i]
        k = i - 1
        while k ≥ 1 && rows[k] > r
            rows[k + 1], vals[k + 1] = rows[k], vals[k]
            k -= 1
        end
        rows[k + 1], vals[k + 1] = r, v
    end
    i = 1
    while i ≤ length(rows)
        r, v = rows[i], vals[i]
        while i < length(rows) && rows[i + 1] == r
            i += 1
            v += vals[i]
        end
        iszero(v) || (push!(rowval, r); push!(nzval, v))
        i += 1
    end
    return nothing
end

"""
    bit_matrix(op::BitOperator, basis::BitBasis; strict = false) -> SparseMatrixCSC

Matrix `⟨s|op|s′⟩` of `op` in `basis` (`Float64` if `op` has real coefficients, else
`ComplexF64`). Images outside the basis are dropped, which is exact for block-diagonal thermal
averages; `strict = true` throws an `ArgumentError` instead (use it for Hamiltonians, where an
image outside the block means a wrong conservation law).

# Example
```julia
b = bit_basis("S=1/2", 2, Canonical(Sz = 0))                 # states 0b01, 0b10
bit_matrix(bit_operator([Term(0.5, "S+" => 1, "S-" => 2)], "S=1/2", 2), b)   # [0 0.5; 0 0]
```
"""
bit_matrix(op::BitOperator, b::BitBasis; strict::Bool = false) = first(_bit_matrix(op, b; strict))

# The matrix and the number of dropped matrix elements (images outside the basis).
function _bit_matrix(op::BitOperator, b::BitBasis; strict::Bool = false)
    (op.sitetype == b.sitetype && op.L == b.L) || throw(ArgumentError(
        "operator on $(op.sitetype) × $(op.L) and basis $(b.sitetype) × $(b.L) do not match"))
    T = isreal(op) ? Float64 : ComplexF64
    conv(x) = T <: Real ? real(x) : x
    n = length(b)
    fermionic = _fermionic_modes(b.sitetype)
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    rowval, nzval = Int[], T[]
    sizehint!(rowval, n * (1 + length(op.offdiagonal) ÷ 2))
    sizehint!(nzval, n * (1 + length(op.offdiagonal) ÷ 2))
    rows, vals = Int[], T[]
    dropped = 0
    for (col, s) in enumerate(b.states)
        empty!(rows)
        empty!(vals)
        d = op.constant
        for (mask, c) in op.diagonal
            (s & mask) == mask && (d += c)
        end
        iszero(d) || (push!(rows, col); push!(vals, conv(d)))
        for t in op.offdiagonal
            s2, sgn = _apply_monomial(t.ops, fermionic, s)
            sgn == 0 && continue
            row = bit_index(b, s2)
            if row == 0
                strict && throw(ArgumentError(
                    "bit ED: the operator maps the state $(bit_config(b, s)) out of the block " *
                        "($(b.charges)); check the conserved quantities"))
                dropped += 1
                continue
            end
            push!(rows, row)
            push!(vals, conv(sgn * t.coef))
        end
        _append_column!(rowval, nzval, rows, vals)
        colptr[col + 1] = length(rowval) + 1
    end
    return SparseMatrixCSC(n, n, colptr, rowval, nzval), dropped
end

# Hermiticity of a sparse matrix without forming A - A': every stored A[i, j] is compared with
# A[j, i], found by binary search in column i.
function _is_hermitian(A::SparseMatrixCSC; rtol = 1.0e-12)
    size(A, 1) == size(A, 2) || return false
    rv, nz = rowvals(A), nonzeros(A)
    scale = isempty(nz) ? 1.0 : max(1.0, maximum(abs, nz))
    for j in axes(A, 2), p in nzrange(A, j)
        i = rv[p]
        r = nzrange(A, i)
        k = searchsortedfirst(view(rv, r), j)
        aji = (k ≤ length(r) && rv[r[k]] == j) ? nz[r[k]] : zero(eltype(A))
        abs(nz[p] - conj(aji)) ≤ rtol * scale || return false
    end
    return true
end

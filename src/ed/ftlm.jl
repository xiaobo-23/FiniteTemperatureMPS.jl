# Finite-temperature Lanczos method (FTLM).
#
# Idea (Jaklič & Prelovšek, PRB 49, 5065 (1994); review: Prelovšek & Bonča, arXiv:1111.5931)
# ------------------------------------------------------------------------------------------
# Thermal traces are estimated with random vectors and Lanczos quadrature. In a symmetry block of
# dimension D, a random vector |r⟩ with independent entries ±1/√D has E[|r⟩⟨r|] = 1/D, so
#
#     Tr f(H) = D · E[⟨r| f(H) |r⟩]                                     (stochastic trace).
#
# M Lanczos steps from |r⟩ give V = [v₁ = r, …, v_M] and T = V†HV = U diag(ε) Uᵀ, and
#
#     ⟨r| f(H) |r⟩ ≈ Σ_j c_j² f(ε_j),       c_j = U_{1j}                (Lanczos quadrature),
#
# exact for polynomials f of degree < 2M. With R random vectors per block (index r):
#
#     Z      ≈ (1/R) Σ_r Σ_blocks D Σ_j c_j² e^{-βε_j},
#     ⟨H⟩    ≈ (1/RZ) Σ_r Σ_blocks D Σ_j c_j² ε_j e^{-βε_j},   ⟨H²⟩ with ε_j²,
#     ⟨O⟩    ≈ (1/RZ) Σ_r Σ_blocks D ⟨φ_r|O|φ_r⟩,  |φ_r⟩ = e^{-βH/2}|r⟩ ≈ V U (e^{-βε/2} ∘ c).
#
# The observable uses the symmetric form Tr e^{-βH/2} O e^{-βH/2} (`symmetric = true`, the
# "low-temperature Lanczos method" of Aichhorn et al., PRB 67, 161103 (2003)): as β → ∞, φ_r
# tends to the ground state for every r and ⟨O⟩ to the exact ground-state value. The original
# form, ⟨O⟩ ≈ (D/RZ) Σ_r Σ_j e^{-βε_j} ⟨r|O|ψ_j⟩⟨ψ_j|r⟩ with Ritz vectors ψ_j = V U[:, j]
# (`symmetric = false`), keeps a statistical error ~ 1/√R as T → 0.
#
# Error sources and their control
# -------------------------------
# 1. Statistics (the only significant one): independent random vectors, so error bars come from
#    a jackknife over r (the ratios ⟨H⟩ = E₁/Z etc. are biased at O(1/R), far below the error
#    bar). The relative error of a trace is ~ 1/√(R D_eff), with D_eff = e^{S(T)} the number of
#    thermally relevant states: tiny at high T in large blocks, large at low T or in small blocks.
#    ln Z and the entropy are the worst at low T: Z_r → D|⟨r|ψ₀⟩|², whose relative fluctuation
#    is ~√2 per vector, so lnZ and S have an error ~ √(2/R)/L that does not vanish as T → 0.
#    `nexact = K` removes this ("orthogonalized FTLM", Morita & Tohyama, PRR 2, 013205 (2020)):
#    the K lowest states of every sampled block are computed (deflated Lanczos) and summed
#    exactly, and the random vectors are projected onto their complement (weight D‖(1-QQ†)r‖²);
#    FTLM then only describes the states above, which matter at higher T where it is good.
#    Measured (Heisenberg chain L = 14, Sz = 0, R = 20, mean over 10 seeds): the error of lnZ/L
#    at β = 8 drops from 1.2e-2 (K = 0) to 2.4e-5 (K = 4), that of E/L from 6.8e-4 to 2.0e-5.
#    Error bars: over 2800 (β, column) points of 6 models × 10 seeds, 68.5 % / 94.4 % / 99.2 %
#    of the deviations from full ED lie within 1σ / 2σ / 3σ (Gaussian: 68.3 / 95.4 / 99.7 %);
#    the smallest sector (924 states) gives 91 % within 2σ. (examples/ed_ftlm_validation.jl)
# 2. Krylov truncation: the quadrature is exact for polynomials of degree < 2M; e^{-βH} needs
#    degree ≈ βW/2 (W = bandwidth), so M = 100 is converged far beyond β = 8 for the benchmarks
#    (Hubbard chain L = 8, β ≤ 8: M = 40 changes the results by 2e-10, M ≥ 60 by < 1e-14).
#    Blocks smaller than `fulldim` are diagonalized exactly (no randomness, no truncation).
# 3. Finite size: none relative to ED (same model, same sector); FTLM is ED with stochastic
#    traces. FTLM fails when the sector's thermal weight sits in a few low states that the
#    random vectors resolve badly (low T, small blocks without `nexact`): look at the error bars.
#
# Implementation notes: full re-orthogonalization (`_lanczos!`) keeps T exact up to roundoff; the
# vectors of a block are drawn from `MersenneTwister(seed)` in block order, so results are
# reproducible; energies are shifted by the lowest Ritz/exact energy before exponentiating. With
# more β values than Lanczos steps, each observable is first projected onto the Ritz vectors,
# G = Uᵀ V†OV U (M × M, cost O(D M²) per vector, in blocks of columns of a ≤ 512 MB scratch
# matrix), and ⟨φ|O|φ⟩ = aᵀ G a costs O(M²) per β; otherwise φ = V U a is formed for every β
# (O(D M) each). Both give the same numbers up to roundoff.
# Memory: the sparse H (16 bytes per nonzero; observables that are not diagonal as much again),
# the Krylov workspace V (M + 1 vectors of the block, shared with the `nexact` ground-state
# runs) and the scratch matrix. Example: Heisenberg Cylinder(6, 4), Sz = 0 (2 704 156 states,
# 64 M nonzeros): H 1.0 GB, V 2.2 GB (M = 100), scratch 0.5 GB. With M = 60
# (data/reference/W4.dat: 200 vectors, 4 exact states) one random vector takes ≈ 12 s on 2 BLAS
# threads, peak RSS 4.6 GB.

"""
    FTLM(; nvectors = 50, krylovdim = 100, seed = 1234, fulldim = 1000, nexact = 0,
         symmetric = true, maxstates = 10^8, verbose = false)

Finite-temperature Lanczos method (Jaklič & Prelovšek): thermal traces from `nvectors` random
vectors per symmetry block and `krylovdim` Lanczos steps each, using the sparse matrices of the
bit ED ([`bit_hamiltonian`](@ref)). For sectors too large for full ED (≳ 10⁴ states); see the
comments at the top of `src/ed/ftlm.jl` for the equations and error sources.

- `nvectors` (R ≥ 2): random vectors per block; error bars ∝ 1/√R (jackknife over vectors);
- `krylovdim` (M): Lanczos steps per vector (memory: M + 1 vectors of the block);
- `seed`: `MersenneTwister(seed)` for the random vectors (±1 entries, random phases if `H` is
  complex);
- `fulldim`: blocks with at most `fulldim` states are diagonalized exactly instead;
- `nexact` (K): the K lowest states of each sampled block are computed by deflated Lanczos and
  counted exactly; the random vectors are projected onto their complement ("orthogonalized
  FTLM"). Removes the low-T error of `lnZ` and `entropy` and reduces all low-T errors (by
  10–100× at β = 8 for K = 4 in the tests), at the cost of K ground-state Lanczos runs per
  sampled block. Recommended for T below the first gaps;
- `symmetric`: observables as `⟨r|e^{-βH/2} O e^{-βH/2}|r⟩` (exact as T → 0) instead of the
  original `Σ_j e^{-βε_j}⟨r|O|ψ_j⟩⟨ψ_j|r⟩`;
- `maxstates`: bound on the number of states of the ensemble;
- `verbose`: print progress (per block; in sampled blocks also after the exact states and
  every 10 vectors). It does not change the results and is not part of `describe(method)`
  (the `"method"` metadata).

`simulate(FTLM(…), model, betas; ensemble, observables)` returns a [`ThermalData`](@ref)
labelled `"FTLM"` with the standard columns (`energy`, observables, `specific_heat`,
`entropy`, `lnZ`, all per site) and their standard errors (`errorbars(td, name)`). `meta`:
[`standard_meta`](@ref) plus `"nstates"`, `"nblocks"`, `"maxblockdim"`, `"nsampled_blocks"`
(blocks treated stochastically), `"nexact_states"` (states summed exactly), `"nvectors"`,
`"krylovdim"`, `"seed"`, `"fulldim"`, `"nexact"`, `"symmetric"`, `"E0"` (lowest energy found),
`"E_exact"` (the ≤ 10 lowest energies summed exactly: the `nexact` lowest states of sampled
blocks and the spectra of blocks ≤ `fulldim`), `"nsamples"` (= R), `"nchains"` (= 1),
`"tau_int"` (= 1/2 per β: the random vectors are independent, there is no Markov chain) and
`"time_s"`.

Supported site types: `"S=1/2"`, `"Fermion"`, `"Electron"`. Off-block matrix elements of
observables are dropped with a warning, as in [`ExactDiag`](@ref).

# Example
```julia
m = Heisenberg(Cylinder(4, 4); J2 = 0.5)                         # Sz = 0: 12 870 states
td = simulate(FTLM(nvectors = 40, seed = 7), m, [0.5, 1.0, 2.0]; ensemble = Canonical(Sz = 0))
td["energy"], errorbars(td, "energy")
```
"""
struct FTLM <: ThermalMethod
    nvectors::Int
    krylovdim::Int
    seed::Int
    fulldim::Int
    nexact::Int
    symmetric::Bool
    maxstates::Int
    verbose::Bool
end
function FTLM(;
        nvectors::Integer = 50, krylovdim::Integer = 100, seed::Integer = 1234,
        fulldim::Integer = 1000, nexact::Integer = 0, symmetric::Bool = true,
        maxstates::Integer = 10^8, verbose::Bool = false
    )
    nvectors ≥ 2 ||
        throw(ArgumentError("FTLM: nvectors ≥ 2 is needed for error bars, got $nvectors"))
    krylovdim ≥ 2 || throw(ArgumentError("FTLM: krylovdim must be ≥ 2, got $krylovdim"))
    (fulldim ≥ 0 && nexact ≥ 0) || throw(ArgumentError("FTLM: fulldim and nexact must be ≥ 0"))
    return FTLM(nvectors, krylovdim, seed, fulldim, nexact, symmetric, maxstates, verbose)
end
method_label(::FTLM) = "FTLM"
# `verbose` only controls printing, so it is left out of the description (meta "method").
describe(m::FTLM) =
    "FTLM(" * join(("$f=$(getfield(m, f))" for f in fieldnames(FTLM) if f !== :verbose), ", ") * ")"

# Contribution of one random vector in one block. Energies are measured from `shift` (the lowest
# Ritz value): z[iβ] = Σ_j c_j² e^{-β(ε_j - shift)}, e1 = Σ c² (ε - shift) e^{…}, e2 with
# (ε - shift)², o[iβ, k] = ⟨O_k⟩-trace with the same exponential factor; all times `weight`.
struct _FTLMSample
    shift::Float64
    weight::Float64
    z::Vector{Float64}
    e1::Vector{Float64}
    e2::Vector{Float64}
    o::Matrix{Float64}
end

# A random start vector: ±1 entries (real) or random phases (complex), normalized.
function _random_vector!(rng::AbstractRNG, v::AbstractVector{T}) where {T}
    if T <: Real
        for i in eachindex(v)
            v[i] = rand(rng, Bool) ? one(T) : -one(T)
        end
    else
        for i in eachindex(v)
            v[i] = cis(2π * rand(rng))
        end
    end
    v ./= sqrt(length(v))
    return v
end

# Re ⟨φ|O|φ⟩ for an observable stored as a diagonal (vector) or a sparse matrix.
function _expectation(O::AbstractVector, φ::AbstractVector)
    s = 0.0
    @inbounds for i in eachindex(φ)
        s += O[i] * abs2(φ[i])
    end
    return s
end
_expectation(O::SparseMatrixCSC, φ::AbstractVector) = real(dot(φ, O * φ))

# O|r⟩ for the original (asymmetric) FTLM form.
_apply(O::AbstractVector, r::AbstractVector) = O .* r
_apply(O::SparseMatrixCSC, r::AbstractVector) = O * r

# One random vector: Lanczos from the normalized start vector in V[:, 1] (orthogonal to Q),
# quadrature for all β. `Os[k] === nothing` marks the energy observable (H/L). With a scratch
# matrix `work` (many β values), the observables are first projected onto the Ritz vectors.
function _ftlm_sample(H, Os, V, Q, weight, betas, L, symmetric::Bool, work = nothing)
    α, β = _lanczos!(V, H, Q; maxdim = size(V, 2) - 1)
    m = length(α)
    F = eigen(SymTridiagonal(α, β))
    ε, U = F.values, F.vectors
    c = U[1, :]
    shift = ε[1]
    nb = length(betas)
    z, e1, e2, o = zeros(nb), zeros(nb), zeros(nb), zeros(nb, length(Os))
    Vm = view(V, :, 1:m)
    projected = symmetric && work !== nothing
    if !symmetric                       # g_k = Uᵀ V† O_k r, once per observable
        g = [O === nothing ? nothing : U' * (Vm' * _apply(O, view(V, :, 1))) for O in Os]
    elseif projected                    # G_k = Re Uᵀ V† O_k V U, once per observable
        G = [O === nothing ? nothing : _ritz_observable(O, Vm, U, work) for O in Os]
    end
    φ = similar(V, symmetric && !projected ? size(V, 1) : 0)
    for (ib, b) in enumerate(betas)
        w = exp.(-b .* (ε .- shift))
        z[ib] = weight * sum(c .^ 2 .* w)
        e1[ib] = weight * sum(c .^ 2 .* (ε .- shift) .* w)
        e2[ib] = weight * sum(c .^ 2 .* (ε .- shift) .^ 2 .* w)
        a = c .* sqrt.(w)               # φ = e^{-βH/2}|r⟩ ≈ V U a
        symmetric && !projected && any(!isnothing, Os) && mul!(φ, Vm, U * a)
        for (k, O) in enumerate(Os)
            if O === nothing
                o[ib, k] = (e1[ib] + shift * z[ib]) / L
            elseif projected
                o[ib, k] = weight * dot(a, G[k], a)
            elseif symmetric
                o[ib, k] = weight * _expectation(O, φ)
            else
                o[ib, k] = weight * real(sum(c .* w .* conj.(g[k])))
            end
        end
    end
    return _FTLMSample(shift, weight, z, e1, e2, o)
end

# The observable between Ritz vectors, G = Re Uᵀ (V† O V) U (m × m), so that
# ⟨φ|O|φ⟩ = aᵀ G a for φ = V U a with real a. O V is formed a few columns at a time in `work`.
function _ritz_observable(O, Vm::AbstractMatrix, U::AbstractMatrix, work::AbstractMatrix)
    m, nw = size(Vm, 2), size(work, 2)
    P = zeros(eltype(Vm), m, m)
    for j0 in 1:nw:m
        js = j0:min(j0 + nw - 1, m)
        Wj = view(work, :, 1:length(js))
        _apply!(Wj, O, view(Vm, :, js))
        mul!(view(P, :, js), Vm', Wj)
    end
    return U' * real(P) * U             # aᵀ P a = aᵀ Re(P) a for Hermitian P and real a
end
_apply!(W::AbstractMatrix, O::AbstractVector, X::AbstractMatrix) = (W .= O .* X)
_apply!(W::AbstractMatrix, O::SparseMatrixCSC, X::AbstractMatrix) = mul!(W, O, X)

# The K lowest eigenpairs of H by deflated Lanczos (one state at a time), in the workspace V.
function _lowest_states!(V::AbstractMatrix, H, K::Integer, seed::Integer)
    Q = zeros(eltype(V), size(H, 1), K)
    E = Float64[]
    for k in 1:K
        Qk = view(Q, :, 1:(k - 1))
        gs = _lanczos_ground_state!(
            V, H, Qk; tol = 1.0e-10, maxrestarts = 200, v0 = nothing, seed = seed + k - 1
        )
        gs.converged || @warn "FTLM: excited state $k not converged (residual $(gs.residual))"
        ψ = gs.vector
        mul!(ψ, Qk, Qk' * ψ, -1, 1)      # re-orthogonalize (roundoff)
        ψ ./= norm(ψ)
        Q[:, k] .= ψ
        push!(E, gs.energy)
    end
    return E, Q
end

# Columns of the scratch matrix for the projected observables: about 2^26 numbers (512 MB).
_work_columns(D::Integer, m::Integer) = clamp(2^26 ÷ max(D, 1), 1, m)

# All samples of one block that is too large for full ED. Exact low states (nexact) are appended
# to Eex/dex.
function _ftlm_block!(samples, Eex, dex, H, Os, method::FTLM, rng, betas, L, t0)
    D = size(H, 1)
    K = min(method.nexact, D - 2)
    T = eltype(H) <: Real ? Float64 : ComplexF64
    M = min(method.krylovdim, D - K)
    V = zeros(T, D, M + 1)              # Krylov workspace, for the exact states and the samples
    Q = zeros(T, D, 0)
    if K > 0
        Ek, Q = _lowest_states!(V, H, K, method.seed)
        append!(Eex, Ek)
        for (k, O) in enumerate(Os)
            append!(dex[k],
                O === nothing ? Ek ./ L : [_expectation(O, view(Q, :, i)) for i in 1:K])
        end
        method.verbose && _ftlm_progress(t0, "$K exact states, E = ", round.(Ek; digits = 8))
    end
    # Many β values: project the observables onto the Ritz vectors once per sample (O(D M²))
    # instead of forming e^{-βH/2}|r⟩ for every β (O(D M) each).
    many = method.symmetric && length(betas) > M && any(!isnothing, Os)
    work = many ? zeros(T, D, _work_columns(D, M)) : nothing
    for r in 1:method.nvectors
        v = view(V, :, 1)
        _random_vector!(rng, v)
        K > 0 && mul!(v, Q, Q' * v, -1, 1)
        nv = norm(v)
        v ./= nv
        push!(samples[r], _ftlm_sample(H, Os, V, Q, D * nv^2, betas, L, method.symmetric, work))
        method.verbose && (r % 10 == 0 || r == method.nvectors) &&
            _ftlm_progress(t0, "vector $r/$(method.nvectors)")
    end
    return nothing
end

function _ftlm_progress(t0, msg...)
    println("FTLM: ", msg..., " (", round(time() - t0; digits = 1), " s)")
    flush(stdout)
    return nothing
end

# Thermal columns from sample totals: Z[iβ], E1 = Σ (E - Eref) e^{-β(E - Eref)}, E2 likewise with
# (E - Eref)², O[iβ, k] (energy observable included), with energies measured from Eref.
function _ftlm_columns(Z, E1, E2, O, betas, Eref, L, names)
    cols = Dict{String, Vector{Float64}}()
    e = E1 ./ Z                                       # ⟨H⟩ - Eref
    for (k, n) in enumerate(names)
        cols[n] = O[:, k] ./ Z
    end
    lnZ = log.(Z) .- betas .* Eref
    cols["specific_heat"] = betas .^ 2 .* (E2 ./ Z .- e .^ 2) ./ L
    cols["lnZ"] = lnZ ./ L
    cols["entropy"] = (lnZ .+ betas .* (e .+ Eref)) ./ L
    return cols
end

# Totals per random vector r over all blocks, with energies measured from Eref (the lowest energy
# found): row r of Zr, E1r, E2r (and Or[r, :, :]) is the exact part (Eex, dex: full blocks and
# `nexact` states) plus the samples of vector r.
function _ftlm_totals(samples, Eex, dex, bs)
    Eref = minimum(Eex; init = Inf)
    for s in samples, x in s
        Eref = min(Eref, x.shift)
    end
    R, nb, no = length(samples), length(bs), length(dex)
    Zex, E1ex, E2ex, Oex = zeros(nb), zeros(nb), zeros(nb), zeros(nb, no)
    for (ib, β) in enumerate(bs)
        w = exp.(-β .* (Eex .- Eref))
        Zex[ib] = sum(w)
        E1ex[ib] = sum(w .* (Eex .- Eref))
        E2ex[ib] = sum(w .* (Eex .- Eref) .^ 2)
        for k in 1:no
            Oex[ib, k] = sum(w .* dex[k])
        end
    end
    Zr, E1r, E2r, Or = zeros(R, nb), zeros(R, nb), zeros(R, nb), zeros(R, nb, no)
    for r in 1:R
        Zr[r, :] .= Zex
        E1r[r, :] .= E1ex
        E2r[r, :] .= E2ex
        Or[r, :, :] .= Oex
        for x in samples[r]
            δ = x.shift - Eref                       # ≥ 0
            f = exp.(-bs .* δ)
            Zr[r, :] .+= f .* x.z
            E1r[r, :] .+= f .* (x.e1 .+ δ .* x.z)
            E2r[r, :] .+= f .* (x.e2 .+ 2δ .* x.e1 .+ δ^2 .* x.z)
            Or[r, :, :] .+= f .* x.o
        end
    end
    return Eref, Zr, E1r, E2r, Or
end

# The columns from the totals of all R vectors, with jackknife error bars from the leave-one-out
# sums S - x_j (O(R) work).
function _ftlm_estimates(label, Zr, E1r, E2r, Or, bs, Eref, L, names)
    R = size(Zr, 1)
    sZ, sE1, sE2 = vec(sum(Zr; dims = 1)), vec(sum(E1r; dims = 1)), vec(sum(E2r; dims = 1))
    sO = dropdims(sum(Or; dims = 1); dims = 1)
    est(n, z, e1, e2, o) = _ftlm_columns(z ./ n, e1 ./ n, e2 ./ n, o ./ n, bs, Eref, L, names)
    full = est(R, sZ, sE1, sE2, sO)
    jack = [
        est(R - 1, sZ - Zr[j, :], sE1 - E1r[j, :], sE2 - E2r[j, :], sO - Or[j, :, :])
            for j in 1:R
    ]
    td = ThermalData(label, bs)
    for n in [names; "specific_heat"; "entropy"; "lnZ"]
        θ = reduce(hcat, [j[n] for j in jack])           # nβ × R
        θbar = vec(mean(θ; dims = 2))
        err = sqrt.((R - 1) / R .* vec(sum((θ .- θbar) .^ 2; dims = 2)))
        setcolumn!(td, n, full[n]; errors = err)
    end
    return td
end

function simulate(
        method::FTLM, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t0 = time()
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    L = nsites(model)
    blocks = bit_blocks(model, ensemble; maxstates = method.maxstates)
    Hop, Oops = bit_operator(model), _bit_observables(model, obs)
    R = method.nvectors
    rng = MersenneTwister(method.seed)
    Eex, dex = Float64[], [Float64[] for _ in obs]     # exactly treated states
    samples = [_FTLMSample[] for _ in 1:R]             # samples[r]: vector r in every block
    dropped = zeros(Int, length(obs))
    nsampled = 0
    for (ib, b) in enumerate(blocks)
        H = bit_hamiltonian(Hop, b)
        Os = _block_observables!(dropped, Oops, b)
        if length(b) ≤ method.fulldim
            Eb, db = _exact_block(H, Os, L)
            append!(Eex, Eb)
            foreach(append!, dex, db)
        else
            nsampled += 1
            _ftlm_block!(samples, Eex, dex, H, Os, method, rng, bs, L, t0)
        end
        if method.verbose
            println("FTLM: block $ib/$(length(blocks)) ($(length(b)) states",
                length(b) ≤ method.fulldim ? ", exact" : "",
                ") done after $(round(time() - t0; digits = 1)) s")
            flush(stdout)
        end
    end
    _warn_offblock(obs, dropped, :warn)
    Eref, Zr, E1r, E2r, Or = _ftlm_totals(samples, Eex, dex, bs)
    names = [o.name for o in obs]
    td = _ftlm_estimates(method_label(method), Zr, E1r, E2r, Or, bs, Eref, L, names)
    merge!(td.meta, standard_meta(method, model, ensemble))
    td.meta["nstates"] = sum(length, blocks)
    td.meta["nblocks"] = length(blocks)
    td.meta["maxblockdim"] = maximum(length, blocks)
    td.meta["nsampled_blocks"] = nsampled
    td.meta["nexact_states"] = length(Eex)
    td.meta["nvectors"] = R
    td.meta["krylovdim"] = method.krylovdim
    td.meta["seed"] = method.seed
    td.meta["fulldim"] = method.fulldim
    td.meta["nexact"] = method.nexact
    td.meta["symmetric"] = method.symmetric
    td.meta["E0"] = Eref
    td.meta["E_exact"] = sort(Eex)[1:min(end, 10)]
    td.meta["nsamples"] = R
    td.meta["nchains"] = 1
    td.meta["tau_int"] = fill(0.5, length(bs))
    td.meta["time_s"] = time() - t0
    return td
end

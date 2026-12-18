# Exact-chain laboratory for METTS error bars (no MPS: dense e^{-βH/2}, exact collapse probabilities).
# Heisenberg chain L = 10, open, Sz = 0 sector (252 states) for the canonical cycles; full space for xz.
# Generates many independent runs (C chains × n kept samples after nwarmup) exactly as the package
# does (random z product state of the sector, then collapse k into cycle[mod1(k, end)]), applies
# several error estimators and reports their coverage against the exact thermal value.
#
# Shared by lab_errorbars, lab_drift, lab_splitrhat, lab_variants and lab_warmup.
using LinearAlgebra, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "..", "src", "core", "statistics.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "methods", "metts", "statistics.jl"))

const L = 10
const D = 2^L
# basis index x = 1 + Σ_k s_k 2^(k-1), s_k = 0 (up) or 1 (down)
spin(x, k) = ((x - 1) >> (k - 1)) & 1
function heisenberg_dense(L)
    H = zeros(2^L, 2^L)
    for x in axes(H, 1), j in 1:(L - 1)
        a, b = spin(x, j), spin(x, j + 1)
        H[x, x] += a == b ? 0.25 : -0.25
        if a != b
            y = ((x - 1) ⊻ (1 << (j - 1)) ⊻ (1 << j)) + 1
            H[y, x] += 0.5
        end
    end
    return H
end
const H = heisenberg_dense(L)
const SEC = [x for x in 1:D if count_ones(x - 1) == L ÷ 2]
const R2 = 1 / sqrt(2)
const PAIR = [1.0 0 0 0; 0 R2 R2 0; 0 R2 -R2 0; 0 0 0 1]
const HAD = [1.0 1.0; 1.0 -1.0] .* R2
eye(n) = Matrix{Float64}(I, n, n)
# kron(A, B): B acts on the fast (low) sites. Pairs (1,2)(3,4)…: PAIR on each pair (symmetric up to signs).
const UA = reduce(kron, fill(PAIR, L ÷ 2))
const UB = kron(eye(2), reduce(kron, fill(PAIR, L ÷ 2 - 1)), eye(2))
const UX = reduce(kron, fill(HAD, L))
const STAG = Diagonal([sum((iseven(k) ? 1 : -1) * (0.5 - spin(x, k)) for k in 1:L)^2 / L for x in 1:D])

# Columns of each U are the basis states in the selected sector (or full space).
function setup(β, idx, bases::Dict{Symbol, Matrix{Float64}})
    Hs = H[idx, idx]
    F = eigen(Symmetric(Hs))
    M = F.vectors * Diagonal(exp.(-β / 2 .* (F.values .- minimum(F.values)))) * F.vectors'
    w = exp.(-β .* (F.values .- minimum(F.values)))
    Z = sum(w)
    exact_e = dot(w, F.values) / Z / L
    exact_c = β^2 * (dot(w, F.values .^ 2) / Z - (dot(w, F.values) / Z)^2) / L
    S = Matrix(STAG)[idx, idx]
    exact_s = dot(w, diag(F.vectors' * S * F.vectors)) / Z
    data = Dict{Symbol, Any}()
    for (name, U) in bases
        MU = M * U
        r = vec(sum(abs2, MU; dims = 1))
        HMU = Hs * MU
        e = vec(sum(MU .* HMU; dims = 1)) ./ r ./ L
        h2 = vec(sum(abs2, HMU; dims = 1)) ./ r
        s = vec(sum(MU .* (S * MU); dims = 1)) ./ r
        data[name] = (; U, MU, r, e, h2, s)
    end
    return (; data, exact_e, exact_c, exact_s, β)
end

# cumulative transition table from basis a to basis b: column i = cumsum of |⟨j_b|M|i_a⟩|²
function trans(st, a::Symbol, b::Symbol)
    Q = (st.data[b].U' * st.data[a].MU) .^ 2       # Q[j, i]
    C = cumsum(Q; dims = 1)
    return C ./ C[end:end, :]
end

function tables(cycle, idx, β)
    bases = Dict(:z => eye(length(idx)))
    :A in cycle && (bases[:A] = UA[idx, idx])
    :B in cycle && (bases[:B] = UB[idx, idx])
    :x in cycle && (bases[:x] = UX)
    st = setup(β, idx, bases)
    T = Dict{Tuple{Symbol, Symbol}, Matrix{Float64}}()
    # Start in z. Only transitions in the cycle, including its wraparound, are needed.
    for (a, b) in zip((:z, cycle...), (cycle..., first(cycle)))
        haskey(T, (a, b)) || (T[(a, b)] = trans(st, a, b))
    end
    return st, T
end

nextstate(C, i, rng) = min(searchsortedfirst(view(C, :, i), rand(rng)), size(C, 1))

# One chain: samples x (energy), h2, s; sequence of bases: z, cycle[1], cycle[2], ...
function run_chain(st, T, cycle, nwarm, n, rng)
    nz = size(st.data[:z].U, 1)
    i = rand(rng, 1:nz)
    b = :z
    e, h2, s = zeros(n), zeros(n), zeros(n)
    for k in 1:(nwarm + n)
        if k > nwarm
            d = st.data[b]
            e[k - nwarm], h2[k - nwarm], s[k - nwarm] = d.e[i], d.h2[i], d.s[i]
        end
        k == nwarm + n && break
        nb = cycle[mod1(k, length(cycle))]
        i = nextstate(T[(b, nb)], i, rng)
        b = nb
    end
    return e, h2, s
end

# Estimators
# ---------------------------------------------------------------------------------------------
chi2_999(m) = m * (1 - 2 / (9m) + 3.090232 * sqrt(2 / (9m)))^3
function lag1(x)
    d = x .- mean(x); v = sum(abs2, d)
    v > 0 ? dot(view(d, 1:(length(d) - 1)), view(d, 2:length(d))) / v : 0.0
end
bins(x, b) = (n = length(x) ÷ b; off = length(x) - n * b; [mean(view(x, (off + (k - 1) * b + 1):(off + k * b))) for k in 1:n])
# binning analysis of one chain (mean only): the single-chain error bar that the multi-chain
# estimates are compared with
function binning_r1(x; minbins = 20)
    N = length(x)
    lv = []
    b = 1
    while N ÷ b ≥ minbins
        m = bins(x, b)
        push!(lv, (b = b, n = length(m), err = std(m) / sqrt(length(m)), r = lag1(m)))
        b *= 2
    end
    K = length(lv)
    test(k) = sum(l.n * max(l.r + 1 / l.n, 0.0)^2 for l in lv[k:K]) < chi2_999(K - k + 1)
    kstar = findfirst(test, 1:(K - 1))
    plateau = kstar === nothing ? (1:K) : (kstar:K)
    kbest = plateau[argmax([lv[k].err for k in plateau])]
    τ = lv[kbest].err^2 / (2 * lv[1].err^2)
    return (err = lv[kbest].err, tau = τ, conv = kstar !== nothing && lv[K].b ≥ 2τ)
end

# biased autocovariance of a chain at lag t
acov(y, t) = dot(view(y, 1:(length(y) - t)), view(y, (1 + t):length(y))) / length(y)

# Stan / Vehtari et al. (2021) multi-chain ESS with Geyer's initial monotone sequence.
# returns (err, tau (package convention 1/2 + Σρ), ess, rhat)
function stan_estimate(chs::Vector{Vector{Float64}})
    C = length(chs); n = length(chs[1])
    μ = mean.(chs)
    ys = [c .- m for (c, m) in zip(chs, μ)]
    W = mean(var.(chs))
    varplus = (n - 1) / n * W + (C > 1 ? var(μ) : 0.0)
    W > 0 || return (err = 0.0, tau = NaN, ess = NaN, rhat = NaN)
    ρ(t) = 1 - (W - mean(acov(y, t) for y in ys)) / varplus
    # Geyer initial positive sequence, then monotone
    rho = zeros(n + 2)
    rho[1] = 1.0                       # lag 0 at index 1
    ev, od = 1.0, ρ(1)
    rho[2] = od
    s = 1                              # last odd lag accepted
    while s < n - 4 && ev + od > 0
        ev, od = ρ(s + 1), ρ(s + 2)
        if ev + od ≥ 0
            rho[s + 2] = ev; rho[s + 3] = od
        end
        s += 2
    end
    maxs = s
    ev > 0 && (rho[maxs + 2] = ev)
    for t in 1:2:(maxs - 3)
        if rho[t + 2] + rho[t + 3] > rho[t] + rho[t + 1]
            rho[t + 2] = (rho[t] + rho[t + 1]) / 2
            rho[t + 3] = rho[t + 2]
        end
    end
    τ̂ = -1 + 2 * sum(rho[1:maxs]) + rho[maxs + 2]
    τ̂ = max(τ̂, 1 / log10(C * n))
    ess = C * n / τ̂
    err = sqrt(varplus / ess)
    rhat = C > 1 ? sqrt(varplus / W) : NaN
    return (err = err, tau = τ̂ / 2, ess = ess, rhat = rhat)
end
function rhat_split(chs)
    h = Vector{Float64}[]
    for c in chs
        m = length(c) ÷ 2
        push!(h, c[1:m]); push!(h, c[(end - m + 1):end])
    end
    n = length(h[1]); W = mean(var.(h)); vp = (n - 1) / n * W + var(mean.(h))
    W > 0 ? sqrt(vp / W) : NaN
end

# Sokal window on the multi-chain autocorrelation (Stan ρ̂_t), c = 6
function sokal_estimate(chs; c = 6)
    C = length(chs); n = length(chs[1])
    μ = mean.(chs)
    ys = [x .- m for (x, m) in zip(chs, μ)]
    W = mean(var.(chs))
    varplus = (n - 1) / n * W + (C > 1 ? var(μ) : 0.0)
    τ = 0.5
    for t in 1:(n - 1)
        τ += 1 - (W - mean(acov(y, t) for y in ys)) / varplus
        t ≥ c * τ && break
    end
    return (err = sqrt(varplus * 2τ / (C * n)), tau = τ)
end

# binning within chains + between-chain spread: bins of length b in each chain, deviations from the grand mean
function binmulti_estimate(chs; minbins_per_chain = 4)
    C = length(chs); n = length(chs[1])
    grand = mean(mean.(chs))
    lv = []
    b = 1
    while n ÷ b ≥ minbins_per_chain
        m = reduce(vcat, [bins(x, b) for x in chs])
        nb = length(m)
        push!(lv, (b = b, nb = nb, err = sqrt(sum(abs2, m .- grand) / (nb - 1) / nb)))
        b *= 2
    end
    return (err = maximum(l.err for l in lv), errlast = lv[end].err, b = lv[end].b)
end

between_estimate(chs) = (err = std(mean.(chs)) / sqrt(length(chs)),)

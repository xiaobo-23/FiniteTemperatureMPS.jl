# Statistics of samples from several independent Markov chains: the mean of an observable, its
# standard error with autocorrelation, the integrated autocorrelation time τ_int, the effective
# sample size and the Gelman–Rubin R̂. METTS (a Markov chain of typical states) gets its error
# bars here; Typicality (independent random states) uses τ_int and R̂ as checks. A new sampling
# method should use `markov_estimate` too, so that all methods report comparable error bars.
#
# This file uses only Statistics and LinearAlgebra, so it can be included on its own (e.g. in
# exact-chain studies of the estimator, experiments/metts/):
#
#     using Statistics, LinearAlgebra
#     include("src/core/statistics.jl")
#
# WHY THIS ESTIMATOR (see also the header of src/methods/metts.jl). The standard error of the mean
# of N correlated samples is σ = √(2τ_int Var/N): there are only N/(2τ_int) independent samples.
# τ_int = 1/2 + Σ_{t≥1} ρ(t) needs the autocorrelation function ρ(t) at all lags. METTS chains in
# a canonical sector mix the conserved charge by local moves (pair collapses swap the charges of
# two sites), so ρ(t) of the energy has a long tail of small amplitude: the charge pattern relaxes
# diffusively. Estimators that look at one chain of a few hundred samples truncate that tail and
# report error bars that are too small. In exact METTS chains (examples/metts_exact_chains.jl:
# Heisenberg L = 10, Sz = 0, dense e^{-βH/2}, 400 samples, 2000 repetitions), a binning analysis
# of a single chain gave error bars whose median was 0.70-0.80 of the true error at β ≤ 1: only
# 85-89% of the means were within 2σ (95% expected). Two ingredients fix most of it:
#   1. several independent chains (each from its own random start): the spread of the chain means
#      measures all correlations within a chain, the slow tail included;
#   2. a multi-chain estimate of τ_int (Vehtari, Gelman, Simpson, Carpenter & Bürkner, Bayesian
#      Analysis 16, 667 (2021), "Stan"): the autocorrelation of all chains around the grand mean,
#      summed with Geyer's initial monotone sequence.
# The error is the larger of the two estimates (2 and 1); `markov_estimate` returns both.
# The convergence diagnostic is the unsplit Gelman–Rubin R̂. The split-R̂ (every chain cut into
# halves, so that it also sees a drift common to all chains) was tested on the exact chains of the
# coverage study: it doubled the fraction of flagged runs at high temperature (37% instead of 22%
# at β = 0.25), and the runs that only it flagged had good error bars (97-98% within 2σ). Neither
# R̂ detects a small drift from a warm-up that is too short: the warm-up must be long enough
# (header of src/methods/metts.jl, section 3).

"""
    markov_estimate(chains) -> NamedTuple
    markov_estimate(x::AbstractVector{<:Real})

Mean of an observable measured along several independent Markov chains (`chains`: a vector of
equally long time series, e.g. the energies of the METTS of every chain), with a standard error that
accounts for autocorrelation. A single series `x` is treated as one chain. Independent samples are
the special case `tau_int = 1/2`.

Returns `(; value, error, tau_int, ess, rhat, error_within, error_between, nchains, n)`:
- `value`: the grand mean.
- `error_within`: `√(var⁺ ⋅ 2tau_int/(C n))`, the standard error from the autocorrelation of the
  chains (`C` chains of `n` samples; `var⁺` is the variance of all samples).
- `error_between`: `std(chain means)/√C`, from the spread of the chain means (`NaN` for one chain).
  It contains all correlations within a chain, but has only `C - 1` degrees of freedom.
- `error`: the larger of the two (`error_within` for one chain).
- `tau_int`: integrated autocorrelation time in samples, `1/2 + Σ_{t≥1} ρ(t)` (`1/2` for
  independent samples); `ess = C n/(2tau_int)` is the effective number of independent samples.
- `rhat`: the Gelman–Rubin potential scale reduction `R̂ = √(var⁺/W)` (`W`: mean variance within
  the chains; `NaN` for one chain). `R̂ ≈ 1` if the chains sample the same distribution;
  `R̂ > 1.05` means that they have not mixed, i.e. the chains are too short for their
  autocorrelation time: the error bar is not reliable.

`ρ(t)` is the autocorrelation of all chains around the grand mean,
`ρ(t) = 1 - (W - ⟨acov_c(t)⟩_c)/var⁺` (`acov_c`: autocovariance of chain `c` around its mean),
summed over lags with Geyer's initial monotone sequence (sums of pairs of lags, truncated at the
first negative pair and made non-increasing), as in Stan (Vehtari et al., Bayesian Analysis 16,
667 (2021)), except that `tau_int` is at least `1/2`: the chains are assumed not to be antithetic
(true for METTS, where a collapse step is a positive semidefinite Markov operator, and for
independent samples). Chains of a few hundred samples cannot resolve a long tail of `ρ(t)`, so
`error_within` can be too small; the spread of the chain means is sensitive to it. The maximum of
the two gave error bars that cover ED within 2σ for 90-96% of the means in exact METTS chains
(see the header of `src/methods/metts.jl`).

A series that is constant up to roundoff (e.g. the density in a canonical ensemble) gives
`error = 0` and `tau_int = ess = rhat = NaN`. Chains that are each constant but differ give
`rhat = Inf` and the between-chain error. At least 4 samples per chain are required.

```julia
chains = [randn(200) for _ in 1:4]
a = markov_estimate(chains)
a.value, a.error, a.tau_int, a.rhat
```
"""
function markov_estimate(chains::AbstractVector{<:AbstractVector{<:Real}})
    C = length(chains)
    C ≥ 1 || throw(ArgumentError("markov_estimate needs at least one chain"))
    n = length(first(chains))
    all(c -> length(c) == n, chains) ||
        throw(DimensionMismatch("chains of different lengths $(length.(chains))"))
    n ≥ 4 || throw(ArgumentError("markov_estimate needs at least 4 samples per chain, got $n"))
    means = [mean(c) for c in chains]
    value = mean(means)
    W = mean(var(c) for c in chains)                         # mean variance within chains
    B = C > 1 ? var(means) : 0.0                             # variance of the chain means
    varplus = (n - 1) / n * W + B                            # variance of all samples
    between = C > 1 ? sqrt(B / C) : NaN
    nt = (; nchains = C, n)
    if !(sqrt(varplus) > 1.0e-12 * max(1.0, abs(value)))      # constant up to roundoff
        return (; value, error = 0.0, tau_int = NaN, ess = NaN, rhat = NaN, error_within = 0.0,
            error_between = C > 1 ? 0.0 : NaN, nt...)
    end
    if !(W > 0)                                              # every chain constant, means differ
        return (; value, error = between, tau_int = NaN, ess = NaN, rhat = Inf, error_within = 0.0,
            error_between = between, nt...)
    end
    τ̂ = _geyer_tau(chains, means, W, varplus)               # = 1 + 2 Σ_{t≥1} ρ(t) = 2 tau_int
    ess = C * n / τ̂
    within = sqrt(varplus / ess)
    rhat = C > 1 ? sqrt(varplus / W) : NaN
    return (; value, error = C > 1 ? max(within, between) : within, tau_int = τ̂ / 2, ess, rhat,
        error_within = within, error_between = between, nt...)
end
markov_estimate(x::AbstractVector{<:Real}) = markov_estimate([x])

# autocovariance of y (mean already subtracted) at lag t, normalized by length(y)
_acov(y::AbstractVector{<:Real}, t::Integer) =
    dot(view(y, 1:(length(y) - t)), view(y, (1 + t):length(y))) / length(y)

# τ̂ = 1 + 2 Σ_{t≥1} ρ(t) of the chains, with Geyer's initial monotone sequence (the algorithm of
# Stan's `compute_effective_sample_size`; ρ at lag t is stored in rho[t + 1]).
function _geyer_tau(chains, means, W::Real, varplus::Real)
    C, n = length(chains), length(first(chains))
    ys = [c .- m for (c, m) in zip(chains, means)]
    ρ(t) = 1 - (W - mean(_acov(y, t) for y in ys)) / varplus
    rho = zeros(n + 2)
    rho[1] = 1.0
    even, odd = 1.0, ρ(1)
    rho[2] = odd
    s = 1                         # pairs of lags (s + 1, s + 2), while their sum is positive
    while s < n - 4 && even + odd > 0
        even, odd = ρ(s + 1), ρ(s + 2)
        if even + odd ≥ 0
            rho[s + 2], rho[s + 3] = even, odd
        end
        s += 2
    end
    even > 0 && (rho[s + 2] = even)
    for t in 1:2:(s - 3)          # initial monotone sequence: pair sums do not increase
        if rho[t + 2] + rho[t + 3] > rho[t] + rho[t + 1]
            rho[t + 2] = rho[t + 3] = (rho[t] + rho[t + 1]) / 2
        end
    end
    τ̂ = -1 + 2 * sum(view(rho, 1:s)) + rho[s + 2]
    # Stan allows τ̂ < 1 (antithetic chains, ess up to C n log10(C n)). METTS chains are not
    # antithetic: a collapse in one basis is a positive semidefinite Markov operator (its matrix
    # ⟨j|e^{-βH/2}|i⟩²/(Z P(i)) is similar to the Hadamard square of the positive matrix e^{-βH/2},
    # positive semidefinite by Schur's product theorem), so ρ(t) ≥ 0 and tau_int ≥ 1/2 for one
    # basis; independent samples have ρ(t) = 0. Smaller estimates are noise of short chains (with
    # 20 samples per chain they produced 6σ "deviations"); the floor, also used for cycles of
    # bases, can only enlarge the error bar. A sampler with antithetic chains would need it removed.
    return max(τ̂, 1.0)
end

# Largest and smallest non-NaN value of `xs` (NaN if there is none): per-β summaries over columns,
# where constant columns have NaN statistics.
_nanmax(xs) = (v = filter(!isnan, collect(Float64, xs)); isempty(v) ? NaN : maximum(v))
_nanmin(xs) = (v = filter(!isnan, collect(Float64, xs)); isempty(v) ? NaN : minimum(v))

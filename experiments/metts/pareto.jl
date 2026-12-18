# Pareto k̂ tail diagnostic (Vehtari, Simpson, Gelman, Yao & Gabry, JMLR 25, 72 (2024); R package
# `posterior`, pareto_khat): shape of a generalized Pareto distribution fitted to the largest draws.

# Zhang & Stephens (2009) estimate of the GPD shape k for exceedances x (≥ 0, sorted ascending),
# with the weakly informative prior of Vehtari et al. (k shrunk towards 1/2 with weight 10/(n + 10)).
function _gpd_shape(x::AbstractVector{<:Real})
    n = length(x)
    m = 30 + floor(Int, sqrt(n))
    q = x[clamp(floor(Int, n / 4 + 0.5), 1, n)]
    q > 0 || (q = x[findfirst(>(0), x)])
    bs = [1 / x[n] + (1 - sqrt(m / (j - 0.5))) / (3q) for j in 1:m]
    ks = [mean(log1p(-b * xi) for xi in x) for b in bs]
    ℓ = [n * (log(-b / k) - k - 1) for (b, k) in zip(bs, ks)]
    w = [1 / sum(exp(l2 - l1) for l2 in ℓ) for l1 in ℓ]
    keep = w .≥ 10eps()
    b = sum(bs[keep] .* w[keep]) / sum(w[keep])
    k = mean(log1p(-b * xi) for xi in x)
    return (n * k + 10 * 0.5) / (n + 10)
end

# k̂ of the heavier of the two tails of the draws x (all chains pooled): the largest (smallest)
# M draws, M = S/5 for S ≤ 225 draws, 3√S above.
function _pareto_khat(x::AbstractVector{<:Real})
    S = length(x)
    M = S > 225 ? ceil(Int, 3 * sqrt(S)) : S ÷ 5
    M ≥ 5 || return NaN
    s = sort(x)
    tailk(t) = (e = sort!(t[2:end] .- t[1]); e[end] > 0 ? _gpd_shape(e) : NaN)
    kr = tailk(s[(S - M):S])
    kl = tailk(reverse(-s[1:(M + 1)]))
    return isnan(kr) ? kl : isnan(kl) ? kr : max(kr, kl)
end
_khat_threshold(S) = min(1 - 1 / log10(S), 0.7)

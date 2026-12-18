# METTS (minimally entangled typical thermal states) with exact dense states: a reproducible illustration for
# metts_tutorial.tex.
#
# Model: Heisenberg chain, L = 10, J = 1, Delta = 1, h = 0, open boundaries (H in common.jl).
# With exact states, METTS is a classical Markov chain on product states. With M = exp(-beta H / 2):
#     METTS                 |phi(i)> = M |i> / sqrt(<i|M^2|i>)
#     collapse a -> b       T(i -> j) = |<j_b|M|i_a>|^2 / <i_a|M^2|i_a>
#     stationary weights    P_a(i) = <i_a|M^2|i_a> / Z
#     energy of a METTS     e_a(i) = <phi(i)|H|phi(i)>
# Four chains:
#     "z"    z-basis collapse only, started from the Neel state: stays in S^z = 0 (canonical ensemble, 252 states)
#     "xz"   alternating x / z collapse, started from the Neel state: full space (grand canonical, 1024 states)
#     "pair" alternating pair bases A, B after the Neel state: stays in S^z = 0 (canonical). In the package:
#            collapse = [PairBasis(within = ["Sz"]), PairBasis(within = ["Sz"], offset = 1)]. Per pair:
#            up-up, (up-dn + dn-up)/sqrt2, (up-dn - dn-up)/sqrt2, dn-dn; A pairs (1,2)(3,4)..., B pairs (2,3)(4,5)...
#            and single end sites. Each pair state keeps its S^z, so the chain keeps the sector.
#     "auto" A, z, B, z, A, ... after the Neel state: S^z = 0 (canonical). The package default for Canonical
#            (collapse = :auto). Section [8].
# Every METTS is measured (also the x-basis ones in the xz chain). tau_int = 1 + 2 sum_{t>=1} rho(t), so that
# error^2 = sigma^2 tau_int / N. Exact tau_int from the spectrum of the symmetrized (reversible) chain.
#
# Sections of the output:
#   [1] checks: stationarity and detailed balance      [2] one realistic run: N = 400, nwarmup = 10, seed = 1
#   [3] tau_int vs beta (exact and from binning)        [4] error vs N (1/sqrt(N))
#   [5] warm-up bias from the Neel state                [6] entanglement of METTS vs the purified state
#   [7] reliability of one binned error bar (N = 400, 20 bins), from the long chains of [3]
#   [8] chain auto: checks, one run, tau_int, reliability, error vs N, warm-up, entanglement (as in [1]-[7])
#   [9] error bars from binning one chain (minbins = 20; the package uses the multi-chain estimates of [10])
#       on the runs of [2], [7] and [8]
#   [10] several chains (as in the package): Rhat, error bar max(within, between) and its coverage, vs one
#       binned chain
#
# Run (about 1 min):
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --startup-file=no metts_demo.jl
# Output: output/metts_demo.txt
include("common.jl")

const out, save = tee("metts_demo")
const t_start = time()

const L = 10
const PARAMS = (J = 1.0, Delta = 1.0, h = 0.0)
const H = heisenberg(L; PARAMS...)
const E, V = eigen(Symmetric(H))
const SEC = sector(L, 0)
const ES = eigvals(Symmetric(H[SEC, SEC]))
const NEEL = neel(L)
const NEEL_SEC = findfirst(==(NEEL), SEC)
const W = reduce(kron, fill([1.0 1.0; 1.0 -1.0] ./ sqrt(2), L))    # columns = x-basis product states
const R2 = 1 / sqrt(2)
const PAIR = [1.0 0.0 0.0 0.0; 0.0 R2 R2 0.0; 0.0 R2 -R2 0.0; 0.0 0.0 0.0 1.0]   # columns = pair basis states
# Pair-basis product states of the S^z = 0 sector (rows and columns in SEC): orthogonal 252 x 252 matrices.
# L = 10 is even, so both pairings are mirror symmetric and the kron order (site 1 fastest) needs no care.
const WA = reduce(kron, fill(PAIR, L ÷ 2))[SEC, SEC]                       # pairs (1,2)(3,4)...(9,10)
const WB = kron(ID2, reduce(kron, fill(PAIR, L ÷ 2 - 1)), ID2)[SEC, SEC]   # 1, (2,3)...(8,9), 10
@assert norm(WA' * WA - I) < 1.0e-12 && norm(WB' * WB - I) < 1.0e-12

E_exact(ens, beta) = thermo(ens == :canonical ? ES : E, beta)[1] / L

"Everything needed for one beta: transition weights, stationary weights, METTS energies per site."
function chains(beta)
    M = expH(E, V, beta / 2)                       # shifted by E0: the scale cancels in T and P
    MW = M * W
    # z-only, S^z = 0 sector: Qz[i, j] = |<j|M|i>|^2 (symmetric)
    Ms, Hs = M[SEC, SEC], H[SEC, SEC]
    Qz = Ms .^ 2
    rz = vec(sum(Qz; dims = 2))                    # <i|M^2|i>
    ez = vec(sum(Ms .* (Hs * Ms); dims = 1)) ./ rz ./ L
    # pairs, S^z = 0 sector: QzA[i, a] = |<a|M|i>|^2 (first collapse, from a z state); Qp[a, b] = |<a|M|b>|^2
    MA, MB = Ms * WA, Ms * WB                      # columns M|a>, M|b>
    QzA, QzB = MA .^ 2, MB .^ 2
    Qp = (WA' * MB) .^ 2
    rA, rB = vec(sum(Qp; dims = 2)), vec(sum(Qp; dims = 1))
    eA = vec(sum(MA .* (Hs * MA); dims = 1)) ./ rA ./ L
    eB = vec(sum(MB .* (Hs * MB); dims = 1)) ./ rB ./ L
    # alternating: Q[i, j] = |<i_z|M|j_x>|^2
    Q = MW .^ 2
    rzf = vec(sum(Q; dims = 2))                    # <i_z|M^2|i_z>
    rx = vec(sum(Q; dims = 1))                     # <j_x|M^2|j_x>
    ezf = vec(sum(M .* (H * M); dims = 1)) ./ rzf ./ L
    ex = vec(sum(MW .* (H * MW); dims = 1)) ./ rx ./ L
    return (; M, MW, Qz, rz, ez, Q, rzf, rx, ezf, ex, QzA, QzB, Qp, rA, rB, eA, eB)
end

"Column-wise cumulative distributions: C[:, i] = cumsum of the (normalized) column Qcol[:, i]."
function cumcols(Qcol)
    C = cumsum(Qcol; dims = 1)
    return C ./ C[end:end, :]
end

next_state(C, i, rng) = min(searchsortedfirst(view(C, :, i), rand(rng)), size(C, 1))

"""
Run a METTS chain of n METTS. `steps` = [(C, e), ...] is used cyclically: C collapses the current METTS into the
next basis and e is the energy table of that basis. `first_step` (if given) is used once, for the first collapse.
Returns the energies of all n METTS (no warm-up removed).
"""
function run_chain(steps, e0, i0, n, rng; first_step = nothing)
    x = Vector{Float64}(undef, n)
    i = i0
    x[1] = e0[i]
    for s in 2:n
        C, e = first_step !== nothing && s == 2 ? first_step : steps[mod1(s - 1 - (first_step !== nothing), length(steps))]
        i = next_state(C, i, rng)
        x[s] = e[i]
    end
    return x
end

function samplers(c)
    z = ([(cumcols(c.Qz), c.ez)], c.ez, NEEL_SEC, nothing)
    xz = ([(cumcols(permutedims(c.Q)), c.ex), (cumcols(c.Q), c.ezf)], c.ezf, NEEL, nothing)
    pair = ([(cumcols(permutedims(c.Qp)), c.eB), (cumcols(c.Qp), c.eA)], c.ez, NEEL_SEC, (cumcols(permutedims(c.QzA)), c.eA))
    auto = ([(cumcols(permutedims(c.QzA)), c.eA), (cumcols(c.QzA), c.ez), (cumcols(permutedims(c.QzB)), c.eB),
        (cumcols(c.QzB), c.ez)], c.ez, NEEL_SEC, nothing)
    return (; z, xz, pair, auto)
end

"Exact tau_int = 1 + 2 sum rho(t) and sigma of f for a reversible chain with symmetrized matrix S and weights p."
function tau_exact(S, p, f)
    F = eigen(Symmetric(S))
    g = sqrt.(p) .* (f .- dot(p, f))
    a2 = (F.vectors' * g) .^ 2
    keep = F.values .< 1 - 1.0e-9                 # drop the stationary mode
    lam = F.values[keep]
    return sum(a2[keep] .* (1 .+ lam) ./ (1 .- lam)) / sum(a2), sqrt(sum(a2))
end

function tau_exact_z(c)
    S = c.Qz ./ sqrt.(c.rz * c.rz')
    return tau_exact(S, c.rz ./ sum(c.rz), c.ez)
end

"""
Alternating chain: the symmetrized two-basis chain is [0 B; B' 0] with B = U diag(s) V'; its eigenpairs are
(+s_k, (u_k, v_k)/sqrt2) and (-s_k, (u_k, -v_k)/sqrt2), so one SVD of B gives tau_int.
"""
function tau_exact_xz(c)
    B = c.Q ./ sqrt.(c.rzf * c.rx')
    F = svd(B)
    p = [c.rzf; c.rx] ./ (sum(c.rzf) + sum(c.rx))
    f = [c.ezf; c.ex]
    g = sqrt.(p) .* (f .- dot(p, f))
    n = length(c.rzf)
    gz, gx = F.U' * g[1:n], F.V' * g[(n + 1):end]
    ap, am = ((gz .+ gx) .^ 2) ./ 2, ((gz .- gx) .^ 2) ./ 2
    keep = F.S .< 1 - 1.0e-9
    s = F.S[keep]
    tau = (sum(ap[keep] .* (1 .+ s) ./ (1 .- s)) + sum(am .* (1 .- F.S) ./ (1 .+ F.S))) / sum(abs2, g)
    count(>=(1 - 1.0e-9), F.S) == 1 || error("the alternating chain is not ergodic")
    return tau, norm(g)
end

"The pair chain alternates the bases A and B exactly as the xz chain alternates z and x."
tau_exact_pair(c) = tau_exact_xz((Q = c.Qp, rzf = c.rA, rx = c.rB, ezf = c.eA, ex = c.eB))

"The steps of chain auto, [(T, P, e), ...]: transition to the next basis (row-stochastic), weights, energies."
function auto_cycle(c)
    Z = sum(c.rz)
    return [(c.QzA ./ c.rz, c.rz ./ Z, c.ez), (permutedims(c.QzA) ./ c.rA, c.rA ./ Z, c.eA),
        (c.QzB ./ c.rz, c.rz ./ Z, c.ez), (permutedims(c.QzB) ./ c.rB, c.rB ./ Z, c.eB)]
end

"""
Exact tau_int and sigma of a chain that cycles through the steps cyc = [(T, P, e), ...] (T: this basis -> the next).
The samples are stationary only up to the phase in the cycle, so sigma^2 and rho(t) are averaged over the phase.
The cycle of 4 is not reversible, so no symmetric eigenproblem: with the one-period kernel K of a phase and
h = P (e - E), sum_{m>=0} h K^m = h (I - K + 1 P')^{-1} (h sums to 0), then the n steps of the period.
"""
function tau_exact_cycle(cyc; check = true)
    n = length(cyc)
    E0 = dot(cyc[1][2], cyc[1][3])
    sig2, acc = 0.0, 0.0
    for ph in 1:n
        T, P, e = cyc[ph]
        h = P .* (e .- E0)
        sig2 += dot(h, e .- E0) / n
        K = Matrix{Float64}(I, length(P), length(P))
        for k in 0:(n - 1)
            K = K * cyc[mod1(ph + k, n)][1]
        end
        check && (count(x -> abs(x) > 1 - 1.0e-9, eigvals(K)) == 1 || error("the cycle is not ergodic"))
        u = (I - K + ones(length(P)) * P')' \ h
        for r in 1:n
            u = cyc[mod1(ph + r - 1, n)][1]' * u
            acc += dot(u, cyc[mod1(ph + r, n)][3] .- E0) / n
        end
    end
    return 1 + 2 * acc / sig2, sqrt(sig2)
end

# Single-chain error bar (the package uses multi-chain estimates: markov_estimate in ../../src/core/statistics.jl):
# binning analysis of one chain (minbins = 20), for the mean (f = identity), implemented here. Level k cuts the last n_k b_k samples into n_k = N / b_k bins of b_k = 2^k samples, while
# n_k >= minbins (N = 400: b = 1, 2, 4, 8, 16); err_k = std(bin means) / sqrt(n_k), r_k = lag-1 autocorrelation of the
# bin means. The plateau starts at the first k < K with sum_{j>=k} n_j max(r_j + 1/n_j, 0)^2 < chi2_99(K - k + 1);
# error = largest err_k on the plateau (on all levels if none); tau = error^2 / (2 err_0^2) (package convention: 1/2 if
# uncorrelated, i.e. half of tau_int here); converged = a plateau exists and b_K >= 2 tau.
# (Explicit loops: 40x faster than bin-mean arrays, same results.)
chi2_99(m) = m * (1 - 2 / (9m) + 2.326348 * sqrt(2 / (9m)))^3

function binning_analysis_pkg(x; minbins = 20)
    N = length(x)
    lv = NamedTuple{(:b, :n, :err, :r), Tuple{Int, Int, Float64, Float64}}[]
    m = zeros(N)
    b = 1
    while N ÷ b >= minbins
        n = N ÷ b
        off = N - n * b
        @inbounds for k in 1:n
            s = 0.0
            for t in (off + (k - 1) * b + 1):(off + k * b)
                s += x[t]
            end
            m[k] = s / b
        end
        mu = sum(view(m, 1:n)) / n
        v, c = 0.0, 0.0
        @inbounds for k in 1:n
            v += (m[k] - mu)^2
            k < n && (c += (m[k] - mu) * (m[k + 1] - mu))
        end
        push!(lv, (b = b, n = n, err = sqrt(v / (n - 1) / n), r = v > 0 ? c / v : 0.0))   # std(m)/sqrt(n), lag-1
        b *= 2
    end
    K = length(lv)
    test(k) = sum(l.n * max(l.r + 1 / l.n, 0.0)^2 for l in lv[k:K]) < chi2_99(K - k + 1)
    kstar = findfirst(test, 1:(K - 1))
    plateau = kstar === nothing ? (1:K) : (kstar:K)
    kbest = plateau[argmax([lv[k].err for k in plateau])]
    tau = lv[kbest].err^2 / (2 * lv[1].err^2)
    return (error = lv[kbest].err, tau = tau, binsize = lv[kbest].b, converged = kstar !== nothing && lv[K].b >= 2tau)
end

"""
As error_bar_stats, with the single-chain binning error bar. Returns the 10%, 50%, 90% quantiles of r = err_r1 / err_true, the
coverage, the fraction of runs flagged as not converged, and the coverage of the converged runs.
"""
function pkg_error_bar_stats(x, exact, err_true; N = 400, minbins = 20)
    nb = length(x) ÷ N
    r = zeros(nb)
    cov, nconv, cov_conv = 0, 0, 0
    for b in 1:nb
        y = view(x, ((b - 1) * N + 1):(b * N))
        a = binning_analysis_pkg(y; minbins)
        hit = abs(mean(y) - exact) <= a.error
        r[b] = a.error / err_true
        cov += hit
        nconv += a.converged
        cov_conv += hit && a.converged
    end
    return (quantile(r, [0.1, 0.5, 0.9])..., cov / nb, 1 - nconv / nb, cov_conv / max(nconv, 1))
end

"Standard error of the mean from non-overlapping bins of b samples."
function binned_error(x, b)
    nb = length(x) ÷ b
    m = [mean(view(x, ((k - 1) * b + 1):(k * b))) for k in 1:nb]
    return std(m) / sqrt(nb)
end

"""
Runs of N METTS = the disjoint blocks of N consecutive samples of a long chain x. For each run: binned error with
`nbins` bins, r = err_bin / err_true. Returns the 10%, 50%, 90% quantiles of r and the coverages, i.e. the fractions
of runs with |mean - exact| <= err_bin and <= err_true (0.683 for Gaussian means and exact error bars).
"""
function error_bar_stats(x, exact, err_true; N = 400, nbins = 20)
    nb = length(x) ÷ N
    r = zeros(nb)
    cov_bin, cov_true = 0, 0
    for b in 1:nb
        y = view(x, ((b - 1) * N + 1):(b * N))
        m, eb = mean(y), binned_error(y, N ÷ nbins)
        r[b] = eb / err_true
        cov_bin += abs(m - exact) <= eb
        cov_true += abs(m - exact) <= err_true
    end
    return (quantile(r, [0.1, 0.5, 0.9])..., cov_bin / nb, cov_true / nb)
end

out("# metts_demo.jl: Heisenberg chain L=$L, J=$(PARAMS.J), Delta=$(PARAMS.Delta), h=$(PARAMS.h), open")
out("# chain z : z collapse only, from Neel -> S^z = 0 sector, canonical (252 states)")
out("# chain xz: alternating x/z collapse, from Neel -> full space, grand canonical (1024 states)")
out("# chain pair: alternating pair bases A = (1,2)(3,4)..., B = 1,(2,3)...,10 after Neel -> S^z = 0, canonical")
out("#   (package: collapse = [PairBasis(within = [\"Sz\"]), PairBasis(within = [\"Sz\"], offset = 1)])")
out("# chain auto: A, z, B, z, A, ... after Neel -> S^z = 0, canonical: the package default for Canonical")
out("#   (collapse = :auto); section [8]")
out("# energies are per site; tau_int = 1 + 2 sum rho(t) (error^2 = sigma^2 tau_int / N)")

# ---------------------------------------------------------------------------------------------------------
out("\n[1] checks at beta = 2")
let c = chains(2.0)
    Pz = c.rz ./ sum(c.rz)
    Tz = c.Qz ./ c.rz
    PzF, Px = c.rzf ./ sum(c.rzf), c.rx ./ sum(c.rx)
    out(@sprintf("  z  : max|P T - P| = %.1e, max|P(i)T(i,j) - P(j)T(j,i)| = %.1e, sum_i P(i) e(i) = %.6f, exact canonical %.6f",
        maximum(abs.(Tz' * Pz - Pz)), maximum(abs.(Pz .* Tz - (Pz .* Tz)')), dot(Pz, c.ez), E_exact(:canonical, 2.0)))
    out(@sprintf("  xz : max|P_z T_zx - P_x| = %.1e, max|P_x T_xz - P_z| = %.1e", maximum(abs.((c.Q ./ c.rzf)' * PzF - Px)),
        maximum(abs.((c.Q ./ c.rx') * Px - PzF))))
    out(@sprintf("       sum_i P_z(i) e_z(i) = %.6f, sum_j P_x(j) e_x(j) = %.6f, exact grand canonical %.6f",
        dot(PzF, c.ezf), dot(Px, c.ex), E_exact(:grand, 2.0)))
    PA, PB = c.rA ./ sum(c.rA), c.rB ./ sum(c.rB)
    out(@sprintf("  pair: max|P_A T_AB - P_B| = %.1e, max|P_B T_BA - P_A| = %.1e", maximum(abs.((c.Qp ./ c.rA)' * PA - PB)),
        maximum(abs.((c.Qp ./ c.rB') * PB - PA))))
    out(@sprintf("       sum_a P_A(a) e_A(a) = %.6f, sum_b P_B(b) e_B(b) = %.6f, exact canonical %.6f",
        dot(PA, c.eA), dot(PB, c.eB), E_exact(:canonical, 2.0)))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[2] one realistic run: N = 400 METTS after nwarmup = 10, seed = 1; error from 20 bins of 20")
out(@sprintf("  %5s %5s %11s %9s %9s %11s %9s %9s", "beta", "chain", "E/L METTS", "err_bin", "err_naive", "E/L exact",
    "|dev|/err", "err_true"))
for beta in (1.0, 4.0)
    c = chains(beta)
    smp = samplers(c)
    for (name, ens, tauf) in ((:z, :canonical, tau_exact_z), (:xz, :grand, tau_exact_xz), (:pair, :canonical, tau_exact_pair))
        steps, e0, i0, first_step = smp[name]
        x = run_chain(steps, e0, i0, 410, MersenneTwister(1); first_step)[11:end]
        m, eb, en, ex = mean(x), binned_error(x, 20), std(x) / sqrt(length(x)), E_exact(ens, beta)
        tau, sig = tauf(c)
        out(@sprintf("  %5.1f %5s %11.5f %9.5f %9.5f %11.5f %9.2f %9.5f", beta, name, m, eb, en, ex, abs(m - ex) / eb,
            sig * sqrt(tau / length(x))))
    end
end

# ---------------------------------------------------------------------------------------------------------
const NLONG = 2^23
out("\n[3] tau_int vs beta: exact (spectral) and from binning one chain of $NLONG METTS (bins of b samples)")
out(@sprintf("  %5s | %8s %9s %9s %9s %9s | %8s %9s %9s %9s %9s | %8s %9s %9s %9s %9s", "beta", "sigma_z", "tau_z",
    "bin 2^12", "bin 2^15", "err400_z", "sigma_xz", "tau_xz", "bin 2^12", "bin 2^15", "err400_xz", "sigma_p", "tau_pair",
    "bin 2^12", "bin 2^15", "err400_p"))
const LONG = Dict{Int, Any}()
const RELIABILITY = Dict{Tuple{Float64, Symbol}, Any}()
const PKG_RELIABILITY = Dict{Tuple{Float64, Symbol}, Any}()
for beta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    c = chains(beta)
    smp = samplers(c)
    cols = String[]
    for (k, (name, tauf)) in enumerate(((:z, tau_exact_z), (:xz, tau_exact_xz), (:pair, tau_exact_pair)))
        tau, sig = tauf(c)
        steps, e0, i0, first_step = smp[name]
        x = run_chain(steps, e0, i0, NLONG + 1000, MersenneTwister(10 + k); first_step)[1001:end]
        en = std(x) / sqrt(length(x))
        tb = [(binned_error(x, b) / en)^2 for b in (2^12, 2^15)]
        push!(cols, @sprintf("%8.5f %9.2f %9.2f %9.2f %9.5f", sig, tau, tb[1], tb[2], sig * sqrt(tau / 400)))
        RELIABILITY[(beta, name)] = error_bar_stats(x, E_exact(name == :xz ? :grand : :canonical, beta), sig * sqrt(tau / 400))
        PKG_RELIABILITY[(beta, name)] = pkg_error_bar_stats(x, E_exact(name == :xz ? :grand : :canonical, beta),
            sig * sqrt(tau / 400))
        beta == 1.0 && (LONG[k] = (x = x, tau = tau, sig = sig))
    end
    out(@sprintf("  %5.2f | %s | %s | %s", beta, cols[1], cols[2], cols[3]))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[4] error vs N at beta = 1: RMS over blocks of N consecutive METTS (from the long chains of [3])")
out("    prediction for N >> tau: RMS = sigma sqrt(tau_int / N)")
out(@sprintf("  %7s %7s | %10s %10s %10s | %10s %10s %10s | %10s %10s %10s", "N", "blocks", "RMS_z", "RMS*sqrtN",
    "predicted", "RMS_xz", "RMS*sqrtN", "predicted", "RMS_pair", "RMS*sqrtN", "predicted"))
for N in (25, 100, 400, 1600, 6400, 25600)
    cols = String[]
    for (k, ens) in ((1, :canonical), (2, :grand), (3, :canonical))
        d = LONG[k]
        nb = length(d.x) ÷ N
        dev = [mean(view(d.x, ((b - 1) * N + 1):(b * N))) - E_exact(ens, 1.0) for b in 1:nb]
        rms = sqrt(mean(dev .^ 2))
        push!(cols, @sprintf("%10.5f %10.4f %10.4f", rms, rms * sqrt(N), d.sig * sqrt(d.tau)))
    end
    out(@sprintf("  %7d %7d | %s | %s | %s", N, NLONG ÷ N, cols[1], cols[2], cols[3]))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[5] warm-up: exact bias <e>_n - E_exact of the n-th METTS of a chain started from the Neel state")
out("    (z, pair: vs canonical; xz: vs grand canonical; the last row is the bias of chain z vs the grand canonical energy)")
for beta in (1.0, 4.0)
    c = chains(beta)
    pz = zeros(length(SEC)); pz[NEEL_SEC] = 1.0
    qz = zeros(2^L); qz[NEEL] = 1.0
    qx = zeros(2^L)
    pp, pA, pB = copy(pz), zeros(length(SEC)), zeros(length(SEC))      # pair chain: z state, then A, B, A, ...
    rows = Tuple{Int, Float64, Float64, Float64}[]
    for n in 0:20
        bz = dot(pz, c.ez) - E_exact(:canonical, beta)
        bxz = (iseven(n) ? dot(qz, c.ezf) : dot(qx, c.ex)) - E_exact(:grand, beta)
        bp = (n == 0 ? dot(pp, c.ez) : isodd(n) ? dot(pA, c.eA) : dot(pB, c.eB)) - E_exact(:canonical, beta)
        n in (0, 1, 2, 3, 5, 10, 20) && push!(rows, (n, bz, bxz, bp))
        pz = c.Qz' * (pz ./ c.rz)
        iseven(n) ? (qx = c.Q' * (qz ./ c.rzf)) : (qz = c.Q * (qx ./ c.rx))
        n == 0 ? (pA = c.QzA' * (pp ./ c.rz)) : isodd(n) ? (pB = c.Qp' * (pA ./ c.rA)) : (pA = c.Qp * (pB ./ c.rB))
    end
    out(@sprintf("  beta = %.0f: n = %s", beta, join([@sprintf("%9d", r[1]) for r in rows])))
    out(@sprintf("    bias z : %s", join([@sprintf("%9.1e", r[2]) for r in rows])))
    out(@sprintf("    bias xz: %s", join([@sprintf("%9.1e", r[3]) for r in rows])))
    out(@sprintf("    bias pair: %s", join([@sprintf("%9.1e", r[4]) for r in rows])))
    out(@sprintf("    z-chain ensemble bias E_canonical - E_grand = %+.4f per site", E_exact(:canonical, beta) - E_exact(:grand, beta)))
end

# ---------------------------------------------------------------------------------------------------------
cut = L ÷ 2
"<S>, <chi> (weights w) and the largest chi with weight > 1e-12 of the normalized columns of Phi, at the middle bond."
function mid_averages(Phi, w)
    P = w ./ sum(w)
    S = zeros(size(Phi, 2)); X = zeros(Int, size(Phi, 2))
    for i in axes(Phi, 2)
        p = chain_cut(Phi[:, i] ./ norm(Phi[:, i]), L, cut)
        S[i], X[i] = vn_entropy(p), chi_needed(p, 1.0e-8)
    end
    return dot(P, S), dot(P, X), maximum(X[P .> 1.0e-12])
end
out("\n[6] entanglement at the middle bond: METTS (bond $cut|$(cut + 1), averaged with P) vs purified state (bond A$cut|P$(cut + 1))")
out("    chi = bond dimension for a discarded weight <= 1e-8; METTS averages over the S^z = 0 z-states (canonical,")
out("    P restricted to the sector), over all x-states (grand canonical) and over the pair states (A and B, each with")
out("    its P, then the mean of the two: the chain alternates); purification from the exact e^{-beta H/2}")
out(@sprintf("  %5s | %8s %8s %8s | %8s %8s %8s | %8s %8s %8s | %8s %6s | %8s %6s", "beta", "<S>_z", "<chi>_z",
    "max chi", "<S>_x", "<chi>_x", "max chi", "<S>_p", "<chi>_p", "max chi", "S_pur_c", "chi", "S_pur_gc", "chi"))
for beta in (0.5, 1.0, 2.0, 4.0, 8.0)
    c = chains(beta)
    cols = String[]
    for (Phi, w) in ((c.M[:, SEC], c.rz), (c.MW, c.rx))
        push!(cols, @sprintf("%8.4f %8.2f %8d", mid_averages(Phi, w)...))
    end
    a, b = mid_averages(c.M[:, SEC] * WA, c.rA), mid_averages(c.M[:, SEC] * WB, c.rB)
    push!(cols, @sprintf("%8.4f %8.2f %8d", (a[1] + b[1]) / 2, (a[2] + b[2]) / 2, max(a[3], b[3])))
    Pc = zeros(2^L, 2^L); Pc[:, SEC] = c.M[:, SEC]
    for (Psi, lab) in ((Pc, :c), (c.M, :gc))
        p = purification_cut(Psi ./ norm(Psi), L, cut)
        push!(cols, @sprintf("%8.4f %6d", vn_entropy(p), chi_needed(p, 1.0e-8)))
    end
    out(@sprintf("  %5.1f | %s", beta, join(cols, " | ")))
end
gsp = chain_cut(V[:, 1], L, cut)
out(@sprintf("  ground state: S = %.4f, chi(1e-8) = %d", vn_entropy(gsp), chi_needed(gsp, 1.0e-8)))

# ---------------------------------------------------------------------------------------------------------
out("\n[7] reliability of one error bar: runs of N = 400 METTS with 20 bins of 20, as in [2]; the runs are the")
out("    $(NLONG ÷ 400) disjoint blocks of 400 samples of the long chains of [3]. r = err_bin / err_true (quantiles);")
out("    coverage = fraction of runs with |mean - exact| <= err_bin, resp. <= err_true (0.683 for Gaussian errors)")
out(@sprintf("  %5s | %6s %6s %6s %8s %8s | %6s %6s %6s %8s %8s | %6s %6s %6s %8s %8s", "beta", "r10_z", "r50_z",
    "r90_z", "cov_bin", "cov_true", "r10_xz", "r50_xz", "r90_xz", "cov_bin", "cov_true", "r10_p", "r50_p", "r90_p",
    "cov_bin", "cov_true"))
for beta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    cols = [@sprintf("%6.2f %6.2f %6.2f %8.3f %8.3f", RELIABILITY[(beta, name)]...) for name in (:z, :xz, :pair)]
    out(@sprintf("  %5.2f | %s | %s | %s", beta, cols[1], cols[2], cols[3]))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[8] chain auto, the package default for Canonical (collapse = :auto): pair A, z, pair B, z, A, ... after Neel.")
out("    sigma and rho(t) are averaged over the phase in the cycle (error^2 = sigma^2 tau_int / N). Exact tau_int from")
out("    the one-period kernel (tau_exact_cycle), checked against the spectral formulas of chains z, xz and pair")
let worst = 0.0
    for beta in (0.25, 2.0)
        c = chains(beta)
        Z = sum(c.rz)
        zc = [(c.Qz ./ c.rz, c.rz ./ Z, c.ez)]
        xzc = [(c.Q ./ c.rzf, c.rzf ./ sum(c.rzf), c.ezf), (permutedims(c.Q) ./ c.rx, c.rx ./ sum(c.rx), c.ex)]
        pc = [(c.Qp ./ c.rA, c.rA ./ Z, c.eA), (permutedims(c.Qp) ./ c.rB, c.rB ./ Z, c.eB)]
        for (cyc, ref) in ((zc, tau_exact_z(c)), (xzc, tau_exact_xz(c)), (pc, tau_exact_pair(c)))
            t, s = tau_exact_cycle(cyc; check = false)
            worst = max(worst, abs(t / ref[1] - 1), abs(s / ref[2] - 1))
        end
    end
    out(@sprintf("  check: tau_exact_cycle vs spectral (tau_int and sigma; z, xz, pair; beta = 0.25, 2): max rel. diff %.1e", worst))
end
let c = chains(2.0), cyc = auto_cycle(c)
    st = maximum(maximum(abs.(cyc[k][1]' * cyc[k][2] - cyc[mod1(k + 1, 4)][2])) for k in 1:4)
    out(@sprintf("  check at beta = 2: max|P T - P_next| = %.1e; sum P e = %.6f (z), %.6f (A), %.6f (B); exact canonical %.6f",
        st, dot(cyc[1][2], cyc[1][3]), dot(cyc[2][2], cyc[2][3]), dot(cyc[4][2], cyc[4][3]), E_exact(:canonical, 2.0)))
end
out("  one realistic run as in [2]: N = 400 METTS after nwarmup = 10, seed = 1, 20 bins of 20")
out(@sprintf("  %5s %11s %9s %9s %11s %9s %9s", "beta", "E/L METTS", "err_bin", "err_naive", "E/L exact", "|dev|/err",
    "err_true"))
for beta in (1.0, 4.0)
    c = chains(beta)
    steps, e0, i0, first_step = samplers(c).auto
    x = run_chain(steps, e0, i0, 410, MersenneTwister(1); first_step)[11:end]
    m, eb, en, ex = mean(x), binned_error(x, 20), std(x) / sqrt(length(x)), E_exact(:canonical, beta)
    tau, sig = tau_exact_cycle(auto_cycle(c))
    out(@sprintf("  %5.1f %11.5f %9.5f %9.5f %11.5f %9.2f %9.5f", beta, m, eb, en, ex, abs(m - ex) / eb,
        sig * sqrt(tau / length(x))))
end
out("  tau_int vs beta as in [3] (exact; binning one chain of $NLONG METTS) and one error bar (N = 400) as in [7]")
out(@sprintf("  %5s | %8s %9s %9s %9s %9s | %6s %6s %6s %8s %8s", "beta", "sigma_a", "tau_auto", "bin 2^12", "bin 2^15",
    "err400_a", "r10_a", "r50_a", "r90_a", "cov_bin", "cov_true"))
const LONG_AUTO = Ref{Any}(nothing)
for beta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    c = chains(beta)
    tau, sig = tau_exact_cycle(auto_cycle(c))
    steps, e0, i0, first_step = samplers(c).auto
    x = run_chain(steps, e0, i0, NLONG + 1000, MersenneTwister(14); first_step)[1001:end]
    en = std(x) / sqrt(length(x))
    tb = [(binned_error(x, b) / en)^2 for b in (2^12, 2^15)]
    rel = RELIABILITY[(beta, :auto)] = error_bar_stats(x, E_exact(:canonical, beta), sig * sqrt(tau / 400))
    PKG_RELIABILITY[(beta, :auto)] = pkg_error_bar_stats(x, E_exact(:canonical, beta), sig * sqrt(tau / 400))
    out(@sprintf("  %5.2f | %8.5f %9.2f %9.2f %9.2f %9.5f | %6.2f %6.2f %6.2f %8.3f %8.3f", beta, sig, tau, tb...,
        sig * sqrt(tau / 400), rel...))
    beta == 1.0 && (LONG_AUTO[] = (x = x, tau = tau, sig = sig))
end
out("  error vs N at beta = 1 as in [4]")
out(@sprintf("  %7s %7s | %10s %10s %10s", "N", "blocks", "RMS_auto", "RMS*sqrtN", "predicted"))
let d = LONG_AUTO[]
    for N in (25, 100, 400, 1600, 6400, 25600)
        nb = length(d.x) ÷ N
        dev = [mean(view(d.x, ((b - 1) * N + 1):(b * N))) - E_exact(:canonical, 1.0) for b in 1:nb]
        rms = sqrt(mean(dev .^ 2))
        out(@sprintf("  %7d %7d | %10.5f %10.4f %10.4f", N, nb, rms, rms * sqrt(N), d.sig * sqrt(d.tau)))
    end
end
out("  warm-up as in [5]: exact bias <e>_n - E_canonical of the n-th METTS of a chain started from the Neel state")
for beta in (1.0, 4.0)
    c = chains(beta)
    cyc = auto_cycle(c)
    d = zeros(length(SEC)); d[NEEL_SEC] = 1.0
    rows = Tuple{Int, Float64}[]
    for n in 0:20
        n in (0, 1, 2, 3, 5, 10, 20) && push!(rows, (n, dot(d, cyc[mod1(n + 1, 4)][3]) - E_exact(:canonical, beta)))
        d = cyc[mod1(n + 1, 4)][1]' * d
    end
    out(@sprintf("  beta = %.0f: n = %s", beta, join([@sprintf("%9d", r[1]) for r in rows])))
    out(@sprintf("    bias auto: %s", join([@sprintf("%9.1e", r[2]) for r in rows])))
end
out("  entanglement at the middle bond as in [6]: chain auto visits z states half of the time, A and B a quarter each")
out(@sprintf("  %5s | %8s %8s %8s", "beta", "<S>_a", "<chi>_a", "max chi"))
for beta in (0.5, 1.0, 2.0, 4.0, 8.0)
    c = chains(beta)
    z = mid_averages(c.M[:, SEC], c.rz)
    a, b = mid_averages(c.M[:, SEC] * WA, c.rA), mid_averages(c.M[:, SEC] * WB, c.rB)
    out(@sprintf("  %5.1f | %8.4f %8.2f %8d", beta, (2z[1] + a[1] + b[1]) / 4, (2z[2] + a[2] + b[2]) / 4,
        max(z[3], a[3], b[3])))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[9] single-chain binning error bars (for comparison with the multi-chain estimates of [10]): binning_analysis(x; minbins = 20) of one chain")
out("    (bins of 1, 2, 4, 8, 16 for N = 400), re-implemented above. tau_r1 = error^2 / (2 err_naive^2) is in the package convention (half of tau_int here)")
out("  the one realistic run of [2] and [8] (N = 400 after nwarmup = 10, seed = 1)")
out(@sprintf("  %5s %5s %11s %9s %9s %8s %9s %11s %9s %9s", "beta", "chain", "E/L METTS", "err_r1", "binsize", "tau_r1",
    "converged", "E/L exact", "|dev|/err", "err_true"))
for beta in (1.0, 4.0)
    c = chains(beta)
    smp = samplers(c)
    for (name, ens) in ((:z, :canonical), (:xz, :grand), (:pair, :canonical), (:auto, :canonical))
        steps, e0, i0, first_step = smp[name]
        x = run_chain(steps, e0, i0, 410, MersenneTwister(1); first_step)[11:end]
        a = binning_analysis_pkg(x)
        tau, sig = name == :auto ? tau_exact_cycle(auto_cycle(c)) :
            (name == :z ? tau_exact_z : name == :xz ? tau_exact_xz : tau_exact_pair)(c)
        ex = E_exact(ens, beta)
        out(@sprintf("  %5.1f %5s %11.5f %9.5f %9d %8.2f %9s %11.5f %9.2f %9.5f", beta, name, mean(x), a.error, a.binsize,
            a.tau, a.converged, ex, abs(mean(x) - ex) / a.error, sig * sqrt(tau / length(x))))
    end
end
out("  reliability as in [7], same runs: r = err_r1 / err_true (quantiles); cov = fraction of runs with")
out("  |mean - exact| <= err_r1; flagged = fraction of runs with converged = false; cov_conv = coverage of the others")
out(@sprintf("  %5s %5s | %6s %6s %6s %8s %8s %8s | %8s %8s", "beta", "chain", "r10", "r50", "r90", "cov", "flagged",
    "cov_conv", "cov_20bin", "r50_20bin"))
for name in (:z, :xz, :pair, :auto), beta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    p = PKG_RELIABILITY[(beta, name)]
    f = RELIABILITY[(beta, name)]
    out(@sprintf("  %5.2f %5s | %6.2f %6.2f %6.2f %8.3f %8.3f %8.3f | %8.3f %8.2f", beta, name, p..., f[4], f[2]))
end

# ---------------------------------------------------------------------------------------------------------
# [10] Several independent chains (as in the package: nchains = 4 by default). Gelman-Rubin Rhat and the error
# bar max(err_within, err_between), with the pooled autocorrelation summed by Geyer's initial monotone sequence
# (as in Stan; Vehtari et al., Bayesian Anal. 16, 667 (2021)). X is n x K (n samples of K chains).
function multichain_estimate(X)
    n, K = size(X)
    means = vec(mean(X; dims = 1))
    W = mean(var(view(X, :, k)) for k in 1:K)
    varplus = (n - 1) / n * W + var(means)
    acov(k, t) = sum((X[s, k] - means[k]) * (X[s + t, k] - means[k]) for s in 1:(n - t)) / n
    rho(t) = 1 - (W - mean(acov(k, t) for k in 1:K)) / varplus
    tau, prev, m = -1.0, Inf, 0
    while 2m + 1 < n
        G = rho(2m) + rho(2m + 1)
        G < 0 && break
        prev = min(G, prev)
        tau += 2prev
        m += 1
    end
    tau = max(tau, 1 / log10(n * K))                 # Stan cap, as in the package
    errw, errb = sqrt(varplus * tau / (n * K)), std(means) / sqrt(K)
    return (mean = mean(X), err = max(errw, errb), errw, errb, Rhat = sqrt(varplus / W), tau)
end

const NRUNS = 2000
function section10()
out("\n[10] several chains: K = 4 chains of n = 100 METTS (N = 400), each after nwarmup = 10 from a uniformly random")
out("     product state of the ensemble (exact at beta = 0), as in the package; $NRUNS runs per row.")
out("     Rhat = sqrt(var_plus / W): W = mean within-chain variance, var_plus = (n-1)/n W + var(chain means);")
out("     expected Rhat ~ 1 + (tau_int - 1)/(2n). err = max(err_within, err_between): err_within = sqrt(var_plus tau/N),")
out("     tau from the pooled autocorrelation (Geyer), err_between = std(chain means)/sqrt(K).")
out("     flag = Rhat > 1.05 or N/tau < 50 (the package then warns); cov = P(|mean - exact| < 2 err), ideal 0.954;")
out("     r50 = median err/err_true; '1 x 400': one chain of 400 from a random start, single-chain binning (minbins 20)")
out(@sprintf("  %5s %5s %8s %8s | %7s %7s %6s %7s %6s %7s | %7s %6s", "beta", "chain", "tau_int", "Rhat_th", "Rhat50",
    "Rhat90", "flag", "cov", "r50", "covbtw", "cov1x400", "r50_1"))
for beta in (0.25, 1.0, 4.0)
    c = chains(beta)
    smp = samplers(c)
    for (name, ens) in ((:auto, :canonical), (:z, :canonical), (:xz, :grand))
        steps, e0, _, first_step = smp[name]
        nst = name == :xz ? 2^L : length(SEC)
        tau, sig = name == :auto ? tau_exact_cycle(auto_cycle(c)) : (name == :z ? tau_exact_z : tau_exact_xz)(c)
        ex, errtrue = E_exact(ens, beta), sig * sqrt(tau / 400)
        rng = MersenneTwister(100 + round(Int, 4beta))
        rh, hit, hitb, flag, r, hit1, r1 = Float64[], 0, 0, 0, Float64[], 0, Float64[]
        for _ in 1:NRUNS
            X = reduce(hcat, [run_chain(steps, e0, rand(rng, 1:nst), 110, rng; first_step)[11:end] for _ in 1:4])
            est = multichain_estimate(X)
            push!(rh, est.Rhat)
            push!(r, est.err / errtrue)
            hit += abs(est.mean - ex) < 2est.err
            hitb += abs(est.mean - ex) < 2est.errb
            flag += est.Rhat > 1.05 || 400 / est.tau < 50
            x1 = run_chain(steps, e0, rand(rng, 1:nst), 410, rng; first_step)[11:end]
            a = binning_analysis_pkg(x1)
            hit1 += abs(mean(x1) - ex) < 2a.error
            push!(r1, a.error / errtrue)
        end
        out(@sprintf("  %5.2f %5s %8.2f %8.3f | %7.3f %7.3f %6.3f %7.3f %6.2f %7.3f | %7.3f %6.2f", beta, name, tau,
            1 + (tau - 1) / 200, median(rh), quantile(rh, 0.9), flag / NRUNS, hit / NRUNS, median(r), hitb / NRUNS,
            hit1 / NRUNS, median(r1)))
    end
end
end
section10()

out(@sprintf("\n# wall time %.1f s", time() - t_start))
save()

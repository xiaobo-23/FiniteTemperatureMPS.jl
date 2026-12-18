# METTS error bars tested on exact Markov chains: no MPS, hence no time step and no truncation.
#
# For a small system the METTS Markov chain (header of src/methods/metts.jl, section 2) can be run
# exactly. With the dense matrix M = e^{-βH/2}, the METTS of a product state |i⟩ is M|i⟩/‖M|i⟩‖,
# and the collapse probabilities p(i → j) = |⟨j|M|i⟩|²/⟨i|M²|i⟩ into every basis are computed
# once. A Markov step is then one draw from a precomputed table, so thousands of independent runs
# take seconds, and the error analysis of the package can be compared with the exact thermal
# values, free of any systematic error. The chains do what `metts_chain` does: start from a
# uniformly random z product state of the sector, collapse k into basis cycle[mod1(k, end)], keep
# the samples after `nwarmup`. Their measurements go through the package's `chain_estimates`
# (`markov_estimate` and the specific-heat estimate) and the warning rule of `simulate`.
#
# System: Heisenberg chain L = 10, open, Sz = 0 sector (252 product states); the grand-canonical
# x/z cycle uses the full space (1024 states). Collapse cycles (`collapse_cycle`):
#     :auto   P0, z, P1, z      P0, P1: pair bases on (1,2)(3,4)… and (2,3)(4,5)… (`PairBasis`)
#     :pairs  P0, P1
#     :z      z only
#     x z     x and z in turn: the grand-canonical `:auto` cycle (`FourierBasis` = x for S = 1/2)
#
# Part 1. Exact integrated autocorrelation time of the energy, τ_int = 1/2 + Σ_{t≥1} ρ(t), from
#   the transition matrices applied to the stationary distribution, and σ√(2τ_int) (σ: standard
#   deviation of the energy per site of a METTS): N samples give an error σ√(2τ_int/N), so the
#   cost of an error bar is ∝ 2τ_int σ². Also ρ(t) of the :auto cycle, with its slow diffusive
#   tail.
# Part 2. Coverage of the error bars over R independent runs: the fraction of runs with
#   |estimate - exact| < k·(error bar), k = 1, 2 (68.3% and 95.4% for exact Gaussian error bars),
#     binning: one chain of 400 samples, binning analysis (`binning_error` below; energy only),
#              the classic single-chain error bar, for comparison;
#     chains:  `chain_estimates` of 4 chains × 100 samples (the `simulate` default) or 4 × 400;
#   for the energy E, the staggered magnetization squared m² and the specific heat C, all per site.
#   Also: median error bar / true error (rms deviation of the runs from the exact value), and the
#   fraction of runs that `simulate` flags (meta["converged"] = false: R̂ > 1.05 or < 50 effective
#   samples in some column).
#
# Discussion: header of src/methods/metts.jl, sections 5 (autocorrelation) and 6 (error bars).
#
# Run from the package root (about a minute after loading), with R runs per case (default 2000):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/metts_exact_chains.jl [R]
# Output: examples/output/metts_exact_chains.txt.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))
using LinearAlgebra, Random, Statistics

const L = 10
const R = isempty(ARGS) ? 2000 : parse(Int, ARGS[1])
const OUT = mkpath(joinpath(@__DIR__, "output"))

# ---------------------------------------------------------------------------------------------
# The system in the z basis: |x⟩, x = 1 + Σ_k s_k 2^(k-1), s_k = 0 (↑) or 1 (↓) at site k
# ---------------------------------------------------------------------------------------------
spin(x, k) = ((x - 1) >> (k - 1)) & 1

function heisenberg_matrix(L)                     # H = Σ_j S_j⋅S_{j+1}, open chain
    H = zeros(2^L, 2^L)
    for x in 1:(2^L), j in 1:(L - 1)
        a, b = spin(x, j), spin(x, j + 1)
        H[x, x] += a == b ? 0.25 : -0.25
        a != b && (H[((x - 1) ⊻ (3 << (j - 1))) + 1, x] += 0.5)     # flip sites j and j + 1
    end
    return H
end
const H = heisenberg_matrix(L)
# m² = (Σ_k (-1)^k S^z_k)²/L, diagonal
const M2 = Diagonal([sum((iseven(k) ? 1 : -1) * (0.5 - spin(x, k)) for k in 1:L)^2 / L for x in 1:(2^L)])
const SECTOR = [x for x in 1:(2^L) if count_ones(x - 1) == L ÷ 2]     # Sz = 0
const FULL = collect(1:(2^L))

# Product bases as unitary matrices; column x is the basis state with label x. In kron(A, B), B
# acts on the low bits (site 1 first). A pair state of sites (j, j + 1): |↑↑⟩, (|↑↓⟩ ± |↓↑⟩)/√2,
# |↓↓⟩ (PairBasis). Pair bases conserve Sz, so their restriction to the sector, U[idx, idx], is a
# basis of the sector.
const PAIR = [1 0 0 0; 0 1 1 0; 0 1 -1 0; 0 0 0 1] .* [1, 1 / √2, 1 / √2, 1]
const HADAMARD = [1 1; 1 -1] ./ √2
eye(n) = Matrix{Float64}(I, n, n)
basis_matrix_full(b::Symbol) =
    b == :z ? eye(2^L) :
    b == :P0 ? reduce(kron, fill(PAIR, L ÷ 2)) :                               # (1,2)(3,4)…(9,10)
    b == :P1 ? kron(eye(2), reduce(kron, fill(PAIR, L ÷ 2 - 1)), eye(2)) :     # (2,3)…(8,9)
    b == :x ? reduce(kron, fill(HADAMARD, L)) : error("unknown basis $b")

const CYCLES = Dict(:auto => [:P0, :z, :P1, :z], :pairs => [:P0, :P1], :z => [:z], :xz => [:x, :z])
const SPACES = Dict(:auto => SECTOR, :pairs => SECTOR, :z => SECTOR, :xz => FULL)
cyclename(c) = c == :xz ? "x z" : ":" * string(c)

# ---------------------------------------------------------------------------------------------
# Exact chains
# ---------------------------------------------------------------------------------------------
# Everything at one β for one cycle: per basis b, `U` (basis states), the weights r(i) =
# ⟨i|e^{-βH}|i⟩ (P_b(i) = r(i)/Z) and the measurements of the METTS of every basis state; the
# cumulative collapse tables a → b; the exact thermal values.
function exact_system(cycle::Symbol, β)
    idx = SPACES[cycle]
    Hs, Ss = H[idx, idx], Matrix(M2)[idx, idx]
    F = eigen(Symmetric(Hs))
    E0 = minimum(F.values)
    Mhalf = F.vectors * Diagonal(exp.(-β / 2 .* (F.values .- E0))) * F.vectors'     # e^{-β(H-E0)/2}
    w = exp.(-β .* (F.values .- E0))
    Z = sum(w)
    Ē, Ē2 = dot(w, F.values) / Z, dot(w, F.values .^ 2) / Z
    exact = Dict("energy" => Ē / L, "specific_heat" => β^2 * (Ē2 - Ē^2) / L,
        "m2" => dot(w, diag(F.vectors' * Ss * F.vectors)) / Z)
    data = Dict{Symbol, Any}()
    for b in unique([:z; CYCLES[cycle]])
        U = basis_matrix_full(b)[idx, idx]
        MU = Mhalf * U
        r = vec(sum(abs2, MU; dims = 1))
        HMU = Hs * MU
        data[b] = (; U, MU, r, energy = vec(sum(MU .* HMU; dims = 1)) ./ r ./ L,
            H2 = vec(sum(abs2, HMU; dims = 1)) ./ r, m2 = vec(sum(MU .* (Ss * MU); dims = 1)) ./ r)
    end
    # collapse table a → b: column i holds the cumulative probabilities of the outcomes j
    tables = Dict{Tuple{Symbol, Symbol}, Matrix{Float64}}()
    for a in keys(data), b in CYCLES[cycle]
        Q = (data[b].U' * data[a].MU) .^ 2                  # Q[j, i] = |⟨j|M|i⟩|²
        C = cumsum(Q; dims = 1)
        tables[(a, b)] = C ./ C[end:end, :]
    end
    return (; cycle = CYCLES[cycle], β, Z = sum(data[:z].r), exact, data, tables)
end

collapse_draw(table, i, rng) = min(searchsortedfirst(view(table, :, i), rand(rng)), size(table, 1))

# One chain, as `metts_chain`: random z state of the space, then collapses in cycle order.
function exact_chain(sys, nwarmup, nsamples, rng)
    i, b = rand(rng, 1:size(sys.data[:z].U, 1)), :z
    series = Dict(n => Float64[] for n in ("energy", "m2", "H", "H2"))
    configs = Vector{Int}[]
    for k in 1:(nwarmup + nsamples)
        if k > nwarmup
            d = sys.data[b]
            push!(series["energy"], d.energy[i]); push!(series["m2"], d.m2[i])
            push!(series["H"], L * d.energy[i]); push!(series["H2"], d.H2[i])
            push!(configs, [i])
        end
        k == nwarmup + nsamples && break
        nb = sys.cycle[mod1(k, length(sys.cycle))]
        i, b = collapse_draw(sys.tables[(b, nb)], i, rng), nb
    end
    # (the collapse bases of the samples are not needed by `chain_estimates`)
    return MettsChain(sys.β, L, ["energy", "m2"], series, configs, CollapseBasis[], Any[])
end

# Exact autocorrelation of the energy of the cyclo-stationary chain (averaged over the phase of the
# cycle): ρ(t) = Σ_p Σ_{i,j} P_{a_p}(i) δe(i) p_t(i → j) δe(j) / (n σ²), δe = e - ⟨e⟩.
function exact_tau(sys; tmax = 400)
    cyc, n, E = sys.cycle, length(sys.cycle), sys.exact["energy"]
    step(a, b) = (Q = (sys.data[b].U' * sys.data[a].MU) .^ 2; Q ./ sum(Q; dims = 1))   # T[j, i] = p(i → j)
    T = Dict((cyc[p], cyc[mod1(p + 1, n)]) => step(cyc[p], cyc[mod1(p + 1, n)]) for p in 1:n)
    acf = zeros(tmax + 1)
    for p in 1:n
        a = cyc[p]
        v = sys.data[a].r ./ sys.Z .* (sys.data[a].energy .- E)
        for t in 0:tmax
            b = cyc[mod1(p + t, n)]
            acf[t + 1] += dot(v, sys.data[b].energy .- E) / n
            t == tmax && break
            v = T[(b, cyc[mod1(p + t + 1, n)])] * v
        end
    end
    τ = 0.5 + sum(acf[2:end]) / acf[1]
    return τ, sqrt(acf[1]), acf ./ acf[1]
end

# ---------------------------------------------------------------------------------------------
# For comparison, the classic error bar of one chain: binning analysis (bin length doubled while
# ≥ 20 bins remain; plateau where the bin means are uncorrelated by a χ² test; largest error on it)
# ---------------------------------------------------------------------------------------------
_chi2_999(m) = m * (1 - 2 / (9m) + 3.090232 * sqrt(2 / (9m)))^3
function _lag1(x)
    d = x .- mean(x)
    v = sum(abs2, d)
    return v > 0 ? dot(view(d, 1:(length(d) - 1)), view(d, 2:length(d))) / v : 0.0
end
_bins(x, b) = (n = length(x) ÷ b; off = length(x) - n * b; [mean(view(x, (off + (k - 1) * b + 1):(off + k * b))) for k in 1:n])
function binning_error(x; minbins = 20)
    levels = []
    b = 1
    while length(x) ÷ b ≥ minbins
        m = _bins(x, b)
        push!(levels, (n = length(m), err = std(m) / sqrt(length(m)), r = _lag1(m)))
        b *= 2
    end
    K = length(levels)
    test(k) = sum(l.n * max(l.r + 1 / l.n, 0.0)^2 for l in levels[k:K]) < _chi2_999(K - k + 1)
    kstar = findfirst(test, 1:(K - 1))
    plateau = kstar === nothing ? (1:K) : (kstar:K)
    return maximum(levels[k].err for k in plateau)
end

# ---------------------------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------------------------
const COLUMNS = ["energy", "m2", "specific_heat"]
# the rule of `simulate` (meta["converged"])
flagged(est) = !isempty(FiniteTemperatureMPS._unreliable_columns(est, COLUMNS))

function chain_coverage(
        cycle, β; nchains = 4, nsamples = 100, nwarmup = 10, runs = R, binning = true, seed = 1
    )
    sys = exact_system(cycle, β)
    rng = MersenneTwister(seed)
    dev = Dict(c => Float64[] for c in COLUMNS)
    err = Dict(c => Float64[] for c in COLUMNS)
    dev1, err1 = Float64[], Float64[]
    nflag = 0
    for _ in 1:runs
        est = chain_estimates([exact_chain(sys, nwarmup, nsamples, rng) for _ in 1:nchains])
        for c in COLUMNS
            push!(dev[c], est[c].value - sys.exact[c])
            push!(err[c], est[c].error)
        end
        nflag += flagged(est)
        if binning                                            # one chain of nchains × nsamples
            x = exact_chain(sys, nwarmup, nchains * nsamples, rng)["energy"]
            push!(dev1, mean(x) - sys.exact["energy"])
            push!(err1, binning_error(x))
        end
    end
    within(d, e, k) = 100 * mean(abs.(d) .< k .* e)
    ratio(d, e) = median(e) / sqrt(mean(abs2, d))
    cells(d, e) = @sprintf("%5.1f%% %5.1f%% %5.2f", within(d, e, 1), within(d, e, 2), ratio(d, e))
    blank = @sprintf("%5s  %5s  %5s", "–", "–", "–")
    lines = String[]
    binning && push!(lines, @sprintf("%-7s %5.2f  %-29s %s   %s   %s   %6s", cyclename(cycle), β,
        "binning: 1 × $(nchains * nsamples)", cells(dev1, err1), blank, blank, "–"))
    push!(lines, @sprintf("%-7s %5.2f  %-29s %s   %s   %s   %5.1f%%", cyclename(cycle), β,
        "chains: $nchains × $nsamples", cells(dev["energy"], err["energy"]), cells(dev["m2"], err["m2"]),
        cells(dev["specific_heat"], err["specific_heat"]), 100 * nflag / runs))
    return lines
end

# ---------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------
report = String[]
say(s) = (println(s); push!(report, s); flush(stdout))

# the dense H is the package's Heisenberg chain: compare thermal energies with ExactDiag
let β = 1.0, sys = exact_system(:auto, β)
    ed = simulate(ExactDiag(), Heisenberg(Chain(L)), [β]; ensemble = Canonical(Sz = 0))
    Δ = abs(sys.exact["energy"] - ed["energy"][1])
    say(@sprintf("check: E/L at β = 1 from the dense H %.12f, ExactDiag %.12f (difference %.1e)",
        sys.exact["energy"], ed["energy"][1], Δ))
    Δ < 1.0e-10 || error("the dense Hamiltonian differs from Heisenberg(Chain($L))")
end

say("\nPart 1: exact τ_int / σ√(2τ_int) of the energy per site (Heisenberg L = $L, open, Sz = 0)")
betas1 = [0.25, 1.0, 2.0, 4.0, 8.0]
say(@sprintf("%-8s", "cycle") * join((@sprintf("%16s", "β = $β") for β in betas1), ""))
for cycle in (:auto, :pairs, :z)
    cells = String[]
    for β in betas1
        τ, σ, _ = exact_tau(exact_system(cycle, β); tmax = cycle == :z ? 4000 : 400)
        push!(cells, @sprintf("%16s", @sprintf("%.2f/%.4f", τ, σ * sqrt(2τ))))
    end
    say(@sprintf("%-8s", cyclename(cycle)) * join(cells, ""))
end
# the slow diffusive tail of ρ(t) (header, section 5), invisible to one chain of a few hundred
# samples
for β in (0.25, 1.0)
    _, _, ρ = exact_tau(exact_system(:auto, β))
    say(@sprintf(":auto, β = %g: ρ(t) at t = 1, 2, 4, 8, 16, 32, 64, 128: ", β) *
        join((@sprintf("%.3f", ρ[t + 1]) for t in (1, 2, 4, 8, 16, 32, 64, 128)), ", "))
end

say("\nPart 2: coverage of the error bars, $R runs per case (z: $(R ÷ 4)); per column: within 1σ, within 2σ, " *
    "median error bar / rms deviation")
say(@sprintf("%-7s %5s  %-29s %-19s   %-19s   %-19s   %s", "cycle", "β", "estimator", "energy", "m²", "specific heat",
    "flagged"))
t = @elapsed for (cycle, β, kw) in ((:auto, 0.25, (;)), (:auto, 1.0, (;)), (:auto, 4.0, (;)), (:pairs, 0.25, (;)),
        (:pairs, 1.0, (;)), (:xz, 1.0, (;)), (:z, 1.0, (; runs = R ÷ 4)),
        (:auto, 0.25, (; nsamples = 400, binning = false, seed = 2)))
    foreach(say, chain_coverage(cycle, β; kw...))
end
say(@sprintf("(%.0f s)", t))

path = joinpath(OUT, "metts_exact_chains.txt")
open(io -> foreach(l -> println(io, l), report), path, "w")
println("-> ", relpath(path))

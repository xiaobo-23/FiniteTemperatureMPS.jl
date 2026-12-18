# Typicality: thermal pure quantum states with MPS (random-state sampling).
# Start at `simulate` below; mpo_helpers.jl supplies the charge checks and ln D. See
# tutorial/hands_on/typicality.md for a four-site example traced through the code.
#
# Idea (quantum typicality; TPQ states: Sugiura & Shimizu, PRL 108, 240401 (2012) and 111, 010401
# (2013); with MPS: Garnerone, de Oliveira, Zanardi, PRA 81, 032336 (2010); Iwaki, Shimizu, Hotta,
# PRR 3, L022015 (2021)). For random states |r⟩ with E[|r⟩⟨r|] ∝ Π (Π: sector projector, 1 in the
# grand-canonical ensemble),
#
#     E⟨r|e^{-βH}|r⟩ ∝ Tr Π e^{-βH} = Z(β),     E⟨r|e^{-βH/2} O e^{-βH/2}|r⟩ ∝ Tr Π e^{-βH} O.
#
# Each sample i evolves ψᵢ(β) = e^{-βH/2}|rᵢ⟩ in imaginary time with the core evolvers (TEBD or
# TDVP, step dβ), and one evolution gives the whole β grid. With the weights
# wᵢ(β) = ⟨ψᵢ(β)|ψᵢ(β)⟩ (accumulated exactly as logarithms of the step norms),
#
#     Z(β)/D ≈ Σᵢ wᵢ(β) / Σᵢ wᵢ(0),     ⟨O⟩_β ≈ Σᵢ wᵢ(β) oᵢ(β) / Σᵢ wᵢ(β),   oᵢ = ⟨ψᵢ|O|ψᵢ⟩/⟨ψᵢ|ψᵢ⟩,
#
# ln Z = ln D + ln(Σ wᵢ(β)/Σ wᵢ(0)), the specific heat from ⟨H²⟩ = Σ wᵢ ⟨H²⟩ᵢ / Σ wᵢ, and
# S = ln Z + β⟨H⟩. These ratio estimators are consistent (bias O(1/n)); the statistical errors are
# leave-one-out jackknife errors, so they include the correlations between numerator and
# denominator. The samples are independent: no Markov chain, no burn-in, no autocorrelation
# (`tau_int` ≈ 1/2, the value for independent samples, serves as a check), and independent chains
# (`nchains`, random streams keyed by (seed, chain)) give the Gelman–Rubin R̂.
#
# Initial states (`initial`):
# * `:random` (default): Gaussian random MPS with i.i.d. real entries on the charge-counting
#   automaton of the sector (bond dimension `chi0` per partial charge), so that E[|r⟩⟨r|] ∝ Π
#   exactly, in both ensembles and for partial sectors. With quantum numbers, a state has
#   definite totals, so the totals Q are first drawn with probability D_Q/D and |r⟩ is weighted by
#   1/√D_Q (importance sampling, E[|r⟩⟨r|] ∝ Σ_Q Π_Q = Π).
# * `:basis`: uniformly random product basis states of the sector (random_sector_state), the
#   cheapest choice, exact for E[|x⟩⟨x|] = Π/D.
#
# Variance. The relative variance of Z is Var(w)/E(w)² = D Σ_x ⟨x|e^{-βH}|x⟩²/Z² - 1 for basis
# states: it grows like D·IPR(ground state) at low T, i.e. exponentially in L. Haar-random states
# have Tr Π e^{-2βH}/Z(β)² ≲ 1 instead (TPQ), and random MPS interpolate between the two as chi0
# grows (Garnerone et al.). Low temperatures and large systems therefore need random initial
# states and more samples; `meta["ess"]` (effective sample size (Σw)²/Σw² per β) shows when the
# average is dominated by few samples (then the error bars are unreliable too; `simulate` warns
# when it drops below 10).
#
# Error sources: statistics (error bars), the Trotter/TDVP step (∝ dβ² for TEBD), and truncation
# (`cutoff`, `maxdim`; `meta["truncerr"]`). Truncation of an unnormalized evolution biases the
# weights wᵢ only through the discarded norm, which is small when truncerr is small.
#
# Compared with METTS (also pure states, imaginary-time evolution): Typicality samples are
# independent and cover all β at once, and give ln Z and the entropy; METTS chains are
# importance-sampled at each β (smaller variance at low T) but correlated and need burn-in.
# Compared with purification: no ancillas (bond dimension of a pure state, not of a density
# matrix), embarrassingly parallel, but statistical errors.

export Typicality

"""
    Typicality(; nsamples = 64, nchains = 4, dbeta = 0.05, cutoff = 1e-10, maxdim = 200,
                 evolver = TEBD(), initial = :random, chi0 = 4, seed = 1,
                 conserve_qns = true, specific_heat = true, verbose = false)

Typicality (thermal pure quantum states with MPS): random initial states |r⟩ with
E[|r⟩⟨r|] ∝ Π are evolved in imaginary time, ψ(β) = e^{-βH/2}|r⟩, and thermal averages are
weighted averages over independent samples, with weights ⟨ψ(β)|ψ(β)⟩; `ln Z` follows from the
average weight. Gives every standard column (`energy`, observables, `specific_heat`, `entropy`,
`lnZ`) with jackknife error bars, in both ensembles, for spin and fermion models on chains and
cylinders.

# Parameters
- `nsamples`: total number of samples, split over `nchains` independent random streams (chain
  `c` draws from a stream keyed by `(seed, c)`, so runs with different seeds share no chain),
  used for the Gelman–Rubin R̂.
- `seed`: integer seed of the random streams (the global RNG is never used).
- `dbeta`, `evolver`: imaginary-time step (in β) and core evolver (`TEBD()` or `TDVP(...)`);
  the step error of TEBD is O(dβ²).
- `cutoff`, `maxdim`: MPS truncation.
- `initial`: `:random` (Gaussian random MPS in the sector with bond dimension `chi0` per
  partial charge; lower variance at low T) or `:basis` (random product basis states).
- `conserve_qns`: use the model's conserved quantities as quantum numbers when every
  Hamiltonian and observable term conserves them.
- `specific_heat`: measure ⟨H²⟩ for every sample and β.

`meta` keys besides the standard ones: `"evolver"`, `"dbeta"`, `"nsteps"` (evolution steps from
β = 0, per β; for [`richardson`](@ref)), `"cutoff"`, `"maxdim"`, `"maxlinkdim"` (max over
samples, per β), `"truncerr"` (mean over samples of the accumulated discarded weight, per β),
`"nsamples"`, `"nchains"`, `"tau_int_columns"` and `"Rhat"` (`Dict` column → Vector per β, from
[`markov_estimate`](@ref); `tau_int` = 1/2 + Σ_{t≥1} ρ(t) of the jackknife pseudo-values along
the chains, ≥ 1/2 and ≈ 1/2 for these independent samples; NaN for a column that is exact in
every sample), `"tau_int"` and `"Rhat_max"` (Vector per β: the largest over the columns, as for
METTS), `"ess"` (effective sample size of the weights (Σw)²/Σw² per β), `"initial"`, `"chi0"`,
`"seed"`, `"time_s"`, `"D"`, `"lnD"`, `"conserve"`. A warning is issued when the effective sample
size is below 10 at some β: the weights are then so heavy tailed that the error bars are
unreliable.

# Example
```julia
model = Heisenberg(Chain(12))
typ = simulate(Typicality(nsamples = 100, dbeta = 0.05), model, [0.5, 1.0, 2.0, 4.0];
               ensemble = Canonical(Sz = 0))
typ["energy"], errorbars(typ, "energy"), typ["lnZ"], typ.meta["ess"]
```
"""
struct Typicality <: ThermalMethod
    nsamples::Int
    nchains::Int
    dbeta::Float64
    cutoff::Float64
    maxdim::Int
    evolver::AbstractEvolver
    initial::Symbol
    chi0::Int
    seed::Int
    conserve_qns::Bool
    specific_heat::Bool
    verbose::Bool
end

function Typicality(;
        nsamples::Integer = 64, nchains::Integer = 4, dbeta::Real = 0.05, cutoff::Real = 1.0e-10,
        maxdim::Integer = 200, evolver::AbstractEvolver = TEBD(), initial::Symbol = :random,
        chi0::Integer = 4, seed::Integer = 1, conserve_qns::Bool = true, specific_heat::Bool = true,
        verbose::Bool = false
    )
    nchains ≥ 1 || throw(ArgumentError("nchains must be ≥ 1, got $nchains"))
    nsamples ≥ 2nchains || throw(ArgumentError(
        "nsamples = $nsamples is less than 2 nchains = $(2nchains); increase nsamples or " *
        "decrease nchains"))
    dbeta > 0 || throw(ArgumentError("dbeta must be positive, got $dbeta"))
    cutoff ≥ 0 || throw(ArgumentError("cutoff must be ≥ 0, got $cutoff"))
    maxdim ≥ 1 || throw(ArgumentError("maxdim must be ≥ 1, got $maxdim"))
    initial in (:random, :basis) ||
        throw(ArgumentError("initial must be :random or :basis, got :$initial"))
    chi0 ≥ 1 || throw(ArgumentError("chi0 must be ≥ 1, got $chi0"))
    return Typicality(Int(nsamples), Int(nchains), Float64(dbeta), Float64(cutoff), Int(maxdim),
        evolver, initial, Int(chi0), Int(seed), conserve_qns, specific_heat, verbose)
end

method_label(::Typicality) = "typ"

# ---------------------------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------------------------

# Gaussian random MPS on the charge-counting automaton of the sector `sec` (see
# `_oth_projector_mpo`): bond states (q, α), q a partial charge, α = 1:chi0. A configuration x of
# the sector has amplitude Σ over the chi0^(L-1) multiplicity paths of products of independent
# N(0,1) numbers, so E[r_x r_y] = δ_xy chi0^(L-1) and E[|r⟩⟨r|] = chi0^(L-1) Π.
# With QN sites, `sec` must fix all conserved charges of the sites (a single QN sector); the link
# of bond j then carries minus the ITensors QN of the partial configuration (zero-flux tensors,
# the last tensor carries the total).
function _typ_random_mps(
        rng::AbstractRNG, sites::AbstractVector{<:Index}, st::AbstractString, sec::NamedTuple,
        chi0::Int
    )
    L = length(sites)
    counter = SectorCounter(st, L, sec)
    P = sector_prefix_charges(counter)
    Q = counter.charges
    d = size(Q, 1)
    pos = [Dict(q => b for (b, q) in enumerate(Pj)) for Pj in P]
    useqn = hasqns(sites[1])
    links = Vector{Index}(undef, L - 1)
    if useqn
        linkqn = [Dict{Vector{Int}, QN}() for _ in 0:L]
        linkqn[1][P[1][1]] = QN()
        for j in 1:L, q in P[j], x in 1:d
            q2 = q .+ Q[x, :]
            haskey(pos[j + 1], q2) || continue
            val = linkqn[j][q] + flux(onehot(sites[j] => x))
            old = get(linkqn[j + 1], q2, nothing)
            old === nothing ? (linkqn[j + 1][q2] = val) : old == val ||
                error("Typicality: site QNs are not a function of the sector charges $(keys(sec))")
        end
        for j in 1:(L - 1)
            links[j] = Index([-linkqn[j + 1][q] => chi0 for q in P[j + 1]]; tags = "Link,l=$j")
        end
    else
        for j in 1:(L - 1)
            links[j] = Index(chi0 * length(P[j + 1]); tags = "Link,l=$j")
        end
    end
    psi = MPS(L)
    for j in 1:L
        is = Index[]
        j > 1 && push!(is, dag(links[j - 1]))
        push!(is, sites[j])
        j < L && push!(is, links[j])
        T = ITensor(Float64, is...)
        na, nb = j == 1 ? 1 : chi0, j == L ? 1 : chi0
        for (a, q) in enumerate(P[j]), x in 1:d
            b = get(pos[j + 1], q .+ Q[x, :], 0)
            b == 0 && continue
            for α in 1:na, β in 1:nb
                iv = Pair{<:Index, Int}[sites[j] => x]
                j > 1 && push!(iv, dag(links[j - 1]) => (a - 1) * chi0 + α)
                j < L && push!(iv, links[j] => (b - 1) * chi0 + β)
                T[iv...] = randn(rng)
            end
        end
        psi[j] = T
    end
    return psi
end

# The full sectors (values of all QN charges `names`) inside the (partial) sector `sec`, with
# their dimensions: Vector of (NamedTuple, D_Q).
function _typ_full_sectors(st::AbstractString, L::Integer, names::Vector{String}, sec::NamedTuple)
    allnames = unique([names; String[string(k) for k in keys(sec)]])
    Qloc = local_charges(st, allnames)
    target = Int[round(Int, 2v) for v in values(sec)]
    idx = [findfirst(==(string(k)), allnames) for k in keys(sec)]
    counts = Dict(zeros(Int, length(allnames)) => 1.0)
    for _ in 1:L
        new = Dict{Vector{Int}, Float64}()
        for (q, n) in counts, a in axes(Qloc, 1)
            q2 = q .+ Qloc[a, :]
            new[q2] = get(new, q2, 0.0) + n
        end
        counts = new
    end
    out = Tuple{NamedTuple, Float64}[]
    for (q, n) in counts
        q[idx] == target || continue
        nt = NamedTuple{Tuple(Symbol.(names))}(Tuple(q[k] / 2 for k in 1:length(names)))
        push!(out, (nt, n))
    end
    sort!(out; by = x -> collect(values(x[1])))
    return out
end

# An initial-state sampler: `(rng) -> (psi normalized, ln⟨r|r⟩)` with E[|r⟩⟨r|] ∝ Π.
function _typ_sampler(
        method::Typicality, sites::AbstractVector{<:Index}, st::AbstractString, sec::NamedTuple,
        names::Vector{String}
    )
    L = length(sites)
    if method.initial === :basis
        return rng -> (MPS(sites, random_sector_state(rng, st, L, sec)), 0.0)
    end
    function normalized(psi)
        lnr = Float64[]
        normalize!(psi; (lognorm!) = lnr)
        return psi, 2 * only(lnr)
    end
    keysec = Set(string.(keys(sec)))
    if isempty(names) || Set(names) ⊆ keysec && all(n -> n in names, keysec)
        # no QNs, or `sec` fixes exactly the QN charges: one automaton for the whole ensemble
        return rng -> normalized(_typ_random_mps(rng, sites, st, sec, method.chi0))
    end
    full = _typ_full_sectors(st, L, names, sec)
    cum = cumsum(last.(full))
    return function (rng)
        k = min(searchsortedfirst(cum, rand(rng) * cum[end]), length(full))
        psi, lw = normalized(_typ_random_mps(rng, sites, st, full[k][1], method.chi0))
        return psi, lw - log(full[k][2])
    end
end

# ---------------------------------------------------------------------------------------------
# Statistics (private): jackknife of ratio estimators, Gelman–Rubin R̂, τ_int
# ---------------------------------------------------------------------------------------------

# Leave-one-out jackknife of θ = f(Σᵢ A[i, :]) for an n × m matrix of per-sample components.
# Returns (θ, standard error, pseudo-values pᵢ = nθ - (n-1)θ₍ᵢ₎); the pseudo-values are
# approximately independent with mean θ and variance n·SE².
function _typ_jackknife(f, A::AbstractMatrix)
    n = size(A, 1)
    S = vec(sum(A; dims = 1))
    θ = f(S)
    p = [n * θ - (n - 1) * f(S .- A[i, :]) for i in 1:n]
    return θ, std(p) / sqrt(n), p
end

# Integrated autocorrelation time τ_int = 1/2 + Σ_{t≥1} ρ(t) (in samples) and Gelman–Rubin R̂ of
# the per-chain series (vector of vectors), from the core estimator `markov_estimate`
# (src/core/statistics.jl: multi-chain Geyer τ_int as in Stan, DESIGN.md §3.2) on the chains cut
# to the shortest length (chain sizes differ by at most one sample). The samples are independent,
# so τ_int ≈ 1/2 and R̂ ≈ 1 are expected: they are checks (`meta["tau_int"]`, `meta["Rhat"]`), not
# used in the error bars, which come from the jackknife. Both are NaN for chains shorter than 4
# samples and for a series that is constant up to round-off (e.g. ln Z at β = 0); R̂ is NaN for one
# chain and Inf for chains that are each constant but differ.
function _typ_chain_stats(chains::Vector{Vector{Float64}})
    n = minimum(length, chains)
    n ≥ 4 || return (tau_int = NaN, rhat = NaN)
    a = markov_estimate([c[1:n] for c in chains])
    return (tau_int = a.tau_int, rhat = a.rhat)
end

# Random stream of chain `c`, keyed by (seed, chain) as in DESIGN.md §3.4, so that runs with
# different seeds share no chain. Every random number of a sample (its initial state) is drawn from
# the stream of its chain; the evolution itself is deterministic.
_typ_rng(seed::Integer, c::Integer) =
    MersenneTwister(UInt32[seed % UInt32, (seed >> 32) % UInt32, c % UInt32])

# ---------------------------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------------------------

_typ_chain_sizes(n::Int, m::Int) = [n ÷ m + (c ≤ n % m ? 1 : 0) for c in 1:m]

"""
    simulate(method::Typicality, model, betas; ensemble = GrandCanonical(),
             observables = default_observables(model)) -> ThermalData

Run [`Typicality`](@ref) at the inverse temperatures `betas`: `method.nsamples` independent
random states, each evolved once through all `betas`. Columns (per site, with jackknife error
bars): `energy`, the observables, `specific_heat` (if `method.specific_heat`), `entropy`, `lnZ`.

# Example
```julia
model = Hubbard(Chain(8); U = 4.0); ens = Canonical(Nup = 4, Ndn = 4)
typ = simulate(Typicality(nsamples = 64, maxdim = 300), model, [0.5, 1.0, 2.0]; ensemble = ens)
ed = simulate(ExactDiag(), model, [0.5, 1.0, 2.0]; ensemble = ens)
(typ["energy"] .- ed["energy"]) ./ errorbars(typ, "energy")       # O(1) numbers
```
"""
function simulate(
        method::Typicality, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t_start = time()
    check_ensemble(model, ensemble)
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    L, st, sec = nsites(model), sitetype(model), sector(ensemble)
    names = _oth_conserved_names(model, obs, method.conserve_qns, "Typicality")
    sites = make_sites(st, L; conserve = names)
    terms = hamiltonian_terms(model)
    H = to_mpo(terms, sites)
    cache = ObservableMPOs(obs, sites)
    lnD = _oth_log_dimension(st, L, sec)
    sample = _typ_sampler(method, sites, st, sec, names)
    sched = beta_schedule(bs, method.dbeta)
    props = Dict{Float64, AbstractPropagator}()
    for (n, step) in sched
        if n > 0 && !haskey(props, step)
            props[step] = propagator(method.evolver, terms, sites; tau = step / 2)
        end
    end

    nb, ns = length(bs), method.nsamples
    sizes = _typ_chain_sizes(ns, method.nchains)
    chain = reduce(vcat, [fill(c, sizes[c]) for c in 1:method.nchains])
    logw0 = zeros(ns)
    logw, h2 = zeros(nb, ns), fill(NaN, nb, ns)
    vals = Dict(n => zeros(nb, ns) for n in cache.names)
    maxlink, terr = zeros(Int, nb, ns), zeros(nb, ns)
    i = 0
    for c in 1:method.nchains
        rng = _typ_rng(method.seed, c)
        for _ in 1:sizes[c]
            i += 1
            psi, lw = sample(rng)
            logw0[i] = lw
            acc = 0.0
            for (k, (n, step)) in enumerate(sched)
                for _ in 1:n
                    psi, ln, info = evolve_step(props[step], psi; method.cutoff, method.maxdim)
                    lw += 2ln
                    acc += info.truncerr
                end
                logw[k, i] = lw
                m = measure(cache, psi)
                foreach(name -> vals[name][k, i] = m[name], cache.names)
                method.specific_heat && (h2[k, i] = expectation_squared(psi, H))
                maxlink[k, i] = maxlinkdim(psi)
                terr[k, i] = acc
            end
            if method.verbose
                @printf("typ  sample %4d/%d (chain %d)  χ = %4d  Σε = %.1e  %8.1f s\n", i, ns, c,
                    maxlinkdim(psi), acc, time() - t_start)
                flush(stdout)
            end
        end
    end

    # Estimators and jackknife errors, β by β.
    obsnames = ["energy"; [o.name for o in obs if o.name != "energy"]]
    outcols = [obsnames; method.specific_heat ? ["specific_heat"] : String[]; "entropy"; "lnZ"]
    est = Dict(n => zeros(nb) for n in outcols)
    err = Dict(n => zeros(nb) for n in outcols)
    tau = Dict(n => zeros(nb) for n in outcols)
    rhat = Dict(n => zeros(nb) for n in outcols)
    ess = zeros(nb)
    m0 = maximum(logw0)
    u0 = exp.(logw0 .- m0)
    nobs = length(obsnames)
    for k in 1:nb
        β = bs[k]
        mk = maximum(logw[k, :])
        u = exp.(logw[k, :] .- mk)
        ess[k] = sum(u)^2 / sum(abs2, u)
        # Columns of A (per-sample terms of the ratio estimators): u, u·o for o in `obsnames`,
        # u·⟨H²⟩, u0.
        uh2 = u .* (method.specific_heat ? h2[k, :] : zeros(ns))
        A = hcat(u, [u .* vals[n][k, :] for n in obsnames]..., uh2, u0)
        fs = Dict{String, Function}()
        for (j, n) in enumerate(obsnames)
            fs[n] = S -> S[1 + j] / S[1]
        end
        # A leave-one-out sum can underflow to 0 when one sample dominates: then -Inf, not an error.
        lnz = S -> (lnD + mk + log(max(S[1], 0.0)) - m0 - log(max(S[end], 0.0))) / L
        fs["lnZ"] = lnz
        fs["entropy"] = S -> lnz(S) + β * S[2] / S[1]
        if method.specific_heat
            fs["specific_heat"] = S -> β^2 * (S[2 + nobs] / S[1] - (L * S[2] / S[1])^2) / L
        end
        for n in outcols
            θ, se, p = _typ_jackknife(fs[n], A)
            est[n][k], err[n][k] = θ, se
            perchain = [p[chain .== c] for c in 1:method.nchains]
            chainstats = _typ_chain_stats(perchain)
            rhat[n][k], tau[n][k] = chainstats.rhat, chainstats.tau_int
        end
    end

    low = bs[ess .< 10]
    isempty(low) || @warn "Typicality: effective sample size (Σw)²/Σw² < 10 at β = $low (minimum " *
        "$(round(minimum(ess); digits = 1)) of $ns samples). The weights are heavy tailed there " *
        "and the error bars unreliable: increase nsamples, or use XTRG or Purification at these β."

    td = ThermalData(method_label(method), bs)
    for n in outcols
        setcolumn!(td, n, est[n]; errors = err[n])
    end
    merge!(td.meta, standard_meta(method, model, ensemble))
    td.meta["evolver"] = string(method.evolver)
    td.meta["dbeta"] = method.dbeta
    td.meta["nsteps"] = cumsum(first.(sched))
    td.meta["cutoff"] = method.cutoff
    td.meta["maxdim"] = method.maxdim
    td.meta["maxlinkdim"] = vec(maximum(maxlink; dims = 2))
    td.meta["truncerr"] = vec(mean(terr; dims = 2))
    td.meta["nsamples"] = ns
    td.meta["nchains"] = method.nchains
    td.meta["tau_int"] = [_nanmax(tau[n][k] for n in outcols) for k in eachindex(bs)]
    td.meta["tau_int_columns"] = tau
    td.meta["Rhat"] = rhat
    td.meta["Rhat_max"] = [_nanmax(rhat[n][k] for n in outcols) for k in eachindex(bs)]
    td.meta["ess"] = ess
    td.meta["initial"] = string(method.initial)
    td.meta["chi0"] = method.chi0
    td.meta["seed"] = method.seed
    td.meta["D"] = exp(lnD)
    td.meta["lnD"] = lnD
    td.meta["conserve"] = names
    td.meta["time_s"] = time() - t_start
    return td
end

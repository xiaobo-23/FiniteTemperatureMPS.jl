# One METTS Markov chain at a fixed β: the sampler (everything a chain needs), the evolution
# |i⟩ → |φᵢ⟩ = e^{-βH/2}|i⟩/‖⋅‖, the measurements, the chain itself, and the estimates from
# several chains. Part of src/methods/metts.jl (see its header for the theory).

# Names that METTS uses for its own series; observables cannot have them.
const _METTS_RESERVED = ("H", "H2", "maxlinkdim", "truncerr", "specific_heat")

"""
    MettsSampler(model, β; ensemble = GrandCanonical(), method = METTS(),
                 observables = default_observables(model))

Everything one METTS chain at inverse temperature `β` needs. Fields:
- `sites`: MPS sites; with quantum numbers for canonical ensembles, if the site type allows.
- `cycle`: the collapse bases ([`collapse_cycle`](@ref)).
- `evolver`: the evolver that `method.evolver` resolves to (see [`METTS`](@ref));
  `propagator`: one step `e^{-(step/2)H}` of it (`nothing` at β = 0); `nsteps` such steps give
  `e^{-βH/2}`.
- `names`: measured observables, `"energy"` first.
- `observables` (an [`ObservableMPOs`](@ref)) and `H` (the Hamiltonian MPO).
- `model`, `ensemble`, `method`, `beta`.

One transition of a custom loop:

```julia
rng = metts_rng(1)
s = MettsSampler(model, 2.0; ensemble = Canonical(Sz = 0))
x = random_sector_state(rng, sitetype(model), nsites(model), s.ensemble)
state = product_state(s.sites, x)                         # |i⟩
phi, ln, info = metts_evolve(s, state)                    # |φᵢ⟩ = e^{-βH/2}|i⟩/‖⋅‖
m = measure(s, phi)                                       # observables, "H", "H2" on |φᵢ⟩
y, next_state = collapse(rng, phi, s, 1)                  # |j⟩ in the first basis of s.cycle
```
"""
struct MettsSampler
    model::AbstractModel
    ensemble::AbstractEnsemble
    method::METTS
    beta::Float64
    nsteps::Int
    step::Float64
    sites::Vector{<:Index}
    cycle::Vector{CollapseBasis}
    names::Vector{String}
    evolver::AbstractEvolver
    propagator::Union{Nothing, AbstractPropagator}
    observables::ObservableMPOs
    H::MPO
    resolved::Vector{_ResolvedBasis}
    zbasis::_ResolvedBasis
end

function MettsSampler(
        model::AbstractModel, β::Real; ensemble::AbstractEnsemble = GrandCanonical(),
        method::METTS = METTS(), observables = default_observables(model)
    )
    return _sampler(_metts_setup(model, ensemble, method, observables), β)
end

Base.show(io::IO, s::MettsSampler) = print(
    io, "MettsSampler(", describe(s.model), ", β = ", s.beta, ", ", describe(s.ensemble), ", ",
    s.nsteps, " steps of ", s.evolver, ", collapse ", s.cycle, ")"
)

# Everything that does not depend on β (shared by the chains of `simulate`).
function _metts_setup(model::AbstractModel, ensemble::AbstractEnsemble, method::METTS, observables)
    cycle = collapse_cycle(method, model, ensemble)  # also validates the sector
    st, L = sitetype(model), nsites(model)
    obs = measurement_list(model, observables)
    names = [o.name for o in obs]
    for n in _METTS_RESERVED
        n in names && throw(ArgumentError(
            "the observable name \"$n\" is reserved by METTS; rename the observable"))
    end
    sites = make_sites(st, L; conserve = String[string(k) for k in keys(sector(ensemble))])
    terms = hamiltonian_terms(model)
    return (;
        model, ensemble, method, names, sites, cycle, terms,
        evolver = metts_evolver(method, model),
        resolved = [_resolve(b, sites) for b in cycle], zbasis = _resolve(ZBasis(), sites),
        observables = ObservableMPOs(obs, sites), H = hamiltonian(model, sites),
    )
end

# The sampler at inverse temperature β: the step schedule and its propagator.
function _sampler(setup, β::Real)
    isfinite(β) && β ≥ 0 || throw(ArgumentError("β must be finite and ≥ 0, got $β"))
    nsteps, step = beta_schedule([Float64(β)], setup.method.dbeta)[1]
    prop = nsteps == 0 ? nothing :
        propagator(setup.evolver, setup.terms, setup.sites; tau = step / 2)
    return MettsSampler(
        setup.model, setup.ensemble, setup.method, Float64(β), nsteps, step, setup.sites,
        setup.cycle, setup.names, setup.evolver, prop, setup.observables, setup.H,
        setup.resolved, setup.zbasis
    )
end

"""
    metts_evolve(s::MettsSampler, state::MPS) -> (phi, lognorm, info)

`phi = e^{-βH/2}|state⟩/‖⋅‖`, by `s.nsteps` steps [`evolve_step`](@ref)`(s.propagator, …)` with
truncation `s.method.cutoff`, `s.method.maxdim`. For a normalized `state`,
`lognorm = ln‖e^{-βH/2}|state⟩‖`, so `exp(2 lognorm) = ⟨i|e^{-βH}|i⟩ = Z P(i)` for `state = |i⟩`.
`info.truncerr` is the discarded weight summed over the steps. The heuristic estimate
`1 - |⟨φ|φ_exact⟩| ≲ ½(Σ_steps √truncerr)²` covers truncation only. At β = 0, `phi` is normalized.
`phi, lognorm = metts_evolve(s, state)` also works.
"""
function metts_evolve(s::MettsSampler, state::MPS)
    if s.propagator === nothing
        phi = copy(state)
        normalize!(phi)
        return phi, lognorm(state), (; truncerr = 0.0)
    end
    phi, log_norm, truncerr = state, 0.0, 0.0
    for _ in 1:s.nsteps
        phi, step_log_norm, info = evolve_step(
            s.propagator, phi; cutoff = s.method.cutoff, maxdim = s.method.maxdim
        )
        log_norm += step_log_norm
        truncerr += info.truncerr
    end
    return phi, log_norm, (; truncerr)
end

"""
    measure(s::MettsSampler, phi::MPS) -> Dict{String,Float64}

`⟨φ|O|φ⟩/⟨φ|φ⟩` for the observables `s.names` (normalization as defined by each
observable), plus `"H"` = ⟨φ|H|φ⟩/⟨φ|φ⟩ and `"H2"` = ⟨φ|H²|φ⟩/⟨φ|φ⟩ for the whole system (not per
site; [`expectation_squared`](@ref), exact).
"""
function measure(s::MettsSampler, phi::MPS)
    m = measure(s.observables, phi)
    m["H"] = real(inner(phi', s.H, phi)) / real(inner(phi, phi))
    m["H2"] = expectation_squared(phi, s.H)
    return m
end

_collapse_target(s::MettsSampler, k::Integer) = s.resolved[mod1(k, length(s.resolved))]
collapse(rng::AbstractRNG, psi::MPS, s::MettsSampler, k::Integer) =
    _collapse(rng, psi, _collapse_target(s, k))

"""
    MettsChain

Time series of one METTS chain, returned by [`metts_chain`](@ref). Fields:
- `beta`, `L`, `names` (observables, `"energy"` first);
- `series`: `Dict` name → values on the kept samples `|φᵢ⟩`, for the observables, `"H"` and `"H2"`
  (⟨φ|H|φ⟩ and ⟨φ|H²|φ⟩, whole system), `"maxlinkdim"` and `"truncerr"` (discarded weight of the
  evolution of the sample);
- `configs`, `bases`: the product state `|i⟩` of each sample and the basis it belongs to; a
  config has one basis state index per block of the basis ([`collapse_blocks`](@ref));
- `extra`: return values of the `callback`, one per sample.

`chain[name]` returns `chain.series[name]`; `length(chain)` is the number of samples.
"""
struct MettsChain
    beta::Float64
    L::Int
    names::Vector{String}
    series::Dict{String, Vector{Float64}}
    configs::Vector{Vector{Int}}
    bases::Vector{CollapseBasis}
    extra::Vector{Any}
end
Base.getindex(c::MettsChain, name::AbstractString) = c.series[name]
Base.length(c::MettsChain) = length(c.configs)
Base.show(io::IO, c::MettsChain) =
    print(io, "MettsChain(β = ", c.beta, ", ", length(c), " samples, ", c.names, ")")

# Samples kept per chain by `simulate`.
_per_chain(m::METTS) = cld(m.nsamples, m.nchains)

"""
    metts_chain(model, β; ensemble = GrandCanonical(), method = METTS(),
                observables = default_observables(model), rng = metts_rng(method.seed),
                nsamples, nwarmup, callback = nothing) -> MettsChain
    metts_chain(s::MettsSampler, rng = metts_rng(s.method.seed); nsamples, nwarmup, callback)

Run one METTS chain at inverse temperature `β` and return the measurements of every kept sample
(a [`MettsChain`](@ref)). The chain starts from a uniformly random computational product state of
the ensemble (the β = 0 distribution), discards `nwarmup` samples and keeps `nsamples`. Defaults:
`nwarmup = method.nwarmup` and `nsamples = cld(method.nsamples, method.nchains)`, the length of
one chain of [`simulate`](@ref). Collapse `k` uses basis `cycle[mod1(k, end)]` (see
[`collapse_cycle`](@ref)). At β = 0 the samples are independent uniform product states.

`callback(phi, config, basis)` is called on every kept sample. `config` and `basis` describe the
input to the evolution that produced `phi`, not the next collapse. Return values are collected
in `chain.extra`, e.g. for entanglement entropies or correlation matrices.

```julia
method = METTS(nsamples = 400, nchains = 4)
s = MettsSampler(model, 2.0; ensemble = Canonical(Sz = 0), method)
chains = [metts_chain(s, metts_rng(method.seed, 1, c)) for c in 1:method.nchains]
est = chain_estimates(chains)            # as simulate(method, model, [2.0]; …)
est["energy"].value, est["energy"].error, est["energy"].rhat
```
"""
function metts_chain(
        s::MettsSampler, rng::AbstractRNG = metts_rng(s.method.seed);
        nsamples::Integer = _per_chain(s.method), nwarmup::Integer = s.method.nwarmup,
        callback = nothing
    )
    nsamples ≥ 1 || throw(ArgumentError("nsamples must be ≥ 1, got $nsamples"))
    nwarmup ≥ 0 || throw(ArgumentError("nwarmup must be ≥ 0, got $nwarmup"))
    st, L = sitetype(s.model), nsites(s.model)
    measured = [s.names; "H"; "H2"]
    series = Dict(n => Float64[] for n in [measured; "maxlinkdim"; "truncerr"])
    configs, bases, extra = Vector{Int}[], CollapseBasis[], Any[]

    function initial()
        config = random_sector_state(rng, st, L, s.ensemble)
        return config, _product_state(s.zbasis, s.sites, config)
    end
    function record!(phi, config, basis, truncerr)
        m = measure(s, phi)
        for n in measured
            push!(series[n], m[n])
        end
        push!(series["maxlinkdim"], maxlinkdim(phi))
        push!(series["truncerr"], truncerr)
        push!(configs, config)
        push!(bases, basis)
        callback === nothing || push!(extra, callback(phi, config, basis))
        return nothing
    end

    if s.nsteps == 0  # β = 0: draw independent uniform states; no warm-up or collapse.
        for _ in 1:nsamples
            config, state = initial()
            record!(state, config, ZBasis(), 0.0)
        end
    else
        config, state = initial()
        basis = ZBasis()
        ntot = nwarmup + nsamples
        for k in 1:ntot
            # Record the input labels with their evolved state, before drawing the next input.
            phi, _, info = metts_evolve(s, state)
            if k > nwarmup
                record!(phi, config, basis, info.truncerr)
            end
            k == ntot && break
            target = _collapse_target(s, k)  # warm-up also advances the cycle
            config, state = _collapse(rng, phi, target)
            basis = target.basis
        end
    end
    return MettsChain(s.beta, L, copy(s.names), series, configs, bases, extra)
end

function metts_chain(
        model::AbstractModel, β::Real; ensemble::AbstractEnsemble = GrandCanonical(),
        method::METTS = METTS(), observables = default_observables(model),
        rng::AbstractRNG = metts_rng(method.seed), nsamples::Integer = _per_chain(method),
        nwarmup::Integer = method.nwarmup, callback = nothing
    )
    sampler = MettsSampler(model, β; ensemble, method, observables)
    return metts_chain(sampler, rng; nsamples, nwarmup, callback)
end

"""
    chain_estimates(chains::AbstractVector{MettsChain}) -> Dict{String,NamedTuple}
    chain_estimates(chain::MettsChain)

Estimates from independent METTS chains of equal length at the same β (one chain: a vector of
one): [`markov_estimate`](@ref) of every observable, and the specific heat
`"specific_heat"` = `β²(⟨H²⟩ - ⟨H⟩²)/L` from the series `"H"` and `"H2"`. Each entry is the
NamedTuple `(; value, error, tau_int, ess, rhat, error_within, error_between, nchains, n)` of
`markov_estimate`. This is what [`simulate`](@ref) reports.

The specific heat is a nonlinear function of two averages. Its value is
`β²(mean(H2) - mean(H)² + error(H)²)/L`: the squared mean overestimates `⟨H⟩²` by the variance of
the mean, estimated by `error(H)²` and added back. Its error, `tau_int` and `rhat` are those of the
linearized series `u = β²(H2 - 2 mean(H) H)/L`, which has the same fluctuations to first order
(delta method).

```julia
est = chain_estimates(chains)
est["energy"].value, est["energy"].error, est["energy"].tau_int, est["energy"].rhat
```
"""
function chain_estimates(chains::AbstractVector{MettsChain})
    isempty(chains) && throw(ArgumentError("chain_estimates needs at least one chain"))
    c1 = first(chains)
    all(c -> c.beta == c1.beta && c.L == c1.L && c.names == c1.names, chains) ||
        throw(ArgumentError(
            "chain_estimates: the chains must have the same β, system and observables"))
    out = Dict(n => markov_estimate([c[n] for c in chains]) for n in c1.names)
    hs, h2s = [c["H"] for c in chains], [c["H2"] for c in chains]
    out["specific_heat"] = _specific_heat_estimate(hs, h2s, c1.beta, c1.L)
    return out
end
chain_estimates(c::MettsChain) = chain_estimates([c])

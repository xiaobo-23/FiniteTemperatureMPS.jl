# Generic imaginary- (or real-) time evolution of MPS with second-order Trotter gates.
#
# The gates are built from `Term`s by grouping the terms that share their leftmost physical
# site into one "window". Each window operator is built with OpSum → MPO on the window's MPS
# sites and contracted to a single ITensor. Hence:
#   * any operator names and any interaction range are supported (next-nearest neighbours, …);
#   * Jordan–Wigner strings are inserted by OpSum on every MPS site inside the window,
#     including ancillas interleaved between physical sites (purification);
#   * the same code serves every layout through `sitemap`.

"""
    term_windows(terms; sitemap = identity) -> Vector{Tuple{UnitRange{Int},Vector{Term}}}

Group `terms` by their leftmost physical site. Each group comes with its MPS window
`sitemap(first):sitemap(last)`, which covers all MPS sites from the group's leftmost to its
rightmost mapped site. Groups are returned left to right. `sitemap` must be increasing.
"""
function term_windows(terms::AbstractVector{Term}; sitemap = identity)
    groups = Dict{Int, Vector{Term}}()
    for t in terms
        push!(get!(groups, minimum(last.(t.ops)), Term[]), t)
    end
    out = Tuple{UnitRange{Int}, Vector{Term}}[]
    for j in sort!(collect(keys(groups)))
        ts = groups[j]
        lo = minimum(sitemap(k) for t in ts for (_, k) in t.ops)
        hi = maximum(sitemap(k) for t in ts for (_, k) in t.ops)
        lo == sitemap(j) || throw(ArgumentError("sitemap must be increasing"))
        push!(out, (lo:hi, ts))
    end
    return out
end

"""
    window_operator(terms, sites, window; sitemap = identity) -> ITensor

`Σ terms` as one ITensor on the MPS sites `sites[window]` (indices `s` and `s'`), including the
Jordan–Wigner strings on every window site between fermionic operators. All terms must lie
inside the window.
"""
function window_operator(
        ts::AbstractVector{Term}, sites::AbstractVector{<:Index}, window::UnitRange{Int};
        sitemap = identity
    )
    a = first(window)
    W = to_mpo(ts, sites[window]; sitemap = j -> sitemap(j) - a + 1)
    h = W[1]
    for k in 2:length(W)
        h *= W[k]
    end
    return h
end

"""
    trotter_gates(terms, sites; tau, sitemap = identity) -> Vector{ITensor}

Gates for `e^{-tau H}` with `H = Σ terms`, to second order (Strang splitting). Write
`H = Σ_w h_w` as a sum over the windows `w = 1, …, n` of [`term_windows`](@ref). Then

    e^{-τH} = e^{-τh₁/2} ⋯ e^{-τh_{n-1}/2} e^{-τh_n} e^{-τh_{n-1}/2} ⋯ e^{-τh₁/2} + O(τ³).

- `tau` real: one imaginary-time step. For thermal states use `tau = dβ/2`, since
  `|ψ(β)⟩ = e^{-βH/2}|ψ₀⟩`.
- `tau = im*dt`: one real-time step `e^{-i dt H}`.

Apply with `apply(gates, psi; cutoff, maxdim)` or [`trotter_step`](@ref).
"""
function trotter_gates(
        terms::AbstractVector{Term}, sites::AbstractVector{<:Index}; tau::Number, sitemap = identity
    )
    wins = term_windows(terms; sitemap)
    isempty(wins) && throw(ArgumentError("no terms"))
    herm = tau isa Real
    return _without_order_warnings() do
        hs = [window_operator(ts, sites, w; sitemap) for (w, ts) in wins]
        half = ITensor[exp(-(tau / 2) * h; ishermitian = herm) for h in hs[1:(end - 1)]]
        mid = exp(-tau * hs[end]; ishermitian = herm)
        ITensor[half; mid; reverse(half)]
    end
end

# A gate on w MPS sites is an ITensor with 2w indices; ITensors warns about every tensor of order
# ≥ 14 (w ≥ 7: cylinders, or ladders with ancillas). Such tensors are intended here.
function _without_order_warnings(f)
    old = ITensors.disable_warn_order()
    try
        return f()
    finally
        ITensors.set_warn_order(old)
    end
end

"""
    trotter_step(gates, psi; cutoff, maxdim, mindim = 1, normalize = true) -> (psi, lognorm)

Apply `gates` to `psi` once, truncating with `cutoff` and `maxdim` (keeping at least `mindim`
states per bond). Methods should prefer the evolver interface ([`evolve_step`](@ref)), which
also reports the discarded weight.
- `normalize = true`: returns the normalized state and `log‖ψ̃‖`, the natural log of the norm
  before normalization. Accumulate it for partition functions:
  `ln(Z/D) = 2 Σ_steps log‖ψ̃‖` for `|ψ(β)⟩ = e^{-βH/2}|ψ₀⟩` with normalized `|ψ₀⟩`.
- `normalize = false`: returns the unnormalized state and `0.0`.
"""
function trotter_step(
        gates::AbstractVector{ITensor}, psi::MPS;
        cutoff = 1.0e-12, maxdim = 1000, mindim = 1, normalize = true
    )
    out = _without_order_warnings(() -> apply(gates, psi; cutoff, maxdim, mindim))
    normalize || return out, 0.0
    ln = lognorm(out)
    normalize!(out)
    return out, ln
end

"""
    beta_schedule(betas, dbeta; start = 0.0, substeps = 1) -> Vector{Tuple{Int,Float64}}

For increasing target inverse temperatures `betas`, return `(nsteps, step)` per target. Stepping
from the previous target (or `start`) by `nsteps` steps of size `step ≤ dbeta` lands exactly on
the target. A target that is not a multiple of `dbeta` away gets shortened steps.

`substeps = k` splits every step into `k` equal steps: exactly `k`× the steps of
`substeps = 1` on any grid, which is what `richardson` needs for the fine run.
"""
function beta_schedule(
        betas::AbstractVector{<:Real}, dbeta::Real; start::Real = 0.0, substeps::Integer = 1
    )
    dbeta > 0 || throw(ArgumentError("dbeta must be positive"))
    substeps ≥ 1 || throw(ArgumentError("substeps must be ≥ 1"))
    issorted(betas) || throw(ArgumentError("betas must be increasing"))
    out = Tuple{Int, Float64}[]
    prev = Float64(start)
    for β in betas
        β ≥ prev || throw(ArgumentError("betas must be ≥ start = $start"))
        Δ = β - prev
        n = Δ == 0 ? 0 : substeps * max(1, ceil(Int, Δ / dbeta - 1.0e-9))
        push!(out, (n, n == 0 ? 0.0 : Δ / n))
        prev = β
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# Evolvers: how an MPS method applies one imaginary-time step e^{-τH}
# ---------------------------------------------------------------------------------------------

"""
    AbstractEvolver

How an MPS method applies one step `e^{-τH}` (keyword `evolver` of the MPS methods):

- [`TEBD`](@ref)`()`: second-order Trotter gates, one per window of terms
  ([`trotter_gates`](@ref)). For chains and ladders (short bond range).
- [`SwapTEBD`](@ref)`()`: second-order Trotter gates on two neighbouring MPS sites; swap gates
  bring distant sites together. For cylinders, periodic chains, next-nearest neighbours.
- [`TDVP`](@ref)`()`: two-site TDVP with the MPO of `H`, after a global Krylov basis expansion.
  For any interaction range.

All are used the same way:

```julia
prop = propagator(evolver, terms, sites; tau = dβ / 2, sitemap)         # once per step size
psi, lognorm, info = evolve_step(prop, psi; cutoff, maxdim)             # one step e^{-τH}
```

`evolve_step` returns the normalized state, `log‖e^{-τH}ψ‖` (natural log; so
`ln(Z/D) = 2 Σ_steps lognorm` for a purification), and `info.truncerr`, the weight discarded by
truncation in this step (sum over all SVDs; accumulate it to monitor the truncation error).

**Choosing.** A TEBD gate on a term that spans `w` MPS sites is a `d^w × d^w` matrix (`d` = local
dimension; ancillas included). That is cheap on chains (`w = 2`, or 3 with ancillas) but grows
exponentially with the bond range of a cylinder (`w = Ly + 1`, or `2Ly + 1` with ancillas), and
a periodic chain has `w = L`. SwapTEBD keeps every gate on two sites and pays with swaps instead
(`≈ 2(r - 1)` SVDs per bond of range `r`). TDVP works with the MPO of `H`, whose cost grows only
polynomially with the range; its error is second order in `τ` plus a projection error, which
the basis expansion removes when the bond dimension is too small to represent `Hψ`
(product states, early steps). Check convergence in `dβ`, `cutoff` and `maxdim` either way.

**Extending** (e.g. a W^II MPO or higher-order Trotter): subtype `AbstractEvolver`, define a
propagator type `<: AbstractPropagator`, and implement [`propagator`](@ref) and
[`evolve_step`](@ref).
"""
abstract type AbstractEvolver end

"""
    AbstractPropagator

A step `e^{-τH}` prepared by [`propagator`](@ref) for fixed `tau` and MPS sites; apply it with
[`evolve_step`](@ref).
"""
abstract type AbstractPropagator end

"""
    propagator(evolver, terms, sites; tau, sitemap = identity) -> AbstractPropagator

Prepare the step `e^{-tau H}`, `H = Σ terms` (on physical sites), for MPS `sites` with physical
site `j` at MPS site `sitemap(j)`. Real `tau`: imaginary time (thermal states use `tau = dβ/2`);
`tau = im*dt`: real time. Prepare once per step size and reuse.
"""
function propagator end

"""
    evolve_step(prop, psi::MPS; cutoff = 1e-12, maxdim = 1000, mindim = 1, normalize = true)
        -> (psi, lognorm, info)

Apply one step `e^{-τH}` prepared by [`propagator`](@ref), truncating with `cutoff`, `maxdim`
(and keeping at least `mindim` states per bond).
- `normalize = true`: the normalized state and `log‖e^{-τH}ψ‖` (natural log, for normalized
  input `ψ`); `normalize = false`: the unnormalized state and `0.0`.
- `info.truncerr`: discarded weight of the step, `Σ (discarded s²)/(all s²)` over the SVDs of
  the step. Truncation errors add in amplitude: after the steps `s`, the error of the normalized
  state is about `‖δψ‖ ≲ Σ_s √truncerr_s`, i.e. `1 - |⟨ψ|ψ_exact⟩| ≲ ½(Σ_s √truncerr_s)²`
  (an estimate, not a bound: imaginary-time evolution can amplify or damp earlier errors).
  Report it, but check convergence in `cutoff` and `maxdim` to establish accuracy.

`psi, ln = evolve_step(…)` (two variables) also works and ignores `info`.
"""
function evolve_step end

"""
    TEBD()

Second-order (Strang) Trotter gates, one per window of terms that share their leftmost site
(see [`trotter_gates`](@ref)). The Trotter error of a thermal state is `O(dβ²)`: halving `dβ`
divides it by ≈ 4. Gates span the full range of each term, ancillas included, so use `TEBD()`
for short-range models (chains, ladders, narrow spin cylinders) and [`SwapTEBD`](@ref) or
[`TDVP`](@ref) otherwise.

Cost: a gate on `w` MPS sites is a `dʷ × dʷ` operator, built once per step size by `exp` (each new
`w` also costs a one-time compilation of ~0.5–2 min), and a step costs `~χ² d^{2w} + χ³ d^{w+1}`
per gate. A cylinder in the ancilla layout has `w = 2Ly + 1`: at `Ly = 4` one step takes about a
minute (χ = 64–128), 65–140× a [`SwapTEBD`](@ref) step (docs/2D_ROADMAP.md §4).
"""
struct TEBD <: AbstractEvolver end

"""
Trotter gates of one step; see [`TEBD`](@ref).
"""
struct TEBDPropagator <: AbstractPropagator
    gates::Vector{ITensor}
    tau::Number
end

propagator(::TEBD, terms::AbstractVector{Term}, sites; tau::Number, sitemap = identity) =
    TEBDPropagator(trotter_gates(terms, sites; tau, sitemap), tau)

function evolve_step(
        p::TEBDPropagator, psi::MPS;
        cutoff = 1.0e-12, maxdim = 1000, mindim = 1, normalize = true
    )
    psi, truncerr = _apply_gates_tracked(p.gates, psi; cutoff, maxdim, mindim)
    info = (; truncerr)
    normalize || return psi, 0.0, info
    ln = lognorm(psi)
    normalize!(psi)
    return psi, ln, info
end

# `apply(gates, psi; cutoff, maxdim)` for gates on contiguous MPS sites (Trotter windows), which
# also returns the discarded weight Σ_gates (1 - ‖ψ_truncated‖²/‖ψ‖²). Each gate is applied at
# the orthogonality center, so the norm of the window tensor is the norm of the state.
function _apply_gates_tracked(gates::AbstractVector{ITensor}, psi0::MPS; cutoff, maxdim, mindim = 1)
    psi = copy(psi0)
    truncerr = _without_order_warnings() do
        err = 0.0
        for g in gates
            ns = sort(findsites(psi, g))
            r = first(ns):last(ns)
            length(r) == length(ns) ||
                throw(ArgumentError("gate acts on non-contiguous MPS sites $ns"))
            orthogonalize!(psi, first(r))
            phi = psi[first(r)]
            for n in (first(r) + 1):last(r)
                phi *= psi[n]
            end
            phi = product(g, phi)
            before = norm(phi)
            setindex!(psi, phi, r; cutoff, maxdim, mindim)
            after = norm(psi[last(r)])
            err += max(0.0, 1 - (after / before)^2)
        end
        err
    end
    return psi, truncerr
end

"""
    TDVP(; nsite = 2, expand = true, krylovdim = 2, expand_cutoff = 1e-10, krylov_maxdim = nothing,
           solver_tol = 1e-12)

Time-dependent variational principle with the MPO of `H` (ITensorMPS `tdvp`, symmetric sweep,
error `O(τ³)` per step, i.e. `O(dβ²)` for a thermal state), for any interaction range.

- `nsite = 2`: two-site TDVP, which adapts the bond dimension (`cutoff`, `maxdim`).
- `expand = true`: before each step, enlarge the MPS basis with the global Krylov expansion of
  Yang & White, PRB 102, 094315 (2020) (ITensorMPS `expand`, `alg = "global_krylov"`): the
  Krylov vectors `Hψ, H²ψ, …` (`krylovdim` of them, each compressed to `krylov_maxdim` and
  `expand_cutoff`) add their basis states to every bond. Without it, TDVP cannot create the
  entanglement of terms that span more than two MPS sites starting from a weakly entangled state
  (product states, the β = 0 purification) and silently misses them (an `O(τ)` error).
- `krylov_maxdim`: bond-dimension cap of the Krylov vectors; `nothing` = the `maxdim` of the step.
  ITensorMPS's own default, `maxlinkdim(ψ) + 1`, is too small for product states (it keeps only 2
  states per bond of `Hψ`).
- `solver_tol`: tolerance of the local Krylov exponentiation (KrylovKit).

Each step costs about `krylovdim + 2` MPO applications. For short-range chains `TEBD()` is
usually faster.

`info.truncerr` counts only the SVD truncations of the sweep, not the projection onto the
tangent space. Once the bond dimension reaches `maxdim`, the projection error dominates and
`truncerr` under-reports: judge TDVP's truncation by comparing runs at two `maxdim`.
"""
struct TDVP <: AbstractEvolver
    nsite::Int
    expand::Bool
    krylovdim::Int
    expand_cutoff::Float64
    krylov_maxdim::Union{Nothing, Int}
    solver_tol::Float64
    function TDVP(;
            nsite::Integer = 2, expand::Bool = true, krylovdim::Integer = 2,
            expand_cutoff::Real = 1.0e-10, krylov_maxdim::Union{Nothing, Integer} = nothing,
            solver_tol::Real = 1.0e-12
        )
        nsite in (1, 2) || throw(ArgumentError("TDVP: nsite must be 1 or 2, got $nsite"))
        krylovdim ≥ 1 || throw(ArgumentError("TDVP: krylovdim must be ≥ 1"))
        return new(nsite, expand, krylovdim, expand_cutoff, krylov_maxdim, solver_tol)
    end
end

"""
MPO of `H` for one TDVP step; see [`TDVP`](@ref).
"""
struct TDVPPropagator <: AbstractPropagator
    H::MPO
    tau::Number
    evolver::TDVP
end

propagator(ev::TDVP, terms::AbstractVector{Term}, sites; tau::Number, sitemap = identity) =
    TDVPPropagator(to_mpo(terms, sites; sitemap), tau, ev)

function evolve_step(
        p::TDVPPropagator, psi::MPS;
        cutoff = 1.0e-12, maxdim = 1000, mindim = 1, normalize = true
    )
    ev = p.evolver
    if ev.expand
        kmax = something(ev.krylov_maxdim, maxdim)
        psi = expand(psi, p.H; alg = "global_krylov", krylovdim = ev.krylovdim,
            cutoff = ev.expand_cutoff, apply_kwargs = (; maxdim = kmax, cutoff = ev.expand_cutoff))
    end
    obs = _TruncationObserver(0.0)
    psi = tdvp(p.H, -p.tau, psi; nsite = ev.nsite, nsteps = 1, cutoff, maxdim, mindim,
        normalize = false, outputlevel = 0, (observer!) = obs,
        updater_kwargs = (; tol = ev.solver_tol, ishermitian = true, eager = true))
    info = (; truncerr = obs.truncerr)
    normalize || return psi, 0.0, info
    ln = lognorm(psi)
    normalize!(psi)
    return psi, ln, info
end

# Sums the discarded weight of every two-site update of a TDVP sweep.
mutable struct _TruncationObserver <: ITensorMPS.AbstractObserver
    truncerr::Float64
end
function ITensorMPS.measure!(o::_TruncationObserver; spec = nothing, kwargs...)
    spec === nothing || (o.truncerr += spec.truncerr)
    return o
end

Base.show(io::IO, ::TEBD) = print(io, "TEBD()")
Base.show(io::IO, e::TDVP) =
    print(io, "TDVP(nsite=$(e.nsite), expand=$(e.expand), krylovdim=$(e.krylovdim))")

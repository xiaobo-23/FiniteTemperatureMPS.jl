# From the β = 0 MPS in initial_state.jl to finite β. `cool_to!` keeps the MPS normalized for
# measurements and adds twice the log of each removed norm to ln Z. See Eqs. (2)–(4) and
# “Errors and their control” in ../purification.jl.

"""
    PurifiedState

The normalized purified thermal state `|ψ(β)⟩ ∝ e^{-βH/2}|ψ₀⟩` of a model, with its
bookkeeping. Make it with [`infinite_temperature_state`](@ref), and advance it with
[`cool_to!`](@ref) or [`cool!`](@ref).

Fields (read only, except `evolver`):
- `model`, `ensemble`;
- `psi::MPS`: normalized, on `2L` sites in the [`AncillaLayout`](@ref) (P₁ A₁ P₂ A₂ …);
- `sites`: the MPS site indices;
- `beta`: the current β;
- `lnZ`: `ln Z(β)`, total (not per site), with `Z = Tr_ensemble e^{-βH}`;
- `lnD`: `ln D`, where `D` is the dimension of the traced space; `lnZ = lnD` at β = 0;
- `nsteps`: number of imaginary-time steps done so far;
- `conserve`: charges used as quantum numbers (empty: none);
- `ancilla_map`: `f[s]`, the ancilla state paired with physical state `s` in `|ψ₀⟩`;
- `evolver`: the default evolver of [`cool_to!`](@ref) (`:auto` is resolved on construction);
- `truncerr`: discarded weight Σε summed over all SVDs of all steps so far (a diagnostic: the
  state changes by `O(√ε)` per truncation; see [`Purification`](@ref));
- `sqrt_truncerr`: `Σ_steps √ε_step`; `½ sqrt_truncerr²` estimates the infidelity `1 - F` of
  `psi` caused by truncation.

Thermal averages are `⟨ψ|O|ψ⟩`, with `O` on the P sites. Use:
- `measure(ps, observables)`, or `ObservableMPOs(observables, ps)` once and then
  `measure(cache, ps)`;
- `hamiltonian(ps)`, `expectation(ps, mpo)`;
- [`thermodynamics`](@ref)`(ps)`;
- `maxlinkdim(ps)` (with `using ITensorMPS`) and `copy(ps)`.

    PurifiedState(model, ensemble, psi::MPS; lnD = ln(sector dimension), beta = 0.0, lnZ = lnD,
                  conserve = String[], ancilla_map = Int[], evolver = :auto)

wraps a user-made `psi`, e.g. another β = 0 construction. `psi` must use the
`AncillaLayout` and is normalized on entry. The bookkeeping is meaningful only if
`Tr_A |ψ⟩⟨ψ| = Π e^{-βH}/Z`.

# Example
```julia
model = Heisenberg(Chain(10))
ps = infinite_temperature_state(model, Canonical(Sz = 0))
cache = ObservableMPOs([correlator("szsz_1_10", "Sz", 1, "Sz", 10)], ps)
for β in 0.5:0.5:2.0
    cool_to!(ps, β)
    println(ps.beta, "  ", thermodynamics(ps).energy, "  ", measure(cache, ps)["szsz_1_10"])
end
```
"""
mutable struct PurifiedState{M <: AbstractModel, E <: AbstractEnsemble}
    model::M
    ensemble::E
    psi::MPS
    sites::Vector{<:Index}
    beta::Float64
    lnZ::Float64
    lnD::Float64
    nsteps::Int
    conserve::Vector{String}
    ancilla_map::Vector{Int}
    evolver::AbstractEvolver
    truncerr::Float64
    sqrt_truncerr::Float64
    # propagators e^{-Δβ H/2}, keyed by (evolver, Δβ); built once, reused by `cool_to!`
    propagators::Dict{Tuple{AbstractEvolver, Float64}, AbstractPropagator}
end

function PurifiedState(
        model::AbstractModel, ensemble::AbstractEnsemble, psi::MPS;
        lnD::Real = _purif_log_dimension(sitetype(model), nsites(model), sector(ensemble)),
        beta::Real = 0.0, lnZ::Real = lnD, conserve = String[], ancilla_map = Int[],
        evolver::Union{Symbol, AbstractEvolver} = :auto
    )
    L = nsites(model)
    length(psi) == nmpssites(AncillaLayout(), L) || throw(ArgumentError(
        "psi has $(length(psi)) sites; the AncillaLayout of L = $L needs $(2L)"))
    psi = normalize(copy(psi))
    return _purif_state(
        model, ensemble, psi, Float64(lnD); beta = Float64(beta), lnZ = Float64(lnZ),
        conserve = String[string(c) for c in conserve], ancilla_map = collect(Int, ancilla_map),
        evolver = _purif_evolver(evolver, model)
    )
end

_purif_state(model, ensemble, psi, lnD; beta = 0.0, lnZ = lnD, conserve, ancilla_map, evolver) =
    PurifiedState(model, ensemble, psi, siteinds(psi), beta, lnZ, lnD, 0, conserve, ancilla_map,
    evolver, 0.0, 0.0, Dict{Tuple{AbstractEvolver, Float64}, AbstractPropagator}())

"""
    infinite_temperature_state(model, ensemble = GrandCanonical(); conserve_qns = true,
                               evolver = :auto) -> PurifiedState

The β = 0 [`PurifiedState`](@ref) of `model` in `ensemble`, with `lnZ = ln D`. It is
[`infinite_temperature_mps`](@ref) for `sitetype(model)` and `nsites(model)`, with quantum
numbers for `conserved_quantities(model)` (none if `conserve_qns = false`). `evolver` (`:auto`,
`TEBD()`, `SwapTEBD()` or `TDVP(...)`; see [`Purification`](@ref)) becomes the default of
[`cool_to!`](@ref).

# Example
```julia
ps = infinite_temperature_state(Hubbard(Chain(4)), Canonical(Nup = 2, Ndn = 2))
thermodynamics(ps)   # lnZ = entropy = log(36)/4, specific_heat = 0
cool_to!(ps, 1.0)
```
"""
function infinite_temperature_state(
        model::AbstractModel, ensemble::AbstractEnsemble = GrandCanonical();
        conserve_qns::Bool = true, evolver::Union{Symbol, AbstractEvolver} = :auto
    )
    check_ensemble(model, ensemble)
    cons = conserve_qns ? conserved_quantities(model) : String[]
    b = infinite_temperature_mps(sitetype(model), nsites(model), ensemble; conserve = cons)
    return _purif_state(model, ensemble, b.psi, b.lnD; conserve = b.conserve,
        ancilla_map = b.ancilla_map, evolver = _purif_evolver(evolver, model))
end

function Base.show(io::IO, ps::PurifiedState)
    lnz = round(ps.lnZ / nsites(ps.model); digits = 8)
    return print(io, "PurifiedState(", describe(ps.model), ", ", describe(ps.ensemble),
        ", β = ", ps.beta, ", lnZ/L = ", lnz, ", maxlinkdim = ", maxlinkdim(ps.psi),
        ", truncerr = ", @sprintf("%.1e", ps.truncerr), ", ", ps.evolver, ")")
end

"""
    copy(ps::PurifiedState) -> PurifiedState

Independent copy (the MPS is copied; the propagators are shared, read only), e.g. to branch off
a real-time evolution at the current β.
"""
Base.copy(ps::PurifiedState) = PurifiedState(
    ps.model, ps.ensemble, copy(ps.psi), ps.sites, ps.beta, ps.lnZ, ps.lnD, ps.nsteps,
    copy(ps.conserve), copy(ps.ancilla_map), ps.evolver, ps.truncerr, ps.sqrt_truncerr,
    copy(ps.propagators)
)

"""
    maxlinkdim(ps::PurifiedState) -> Int

Largest bond dimension of `ps.psi`. A method of `ITensorMPS.maxlinkdim`, which is not re-exported:
call it after `using ITensorMPS`, or as `ITensorMPS.maxlinkdim(ps)`.
"""
ITensorMPS.maxlinkdim(ps::PurifiedState) = maxlinkdim(ps.psi)

"""
    hamiltonian(ps::PurifiedState) -> MPO

The model Hamiltonian as an MPO on the P sites of `ps.sites` (identities or Jordan–Wigner
strings on the ancillas).
"""
hamiltonian(ps::PurifiedState) = hamiltonian(ps.model, ps.sites; sitemap = _PURIF_SITEMAP)

"""
    ObservableMPOs(observables, ps::PurifiedState)

Observables as MPOs on the P sites of `ps`, for [`measure`](@ref)`(cache, ps)`.
"""
ObservableMPOs(observables::AbstractVector{Observable}, ps::PurifiedState) =
    ObservableMPOs(observables, ps.sites; sitemap = _PURIF_SITEMAP)

"""
    measure(cache::ObservableMPOs, ps::PurifiedState) -> Dict{String,Float64}
    measure(ps::PurifiedState, observables) -> Dict{String,Float64}

Thermal averages `⟨O⟩_β` at `β = ps.beta`. With a cache from `ObservableMPOs(observables, ps)`,
the MPOs are built only once.
"""
measure(cache::ObservableMPOs, ps::PurifiedState) = measure(cache, ps.psi)
measure(ps::PurifiedState, observables::AbstractVector{Observable}) =
    measure(ObservableMPOs(observables, ps), ps)

"""
    expectation(ps::PurifiedState, W::MPO) -> Float64

`⟨ψ|W|ψ⟩` for an MPO `W` on `ps.sites`, e.g. `hamiltonian(ps)`.
"""
expectation(ps::PurifiedState, W::MPO) = expectation(ps.psi, W)

# The propagator e^{-step·H/2} of `evolver` on the sites of `ps`, built once and cached.
function _purif_propagator!(ps::PurifiedState, evolver::AbstractEvolver, step::Float64)
    return get!(ps.propagators, (evolver, step)) do
        length(ps.propagators) ≥ 8 && empty!(ps.propagators)
        propagator(
            evolver, hamiltonian_terms(ps.model), ps.sites;
            tau = step / 2, sitemap = _PURIF_SITEMAP
        )
    end
end

"""
    cool_to!(ps::PurifiedState, beta; dbeta = 0.05, cutoff = 1e-12, maxdim = 500,
             evolver = ps.evolver, substeps = 1) -> ps

Evolve `ps` in imaginary time from `ps.beta` to `beta ≥ ps.beta`.
- Steps: `n = ⌈(beta - ps.beta)/dbeta⌉` equal steps `Δβ = (beta - ps.beta)/n ≤ dbeta`
  (core `beta_schedule`), so `ps.beta` lands exactly on `beta`. `substeps = k` splits each of
  them into `k` equal steps (`k n` steps of `Δβ/k`). This differs from `dbeta/k` where
  `beta - ps.beta` is not a multiple of `dbeta` (e.g. `0.25` with `dbeta = 0.1`: 3 steps of
  `0.0833`; `dbeta = 0.05`: 5 steps of `0.05`; `substeps = 2`: 6 steps of `0.0417`). Richardson
  extrapolation needs every step divided by exactly `k`, so [`convergence_check`](@ref) uses
  `substeps`.
- Each step is `ψ ← e^{-ΔβH/2}ψ / ‖e^{-ΔβH/2}ψ‖` with `evolver` (`TEBD()`, `SwapTEBD()`,
  `TDVP(...)` or `:auto`; core [`evolve_step`](@ref)), truncated with `cutoff` and `maxdim`. The
  propagator is built once per `(evolver, Δβ)` and cached in `ps`.
- Updates `ps.lnZ += 2 ln‖e^{-ΔβH/2}ψ‖`, `ps.beta`, `ps.nsteps`, and the discarded weight
  `ps.truncerr`, `ps.sqrt_truncerr`.
`beta == ps.beta` does nothing. The step error of thermal averages and of `ln Z/L` is
`O(Δβ²)`.

# Example
```julia
ps = infinite_temperature_state(model)
cool_to!(ps, 1.0; dbeta = 0.05)     # 20 steps
thermodynamics(ps).energy, ps.nsteps, ps.truncerr
```
"""
function cool_to!(
        ps::PurifiedState, beta::Real; dbeta::Real = 0.05, cutoff::Real = 1.0e-12,
        maxdim::Integer = 500, evolver::Union{Symbol, AbstractEvolver} = ps.evolver,
        substeps::Integer = 1
    )
    beta ≥ ps.beta || throw(ArgumentError("cannot heat: target β = $beta < current β = $(ps.beta)"))
    substeps ≥ 1 || throw(ArgumentError("substeps must be ≥ 1, got $substeps"))
    (n, step), = beta_schedule([Float64(beta)], dbeta; start = ps.beta, substeps)
    if n > 0
        prop = _purif_propagator!(ps, _purif_evolver(evolver, ps.model), step)
        for _ in 1:n
            ps.psi, ln, info = evolve_step(prop, ps.psi; cutoff, maxdim)
            ps.lnZ += 2ln
            ps.truncerr += info.truncerr
            ps.sqrt_truncerr += sqrt(info.truncerr)
        end
        ps.nsteps += n
    end
    ps.beta = Float64(beta)
    return ps
end

"""
    cool!(ps::PurifiedState, delta; kwargs...) -> ps

Advance `ps` by `delta ≥ 0` in β: same as [`cool_to!`](@ref)`(ps, ps.beta + delta; kwargs...)`,
i.e. steps of at most `dbeta`. Repeated small increments accumulate floating-point error in
`ps.beta`, so prefer `cool_to!` for a list of target temperatures.

# Example
```julia
ps = infinite_temperature_state(model)
for _ in 1:10
    cool!(ps, 0.2)                  # β = 0.2, 0.4, …, 2.0
    @show ps.beta thermodynamics(ps)
end
```
"""
function cool!(ps::PurifiedState, delta::Real; kwargs...)
    delta ≥ 0 || throw(ArgumentError("cool! needs delta ≥ 0, got $delta"))
    return cool_to!(ps, ps.beta + delta; kwargs...)
end

"""
    thermodynamics(ps::PurifiedState; H = hamiltonian(ps), specific_heat = true)
        -> (; energy, specific_heat, entropy, lnZ)

Thermodynamics at `β = ps.beta`, all **per site** (`L = nsites(ps.model)`), as in the standard
[`ThermalData`](@ref) columns:
- `energy = ⟨H⟩/L`;
- `specific_heat = β²(⟨H²⟩ - ⟨H⟩²)/L`, with `⟨H²⟩ = ‖H|ψ⟩‖²` contracted exactly (core
  [`expectation_squared`](@ref), no truncation). It is `0` at β = 0, and `NaN` if
  `specific_heat = false`, which skips the cost;
- `entropy = (ln Z + β⟨H⟩)/L`;
- `lnZ = ln Z/L`.
Pass `H` to reuse the Hamiltonian MPO across calls.

# Example
```julia
ps = cool_to!(infinite_temperature_state(model, Canonical(Sz = 0)), 2.0)
th = thermodynamics(ps)
th.energy, th.specific_heat, th.entropy, th.lnZ
```
"""
function thermodynamics(ps::PurifiedState; H::MPO = hamiltonian(ps), specific_heat::Bool = true)
    L = nsites(ps.model)
    β = ps.beta
    E = expectation(ps.psi, H)
    C = !specific_heat ? NaN : β == 0 ? 0.0 : β^2 * (expectation_squared(ps.psi, H) - E^2) / L
    return (energy = E / L, specific_heat = C, entropy = (ps.lnZ + β * E) / L, lnZ = ps.lnZ / L)
end

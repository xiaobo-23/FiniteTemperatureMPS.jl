# XTRG: exponential thermal tensor renormalization group.
# Start at `simulate` below; mpo_helpers.jl supplies the sector projector, spectral bounds and
# traces. See tutorial/hands_on/xtrg.md for a four-site example traced through the code.
#
# Idea (Chen, Chen, Chen, Li, Weichselbaum, PRX 8, 031082 (2018)). Write the (unnormalized)
# thermal density matrix ρ(β) = Π e^{-βH} as a matrix product operator (MPO). Here Π projects on
# the canonical sector (Π = 1 in the grand-canonical ensemble); it commutes with H. Then
#
#     ρ(τ₀)        ≈ Π T_N(-τ₀ H),     T_N(x) = Σ_{m=0}^{N} xᵐ/m!      (Taylor series, tiny τ₀)
#     ρ(2b)        = ρ(b)† ρ(b)                                       (one MPO product, compressed)
#
# so n products reach β = 2ⁿ τ₀: the temperature falls exponentially with the number of steps,
# instead of linearly as in purification or METTS (n ≈ 12 steps from τ₀ = 2⁻¹⁰ to β = 4). There is
# no Trotter error. The error sources are
#
# 1. the truncated Taylor series. Per eigenvalue λ of the shifted H (|λ| ≤ R, see below),
#    T_N(-τ₀λ) = e^{-τ₀λ}(1 + ε) with |ε| ≤ (τ₀R)^{N+1} e^{2τ₀R}/(N+1)!; after the doublings
#    each Boltzmann weight carries (1 + ε)^{β/τ₀}, so |δ ln Z| and |δ ln w| ≤ (β/τ₀)|ε|. The
#    order N is chosen so that this bound is ≤ `series_tol` (`meta["series_error_bound"]`).
# 2. MPO compression (SVD truncation with `cutoff` and `maxdim` in the Frobenius norm), reported
#    as the accumulated discarded weight `meta["truncerr"]` and the bond dimension
#    `meta["maxlinkdim"]`. Compression errors made at small b act like an O(√cutoff / b)
#    perturbation of H, so the cutoff must be tiny and `maxdim` is the real control parameter
#    (as in the original XTRG, which works at fixed bond dimension).
#
# The MPO product. The zip-up algorithm (ITensorMPS `apply(...; alg = "zipup")`, Stoudenmire &
# White 2010) contracts and truncates site by site in a single sweep, in a gauge where the part
# of the product to the right is NOT orthonormal: its truncations (`zipup_factor * maxdim`
# states) are therefore not controlled. For near-unitary MPOs (time evolution) this is harmless,
# but ρ(b) is far from unitary: on a 3×3 spinless-fermion cylinder at maxdim = 256 (= the exact
# operator rank, so no truncation is needed at all) the zip-up product alone gave relative
# errors growing ∝ b⁴ per squaring, 2·10⁻¹⁰ at b = 2⁻⁷ up to 2·10⁻⁴ at b = 1/4, i.e. errors of
# 10⁻⁵ in E, 10⁻⁴ in ln Z and 10⁻³ in C at β ≥ 1 despite cutoff = 10⁻²⁴; raising the zip-up's
# maximal dimension to d²·maxdim only reduced them. We therefore use the zip-up result only as the
# initial guess of a variational two-site fit C ≈ A†A (`_xtrg_fit`, `fit_sweeps` sweeps; one
# sweep was converged in all our tests: a second changed nothing beyond 10⁻¹⁵), whose SVD
# truncations are done in mixed-canonical form and hence optimal; with it, the error of each
# product above was ~10⁻¹⁵. The XTRG paper likewise compresses the product variationally, at
# O(D⁴) cost (Chen et al. 2018, Sec. II and App. D1). On chains the zip-up alone happens to be
# fine (Heisenberg chain L = 12: as accurate as the fit within a factor of 2, and 1.4–1.6×
# faster), so `fit_sweeps = 0` is an option there; on the 3×3 cylinder it gave 1e-5 in E instead
# of 3e-12.
#
# Shift. The series is applied to H_s = H - c with c = (E_min + E_max)/2 and R = (E_max - E_min)/2
# from rigorous spectral bounds (Weyl's inequality on the term windows); then
# ln Z = ln Tr Π e^{-βH_s} - βc. This keeps the Taylor coefficients well conditioned.
#
# Normalization. For the shifted Hamiltonian write ρ_s(b) = Π e^{-bH_s}. The MPOs are kept at
# unit Frobenius norm, A_k = ρ_s(2ᵏτ)/e^{t_k}, with the log scale t_k accumulated exactly:
# t_{k+1} = 2t_k + ln‖compress(A_k†A_k)‖.
#
# Measurements (bilayer). At β = 2b with A = ρ_s(b)/e^t:
#
#     Z = e^{2t - βc} Tr(A A†),    ⟨O⟩ = Tr(A O A†) / Tr(A A†),    ⟨H²⟩ = Tr(A H H A†) / Tr(A A†)
#
# The effective density matrix A†A is positive by construction, even after truncation. The traces
# are exact MPO contractions (`_oth_trace_product`), costing O(D³ w d²) per site for an
# observable MPO of bond dimension w (O(D³ w² d²) for ⟨H²⟩).
#
# Which β? One doubling sequence ("run") gives β = 2^{k+1} τ for k = 0, 1, 2, …. A requested β > 0
# is reached with τ(β) = (β/2)/2ⁿ, n = max(0, ⌈log₂(β/(2τ₀))⌉) (so τ(β) ≤ τ₀); betas with the same
# τ(β) share one run, e.g. the benchmark grid β = 0.25·2ᵏ needs a single run, and a grid with
# ratio 2^{1/m} needs m runs (interleaved τ₀, as in the XTRG paper). A dense linear grid costs one
# run per β; cheaper alternatives (products of stored MPOs ρ(2ᵏτ₀) following the binary digits of
# β/τ₀, or linear steps ρ(b + δ) = ρ(δ)ρ(b)) are possible but not implemented.
#
# Canonical ensembles. Π is an exact MPO (bond dimension = number of partial charges, from the
# core's sector automaton; see `_oth_projector_mpo`), multiplied in from the start: ρ(τ₀) = Π T_N.
# Every MPO then lives in the sector, and the relative truncations never sacrifice sector weight
# for weight in other sectors. With quantum numbers (default when H and the observables conserve
# them) the MPOs are block sparse, which makes everything much faster.
#
# Fermions need nothing special: H and the observables are Jordan–Wigner MPOs (core `to_mpo`),
# and Π is diagonal in the occupation basis.
#
# Cost. Per squaring: one zip-up product (initial guess) plus `fit_sweeps` two-site fit sweeps,
# each O(D⁴ d³–d⁴) per site in the worst case (no quantum numbers) with memory O(D³ d²); in
# practice one fit sweep adds 15–60% to the cost of the zip-up. Compared with purification (bond
# dimension χ of an MPS on 2L sites, O(χ³) per step, β/dβ steps): XTRG needs only log₂(β/τ₀)
# steps but each costs more, D (MPO) ~ χ (purification). On the d = 2 chain B1 it cost the same as
# purification with Richardson at 1e-7 and reached 1e-9 in one minute (5–7× more accurate than
# purification's best, in 2.3× its time); for the Hubbard chain (d = 4) and 4×3 cylinders
# purification was as fast or faster at equal accuracy (docs/other_methods.md §7.3).

export XTRG

"""
    XTRG(; tau0 = 2.0^-8, order = 0, series_tol = 1e-12, cutoff = 1e-24, maxdim = 200,
           zipup_factor = 2, fit_sweeps = 1, conserve_qns = true, specific_heat = true,
           verbose = false)

Exponential thermal tensor renormalization group (Chen et al., PRX 8, 031082 (2018)): the
density matrix ρ(β) = Π e^{-βH} (Π: sector projector, 1 in the grand-canonical ensemble) is an
MPO. ρ(τ) at a tiny τ ≤ τ₀ comes from a Taylor series and is squared repeatedly,
ρ(2b) = ρ(b)†ρ(b), so the number of MPO products grows only logarithmically with β; observables
are bilayer traces Tr(ρ(β/2) O ρ(β/2)†). Gives every standard column (`energy`, observables,
`specific_heat`, `entropy`, `lnZ`) in both ensembles, for spin and fermion models on chains
and cylinders, without Trotter error.

# Parameters
- `tau0`: largest initial imaginary time τ₀; every β > 0 is reached as β = 2^{n+1} τ with
  τ ≤ τ₀ (betas sharing τ share one run; the geometric grid β = 2ᵏ β₀ is one run).
- `order`: Taylor order N of ρ(τ) ≈ Π T_N(-τ H_s); `0` chooses the smallest N whose error bound
  on ln Z (and on every log Boltzmann weight) is ≤ `series_tol` at the largest β of the run.
- `cutoff`, `maxdim`: SVD truncation of the MPOs (relative discarded Frobenius weight, bond
  dimension). Keep `cutoff` tiny: truncations at small β act like an O(√cutoff/β) change of H,
  so the bond dimension `maxdim` should be the controlling parameter (as in the XTRG papers).
  Spinless fermions, L = 8, `maxdim = 100`: max |δ ln Z| = 4e-6, 3e-8, 2.5e-9 at cutoff 1e-16,
  1e-20, 1e-24 (the last limited by `maxdim`); 1e-24 keeps singular values down to 1e-12 of
  the largest, still well above Float64 round-off.
- `zipup_factor`: the zip-up product, used as the initial guess of each squaring, keeps up to
  `zipup_factor * maxdim` states (cutoff/10) before an SVD compression to `maxdim`.
- `fit_sweeps`: number of variational two-site sweeps that then optimize the compressed product
  ρ(b)†ρ(b) (truncations with `cutoff`, `maxdim` in canonical form). `0` keeps the bare zip-up
  result, whose errors are not controlled by `cutoff` (up to 10⁻⁴ relative on a 3×3 cylinder
  even at the exact rank; see the source header); one sweep was converged in all our tests.
  On chains `fit_sweeps = 0` was as accurate and 1.4–1.6× faster.
- `conserve_qns`: use the model's conserved quantities as ITensors quantum numbers when every
  Hamiltonian and observable term conserves them (falls back to none, with a warning).
- `specific_heat`: measure ⟨H²⟩ (the most expensive measurement).
- `verbose`: print progress.

Error sources: series truncation (bound in `meta["series_error_bound"]`, per β), MPO compression
(`meta["truncerr"]`, accumulated discarded weight, and `meta["maxlinkdim"]`, per β). There is no
Trotter error. Converge in `maxdim` (and check `tau0`).

`meta` keys besides the standard ones: `"tau0"`, `"tau0_used"` (τ per β), `"ndoublings"`,
`"series_order"`, `"series_error_bound"`, `"cutoff"`, `"maxdim"`, `"fit_sweeps"`, `"maxlinkdim"`,
`"truncerr"`, `"shift"` (c), `"spectral_bounds"`, `"nruns"`, `"elapsed_s"` (per β), `"time_s"`,
`"D"`, `"lnD"`, `"conserve"`, `"evolver"` (`"none (MPO squaring)"`; XTRG has no dβ).

# Example
```julia
model = Heisenberg(Chain(12))
betas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]          # β = 0.25·2ᵏ: a single doubling run
xt = simulate(XTRG(maxdim = 200), model, betas; ensemble = Canonical(Sz = 0))
xt["energy"], xt["lnZ"], xt.meta["maxlinkdim"], xt.meta["truncerr"]
```
"""
struct XTRG <: ThermalMethod
    tau0::Float64
    order::Int
    series_tol::Float64
    cutoff::Float64
    maxdim::Int
    zipup_factor::Float64
    fit_sweeps::Int
    conserve_qns::Bool
    specific_heat::Bool
    verbose::Bool
end

function XTRG(;
        tau0::Real = 2.0^-8, order::Integer = 0, series_tol::Real = 1.0e-12, cutoff::Real = 1.0e-24,
        maxdim::Integer = 200, zipup_factor::Real = 2, fit_sweeps::Integer = 1,
        conserve_qns::Bool = true, specific_heat::Bool = true, verbose::Bool = false
    )
    tau0 > 0 || throw(ArgumentError("tau0 must be positive, got $tau0"))
    order ≥ 0 || throw(ArgumentError("order must be ≥ 0 (0 = automatic), got $order"))
    series_tol > 0 || throw(ArgumentError("series_tol must be positive, got $series_tol"))
    cutoff ≥ 0 || throw(ArgumentError("cutoff must be ≥ 0, got $cutoff"))
    maxdim ≥ 1 || throw(ArgumentError("maxdim must be ≥ 1, got $maxdim"))
    zipup_factor ≥ 1 || throw(ArgumentError("zipup_factor must be ≥ 1, got $zipup_factor"))
    fit_sweeps ≥ 0 || throw(ArgumentError("fit_sweeps must be ≥ 0, got $fit_sweeps"))
    return XTRG(Float64(tau0), Int(order), Float64(series_tol), Float64(cutoff), Int(maxdim),
        Float64(zipup_factor), Int(fit_sweeps), conserve_qns, specific_heat, verbose)
end

method_label(::XTRG) = "xtrg"

# ---------------------------------------------------------------------------------------------
# Plan: which doubling runs reach which betas
# ---------------------------------------------------------------------------------------------

# Runs `(τ, [(i, n), …])`: β_i = 2^{n+1} τ is measured after n doublings of ρ(τ), τ ≤ tau0.
function _xtrg_plan(bs::Vector{Float64}, tau0::Float64)
    runs = Tuple{Float64, Vector{Tuple{Int, Int}}}[]
    for (i, β) in enumerate(bs)
        β > 0 || continue
        b = β / 2
        n = max(0, ceil(Int, log2(b / tau0) - 1.0e-10))
        τ = b / 2.0^n
        r = findfirst(run -> isapprox(run[1], τ; rtol = 1.0e-10), runs)
        r === nothing ? push!(runs, (τ, [(i, n)])) : push!(runs[r][2], (i, n))
    end
    return runs
end

# Bound on |δ ln w| for every Boltzmann weight at β = ratio·τ (see the file header):
# ratio · (τR)^{N+1} e^{2τR} / (N+1)!.
_xtrg_series_bound(N::Integer, τR::Real, ratio::Real) =
    ratio * exp((N + 1) * log(τR) - sum(log, 1:(N + 1)) + 2τR)

function _xtrg_series_order(τR::Real, ratio::Real, tol::Real, order::Integer)
    order > 0 && return Int(order)
    τR == 0 && return 1
    N = 1
    while _xtrg_series_bound(N, τR, ratio) > tol && N < 100
        N += 1
    end
    return N
end

# ---------------------------------------------------------------------------------------------
# The two MPO operations: series and squaring
# ---------------------------------------------------------------------------------------------

# Truncation-error accumulator for `truncate!(…; callback)`.
function _xtrg_error_counter()
    total = Ref(0.0)
    cb = (; link, truncation_error) -> (total[] += truncation_error; nothing)
    return total, cb
end

# Π̃ T_N(-τ H_s) by Horner's rule, R ← Π̃ - (τ/k) H_s R for k = N, …, 1 (H_s R exact, then SVD
# compression). Returns the normalized MPO, ln of its norm, and the discarded weight.
function _xtrg_series(Pt::MPO, Hs::MPO, τ::Float64, N::Int; cutoff, maxdim)
    total, cb = _xtrg_error_counter()
    R = copy(Pt)
    for k in N:-1:1
        HR = apply(Hs, R; alg = "naive", truncate = false)
        R = +(Pt, (-τ / k) * HR; alg = "directsum")
        truncate!(R; cutoff, maxdim, callback = cb)
    end
    lnr = Float64[]
    normalize!(R; (lognorm!) = lnr)
    return R, only(lnr), total[]
end

# compress(A†A), normalized; returns (MPO, ln‖compress(A†A)‖, discarded weight). The zip-up
# product is only the initial guess: its sweep truncates in a non-orthogonal gauge, which can
# leave errors far above `cutoff` (see the file header), so `fit_sweeps` variational sweeps
# follow, whose truncations are controlled. The reported discarded weight is that of the last
# fit sweep (of the zip-up's final SVD sweep if `fit_sweeps == 0`).
function _xtrg_square(A::MPO; cutoff, maxdim, zipup_factor, fit_sweeps)
    total, cb = _xtrg_error_counter()
    C = apply(_oth_adjoint(A), A; alg = "zipup", cutoff = cutoff / 10,
        maxdim = ceil(Int, zipup_factor * maxdim),
        truncate_kwargs = (; cutoff, maxdim, callback = cb))
    err = total[]
    if fit_sweeps > 0 && length(A) > 1
        C, err = _xtrg_fit(A, C; cutoff, maxdim, nsweeps = fit_sweeps)
    end
    lnc = Float64[]
    normalize!(C; (lognorm!) = lnc)
    return C, only(lnc), err
end

# Variational two-site fit C ≈ A†A: maximize the overlap Tr(C† A†A) sweeping left → right →
# left, with C in mixed-canonical form, so that the SVD truncation of each two-site tensor
# (`cutoff`, `maxdim`) is optimal in the Frobenius norm and its discarded weight is the true
# one. Environments are three-layer (links of C, A†, A): L[j] covers sites 1…j-1, R[j] sites
# j…N. The two-site target is (L A†ⱼ Aⱼ)·(A†ⱼ₊₁ Aⱼ₊₁ R), O((2d³ + d⁴) D⁴) per bond for
# bond dimension D, comparable to the zip-up product. Returns (C, discarded weight of the last
# sweep).
function _xtrg_fit(A::MPO, C0::MPO; cutoff, maxdim, nsweeps::Int)
    N = length(A)
    C = orthogonalize(C0, 1)
    X = sim(linkinds, replaceprime(_oth_adjoint(A), 0 => 2; tags = "Site"))  # A†, column s → s''
    Y = replaceprime(A, 1 => 2; tags = "Site")                                # A, row s' → s''
    Lenv = Vector{ITensor}(undef, N + 1)
    Renv = Vector{ITensor}(undef, N + 2)
    Lenv[1] = ITensor(1.0)
    Renv[N + 1] = ITensor(1.0)
    for j in N:-1:3
        Renv[j] = ((Renv[j + 1] * X[j]) * Y[j]) * dag(C[j])
    end
    discarded = 0.0
    for _ in 1:nsweeps
        discarded = 0.0
        for (j, toright) in [[(j, true) for j in 1:(N - 1)]; [(j, false) for j in (N - 1):-1:1]]
            PL = (Lenv[j] * X[j]) * Y[j]
            PR = (Renv[j + 2] * X[j + 1]) * Y[j + 1]
            ltags = tags(linkind(C, j))
            U, S, V, spec = svd(PL * PR, uniqueinds(C[j], C[j + 1]); cutoff, maxdim,
                lefttags = ltags, righttags = ltags)
            discarded += spec.truncerr
            if toright
                C[j], C[j + 1] = U, S * V
                Lenv[j + 1] = PL * dag(U)
            else
                C[j], C[j + 1] = U * S, V
                Renv[j + 1] = PR * dag(V)
            end
        end
    end
    ITensorMPS.setleftlim!(C, 0)                 # orthogonality center: site 1
    ITensorMPS.setrightlim!(C, 2)
    return C, discarded
end

# Measurements on ρ(β) ∝ A†A with A = ρ_s(β/2)/e^t (file header).
function _xtrg_measure(
        A::MPO, t::Float64, β::Float64, shift::Float64, cache::ObservableMPOs, H::MPO, L::Int,
        want_c::Bool
    )
    Ad = _oth_adjoint(A)
    nrm = real(_oth_trace_product(A, Ad))
    vals = Dict{String, Float64}()
    for (name, W) in zip(cache.names, cache.mpos)
        vals[name] = real(_oth_trace_product(A, W, Ad)) / nrm
    end
    lnZ = 2t + log(nrm) - β * shift
    E = L * vals["energy"]
    C = want_c ? β^2 * (real(_oth_trace_product(A, H, H, Ad)) / nrm - E^2) / L : NaN
    return vals, lnZ / L, (lnZ + β * E) / L, C
end

# ---------------------------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------------------------

"""
    simulate(method::XTRG, model, betas; ensemble = GrandCanonical(),
             observables = default_observables(model)) -> ThermalData

Run XTRG (see [`XTRG`](@ref)) at the inverse temperatures `betas`. Columns: `energy`, the
observables, `specific_heat` (if `method.specific_heat`), `entropy`, `lnZ`, all per site.

# Example
```julia
model = Hubbard(Chain(8); U = 4.0); ens = Canonical(Nup = 4, Ndn = 4)
betas = [0.5, 1.0, 2.0, 4.0]
xt = simulate(XTRG(maxdim = 300), model, betas; ensemble = ens)
compare(xt, simulate(ExactDiag(), model, betas; ensemble = ens))
```
"""
function simulate(
        method::XTRG, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model)
    )
    t_start = time()
    check_ensemble(model, ensemble)
    bs = check_betas(betas)
    obs = measurement_list(model, observables)
    L, st, sec = nsites(model), sitetype(model), sector(ensemble)
    names = _oth_conserved_names(model, obs, method.conserve_qns, "XTRG")
    sites = make_sites(st, L; conserve = names)
    terms = hamiltonian_terms(model)

    lo, hi = _oth_spectral_bounds(st, L, terms)
    shift, radius = (lo + hi) / 2, (hi - lo) / 2
    H = to_mpo(terms, sites)
    Hs = to_mpo([terms; Term(-shift, "Id" => 1)], sites)
    cache = ObservableMPOs(obs, sites)
    Pt = _oth_normalized_projector(sites, st, sec)
    lnD = _oth_log_dimension(st, L, sec)

    nb = length(bs)
    obsnames = ["energy"; [o.name for o in obs if o.name != "energy"]]
    cols = Dict(n => fill(NaN, nb) for n in [obsnames; "specific_heat"; "entropy"; "lnZ"])
    tau_used, ndoublings = zeros(nb), zeros(Int, nb)
    series_order, series_bound = zeros(Int, nb), zeros(nb)
    maxlink, truncerr, elapsed = zeros(Int, nb), zeros(nb), zeros(nb)
    # Measurements at β = bs[i] from A, where ρ_s(β/2) = e^t A (file header).
    function record!(i, A, t, β)
        vals, lnz, s, c = _xtrg_measure(A, t, β, shift, cache, H, L, method.specific_heat)
        foreach(n -> cols[n][i] = vals[n], obsnames)
        cols["lnZ"][i], cols["entropy"][i], cols["specific_heat"][i] = lnz, s, c
        maxlink[i] = maxlinkdim(A)
        elapsed[i] = time() - t_start
        if method.verbose
            @printf("xtrg  β = %8.4f  E/L = %+.10f  lnZ/L = %.10f  D = %4d  Σε = %.1e  %8.1f s\n",
                β, vals["energy"], lnz, maxlink[i], truncerr[i], elapsed[i])
            flush(stdout)
        end
        return nothing
    end

    # β = 0: ρ = Π exactly.
    for i in findall(iszero, bs)
        record!(i, Pt, lnD / 2, 0.0)
    end

    runs = _xtrg_plan(bs, method.tau0)
    for (τ, targets) in runs
        nmax = maximum(last, targets)
        ratio = 2.0^(nmax + 1)                         # β_max / τ of this run
        N = _xtrg_series_order(τ * radius, ratio, method.series_tol, method.order)
        A, lnr, err = _xtrg_series(Pt, Hs, τ, N; method.cutoff, method.maxdim)
        t = lnD / 2 + lnr                              # ρ_s(τ) = e^t A
        acc = err                                      # accumulated discarded weight
        for k in 0:nmax
            if k > 0
                A, lnc, err = _xtrg_square(A; method.cutoff, method.maxdim, method.zipup_factor,
                    method.fit_sweeps)
                t = 2t + lnc
                acc += err
            end
            for (i, n) in targets
                n == k || continue
                tau_used[i], ndoublings[i], series_order[i] = τ, n, N
                series_bound[i] = _xtrg_series_bound(N, τ * radius, 2.0^(n + 1))
                truncerr[i] = acc
                record!(i, A, t, bs[i])
            end
        end
    end

    td = ThermalData(method_label(method), bs)
    for n in [obsnames; method.specific_heat ? ["specific_heat"] : String[]; "entropy"; "lnZ"]
        setcolumn!(td, n, cols[n])
    end
    merge!(td.meta, standard_meta(method, model, ensemble))
    td.meta["evolver"] = "none (MPO squaring)"
    td.meta["tau0"] = method.tau0
    td.meta["tau0_used"] = tau_used
    td.meta["ndoublings"] = ndoublings
    td.meta["series_order"] = series_order
    td.meta["series_error_bound"] = series_bound
    td.meta["cutoff"] = method.cutoff
    td.meta["maxdim"] = method.maxdim
    td.meta["fit_sweeps"] = method.fit_sweeps
    td.meta["maxlinkdim"] = maxlink
    td.meta["truncerr"] = truncerr
    td.meta["shift"] = shift
    td.meta["spectral_bounds"] = (lo, hi)
    td.meta["nruns"] = length(runs)
    td.meta["elapsed_s"] = elapsed
    td.meta["D"] = exp(lnD)
    td.meta["lnD"] = lnD
    td.meta["conserve"] = names
    td.meta["time_s"] = time() - t_start
    return td
end

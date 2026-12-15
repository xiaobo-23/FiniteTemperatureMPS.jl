# ThermalData, the result type of every method: one row per β, one column per quantity (energy,
# specific heat, entropy, ln Z, observables; all per site), optional error bars and metadata.
# This file also holds what works on any method's output: `compare` with a reference,
# `richardson` extrapolation in the time step, the `.dat` writer `write_dat`, and
# `consistency_check` (thermodynamic identities between the columns).

"""
    ThermalData(label, betas; meta = Dict{String,Any}())

Thermodynamic results vs inverse temperature, returned by [`simulate`](@ref).

Fields:
- `label`: short method label used in column names (`"ED"`, `"purif"`, `"metts"`, …).
- `betas`: inverse temperatures.
- `names`: column order.
- `values`: `Dict` column name → values, one per β.
- `errors`: `Dict` column name → standard errors, for stochastic methods; absent means exact up
  to systematic errors.
- `meta`: `Dict{String,Any}` with `"model"`, `"ensemble"`, `"method"`, `"L"`, `"sitetype"` (see
  [`standard_meta`](@ref)) and `"time_s"`, plus method-specific entries such as `"maxlinkdim"`.

Standard column names (all per site, `L = nsites(model)`):
- `"energy"`: ⟨H⟩/L.
- `"specific_heat"`: β²(⟨H²⟩-⟨H⟩²)/L.
- `"entropy"`: S/L.
- `"lnZ"`: ln Z / L.
- plus one column per [`Observable`](@ref).

Access columns with `td["energy"]` and error bars with `errorbars(td, "energy")`.
"""
mutable struct ThermalData
    label::String
    betas::Vector{Float64}
    names::Vector{String}
    values::Dict{String, Vector{Float64}}
    errors::Dict{String, Vector{Float64}}
    meta::Dict{String, Any}
end
ThermalData(label::AbstractString, betas::AbstractVector{<:Real}; meta = Dict{String, Any}()) =
    ThermalData(String(label), collect(Float64, betas), String[], Dict{String, Vector{Float64}}(),
    Dict{String, Vector{Float64}}(), Dict{String, Any}(meta))

"""
    setcolumn!(td, name, values; errors = nothing) -> td

Add or replace column `name` (and its standard errors).
"""
function setcolumn!(
        td::ThermalData, name::AbstractString, vals::AbstractVector{<:Real}; errors = nothing
    )
    length(vals) == length(td.betas) || throw(DimensionMismatch(
        "column $name has $(length(vals)) values for $(length(td.betas)) betas"))
    name in td.names || push!(td.names, String(name))
    td.values[name] = collect(Float64, vals)
    if errors !== nothing
        length(errors) == length(td.betas) || throw(DimensionMismatch("errors of $name"))
        td.errors[name] = collect(Float64, errors)
    end
    return td
end

Base.getindex(td::ThermalData, name::AbstractString) = td.values[name]
Base.haskey(td::ThermalData, name::AbstractString) = haskey(td.values, name)
Base.keys(td::ThermalData) = td.names

"""
    errorbars(td, name) -> Union{Vector{Float64},Nothing}

Standard errors of column `name`, or `nothing` if the column has none.
"""
errorbars(td::ThermalData, name::AbstractString) = get(td.errors, name, nothing)

"""
    temperatures(td) -> Vector{Float64}

`T = 1/β` (`Inf` at β = 0).
"""
temperatures(td::ThermalData) = 1 ./ td.betas

function _match_betas(td::ThermalData, ref::ThermalData)
    idx = Tuple{Int, Int}[]
    for (i, β) in enumerate(td.betas)
        k = findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas)
        k === nothing || push!(idx, (i, k))
    end
    return idx
end

"""
    compare(td, reference; names = common columns) -> Vector{Pair{String,Float64}}

`name => max_β |td[name] - reference[name]|` over the β values present in both.
"""
function compare(td::ThermalData, ref::ThermalData; names = filter(n -> haskey(ref, n), td.names))
    idx = _match_betas(td, ref)
    isempty(idx) && throw(ArgumentError("no common β values"))
    return [n => maximum(abs(td[n][i] - ref[n][k]) for (i, k) in idx) for n in names]
end

"""
    richardson(coarse, fine; ratio = 2, order = 2) -> ThermalData

Richardson extrapolation of a systematic error `∝ h^order` to `h → 0`, from a run with step `h`
(`coarse`) and one with step `h/ratio` (`fine`). For the second-order time step of the MPS
methods (error `∝ dβ²`) run with `dbeta` and `dbeta/2` and use the defaults:

    X_∞ = X_fine + (X_fine - X_coarse) / (ratio^order - 1)

at every β and column common to both runs.
- `meta["richardson_correction"]`: `Dict` column → `X_∞ - X_fine`, the estimated remaining step
  error of the fine run. If the ratio `(X_coarse - X_∞)/(X_fine - X_∞)` is not close to
  `ratio^order` (check with a third run), the step error is not yet in its asymptotic regime, or is
  smaller than other errors (truncation, statistics), and the extrapolation is not meaningful.
- Statistical errors (if either run has them) are propagated:
  `σ_∞² = [(r^p σ_fine)² + σ_coarse²] / (r^p - 1)²`, with `r^p = ratio^order`. This treats the
  runs as independent; for runs with the same seed (correlated samples) it overestimates σ_∞.
- Every β must be reached in steps of exactly `h` and `h/ratio`, i.e. be a multiple of the coarse
  `dbeta` (`beta_schedule` otherwise shortens the steps, and the fine run does not take `ratio`×
  the steps). If both runs store `meta["nsteps"]` (one entry per β), a warning lists the β values
  where this fails; there the extrapolation is biased.

```julia
a = simulate(Purification(dbeta = 0.1), model, betas)
b = simulate(Purification(dbeta = 0.05), model, betas)
x = richardson(a, b)                       # ≈ dβ → 0
x.meta["richardson_correction"]["energy"]  # ≈ remaining dβ error of b
```
"""
function richardson(coarse::ThermalData, fine::ThermalData; ratio::Real = 2, order::Real = 2)
    rp = float(ratio)^order
    rp > 1 || throw(ArgumentError("richardson needs ratio^order > 1"))
    idx = _match_betas(fine, coarse)
    isempty(idx) && throw(ArgumentError("no common β values"))
    nc, nf = get(coarse.meta, "nsteps", nothing), get(fine.meta, "nsteps", nothing)
    if nc isa AbstractVector && nf isa AbstractVector
        bad = [fine.betas[i] for (i, k) in idx if nf[i] != ratio * nc[k]]
        isempty(bad) || @warn "richardson: at β = $bad the fine run does not take exactly " *
            "$ratio× the steps of the coarse run (β is not a multiple of the coarse dbeta, so " *
            "steps were shortened); the step error does not scale by ratio^order there and the " *
            "extrapolation is biased."
    end
    out = ThermalData(fine.label, fine.betas[first.(idx)]; meta = copy(fine.meta))
    corr = Dict{String, Vector{Float64}}()
    for n in fine.names
        haskey(coarse, n) || continue
        xf = [fine[n][i] for (i, _) in idx]
        xc = [coarse[n][k] for (_, k) in idx]
        c = (xf .- xc) ./ (rp - 1)
        corr[n] = c
        ef, ec = errorbars(fine, n), errorbars(coarse, n)
        errs = if ef === nothing && ec === nothing
            nothing
        else
            [sqrt((rp * (ef === nothing ? 0.0 : ef[i]))^2 + (ec === nothing ? 0.0 : ec[k])^2) /
                (rp - 1) for (i, k) in idx]
        end
        setcolumn!(out, n, xf .+ c; errors = errs)
    end
    out.meta["richardson_correction"] = corr
    out.meta["richardson"] = "X_fine + (X_fine - X_coarse)/($ratio^$order - 1)"
    return out
end

function _header_line(td::ThermalData, ref)
    m = td.meta
    s = "# " * td.label * (ref === nothing ? "" : " vs " * ref.label) * ":"
    for key in ("model", "ensemble", "method")
        haskey(m, key) && (s *= " " * string(m[key]))
    end
    return s
end

_fmt(x::Real) = isfinite(x) ? @sprintf(" %15.8f", x) : @sprintf(" %15s", string(x))

"""
    write_dat(io_or_path, td; reference = nothing, names = td.names)

Write `td` as a whitespace-separated data set, one row per β:

    # purif vs ED: HubbardChain(L=8, …) canonical Nup=4 Ndn=4 Purification(dbeta=0.05, …)
    #     beta        T   energy_purif     energy_ED  …
      0.5000   2.0000    -0.87526464    -0.87527533  …
    # max |purif - ED|:  energy 2.0e-05  …

- Columns with error bars get an extra `d<name>_<label>` column after the value.
- With a `reference` (e.g. the ED result), each column `X_label` is followed by `X_reflabel`
  where available, and a last line gives the maximum deviations.
"""
function write_dat(
        io::IO, td::ThermalData; reference::Union{Nothing, ThermalData} = nothing, names = td.names
    )
    println(io, _header_line(td, reference))
    idx = reference === nothing ? [(i, 0) for i in eachindex(td.betas)] :
        _match_betas(td, reference)
    cols = String[]
    for n in names
        push!(cols, "$(n)_$(td.label)")
        haskey(td.errors, n) && push!(cols, "d$(n)_$(td.label)")
        reference !== nothing && haskey(reference, n) && push!(cols, "$(n)_$(reference.label)")
    end
    println(io, @sprintf("#%8s %8s", "beta", "T") * join(@sprintf(" %15s", c) for c in cols))
    for (i, k) in idx
        β = td.betas[i]
        row = @sprintf("%9.4f %8.4f", β, β == 0 ? Inf : 1 / β)
        for n in names
            row *= _fmt(td[n][i])
            haskey(td.errors, n) && (row *= _fmt(td.errors[n][i]))
            reference !== nothing && haskey(reference, n) && (row *= _fmt(reference[n][k]))
        end
        println(io, row)
    end
    if reference !== nothing
        d = compare(td, reference; names = filter(n -> haskey(reference, n), names))
        println(io, "# max |$(td.label) - $(reference.label)|:" *
            join(@sprintf("  %s %.1e", n, v) for (n, v) in d))
    end
    return nothing
end
function write_dat(path::AbstractString, td::ThermalData; kwargs...)
    open(io -> write_dat(io, td; kwargs...), path, "w")
    return path
end

function Base.show(io::IO, ::MIME"text/plain", td::ThermalData)
    println(io, "ThermalData \"", td.label, "\": ", length(td.betas), " β values, columns ",
        td.names)
    write_dat(io, td)
end
Base.show(io::IO, td::ThermalData) =
    print(io, "ThermalData(\"", td.label, "\", ", length(td.betas), " β, ", td.names, ")")

# ---------------------------------------------------------------------------------------------
# Internal consistency of thermodynamic data
# ---------------------------------------------------------------------------------------------

# Weights w of the derivative at x0 (one of the points `xs`) of the polynomial interpolating
# the points: p'(x0) = Σ_k w[k] y[k].
function _derivative_weights(xs::AbstractVector{<:Real}, x0::Real)
    w = zeros(length(xs))
    for k in eachindex(xs)
        if xs[k] == x0
            w[k] = sum(1 / (x0 - xs[m]) for m in eachindex(xs) if m != k)
        else
            num = prod((x0 - xs[m] for m in eachindex(xs) if m != k && xs[m] != x0); init = 1.0)
            den = prod(xs[k] - xs[m] for m in eachindex(xs) if m != k)
            w[k] = num / den
        end
    end
    return w
end

"""
    consistency_check(td::ThermalData; points = 7) -> NamedTuple

Thermodynamic identities between the columns of `td` (all per site), checked by numerical
differentiation in β. Works on the output of any method and needs no reference; run the method
on a fine, increasing β grid (e.g. `0:0.1:4`) to use it:

- `energy_residual = E + d(lnZ)/dβ` (needs `"energy"` and `"lnZ"`; purification gets `ln Z` from
  the norms and `E` from the state, so this tests the norm bookkeeping and the truncation);
- `specific_heat_residual = C + β² dE/dβ` (needs `"specific_heat"`; tests `⟨H²⟩`);
- `min_entropy = min S` (must be ≥ 0 for a sector of dimension ≥ 1: `S → ln(degeneracy)`) and
  `max_energy_increase = max_i (E_{i+1} - E_i)` (must be ≤ 0: `dE/dβ = -C/β² ≤ 0`).

Derivatives at `β_i` use the polynomial through the `points` (odd, ≥ 5) grid points centred on
`β_i` (any spacing; error `O(h^(points-1))`), so residuals are given at the interior points
`betas = td.betas[r+1:end-r]`, `r = (points-1)/2`. `*_fd_error` = |derivative from `points` −
derivative from `points - 2` points| (times β² for C): the differentiation error of the smaller
stencil, a generous estimate of that of the larger one. It can dip at an isolated β where that
error changes sign, so compare maxima over the grid (as in the example). A residual well above
`fd_error` and above the method's own error estimate signals a problem. Missing columns give
`nothing`. For exact data at spacing 0.1 (Heisenberg chain, β ≤ 2) the residuals are ≈ 1e-8
and `fd_error` ≈ 1e-6.

The identities hold for the exact thermal state of any Hamiltonian. A second-order step makes
a purification run the exact thermal state of `H_eff = H + O(dβ²)` (see the header of
`src/methods/purification.jl`), so its residuals are `O(dβ²)`, like the step error itself.
For sampling methods (METTS, typicality) the residuals also carry the statistical noise of the
columns, amplified by the differentiation.

# Example
```julia
td = simulate(Purification(dbeta = 0.05), model, 0:0.1:4; ensemble)
cc = consistency_check(td)
maximum(abs, cc.energy_residual), maximum(cc.energy_fd_error), cc.min_entropy
```
"""
function consistency_check(td::ThermalData; points::Integer = 7)
    (isodd(points) && points ≥ 5) || throw(ArgumentError("points must be odd and ≥ 5, got $points"))
    b = td.betas
    n = length(b)
    n ≥ points || throw(ArgumentError("consistency_check needs ≥ $points β values, got $n"))
    all(diff(b) .> 0) ||
        throw(ArgumentError("consistency_check needs strictly increasing β values"))
    r = (points - 1) ÷ 2
    inner = (r + 1):(n - r)
    deriv(y, i, r) = sum(_derivative_weights(b[(i - r):(i + r)], b[i]) .* y[(i - r):(i + r)])
    E = haskey(td, "energy") ? td["energy"] : nothing
    eres = efd = cres = cfd = nothing
    if E !== nothing && haskey(td, "lnZ")
        lnZ = td["lnZ"]
        eres = [E[i] + deriv(lnZ, i, r) for i in inner]
        efd = [abs(deriv(lnZ, i, r) - deriv(lnZ, i, r - 1)) for i in inner]
    end
    if E !== nothing && haskey(td, "specific_heat")
        C = td["specific_heat"]
        cres = [C[i] + b[i]^2 * deriv(E, i, r) for i in inner]
        cfd = [b[i]^2 * abs(deriv(E, i, r) - deriv(E, i, r - 1)) for i in inner]
    end
    smin = haskey(td, "entropy") ? minimum(td["entropy"]) : nothing
    einc = E === nothing ? nothing : maximum(diff(E))
    return (betas = b[inner], energy_residual = eres, energy_fd_error = efd,
        specific_heat_residual = cres, specific_heat_fd_error = cfd, min_entropy = smin,
        max_energy_increase = einc)
end

# Error control: split each cooling step to test the time discretization, then change the SVD
# parameters at fixed step size to isolate truncation. See “Errors and their control” in
# ../purification.jl and `consistency_check` in ../../core/thermal_data.jl.

"""
    convergence_check(method::Purification, model, betas; ensemble = GrandCanonical(),
                      observables = default_observables(model), dbeta_levels = 2,
                      maxdim_factor = 2, cutoff_factor = 0.01)
        -> (; result, runs, truncation_run, step_error, truncation_error, ratio)

Establish the accuracy of a purification run by varying its two control parameters:

1. **Step size.** `runs[k]` for `k = 1 … dbeta_levels` (≥ 2) runs with steps `dbeta/2^(k-1)`:
   the steps of `runs[1]` (= `simulate(method, …)`, steps ≤ `dbeta` landing on every β), each
   split into `2^(k-1)` equal steps ([`cool_to!`](@ref) `substeps`; identical to a run with
   `dbeta/2^(k-1)` when every β is a multiple of `dbeta`, and halving every step exactly
   otherwise). The step error is `∝ Δβ²`, so the two finest runs give the Richardson
   extrapolation `result = richardson(runs[end-1], runs[end])` and
   `step_error[col] = |X_fine - X_coarse|/3`, the estimated step error of the finest run (the
   size of the Richardson correction). With `dbeta_levels ≥ 3`,
   `ratio[col] = (X₁ - X₂)/(X₂ - X₃)` for the three finest runs must be ≈ 4 (asymptotic regime,
   step error larger than the truncation error); otherwise `ratio === nothing`.
2. **Truncation.** `truncation_run` is the finest run repeated with `maxdim * maxdim_factor` and
   `cutoff * cutoff_factor`, and `truncation_error[col] = |X_truncation_run - X_fine|`.
   - Tightening (`maxdim_factor ≥ 1`, `cutoff_factor ≤ 1`, the default `2` and `0.01`): the
     change estimates the truncation error of the finest run directly.
   - Loosening (`maxdim_factor ≤ 1`, `cutoff_factor ≥ 1`, e.g. `0.5` and `100`): much cheaper
     (the cost grows as maxdim³); the change is about the truncation error of the looser run,
     a conservative estimate when the error decreases with the bond dimension.
   Both factors equal to 1 skip the run (`truncation_run === nothing`, zero estimates).
   The entropy `S = lnZ + βE` (per site, exactly so in every run) is the exception: the
   truncation errors of `lnZ` and `βE` can partly cancel in the change of `S` between two runs
   but not in the error of either (seen in benchmark B2 at low T), so
   `truncation_error["entropy"] = truncation_error["lnZ"] + β truncation_error["energy"]`,
   which bounds that change.

`result` carries `errors = step_error + truncation_error` for every column (a systematic error
estimate, conservative for the extrapolated values; written by `write_dat` as `d<col>` columns);
`result.meta["errors"]` says so, and `result.meta["dbetas"]` lists the step sizes. All
dictionaries map column name → vector over `betas`.

Richardson removes the step error only. The truncation error stays: while χ < maxdim it is set
by `cutoff`, ≈ 1–4 √cutoff in E (≈ 2e-6 at the default 1e-12; see [`Purification`](@ref)). It
is part of `truncation_error`, so the error bars remain valid, but for a target accuracy δ use
`cutoff ≲ δ²` in `method` (1e-14 for 1e-7).

Cost: `1 + 2 + … + 2^(dbeta_levels-1)` times the base run, plus the truncation run.

# Example
```julia
model = Heisenberg(Chain(12)); ens = Canonical(Sz = 0)
cc = convergence_check(Purification(dbeta = 0.1, cutoff = 1e-14), model, [0.5, 1.0, 2.0, 4.0];
                       ensemble = ens, dbeta_levels = 3)     # cutoff 1e-14: floor ≈ 1e-7
cc.ratio["energy"]              # ≈ 4 where the step error dominates
cc.result["energy"], errorbars(cc.result, "energy")
ed = simulate(ExactDiag(), model, cc.result.betas; ensemble = ens)
write_dat("conv.dat", cc.result; reference = ed)
```
"""
function convergence_check(
        method::Purification, model::AbstractModel, betas;
        ensemble::AbstractEnsemble = GrandCanonical(), observables = default_observables(model),
        dbeta_levels::Integer = 2, maxdim_factor::Real = 2, cutoff_factor::Real = 0.01
    )
    dbeta_levels ≥ 2 ||
        throw(ArgumentError("convergence_check needs dbeta_levels ≥ 2, got $dbeta_levels"))
    maxdim_factor > 0 || throw(ArgumentError("maxdim_factor must be positive, got $maxdim_factor"))
    cutoff_factor ≥ 0 || throw(ArgumentError("cutoff_factor must be ≥ 0, got $cutoff_factor"))
    tighten = maxdim_factor ≥ 1 && cutoff_factor ≤ 1
    loosen = maxdim_factor ≤ 1 && cutoff_factor ≥ 1
    tighten || loosen || throw(ArgumentError(
        "maxdim_factor and cutoff_factor must both tighten the truncation (maxdim_factor ≥ 1, " *
            "cutoff_factor ≤ 1) or both loosen it (≤ 1, ≥ 1), got $maxdim_factor, $cutoff_factor"))
    substeps = [2^(k - 1) for k in 1:dbeta_levels]
    dbetas = method.dbeta ./ substeps
    runs = ThermalData[
        _purif_simulate(method, model, betas, k; ensemble, observables) for k in substeps
    ]
    coarse, fine = runs[end - 1], runs[end]
    truncation_run = nothing
    if maxdim_factor != 1 || cutoff_factor != 1
        m = _purif_with(method; maxdim = max(1, round(Int, method.maxdim * maxdim_factor)),
            cutoff = method.cutoff * cutoff_factor)
        truncation_run = _purif_simulate(m, model, betas, substeps[end]; ensemble, observables)
    end
    result = richardson(coarse, fine)
    step_error = Dict(n => abs.(result.meta["richardson_correction"][n]) for n in result.names)
    truncation_error = Dict(n => truncation_run === nothing ? zeros(length(result.betas)) :
                                 abs.(truncation_run[n] .- fine[n]) for n in result.names)
    if all(in(result.names), ("entropy", "lnZ", "energy"))
        truncation_error["entropy"] =
            truncation_error["lnZ"] .+ result.betas .* truncation_error["energy"]
    end
    for n in result.names
        setcolumn!(result, n, result[n]; errors = step_error[n] .+ truncation_error[n])
    end
    result.meta["dbetas"] = dbetas
    result.meta["errors"] = "systematic error estimate: |Richardson correction| (dbeta) + " *
        "|change with maxdim×$(maxdim_factor), cutoff×$(cutoff_factor)| (truncation)"
    ratio = nothing
    if dbeta_levels ≥ 3
        r1, r2, r3 = runs[end - 2], runs[end - 1], runs[end]
        ratio = Dict(n => (r1[n] .- r2[n]) ./ (r2[n] .- r3[n]) for n in result.names)
    end
    return (; result, runs, truncation_run, step_error, truncation_error, ratio)
end

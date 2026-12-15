# The method interface: the supertype `ThermalMethod`, the entry point `simulate`, and the
# helpers every method uses to validate its input (`check_betas`) and to label its output
# (`method_label`, `standard_meta`).

"""
    ThermalMethod

Supertype of finite-temperature methods. A method is a small struct of numerical parameters
that implements

    simulate(method, model, betas; ensemble = GrandCanonical(),
             observables = default_observables(model)) -> ThermalData

Built in:
- exact references for small systems: [`ExactDiag`](@ref), `BitED` and `FTLM` (`src/ed/`);
- MPS methods: `Purification` (`src/methods/purification.jl`), `METTS`
  (`src/methods/metts.jl`), `XTRG` and `Typicality` (`src/methods/other/`).

To add a method, e.g. Lindblad dynamics:
1. subtype `ThermalMethod`;
2. implement `simulate`;
3. optionally override [`method_label`](@ref).

A method should:
- call [`check_ensemble`](@ref) and [`check_betas`](@ref);
- measure [`measurement_list`](@ref)`(model, observables)`, which puts the energy first;
- return a [`ThermalData`](@ref) with `meta` filled by [`standard_meta`](@ref).
"""
abstract type ThermalMethod end

"""
    simulate(method::ThermalMethod, model::AbstractModel, betas;
             ensemble = GrandCanonical(), observables = default_observables(model)) -> ThermalData

Thermal expectation values of `model` at the inverse temperatures `betas` (increasing), in
`ensemble`, with `method`. See [`ThermalData`](@ref) for the columns.
"""
function simulate end

"""
    method_label(method) -> String

Short label used in column names (default: lowercase type name).
"""
method_label(m::ThermalMethod) = lowercase(string(nameof(typeof(m))))

"""
    describe(method) -> String

e.g. `"Purification(dbeta=0.05, cutoff=1.0e-12, maxdim=500)"`.
"""
function describe(m::ThermalMethod)
    T = typeof(m)
    fields = join(("$f=$(getfield(m, f))" for f in fieldnames(T)), ", ")
    return string(nameof(T)) * "(" * fields * ")"
end
Base.show(io::IO, m::ThermalMethod) = print(io, describe(m))

"""
    check_betas(betas) -> Vector{Float64}

Check that `betas` is a non-empty, sorted (non-decreasing) list of finite values `β ≥ 0` (an
`ArgumentError` otherwise) and return it as a `Vector{Float64}`.
"""
function check_betas(betas)
    b = collect(Float64, betas)
    isempty(b) && throw(ArgumentError("no β values"))
    all(β -> isfinite(β) && β ≥ 0, b) || throw(ArgumentError("β must be finite and ≥ 0"))
    issorted(b) || throw(ArgumentError("β values must be increasing"))
    return b
end

"""
    standard_meta(method, model, ensemble) -> Dict{String,Any}

The common `meta` entries of a [`ThermalData`](@ref): `"model"`, `"ensemble"` and `"method"`
(the [`describe`](@ref) strings), `"L"` (number of sites) and `"sitetype"`.
"""
standard_meta(method::ThermalMethod, model::AbstractModel, ensemble::AbstractEnsemble) =
    Dict{String, Any}("model" => describe(model), "ensemble" => describe(ensemble),
    "method" => describe(method), "L" => nsites(model), "sitetype" => sitetype(model))

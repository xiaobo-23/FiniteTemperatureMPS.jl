# Typicality: thermal averages from random initial MPS, against exact diagonalization.
#
# Each sample draws a random MPS |r⟩ with E|r⟩⟨r| ∝ Π, the projector onto the ensemble's sector.
# It evolves |r⟩ in imaginary time with the core TEBD evolver, ψ(β) = e^{-βH/2}|r⟩, and records
# the weight w(β) = ⟨ψ|ψ⟩ and the expectation values at every β. Then
#     Z/D = E[w(β)]/E[w(0)],    ⟨O⟩ = E[w o]/E[w],
# ratio estimators with jackknife error bars. The samples are independent: no burn-in and no
# autocorrelation. One evolution per sample gives all β. Unlike METTS, it gives ln Z and S
# with error bars. See docs/other_methods.md §6 and src/methods/typicality.jl.
#
# 1. B1: Heisenberg chain L = 12, Sz = 0 (924 states), 64 samples.
# 2. B4: transverse-field Ising chain L = 12, hx = 0.5, grand canonical, 64 samples. There is
#    no conserved charge: one random MPS on the full space per sample.
# 3. B5: Hubbard chain L = 8, U = 4, Nup = Ndn = 4 (4900 states), 32 samples. Random MPS on
#    the charge-counting automaton of the sector (two U(1) charges). At low T the weights of the
#    samples are very unequal (few effective samples), and `simulate` warns about it.
# For each case: the error bars at β = 1 and 8, the fraction of the (value − ED)/σ within 1σ and
# 2σ (expect ≈ 68% and 95%), the largest |z|, the Gelman–Rubin R̂ over 4 independent streams,
# the mean integrated autocorrelation time (≈ 1/2 for independent samples), and the effective
# number of samples (Σw)²/Σw² at the lowest temperature.
#
# Run from the package root, all parts or a selection (B1 B4 B5); ≈ 8.5 min on 2 BLAS threads,
# including ≈ 1 min of compilation:
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/typicality.jl [parts...]
# Output in examples/output/: other_typ_<case>.dat, Typicality (with error bars) next to ED,
# written by `write_record` (scripts/datfiles.jl): the meta, including the z-scores against ED, as
# TOML `# meta` lines, then the data at full precision (read back with `read_record`).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # the package, Printf and write_record
using Logging: with_logger, NullLogger

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))
const BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]      # the benchmark grid (DESIGN.md §4)

# z-scores (Typicality - ED)/σ over all columns and β (entries exact in every sample have σ = 0)
function zscores(typ, ed)
    z = Float64[]
    for n in typ.names
        haskey(ed, n) || continue
        σ = errorbars(typ, n)
        for k in eachindex(typ.betas)
            σ[k] > 1.0e-10 && push!(z, (typ[n][k] - ed[n][k]) / σ[k])
        end
    end
    return z
end

function report(tag, typ, ed)
    z = zscores(typ, ed)
    i1, i8 = findfirst(==(1.0), typ.betas), lastindex(typ.betas)
    rhat = maximum(r for v in values(typ.meta["Rhat"]) for r in v if isfinite(r))
    taus = [t for v in values(typ.meta["tau_int_columns"]) for t in v if isfinite(t)]
    @printf("%-22s σE(β=1,8) %.4f %.4f  σC(β=1) %.4f  σlnZ(β=8) %.4f | within 1σ %3.0f%%, 2σ %3.0f%% of %d, max|z| %.2f | R̂ ≤ %.3f  mean τ_int %.2f  ess(β=8) %5.1f  χ %3d  %6.1f s\n",
        tag, errorbars(typ, "energy")[i1], errorbars(typ, "energy")[i8], errorbars(typ, "specific_heat")[i1],
        errorbars(typ, "lnZ")[i8], 100 * count(x -> abs(x) < 1, z) / length(z), 100 * count(x -> abs(x) < 2, z) / length(z),
        length(z), maximum(abs.(z)), rhat, sum(taus) / length(taus), typ.meta["ess"][i8], maximum(typ.meta["maxlinkdim"]),
        typ.meta["time_s"])
    flush(stdout)
    return z
end

# z = (typ - ED)/σ over all columns and β, summarized in the meta key "z_vs_ED"
function save(name, typ, ed)
    z = zscores(typ, ed)
    zsum = Dict{String, Any}("points" => length(z), "within_1sigma" => count(x -> abs(x) < 1, z),
        "within_2sigma" => count(x -> abs(x) < 2, z), "max_abs" => maximum(abs.(z)))
    write_record(joinpath(OUTDIR, "other_typ_$name.dat"), typ; reference = ed,
        meta = Dict{String, Any}("z_vs_ED" => zsum))
end

function run_case(name, model, ens; kwargs...)
    println("\n=== ", name, ": ", describe(model), ", ", describe(ens))
    flush(stdout)
    ed = simulate(ExactDiag(), model, BETAS; ensemble = ens)
    # compile first (honest timings); silenced: 4 samples trigger the small-sample warning
    with_logger(NullLogger()) do
        simulate(Typicality(nsamples = 4, nchains = 2, dbeta = 0.25, maxdim = 8), model, [0.25]; ensemble = ens)
    end
    typ = simulate(Typicality(; kwargs...), model, BETAS; ensemble = ens)
    report("typ n=$(typ.meta["nsamples"])", typ, ed)
    save(name, typ, ed)
    return typ, ed
end

parts = isempty(ARGS) ? ["B1", "B4", "B5"] : ARGS
"B1" in parts && run_case("B1", Heisenberg(Chain(12)), Canonical(Sz = 0); nsamples = 64, maxdim = 200, seed = 1)
"B4" in parts && run_case("B4", TransverseFieldIsing(Chain(12); hx = 0.5), GrandCanonical(); nsamples = 64, maxdim = 200, seed = 2)
"B5" in parts && run_case("B5", Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4); nsamples = 32, maxdim = 200, seed = 3)

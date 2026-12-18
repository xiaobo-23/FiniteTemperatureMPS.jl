# Accuracy versus cost: XTRG, Purification and Typicality on the benchmarks B1 and B5, against ED.
#
#   B1: Heisenberg chain L = 12, Sz = 0 (924 states).
#   B5: Hubbard chain L = 8, U = 4, Nup = Ndn = 4 (4900 states).
#
# Each method runs with a few settings on the benchmark grid β = 0.25, 0.5, …, 8:
# - XTRG: maxdim (no Trotter error; the error is set by the MPO bond dimension);
# - Purification: dβ at a large maxdim (Trotter error ∝ dβ², plus the Richardson extrapolation of
#   each pair dβ, dβ/2), for the default cutoff 1e-12 and (B1) tighter ones, then maxdim at
#   fixed dβ. The steps dβ = 1/8, 1/16, … divide every β of the grid, as `richardson` requires
#   (with dβ = 0.1 the first steps would be shortened and the extrapolation biased);
# - Typicality (B1 only; B5 is in examples/typicality.jl): the number of samples
#   (statistical error ∝ 1/√n; dβ = 0.05).
# The table lists the max over β of |method − ED| (per site) for E, C, S, ln Z and the other
# observables, the largest bond dimension and the wall time. Each method first runs once cheaply
# (maxdim 8, one β), so the times exclude compilation. Typicality also gives its error bars; its row
# shows the largest error bar of E and the fraction of the z = (typ − ED)/σ within 2σ.
#
# Run from the package root, both cases or one (B1 B5); ≈ 31 min on 2 BLAS threads (B1 ≈ 11 min,
# B5 ≈ 19 min), including ≈ 1 min of compilation:
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/compare_methods.jl [cases...]
# Output in examples/output/: other_compare_<case>.txt (the table), and for each method one run
# next to ED, other_compare_<case>_<method>.dat: the most accurate single run of XTRG and
# Purification, the run with the most samples of Typicality.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))
using Logging: with_logger, NullLogger

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))
const BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
const THERMO = ("energy" => "E", "specific_heat" => "C", "entropy" => "S", "lnZ" => "lnZ")

maxdev(td, ref, n) = maximum(abs.(td[n] .- ref[n]))
ctag(cutoff) = cutoff == 1.0e-12 ? "" : @sprintf(" cutoff=%.0e", cutoff)     # 1e-12: Purification's default

function zcoverage(td, ed)
    z = Float64[]
    for n in td.names
        haskey(ed, n) || continue
        σ = errorbars(td, n)
        for k in eachindex(td.betas)
            σ[k] > 1.0e-10 && push!(z, (td[n][k] - ed[n][k]) / σ[k])
        end
    end
    return @sprintf("  (σE ≤ %.1e; within 2σ: %d/%d)", maximum(errorbars(td, "energy")),
        count(x -> abs(x) < 2, z), length(z))
end

# one table row; `time` and `D` are passed explicitly for the Richardson row (two runs)
function row(io, tag, td, ed; time = td.meta["time_s"], D = maximum(td.meta["maxlinkdim"]), extra = "")
    obs = [n for n in td.names if haskey(ed, n) && !(n in first.(THERMO))]
    s = @sprintf("%-32s", tag)
    for (n, l) in THERMO
        s *= @sprintf("  %s %.1e", l, maxdev(td, ed, n))
    end
    s *= @sprintf("  obs %.1e  D %4d  %7.1f s", maximum(n -> maxdev(td, ed, n), obs; init = 0.0), D, time) * extra
    println(s)
    println(io, s)
    flush(stdout)
    flush(io)
    return maximum(maxdev(td, ed, n) for (n, _) in THERMO)
end

function save_best(case, method, td, ed)
    open(joinpath(OUTDIR, "other_compare_$(case)_$method.dat"), "w") do io
        write_dat(io, td; reference = ed)
        println(io, "# meta time_s = ", td.meta["time_s"])
        println(io, "# meta maxlinkdim = ", td.meta["maxlinkdim"])
    end
end

function compare_case(case, model, ens; xtrg_dims, purif_steps, purif_cutoffs, purif_dims, purif_maxdim, samples)
    println("\n=== ", case, ": ", describe(model), ", ", describe(ens))
    ed = simulate(ExactDiag(), model, BETAS; ensemble = ens)
    # warm-up: compile every method on a cheap run (silenced: 4 samples trigger Typicality's
    # small-sample warning)
    with_logger(NullLogger()) do
        simulate(XTRG(maxdim = 8), model, [0.25]; ensemble = ens)
        simulate(Purification(dbeta = 0.25, maxdim = 8), model, [0.25]; ensemble = ens)
        isempty(samples) || simulate(Typicality(nsamples = 4, nchains = 2, dbeta = 0.25, maxdim = 8), model, [0.25];
            ensemble = ens)
    end

    open(joinpath(OUTDIR, "other_compare_$case.txt"), "w") do io
        println(io, "# ", case, ": ", describe(model), ", ", describe(ens), "; β = ", BETAS)
        println(io, "# max over β of |method - ED| per site; D = largest bond dimension; wall time without compilation")
        best = Dict{String, Any}()
        keep!(method, td, err) = (haskey(best, method) && best[method][2] ≤ err) || (best[method] = (td, err))

        for D in xtrg_dims
            td = simulate(XTRG(maxdim = D), model, BETAS; ensemble = ens)
            keep!("xtrg", td, row(io, "xtrg maxdim=$D", td, ed))
        end

        # purification at maxdim = purif_maxdim: the dβ scan and the Richardson extrapolation of
        # each pair (dβ, dβ/2), for each cutoff; then maxdim at the second dβ and the last cutoff
        for cut in purif_cutoffs
            runs = [simulate(Purification(dbeta = db, cutoff = cut, maxdim = purif_maxdim), model, BETAS; ensemble = ens)
                    for db in purif_steps]
            for (db, td) in zip(purif_steps, runs)
                keep!("purification", td, row(io, "purif dβ=$db maxdim=$purif_maxdim" * ctag(cut), td, ed))
            end
            for i in 1:(length(runs) - 1)
                coarse, fine = runs[i], runs[i + 1]
                row(io, "purif Richardson dβ=$(purif_steps[i]),$(purif_steps[i + 1])" * ctag(cut), richardson(coarse, fine),
                    ed; time = coarse.meta["time_s"] + fine.meta["time_s"], D = maximum(fine.meta["maxlinkdim"]))
            end
        end
        for D in purif_dims
            td = simulate(Purification(dbeta = purif_steps[2], cutoff = last(purif_cutoffs), maxdim = D), model, BETAS;
                ensemble = ens)
            row(io, "purif dβ=$(purif_steps[2]) maxdim=$D" * ctag(last(purif_cutoffs)), td, ed)
        end

        # typicality: the statistical error decreases ∝ 1/√n; the largest n is saved
        for n in samples
            td = simulate(Typicality(nsamples = n, maxdim = purif_maxdim, seed = 7), model, BETAS; ensemble = ens)
            best["typ"] = (td, row(io, "typ nsamples=$n", td, ed; extra = zcoverage(td, ed)))
        end
        foreach(((m, (td, _)),) -> save_best(case, m, td, ed), best)
    end
end

cases = isempty(ARGS) ? ["B1", "B5"] : ARGS
"B1" in cases && compare_case("B1", Heisenberg(Chain(12)), Canonical(Sz = 0);
    xtrg_dims = (50, 100, 200), purif_steps = (0.125, 0.0625, 0.03125), purif_cutoffs = (1.0e-12, 1.0e-14, 1.0e-16),
    purif_dims = (50, 100, 200), purif_maxdim = 600, samples = (32, 128))
# B5 is ≈ 10× more expensive per run (d = 4, two charges), hence fewer settings; Typicality
# for B5 is in examples/typicality.jl
"B5" in cases && compare_case("B5", Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4);
    xtrg_dims = (100, 200, 300), purif_steps = (0.125, 0.0625), purif_cutoffs = (1.0e-12,), purif_dims = (128, 256),
    purif_maxdim = 500, samples = ())

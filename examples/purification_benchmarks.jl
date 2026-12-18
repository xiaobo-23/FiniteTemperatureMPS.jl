# Purification on the benchmark cases of DESIGN.md §4, with every error controlled.
#
# For each case, `convergence_check` runs
#   1. two step sizes, dβ and dβ/2 (the steps of the dβ run, ≤ dβ and landing on every β, each
#      split in two). The step error is ∝ dβ², so their Richardson extrapolation is the result;
#      its correction |X(dβ/2) - X(dβ)|/3 is the step-error estimate of the dβ/2 run.
#   2. the dβ/2 run again with a LOOSER truncation (maxdim/2, cutoff×100). The change is about
#      the truncation error of the looser run: a conservative estimate for the main runs, at a
#      fraction of their cost (∝ maxdim³).
# The estimated error (step + truncation) is then compared with the actual error vs the exact
# reference, data/reference/B<k>.dat (exact diagonalization, see data/reference/README.md; ED is
# computed here if the file is missing): the estimate should cover the actual error. B9 (L = 32)
# has no exact reference: its result ± estimate is for the comparison with the other methods.
#
# Run from the package root, all cases (B1 B4 B5 B7 B2 B6 B9, in this order) or a selection (run
# times: the "time" lines of examples/output/purification_benchmarks.txt):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/purification_benchmarks.jl [cases...]
# Output (examples/output/):
#   purification_B<k>.dat        Richardson result, error estimates (d<col>) and the exact
#                                reference (write_dat),
#                                followed by "#" lines: parameters, per-β χ, Σε, steps, times;
#   purification_benchmarks.txt  one block per case (appended): per-β χ, Σε, estimated and actual
#                                errors of E, C, lnZ, and the runtimes.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # + read_record

const BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# id => (model, ensemble, method of the coarse run, β grid). Parameters were chosen so that every
# case finishes in ≲ 10 min (measured at load ≈ 4, all three runs: B1 2.1, B4 0.6, B5 7.4, B7 5.0,
# B2 4.9, B6 6.0, B9 1.4 min); whether they are converged is what the run itself reports.
# - Evolver: the default `:auto` everywhere: TEBD for the chains and for the Ly = 3 spin and
#   spinless-fermion cylinders (largest Trotter gate d^w = 2⁷ = 128), SwapTEBD for the Hubbard
#   ladder B6 (d^w = 4⁵ = 1024).
# - dβ: the coarse step must be in the dβ² regime for the Richardson extrapolation to work: with
#   TEBD, dβ·‖h_bond‖ ≲ 0.2–0.4 (Heisenberg: 0.1–0.2; Hubbard U = 4: dβ ≤ 0.1, see
#   test/test_purification.jl); SwapTEBD's step error is ≈ 1.5× TEBD's.
# - B6 (Hubbard ladder): truncation-limited. Two legs × two spin species cross every cut, so the
#   purified state of the doubled ladder needs χ ≳ 10³ for |ΔE/L| ~ 1e-3 already at β = 1 (3 × 2
#   ladder at β = 1, examples/purification_ladder.jl: |ΔE/L| = 7e-2, 2e-2, 4e-3 at χ = 128, 256,
#   512): only β ≤ 2, with χ = 2048 (and χ = 1024 for the truncation check).
# - B2, B7 (Ly = 3 cylinders, TEBD with 7-site gates): truncation-limited at low T. B2 runs to
#   β = 8 with χ = 256 to show it; B7 only to β = 4, with χ = 512 (its sector, N = 6 at μ = 0, is
#   far above the global ground state: a leak out of it would grow as e^{βΔE}, which the
#   quantum numbers forbid, see src/methods/purification.jl).
# - B9 (Heisenberg chain, L = 32) has no exact reference (cross-method case): the run reports the
#   result with its error estimate, for comparison with the other methods, on their β grid
#   (β ≤ 4, as examples/output/metts_B9.dat). At low T the purified state needs χ ~ χ_GS²
#   (physical and ancilla chains both near the ground state), so the truncation error grows with β
#   at fixed maxdim.
const CASES = Dict(
    "B1" => (Heisenberg(Chain(12)), Canonical(Sz = 0),
        Purification(dbeta = 0.1, cutoff = 1.0e-13, maxdim = 400, verbose = true), BETAS),
    "B4" => (TransverseFieldIsing(Chain(12); hx = 0.5), GrandCanonical(),     # no QNs: dense tensors
        Purification(dbeta = 0.1, cutoff = 1.0e-13, maxdim = 400, verbose = true), BETAS),
    "B2" => (Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0),
        Purification(dbeta = 0.2, cutoff = 1.0e-11, maxdim = 256, verbose = true), BETAS),
    "B5" => (Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4),
        Purification(dbeta = 0.1, cutoff = 1.0e-11, maxdim = 500, verbose = true), BETAS),
    "B6" => (Hubbard(Cylinder(4, 2); U = 4.0), Canonical(Nup = 4, Ndn = 4),
        Purification(dbeta = 0.1, cutoff = 1.0e-10, maxdim = 2048, verbose = true), BETAS[1:4]),
    "B7" => (SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6),
        Purification(dbeta = 0.2, cutoff = 1.0e-11, maxdim = 512, verbose = true), BETAS[1:5]),
    "B9" => (Heisenberg(Chain(32)), Canonical(Sz = 0),
        Purification(dbeta = 0.1, cutoff = 1.0e-12, maxdim = 400, verbose = true), BETAS[1:5]),
)
const ORDER = ["B1", "B4", "B5", "B7", "B2", "B6", "B9"]
const CROSS_METHOD = ("B9",)     # no exact reference

const OUT = mkpath(joinpath(@__DIR__, "output"))

fmt(x) = @sprintf("%.1e", x)

# The exact reference at `betas`: data/reference/<id>.dat (β = 0.05:0.05:16, full precision) if it
# exists and is for this model and ensemble, else ED computed here; `nothing` for the cross-method
# cases. Returns (data, source).
function reference_data(id, model, ens, betas)
    id in CROSS_METHOD && return nothing, "none (cross-method case, too large for ED)"
    path = joinpath(@__DIR__, "..", "data", "reference", "$id.dat")
    if isfile(path)
        ref, _ = read_record(path)
        idx = [findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas) for β in betas]
        same = get(ref.meta, "model", "") == describe(model) && get(ref.meta, "ensemble", "") == describe(ens)
        if same && all(!isnothing, idx)
            out = ThermalData(ref.label, collect(Float64, betas); meta = ref.meta)
            foreach(n -> setcolumn!(out, n, ref[n][idx]), ref.names)
            return out, "data/reference/$id.dat"
        end
        @warn "$path does not match $(describe(model)), $(describe(ens)) at β = $betas; computing ED"
    end
    return simulate(ExactDiag(), model, betas; ensemble = ens), "ED (computed here)"
end

function run_case(id)
    model, ens, method, betas = CASES[id]
    println("\n=== $id: ", describe(model), "  ", describe(ens), "\n", describe(method))
    flush(stdout)
    ted = @elapsed ((ed, refsrc) = reference_data(id, model, ens, betas))
    t = @elapsed cc = convergence_check(method, model, betas; ensemble = ens,
        maxdim_factor = 0.5, cutoff_factor = 100)
    res, fine, loose = cc.result, cc.runs[end], cc.truncation_run
    # the .dat file: result ± estimate next to the reference, then the bookkeeping as comments
    path = joinpath(OUT, "purification_$id.dat")
    write_dat(path, res; reference = ed)
    open(path, "a") do io
        println(io, "# case $id: ", describe(model), ", ", describe(ens))
        println(io, "# runs: dbeta = ", join(res.meta["dbetas"], ", "), " (Richardson), maxdim = ",
            method.maxdim, ", cutoff = ", method.cutoff, ", evolver = ", fine.meta["evolver"],
            " (", fine.meta["evolver_rule"], ")")
        println(io, "# truncation check: maxdim = ", loose.meta["maxdim"], ", cutoff = ", fmt(loose.meta["cutoff"]))
        println(io, "# reference: ", refsrc)
        println(io, "# errors d<col> = ", res.meta["errors"])
        println(io, "# beta: ", join(betas, " "))
        println(io, "# maxlinkdim (dbeta/2 run): ", join(fine.meta["maxlinkdim"], " "))
        println(io, "# truncerr Σε (dbeta/2 run): ", join(fmt.(fine.meta["truncerr"]), " "))
        println(io, "# infidelity estimate ½(Σ√ε)²: ", join(fmt.(fine.meta["infidelity_estimate"]), " "))
        println(io, "# sector leak max <(Q - Q0)^2> (dbeta/2 run): ", join(fmt.(fine.meta["sector_leak"]), " "))
        println(io, "# nsteps (dbeta/2 run): ", join(fine.meta["nsteps"], " "))
        println(io, "# time_s: ", join([@sprintf("dbeta=%g: %.0f", r.meta["dbeta"], r.meta["time_s"]) for r in cc.runs], ", "),
            @sprintf(", truncation check: %.0f, total %.0f, reference %.1f", loose.meta["time_s"], t, ted))
    end
    # the summary block
    open(joinpath(OUT, "purification_benchmarks.txt"), "a") do io
        println(io, "\n== $id  ", describe(model), "  ", describe(ens))
        println(io, "   evolver ", fine.meta["evolver"], " (", fine.meta["evolver_rule"], ")")
        println(io, "   dbeta ", join(res.meta["dbetas"], "/"), " + Richardson; maxdim ", method.maxdim,
            ", cutoff ", method.cutoff, "; truncation check maxdim ", loose.meta["maxdim"], ", cutoff ",
            fmt(loose.meta["cutoff"]))
        @printf(io, "   time: %s; truncation check %.0f s; total %.0f s\n",
            join([@sprintf("dbeta %g %.0f s", r.meta["dbeta"], r.meta["time_s"]) for r in cc.runs], ", "),
            loose.meta["time_s"], t)
        println(io, "   reference: ", refsrc, @sprintf(" (%.1f s)", ted))
        ens isa Canonical && println(io, "   sector leak max ⟨(Q - Q₀)²⟩ over all runs and β: ",
            fmt(maximum(maximum(r.meta["sector_leak"]) for r in [cc.runs; loose])))
        if ed === nothing      # no reference: the result and its error estimate
            println(io, "   Richardson result ± estimate (step + truncation)")
            @printf(io, "   %5s %5s %8s | %24s | %24s | %24s\n", "β", "χ", "Σε", "E/L", "C/L", "lnZ/L")
            for (i, β) in enumerate(betas)
                @printf(io, "   %5.2f %5d %8s |%s\n", β, fine.meta["maxlinkdim"][i], fmt(fine.meta["truncerr"][i]),
                    join([@sprintf(" %13.9f ± %8s |", res[n][i], fmt(errorbars(res, n)[i]))
                          for n in ("energy", "specific_heat", "lnZ")]))
            end
            return
        end
        println(io, "   err = |Richardson - exact|, est = step + truncation estimate, fine = |X(dbeta/2) - exact|")
        @printf(io, "   %5s %5s %8s | %8s %8s %8s | %8s %8s %8s | %8s %8s %8s\n", "β", "χ", "Σε",
            "E err", "E est", "E fine", "C err", "C est", "C fine", "lnZ err", "lnZ est", "lnZ fine")
        for (i, β) in enumerate(betas)
            cols = String[]
            for n in ("energy", "specific_heat", "lnZ")
                push!(cols, join(fmt.([abs(res[n][i] - ed[n][i]), errorbars(res, n)[i],
                    abs(fine[n][i] - ed[n][i])]), " "))
            end
            @printf(io, "   %5.2f %5d %8s | %s | %s | %s\n", β, fine.meta["maxlinkdim"][i],
                fmt(fine.meta["truncerr"][i]), cols...)
        end
        errs = compare(res, ed)
        println(io, "   max |Richardson - exact|:", join([" $n " * fmt(e) for (n, e) in errs]))
        # (+ 1e-12: round-off, e.g. ⟨S^z⟩ = 0 in the sector Sz = 0 has a zero error estimate)
        covered = [all(abs.(res[n] .- ed[n]) .≤ errorbars(res, n) .+ 1.0e-12) for (n, _) in errs]
        println(io, "   estimate covers the actual error: ", all(covered) ? "all columns" :
            join([n for ((n, _), c) in zip(errs, covered) if !c], ", ") * " NOT covered")
    end
    println("$id done in ", round(t; digits = 1), " s")
    flush(stdout)
    return cc, ed
end

for id in (isempty(ARGS) ? ORDER : ARGS)
    haskey(CASES, id) || error("unknown case $id; known: ", join(sort(collect(keys(CASES))), ", "))
    run_case(id)
end

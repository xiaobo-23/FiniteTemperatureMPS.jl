# XTRG, the exponential thermal tensor renormalization group, against exact diagonalization.
#
# XTRG writes ρ(τ) = e^{-τH} as an MPO at a tiny τ (Taylor series, error bound 1e-12) and then
# squares it, ρ(2τ) = ρ(τ)ρ(τ). Each MPO product is compressed to the bond dimension `maxdim`,
# so ten products go from τ ≈ 0.004 to β = 8, without Trotter error. There is one doubling run
# per geometric β grid. See docs/other_methods.md §5 and src/methods/xtrg.jl.
#
# 1. B1: Heisenberg chain L = 12, Sz = 0. Convergence in maxdim (50, 100, 200).
# 2. The same chain on a finer β grid (ratio √2): two interleaved doubling runs.
# 3. B4: transverse-field Ising chain L = 12, hx = 0.5, grand canonical. No charge is
#    conserved, so the MPOs are dense. Convergence in maxdim (16, 32, 64): this gapped chain
#    needs at most 42 states (at cutoff 1e-24) at any β.
# 4. Cylinders, spins and fermions:
#    - B2: Heisenberg 4×3, Sz = 0;
#    - B7: spinless fermions 4×3, V = 2, N = 6 (Jordan–Wigner strings across the cylinder);
#    - the Hubbard 3×2 ladder, U = 4: grand canonical (μ = 0, half filling on average) and
#      canonical Nup = Ndn = 3. The canonical ρ(β) is block sparse with quantum numbers, but its
#      bond dimension at high T is larger than in the grand-canonical ensemble.
#
# Run from the package root, all parts or a selection (B1 grid B4 cylinders); ≈ 25 min on 2 BLAS
# threads, including ≈ 1 min of compilation:
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/xtrg.jl [parts...]
# Output in examples/output/: other_xtrg_<case>.dat, XTRG next to ED, with the cost and the
# convergence data in `# meta` lines at the end.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))

const OUTDIR = mkpath(joinpath(@__DIR__, "output"))
const BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]      # the benchmark grid (DESIGN.md §4): one run
const THERMO = ("energy" => "E", "specific_heat" => "C", "entropy" => "S", "lnZ" => "lnZ")

maxdev(td, ref, n) = maximum(abs.(td[n] .- ref[n]))

# One line per run: max over β of |XTRG - ED| for E, C, S, ln Z (per site) and for the other
# observables; the largest bond dimension, the accumulated discarded weight, the time.
function report(tag, xt, ed)
    obs = [n for n in xt.names if haskey(ed, n) && !(n in first.(THERMO))]
    @printf("%-30s", tag)
    for (n, s) in THERMO
        @printf("  %s %.1e", s, maxdev(xt, ed, n))
    end
    @printf("  obs %.1e  D %4d  Σε %.1e  %6.1f s\n", maximum(n -> maxdev(xt, ed, n), obs; init = 0.0),
        maximum(xt.meta["maxlinkdim"]), maximum(xt.meta["truncerr"]), xt.meta["time_s"])
    flush(stdout)
end

# XTRG next to ED, then the XTRG metadata (cost, bond dimensions, series data) as comment lines
function save(name, xt, ed; extra = Pair{String, Any}[])
    open(joinpath(OUTDIR, "other_xtrg_$name.dat"), "w") do io
        write_dat(io, xt; reference = ed)
        for k in ("time_s", "maxdim", "cutoff", "maxlinkdim", "truncerr", "tau0_used", "ndoublings",
                "series_order", "series_error_bound", "nruns", "elapsed_s")
            println(io, "# meta ", k, " = ", xt.meta[k])
        end
        foreach(((k, v),) -> println(io, "# ", k, " = ", v), extra)
    end
end

function header(title, model, ens)
    println("\n=== ", title, ": ", describe(model), ", ", describe(ens))
    flush(stdout)
end

# 1. B1: convergence in maxdim -------------------------------------------------------------------
function part_B1()
    model, ens = Heisenberg(Chain(12)), Canonical(Sz = 0)
    header("B1", model, ens)
    ed = simulate(ExactDiag(), model, BETAS; ensemble = ens)
    simulate(XTRG(maxdim = 8), model, [0.5]; ensemble = ens)     # compile first: honest timings
    rows = String[]
    xt = nothing
    for D in (50, 100, 200)
        xt = simulate(XTRG(maxdim = D), model, BETAS; ensemble = ens)
        report("xtrg maxdim=$D", xt, ed)
        push!(rows, @sprintf("maxdim %d: %s  time %.1f s", D,
            join([@sprintf("%s %.1e", s, maxdev(xt, ed, n)) for (n, s) in THERMO], " "), xt.meta["time_s"]))
    end
    save("B1", xt, ed; extra = ["convergence (max over β of |XTRG - ED|)" => join(rows, "; ")])
    @printf("ln Z/L at β = 8: XTRG %.10f, ED %.10f\n", xt["lnZ"][end], ed["lnZ"][end])
end

# 2. A finer β grid: β = 0.25·2^{k/2} needs two interleaved runs (τ and τ/√2) ----------------------
function part_grid()
    model, ens = Heisenberg(Chain(12)), Canonical(Sz = 0)
    header("B1 on a √2 grid", model, ens)
    betas = 0.25 .* 2.0 .^ (0:0.5:5)
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    xt = simulate(XTRG(maxdim = 100), model, betas; ensemble = ens)
    report("xtrg maxdim=100, $(length(betas)) β", xt, ed)
    println("runs: ", xt.meta["nruns"], ", τ per β: ", round.(xt.meta["tau0_used"]; sigdigits = 4))
    save("B1_sqrt2grid", xt, ed)
end

# 3. B4: grand canonical, no quantum numbers -------------------------------------------------------
function part_B4()
    model, ens = TransverseFieldIsing(Chain(12); hx = 0.5), GrandCanonical()
    header("B4", model, ens)
    ed = simulate(ExactDiag(), model, BETAS; ensemble = ens)
    simulate(XTRG(maxdim = 8), model, [0.5]; ensemble = ens)     # compile the dense (no QN) case
    xt = nothing
    for D in (16, 32, 64)
        xt = simulate(XTRG(maxdim = D), model, BETAS; ensemble = ens)
        report("xtrg maxdim=$D", xt, ed)
    end
    save("B4", xt, ed)
end

# 4. Cylinders and ladders, spins and fermions -----------------------------------------------------
function part_cylinders()
    for (name, model, ens, Ds) in (
            ("B2", Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0), (100, 200)),
            ("B7", SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6), (100, 200)),
            ("hubbard_ladder3x2_gc", Hubbard(Cylinder(3, 2); U = 4.0), GrandCanonical(), (100, 200)),
            ("hubbard_ladder3x2_n33", Hubbard(Cylinder(3, 2); U = 4.0), Canonical(Nup = 3, Ndn = 3), (100, 200)),
        )
        header(name, model, ens)
        ed = simulate(ExactDiag(), model, BETAS; ensemble = ens)
        simulate(XTRG(maxdim = 8), model, [0.5]; ensemble = ens)     # compile first
        xt = nothing
        for D in Ds
            xt = simulate(XTRG(maxdim = D), model, BETAS; ensemble = ens)
            report("xtrg maxdim=$D", xt, ed)
        end
        save(name, xt, ed)
    end
end

parts = isempty(ARGS) ? ["B1", "grid", "B4", "cylinders"] : ARGS
"B1" in parts && part_B1()
"grid" in parts && part_grid()
"B4" in parts && part_B4()
"cylinders" in parts && part_cylinders()

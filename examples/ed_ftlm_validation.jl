# Validation of FTLM against full ED: are the error bars right, and what do the variants change?
#
# 1. Coverage of the error bars. Six models (spins and fermions, canonical and grand canonical),
#    FTLM with R = 20 random vectors and M = 100 Lanczos steps, 10 seeds each, at
#    β = 0.1 … 8, all columns. z = (FTLM - ED)/σ for every point with σ > 0; if the error bars
#    are right, |z| ≤ 1, 2, 3 for about 68.3, 95.4, 99.7 % of the points and ⟨z²⟩ ≈ 1.
#    (Points with σ = 0, e.g. sz in an Sz sector or β = 0 diagonal observables, must be exact.)
# 2. Variants on the Heisenberg chain L = 14, Sz = 0: the symmetric observable estimator
#    (default) vs the original Jaklič–Prelovšek form, and nexact = 4 (the 4 lowest states of the
#    sector exact): mean |deviation| from ED and mean error bar over the 10 seeds.
# 3. Krylov dimension M = 20 … 150 (Hubbard chain L = 8): the results do not depend on M.
#
# The numbers quoted in src/ed/ftlm.jl come from this script.
#
# Run from the package root (≈ 3 min):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/ed_ftlm_validation.jl
# Output: examples/output/ed_ftlm_validation.dat (coverage per case).

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # the package and write_table
using Statistics

const BETAS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# z-scores (FTLM - ED)/σ of all points with σ > 1e-10; the others must agree with ED.
function zscores(a, ref)
    z = Float64[]
    for n in ref.names, i in eachindex(ref.betas)
        σ, d = a.errors[n][i], a[n][i] - ref[n][i]
        if σ > 1.0e-10
            push!(z, d / σ)
        elseif abs(d) > 1.0e-9
            println("   !! $n at β = $(ref.betas[i]): zero error bar but deviation $d")
        end
    end
    return z
end

# --- 1. coverage ---------------------------------------------------------------------------------
# (name, model, ensemble, fulldim): fulldim = 0 samples every block; 100 diagonalizes the small
# blocks of the grand-canonical Heisenberg chain exactly (mixed exact/stochastic blocks)
cases = [
    ("Heisenberg Chain(14) Sz=0", Heisenberg(Chain(14)), Canonical(Sz = 0), 0),
    ("J1J2 Cylinder(4,3) Sz=0", Heisenberg(Cylinder(4, 3); J2 = 0.5), Canonical(Sz = 0), 0),
    ("Hubbard Chain(8) U=4 4/4", Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4), 0),
    ("Spinless Cyl(4,3) V=2 N=6", SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6), 0),
    ("TFIM Chain(12) hx=0.5 GC", TransverseFieldIsing(Chain(12); hx = 0.5), GrandCanonical(), 0),
    ("Heisenberg Chain(12) GC", Heisenberg(Chain(12)), GrandCanonical(), 100),
]
println("== 1. coverage of the error bars (R = 20, M = 100, seeds 1-10, β = $(BETAS))")
@printf("%-28s %6s %7s %7s %7s %7s %6s\n", "case", "points", "≤1σ", "≤2σ", "≤3σ", "⟨z²⟩", "max|z|")
rows = NTuple{6, Float64}[]
allz = Float64[]
for (name, m, e, fd) in cases
    t0 = time()
    ref = simulate(ExactDiag(), m, BETAS; ensemble = e)
    zs = Float64[]
    for seed in 1:10
        append!(zs, zscores(simulate(FTLM(nvectors = 20, krylovdim = 100, fulldim = fd, seed = seed), m, BETAS; ensemble = e), ref))
    end
    append!(allz, zs)
    push!(rows, (length(zs), mean(abs.(zs) .≤ 1), mean(abs.(zs) .≤ 2), mean(abs.(zs) .≤ 3), mean(zs .^ 2), maximum(abs, zs)))
    @printf("%-28s %6d %7.3f %7.3f %7.3f %7.2f %6.2f  (%.0f s)\n", name, rows[end]..., time() - t0)
    flush(stdout)
end
push!(rows, (length(allz), mean(abs.(allz) .≤ 1), mean(abs.(allz) .≤ 2), mean(abs.(allz) .≤ 3), mean(allz .^ 2), maximum(abs, allz)))
@printf("%-28s %6d %7.3f %7.3f %7.3f %7.2f %6.2f\n", "all", rows[end]...)
println("Gaussian:                           0.683   0.954   0.997    1.00")
println("The points of one run share the random vectors, so the fractions per case scatter by a few %;")
println("the error bars are slightly small for the smallest sector (spinless N = 6: 924 states) and")
println("at low T, where a few states carry the weight (see part 2).")
file = write_table(joinpath(@__DIR__, "output", "ed_ftlm_validation.dat"),
    ["case", "points", "within_1sigma", "within_2sigma", "within_3sigma", "mean_z2", "max_abs_z"],
    [collect(1:length(rows)), [[r[k] for r in rows] for k in 1:6]...];
    comments = ["FTLM error-bar coverage vs full ED (examples/ed_ftlm_validation.jl): R = 20, M = 100, seeds 1-10, beta = $(BETAS)";
        ["case $i: $(c[1])" for (i, c) in enumerate(cases)]; "case $(length(rows)): all cases"])
println("-> ", relpath(file, normpath(joinpath(@__DIR__, ".."))))

# --- 2. variants -------------------------------------------------------------------------------
println("\n== 2. variants, Heisenberg Chain(14) Sz=0, R = 20, 10 seeds: mean |FTLM - ED| (mean σ)")
m, e = Heisenberg(Chain(14)), Canonical(Sz = 0)
ref = simulate(ExactDiag(), m, BETAS; ensemble = e)
columns = ("energy", "szsz_nn", "specific_heat", "entropy", "lnZ")
for (label, kw) in [("symmetric (default)", (;)), ("original (Jaklič–Prelovšek)", (symmetric = false,)),
        ("nexact = 4", (nexact = 4,))]
    dev = Dict(n => zeros(length(BETAS)) for n in columns)
    sig = Dict(n => zeros(length(BETAS)) for n in columns)
    for seed in 1:10
        a = simulate(FTLM(; nvectors = 20, krylovdim = 100, fulldim = 0, seed, kw...), m, BETAS; ensemble = e)
        for n in columns
            dev[n] .+= abs.(a[n] .- ref[n]) ./ 10
            sig[n] .+= a.errors[n] ./ 10
        end
    end
    println(label)
    for n in columns
        print("   ", rpad(n, 14))
        foreach(i -> @printf(" β=%-4g %.1e (%.1e)", BETAS[i], dev[n][i], sig[n][i]), (1, 4, 6, 7))
        println()
    end
    flush(stdout)
end
println("The symmetric form makes observables (szsz_nn) exact as T → 0; nexact = 4 also fixes lnZ and")
println("the entropy, whose error otherwise stays ~ √(2/R)/L at low T.")

# --- 3. Krylov dimension ------------------------------------------------------------------------
println("\n== 3. krylovdim, Hubbard Chain(8) U=4 Nup=Ndn=4, R = 20, seed 1: max over β of |FTLM - ED|")
m, e = Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4)
ref = simulate(ExactDiag(), m, BETAS; ensemble = e)
runs = [(M, simulate(FTLM(nvectors = 20, krylovdim = M, fulldim = 0, seed = 1), m, BETAS; ensemble = e)) for M in (20, 40, 60, 100, 150)]
for (M, a) in runs
    @printf("M = %3d  energy %.1e  docc %.1e  C %.1e  S %.1e   change vs M = 150: %.1e\n", M,
        (maximum(abs, a[n] - ref[n]) for n in ("energy", "docc", "specific_heat", "entropy"))...,
        maximum(maximum(abs, a[n] - runs[end][2][n]) for n in ref.names))
end
println("The deviations are statistical (same random vectors for every M); M ≥ 40 is converged.")
@printf("\nmaxrss %.2f GB\n", Sys.maxrss() / 2^30)

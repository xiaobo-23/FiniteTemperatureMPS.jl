# The finite-temperature Lanczos method (FTLM): validation against full ED, then systems beyond
# full ED.
#
# FTLM (src/ed/ftlm.jl) replaces the trace over all states of a symmetry sector by an average over
# R random vectors and evaluates e^{-βH} in the Krylov space of M Lanczos steps from each vector.
# Its cost is R·M sparse matrix-vector products and memory M + 1 vectors, instead of the D³ time
# and D² memory of full ED; its error is statistical (∝ 1/√R, error bars from a jackknife over
# the vectors) and grows at low T, where few states carry the weight; `nexact = K` treats the K
# lowest states of each sector exactly and removes most of that low-T error.
#
# Parts:
#   B3       J1-J2 Heisenberg 4×4 cylinder (J2 = 0.5), Sz = 0 (12 870 states): FTLM with R = 20
#            vectors, without and with nexact = 4, against the full ED of data/reference/B3.dat
#            (deviations in units of the error bar, coverage of the error bars).         ~15 s
#   chain    Heisenberg chain L = 20, Sz = 0 (184 756 states, beyond dense ED): FTLM, the
#            Lanczos ground state, and the finite-size trend L = 12 (ED), 16, 20.          ~1 min
#   hubbard  Hubbard 4×3 cylinder, U = 4, half filling Nup = Ndn = 6 (853 776 states): FTLM
#            with R = 10, M = 60, nexact = 1, checked against the exact β = 0 values.
#            ~1.5 min, 2.3 GB
#
# Run from the package root, all parts or a selection (B3 chain hubbard); the times above are
# with 2 BLAS threads, plus ≈ 30 s to load and compile; B3 and chain together need 1.4 GB:
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/ed_ftlm.jl [parts...]
# Output (write_dat tables, columns `<name>_FTLM` and error bars `d<name>_FTLM`, B3 also with the
# ED columns): examples/output/ed_ftlm_B3.dat, ed_ftlm_B3_nexact.dat, ed_ftlm_chain_L20.dat,
# ed_ftlm_hubbard_4x3.dat.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # the package and read_record, coverage

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUTDIR = mkpath(joinpath(@__DIR__, "output"))

# Rows "β  value ± error  [reference]" for a few columns.
function print_table(td, names; ref = nothing)
    @printf("%6s", "β")
    for n in names
        @printf(" %24s", n * " (FTLM)")
        ref === nothing || @printf(" %12s", "ED")
    end
    println()
    for (i, β) in enumerate(td.betas)
        @printf("%6.2f", β)
        for n in names
            @printf(" %13.8f ± %.1e", td[n][i], td.errors[n][i])
            ref === nothing || @printf(" %12.8f", ref[n][findfirst(b -> isapprox(b, β; atol = 1.0e-10), ref.betas)])
        end
        println()
    end
    return flush(stdout)
end

# --- B3: FTLM against full ED ------------------------------------------------------------------
function part_B3()
    println("\n== B3: J1-J2 Heisenberg 4x4 cylinder, Sz = 0: FTLM vs full ED")
    path = joinpath(ROOT, "data", "reference", "B3.dat")
    isfile(path) || error("$path is missing: run examples/ed_reference_data.jl B3 first")
    ref, _ = read_record(path)
    m, ens = Heisenberg(Cylinder(4, 4); J2 = 0.5), Canonical(Sz = 0)
    betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for (tag, method) in (("B3", FTLM(nvectors = 20, seed = 1)), ("B3_nexact", FTLM(nvectors = 20, seed = 1, nexact = 4)))
        td = simulate(method, m, betas; ensemble = ens)
        file = write_dat(joinpath(OUTDIR, "ed_ftlm_$tag.dat"), td; reference = ref)
        println("\n", td.meta["method"], ": ", round(td.meta["time_s"]; digits = 1), " s -> ", relpath(file, ROOT))
        print_table(td, ["energy", "specific_heat", "entropy"]; ref)
        cov = [coverage(td, ref, k) for k in 1:3]
        @printf("coverage of the error bars (%d points): %.0f %% within 1σ, %.0f %% within 2σ, %.0f %% within 3σ\n",
            cov[1][2], 100cov[1][1], 100cov[2][1], 100cov[3][1])
        flush(stdout)
    end
    println("""
    Without nexact the error of ln Z and S stays ~ √(2/R)/L as T → 0 (the weight of the ground state
    in each random vector fluctuates); with the 4 lowest states exact it drops by orders of
    magnitude at β = 8, and the error bars still cover the exact values.""")
    return nothing
end

# --- Heisenberg chain L = 20: beyond full ED ------------------------------------------------------
function part_chain()
    println("\n== Heisenberg chain, Sz = 0: L = 12 (ED), 16 and 20 (FTLM)")
    betas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    gs = lanczos_ground_state(HeisenbergChain(L = 20), Canonical(Sz = 0))
    @printf("L = 20 Lanczos ground state: E0 = %.10f (E0/L = %.10f), residual %.1e, %d matvecs\n",
        gs.energy, gs.energy / 20, gs.residual, gs.matvecs)
    res = Dict{Int, ThermalData}()
    res[12] = simulate(ExactDiag(), HeisenbergChain(L = 12), betas; ensemble = Canonical(Sz = 0))
    for L in (16, 20)
        res[L] = simulate(FTLM(nvectors = 20, krylovdim = 100, nexact = 1, seed = 5, verbose = L == 20),
            HeisenbergChain(L = L), betas; ensemble = Canonical(Sz = 0))
        @printf("L = %d: %d states, %.1f s\n", L, res[L].meta["nstates"], res[L].meta["time_s"])
        flush(stdout)
    end
    file = write_dat(joinpath(OUTDIR, "ed_ftlm_chain_L20.dat"), res[20])
    println("-> ", relpath(file, ROOT), "\n")
    print_table(res[20], ["energy", "specific_heat", "entropy"])
    println("\nfinite-size trend of E/L and C/L (L = 12 exact; error bars of FTLM in parentheses):")
    @printf("%6s %12s %22s %22s %10s %18s %18s\n", "β", "E/L L=12", "E/L L=16", "E/L L=20", "C/L L=12", "C/L L=16", "C/L L=20")
    for (i, β) in enumerate(betas)
        @printf("%6.2f %12.8f %13.8f(%.0e) %13.8f(%.0e) %10.6f %10.6f(%.0e) %10.6f(%.0e)\n", β,
            res[12]["energy"][i], res[16]["energy"][i], res[16].errors["energy"][i], res[20]["energy"][i],
            res[20].errors["energy"][i], res[12]["specific_heat"][i], res[16]["specific_heat"][i],
            res[16].errors["specific_heat"][i], res[20]["specific_heat"][i], res[20].errors["specific_heat"][i])
    end
    println("At high T, E/L differs by O(1/L) terms: the fixed Sz = 0 alone gives E/L = -1/(4L) at β = 0")
    println("(⟨SᶻᵢSᶻⱼ⟩ = -1/(4(L-1)) in the sector), plus the open ends; at low T the finite-size gap")
    println("(∝ 1/L) suppresses C/L, less so for larger L.")
    return flush(stdout)
end

# --- Hubbard 4×3 cylinder at half filling: beyond full ED ----------------------------------------
function part_hubbard()
    println("\n== Hubbard 4x3 cylinder, U = 4, Nup = Ndn = 6 (half filling)")
    m, ens = Hubbard(Cylinder(4, 3); U = 4.0), Canonical(Nup = 6, Ndn = 6)
    betas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    td = simulate(FTLM(nvectors = 10, krylovdim = 60, nexact = 1, seed = 3, verbose = true), m, betas; ensemble = ens)
    D = td.meta["nstates"]
    @printf("%d states, %.1f s, E0 = %.10f (Lanczos, exact)\n", D, td.meta["time_s"], td.meta["E0"])
    file = write_dat(joinpath(OUTDIR, "ed_ftlm_hubbard_4x3.dat"), td)
    println("-> ", relpath(file, ROOT), "\n")
    print_table(td, ["energy", "docc", "specific_heat", "entropy"])
    # β = 0: every state equally likely; ⟨n↑n↓⟩ = (6/12)² since the two species are independent
    @printf("\nβ = 0 checks: docc %.12f (exact 0.25), S/L %.12f (exact ln(%d)/12 = %.12f)\n",
        td["docc"][1], td["entropy"][1], D, log(D) / 12)
    println("(β = 0: for ±1 random vectors diagonal observables and S are exact; projecting out the exact")
    println(" ground state (nexact = 1) changes this only by O(1/D).)")
    return flush(stdout)
end

const PARTS = ("B3" => part_B3, "chain" => part_chain, "hubbard" => part_hubbard)
for (name, f) in PARTS
    isempty(ARGS) || name in ARGS || continue
    f()
end
@printf("\nmaxrss %.2f GB\n", Sys.maxrss() / 2^30)

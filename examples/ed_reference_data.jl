# Reference data for the benchmark cases of DESIGN.md §4: data/reference/<id>.dat.
#
# How each case is computed (details and accuracies: data/reference/README.md):
#
#   B1, B2, B5, B6, B7  full ED of the sector (`ExactDiag`), checked against the independent bit
#                       ED (`BitED`, all columns, all β)
#   B3                  full ED of the Sz = 0 sector (12 870 states, one dense block: 8 minutes
#                       and 3.9 GB), checked element-wise against the bit-ED matrices (H and the
#                       observables) and against FTLM (error bars)
#   B4                  full ED (4096 states), checked against `BitED` and against the exact
#                       free-fermion (Jordan–Wigner) solution of the open TFIM chain
#   B8, B8c             U = 0 Hubbard model on 32 sites: free fermions (`free_fermion_reference`,
#                       all columns), grand canonical and Nup = Ndn = 16, checked against
#                       `free_fermion_thermodynamics`
#   W1, W2              width family (Heisenberg on 6 × Ly, Sz = 0; benchmarks/cases.jl): full
#                       ED (20 and 924 states), checked against `BitED`
#   W3, W4              6 × 3 and 6 × 4 cylinders (48 620 and 2 704 156 states, too large for
#                       full ED): FTLM with error bars (`FTLM_RUNS` below; the record is run A),
#                       checked against the exact β = 0 limits (ln Z = ln D, ⟨H⟩ = Tr H / D), an
#                       independent run B (other seed and `nexact`) and a larger Krylov dimension;
#                       W3 also against the identity ss_nn = energy·L/N_bonds, which W4 uses to
#                       obtain ss_nn without the 1 GB ss_nn matrix (and sz = 0 exactly in Sz = 0)
#
# The β grid is 0.05, 0.10, …, 16.0 (320 values, containing the benchmark grid 0.25, 0.5, 1, 2,
# 4, 8): ED and free fermions cost the same for any number of β values (FTLM nearly so), and the
# dense grid gives smooth curves and a reference for every β = k · 0.05 that an MPS method may
# produce. Runtimes (2 BLAS threads, shared machine): B1–B8 ≈ 12 min (B3 8 min), W1 + W2
# 0.5 min, W3 26 min (1.4 GB), W4 51 min (5.0 GB).
#
# Each file is a *record* (scripts/datfiles.jl): the `write_dat` table, then the metadata as
# TOML in `# meta` comment lines (model, ensemble, method, checks, timings, …) and the columns at
# full precision in `# data` lines. Read it back with `read_record(path)` (scripts/datfiles.jl).
#
# Run from the package root, all cases or a selection such as `B1 B5` (run times above):
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. examples/ed_reference_data.jl [cases...]
# Output: data/reference/<id>.dat.

include(joinpath(@__DIR__, "..", "scripts", "load.jl"))     # + write_record, read_record
using FiniteTemperatureMPS: EDBasis, operator_matrix

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUTDIR = joinpath(ROOT, "data", "reference")
const BETAS = round.(0.05 .* (1:320); digits = 10)
const BENCHMARK_BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# The cases of DESIGN.md §4 (ids as in benchmarks/cases.jl; B9 has no exact reference).
const CASES = [
    (id = "B1", title = "Heisenberg chain L=12, Sz=0", kind = :ED,
        model = Heisenberg(Chain(12)), ensemble = Canonical(Sz = 0)),
    (id = "B2", title = "Heisenberg 4x3 cylinder, Sz=0", kind = :ED,
        model = Heisenberg(Cylinder(4, 3)), ensemble = Canonical(Sz = 0)),
    (id = "B3", title = "J1-J2 Heisenberg (J2=0.5) 4x4 cylinder, Sz=0", kind = :ED_large,
        model = Heisenberg(Cylinder(4, 4); J2 = 0.5), ensemble = Canonical(Sz = 0)),
    (id = "B4", title = "transverse-field Ising chain L=12, hx=0.5", kind = :ED,
        model = TransverseFieldIsing(Chain(12); hx = 0.5), ensemble = GrandCanonical()),
    (id = "B5", title = "Hubbard chain L=8, U=4, Nup=Ndn=4", kind = :ED,
        model = Hubbard(Chain(8); U = 4.0), ensemble = Canonical(Nup = 4, Ndn = 4)),
    (id = "B6", title = "Hubbard 4x2 ladder, U=4, Nup=Ndn=4", kind = :ED,
        model = Hubbard(Cylinder(4, 2); U = 4.0), ensemble = Canonical(Nup = 4, Ndn = 4)),
    (id = "B7", title = "spinless fermions 4x3 cylinder, V=2, N=6", kind = :ED,
        model = SpinlessFermions(Cylinder(4, 3); V = 2.0), ensemble = Canonical(N = 6)),
    (id = "B8", title = "free Hubbard (U=0) 8x4 cylinder, grand canonical", kind = :free_fermions,
        model = Hubbard(Cylinder(8, 4); U = 0.0), ensemble = GrandCanonical()),
    (id = "B8c", title = "free Hubbard (U=0) 8x4 cylinder, Nup=Ndn=16", kind = :free_fermions,
        model = Hubbard(Cylinder(8, 4); U = 0.0), ensemble = Canonical(Nup = 16, Ndn = 16)),
    # width family of the width-scaling figure (benchmarks/cases.jl): Heisenberg on 6 × Ly
    (id = "W1", title = "Heisenberg 6x1 chain, Sz=0", kind = :ED,
        model = Heisenberg(Chain(6)), ensemble = Canonical(Sz = 0)),
    (id = "W2", title = "Heisenberg 6x2 ladder, Sz=0", kind = :ED,
        model = Heisenberg(Cylinder(6, 2)), ensemble = Canonical(Sz = 0)),
    (id = "W3", title = "Heisenberg 6x3 cylinder, Sz=0", kind = :FTLM,
        model = Heisenberg(Cylinder(6, 3)), ensemble = Canonical(Sz = 0)),
    (id = "W4", title = "Heisenberg 6x4 cylinder, Sz=0", kind = :FTLM,
        model = Heisenberg(Cylinder(6, 4)), ensemble = Canonical(Sz = 0)),
]

# FTLM runs of the :FTLM cases: A is written to the file, B (other seed and `nexact`) is an
# independent check; `krylov` = (M, M′): the Krylov truncation is checked by repeating
# `nkrylov` random vectors (nexact = 0) with M′ Lanczos steps. Measured cost (2 BLAS threads,
# loaded machine): W3 0.6 s per random vector (M = 100), 8 exact states in 4 s; W4 12 s per
# vector (M = 60), 4 exact states in 99 s. Memory of W4: H 1.0 GB, Krylov vectors 1.3 GB
# (2.2 GB for M′ = 100), scratch 0.5 GB; peak RSS 4.6 GB in runs A and B, 5.0 GB in the M′ = 100
# Krylov check. (M = 40 is converged to 3e-10 in W3 for all β ≤ 16, so M = 60 is ample for W4,
# whose spectrum is ≈ 1.4× wider; the check gives 4e-13.)
const FTLM_RUNS = Dict(
    "W3" => (A = FTLM(nvectors = 2000, krylovdim = 100, nexact = 8, seed = 3001, fulldim = 0, verbose = true),
        B = FTLM(nvectors = 500, krylovdim = 100, nexact = 4, seed = 3002, fulldim = 0, verbose = true),
        krylov = (100, 150), nkrylov = 6),
    "W4" => (A = FTLM(nvectors = 200, krylovdim = 60, nexact = 4, seed = 4001, fulldim = 0, verbose = true),
        B = FTLM(nvectors = 30, krylovdim = 60, nexact = 1, seed = 4002, fulldim = 0, verbose = true),
        krylov = (60, 100), nkrylov = 2),
)
# β values at which the relative FTLM errors are stored in the metadata (ftlm_relerr_<column>).
const RELERR_BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

# E/L of B5 quoted in DESIGN.md §4.
const B5_KNOWN = ([0.5, 1.0, 2.0, 4.0, 8.0], [-0.87527533, -1.23757272, -1.43022902, -1.50715391, -1.52606740])

"Largest |a[n] - b[n]| over the columns common to both and all β."
maxdev(a, b) = maximum(maximum(abs, a[n] .- b[n]) for n in a.names if haskey(b, n))

"Largest element-wise difference between the bit-ED matrices and `operator_matrix` (H and the
default observables) over all blocks of the ensemble."
function matrix_check(model, ensemble)
    st, L = sitetype(model), nsites(model)
    obs = default_observables(model)
    dev = 0.0
    for b in bit_blocks(model, ensemble)
        eb = EDBasis(st, [bit_config(b, s) for s in b.states])
        dev = max(dev, maximum(abs, bit_hamiltonian(model, b) - operator_matrix(hamiltonian_terms(model), eb; strict = true); init = 0.0))
        for o in obs
            A = bit_matrix(bit_operator(o.terms, st, L), b)
            dev = max(dev, maximum(abs, A - operator_matrix(o.terms, eb); init = 0.0))
        end
    end
    return dev
end

# --- FTLM references (W3, W4) -----------------------------------------------------------------

describe_ftlm(f::FTLM) = "FTLM(nvectors = $(f.nvectors), krylovdim = $(f.krylovdim), nexact = $(f.nexact), seed = $(f.seed))"

"Tr H / D in the block `b`: the mean diagonal element of the bit operator `op` (⟨H⟩ at β = 0)."
function mean_diagonal(op::BitOperator, b::BitBasis)
    s = 0.0
    for x in b.states
        d = op.constant
        for (mask, c) in op.diagonal
            (x & mask) == mask && (d += c)
        end
        s += real(d)
    end
    return s / length(b)
end

"z-scores (a - b)/√(σa² + σb²) of the columns common to `a` and `b`, at all β or at `betas`."
function zscores(a, b; betas = a.betas)
    z = Float64[]
    for n in a.names, β in betas
        haskey(b, n) || continue
        i, j = findfirst(≈(β), a.betas), findfirst(≈(β), b.betas)
        σ = hypot(errorbars(a, n)[i], errorbars(b, n)[j])
        σ > 1.0e-12 && push!(z, (a[n][i] - b[n][j]) / σ)
    end
    return z
end

"""The record of an FTLM run on [0; BETAS]: β = 0 dropped (it only serves the checks), standard
column order. Columns that were not sampled (W4) are exact: `sz` = 0 in the sector Sz = 0, and
`ss_nn` = energy · L / N_bonds since H = Σ_nn S_i·S_j (J = 1)."""
function ftlm_record(a, m)
    L, nb = nsites(m), length(lattice_bonds(m.lattice, :nn))
    keep = 2:length(a.betas)
    td = ThermalData("FTLM", a.betas[keep]; meta = a.meta)
    delete!(td.meta, "tau_int")                       # = 1/2 for every β: independent vectors
    for n in [[o.name for o in measurement_list(m, default_observables(m))]; ["specific_heat", "entropy", "lnZ"]]
        if haskey(a, n)
            setcolumn!(td, n, a[n][keep]; errors = errorbars(a, n)[keep])
        elseif n == "sz"
            setcolumn!(td, n, zeros(length(keep)); errors = zeros(length(keep)))
        elseif n == "ss_nn"
            setcolumn!(td, n, a["energy"][keep] .* (L / nb); errors = errorbars(a, "energy")[keep] .* (L / nb))
        else
            error("ftlm_record: column $n was not computed")
        end
    end
    return td
end

"""FTLM reference of a case too large for full ED (written for the nn Heisenberg model with
J = Δ = 1, h = J2 = 0: the width family). Returns (td, checks, accuracy)."""
function compute_ftlm(case)
    m, ens = case.model, case.ensemble
    (m isa Heisenberg && m.J == 1 && m.Delta == 1 && m.h == 0 && m.J2 == 0) ||
        error("compute_ftlm assumes the nn Heisenberg model with J = Δ = 1 (β = 0 energy, ss_nn identity)")
    runs = FTLM_RUNS[case.id]
    L, nb = nsites(m), length(lattice_bonds(m.lattice, :nn))
    # W4: sample only szsz_nn (diagonal); sz and ss_nn follow exactly (see ftlm_record)
    sampled = case.id == "W4" ? filter(o -> o.name == "szsz_nn", default_observables(m)) : default_observables(m)
    ftlm(f; observables = sampled) = (GC.gc(); simulate(f, m, [0.0; BETAS]; ensemble = ens, observables))
    checks = Dict{String, Any}()

    a = ftlm(runs.A)
    td = ftlm_record(a, m)

    # β = 0: Z = D and ⟨H⟩ = Tr H / D exactly; Tr H / D = -J N_bonds / (4 (L - 1)) since
    # ⟨S^z_i S^z_j⟩ = -1/(4(L - 1)) (i ≠ j) when all states of Sz = 0 are equally likely
    trH = mean_diagonal(bit_operator(m), only(bit_blocks(m, ens))) / L
    checks["check_trH_formula_dev"] = trH + nb / (4 * (L - 1)) / L
    checks["check_beta0_lnZ_dev"] = a["lnZ"][1] - log(a.meta["nstates"]) / L
    checks["check_beta0_lnZ_err"] = errorbars(a, "lnZ")[1]
    checks["check_beta0_energy_dev"] = a["energy"][1] - trH
    checks["check_beta0_energy_err"] = errorbars(a, "energy")[1]

    # an independent run: other random vectors, other number of exact states
    t0 = time()
    b = ftlm(runs.B)
    zall, zsel = zscores(a, b), zscores(a, b; betas = RELERR_BETAS)
    checks["check_independent_run"] = describe_ftlm(runs.B) * ", $(length(zall)) points (columns × β, β = 0:0.05:16): " *
        @sprintf("%.1f %% within 2σ (σ² = σ_A² + σ_B²), max |z| = %.2f; at β = 0.25, 0.5, 1, 2, 4, 8, 16: max |z| = %.2f",
        100 * count(x -> abs(x) ≤ 2, zall) / length(zall), maximum(abs, zall), maximum(abs, zsel))
    checks["check_independent_run_maxz"] = maximum(abs, zall)
    checks["check_independent_run_time_s"] = round(time() - t0; digits = 1)

    if case.id == "W4"
        checks["columns_not_sampled"] = "sz = 0 (exact in the sector Sz = 0); ss_nn = energy·L/N_bonds " *
            "(exact for H = Σ_nn S_i·S_j; W3 samples both and checks this to roundoff)"
    else
        checks["check_ss_nn_identity_maxdev"] = maximum(abs, td["ss_nn"] .- td["energy"] .* (L / nb))
    end
    # Krylov truncation: the same random vectors with M and M′ Lanczos steps (nexact = 0, where
    # the truncation matters most: the low states are not computed exactly)
    M1, M2 = runs.krylov
    k1, k2 = (ftlm(FTLM(nvectors = runs.nkrylov, krylovdim = M, seed = 7, fulldim = 0)) for M in (M1, M2))
    dk = maxdev(k1, k2)
    checks["check_krylov_M$(M1)_vs_M$(M2)_maxdev"] = dk
    krylov = @sprintf("M = %d (M = %d changes all columns by < %.0e)", M1, M2, 10.0^ceil(log10(max(dk, 1.0e-16))))
    checks["maxrss_GB"] = round(Sys.maxrss() / 2^30; digits = 2)

    # relative statistical errors per β, and their maxima over β ≤ 4
    k = [findfirst(≈(β), td.betas) for β in RELERR_BETAS]
    checks["ftlm_relerr_betas"] = RELERR_BETAS
    for n in ("energy", "ss_nn", "szsz_nn", "specific_heat", "entropy", "lnZ")
        checks["ftlm_relerr_" * n] = [round(errorbars(td, n)[i] / abs(td[n][i]); sigdigits = 2) for i in k]
    end
    low = findall(≤(4), td.betas)
    maxrel(n) = maximum(errorbars(td, n)[low] ./ abs.(td[n][low]))
    accuracy = "$(describe_ftlm(runs.A)); statistical errors (1σ, jackknife over the random vectors) " *
        "in the columns d<name>_FTLM; relative, max over β ≤ 4: " *
        @sprintf("energy %.1e, ss_nn %.1e, szsz_nn %.1e, lnZ %.1e, entropy %.1e, specific_heat %.1e",
        maxrel("energy"), maxrel("ss_nn"), maxrel("szsz_nn"), maxrel("lnZ"), maxrel("entropy"), maxrel("specific_heat")) *
        " (per β: ftlm_relerr_*); Krylov dimension $krylov"
    return td, checks, accuracy
end

function compute(case)
    case.kind == :FTLM && return compute_ftlm(case)
    m, ens = case.model, case.ensemble
    checks = Dict{String, Any}()
    if case.kind == :free_fermions
        td = free_fermion_reference(m, BETAS; ensemble = ens)
        ff = free_fermion_thermodynamics(m, BETAS; ensemble = ens)
        checks["check_free_fermion_thermodynamics_maxdev"] = maxdev(ff, td)
        accuracy = "exact up to roundoff (free fermions; checks ≤ 1e-12)"
    elseif case.kind == :ED
        td = simulate(ExactDiag(), m, BETAS; ensemble = ens)
        checks["check_bitED_maxdev"] = maxdev(simulate(BitED(), m, BETAS; ensemble = ens), td)
        if m isa TransverseFieldIsing
            checks["check_tfim_free_fermions_maxdev"] = maxdev(tfim_free_fermion_thermodynamics(m, BETAS), td)
        end
        accuracy = "exact up to roundoff (full ED; checks ≤ 1e-12)"
    else                                          # :ED_large: one dense block of 12 870 states
        checks["check_matrices_bitED_maxdev"] = matrix_check(m, ens)
        td = simulate(ExactDiag(maxblock = 13_000), m, BETAS; ensemble = ens)
        fl = simulate(FTLM(nvectors = 50, krylovdim = 100, seed = 2024), m, BENCHMARK_BETAS; ensemble = ens)
        z = [(fl[n][i] - td[n][findfirst(≈(β), td.betas)]) / fl.errors[n][i]
             for n in fl.names for (i, β) in enumerate(fl.betas) if fl.errors[n][i] > 1.0e-10]
        checks["check_FTLM"] = "FTLM(nvectors = 50, krylovdim = 100, seed = 2024) at β = 0.25…8: " *
            "$(count(x -> abs(x) ≤ 2, z))/$(length(z)) points within 2σ, max |dev|/σ = $(round(maximum(abs, z); digits = 2))"
        accuracy = "exact up to roundoff (full ED of the Sz = 0 block; checks ≤ 1e-12)"
    end
    if case.id == "B5"
        k = [findfirst(≈(β), td.betas) for β in B5_KNOWN[1]]
        checks["check_DESIGN_values_maxdev"] = maximum(abs, td["energy"][k] .- B5_KNOWN[2])
    end
    return td, checks, accuracy
end

function main(ids)
    mkpath(OUTDIR)
    for case in CASES
        isempty(ids) || case.id in ids || continue
        t0 = time()
        println("== ", case.id, ": ", case.title); flush(stdout)
        td, checks, accuracy = compute(case)
        meta = Dict{String, Any}(
            "case" => case.id, "case_title" => case.title, "reference_kind" => string(case.kind),
            "accuracy" => accuracy, "betas_grid" => "0.05:0.05:16 (320 values)",
            "generated_by" => "examples/ed_reference_data.jl", "generated_on" => Libc.strftime("%Y-%m-%d", time()),
            "julia_version" => string(VERSION), "wall_s" => round(time() - t0; digits = 1))
        merge!(meta, checks)
        path = write_record(joinpath(OUTDIR, case.id * ".dat"), td; meta)
        for (k, v) in sort!(collect(checks); by = first)
            println("   ", k, " = ", v isa Real ? @sprintf("%.1e", v) : v)
        end
        @printf("   wrote %s (%.1f s, maxrss %.2f GB)\n", relpath(path, ROOT), time() - t0, Sys.maxrss() / 2^30)
        flush(stdout)
    end
    return nothing
end

main(ARGS)

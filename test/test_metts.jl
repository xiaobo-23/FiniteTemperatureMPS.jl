# Tests of METTS (src/methods/metts.jl and src/methods/metts/*.jl):
#   1. the collapse: Born frequencies in single-site, rotated and two-site bases (QN and non-QN
#      sites, spins and fermions), basis matrices and collapse cycles;
#   2. the METTS identity Σᵢ P(i)⟨φᵢ|O|φᵢ⟩ = ⟨O⟩ by exact enumeration in rotated product bases
#      (fermions: parity-mixing bases; also periodic chains), with TEBD, SwapTEBD and TDVP, and
#      the dβ² scaling of the time-step bias of this average (TEBD, SwapTEBD);
#   3. Markov chains against exact diagonalization: chains, a ladder and a small cylinder; spin and
#      fermion models; grand-canonical, canonical and partial-sector ensembles; TEBD, SwapTEBD
#      and TDVP (canonical ladders and cylinders: examples/metts_ladder.jl, metts_cylinder.jl and
#      metts_benchmarks.jl, which take longer).
#      Every (β, column) point must satisfy |METTS - ED| < 4σ + (Trotter tolerance), and at least
#      80% of all points must be within 2σ (95% expected for exact Gaussian error bars);
#   4. the convergence diagnostics (R̂, effective sample size, warnings), reproducibility, `meta`,
#      the evolver rule, input checks, and `entropy_from_energy`.
# All random numbers come from fixed seeds. Run alone:
#     julia --project=. test/test_metts.jl
# (`markov_estimate`, which gives the error bars, is tested in test_core.jl.)

include(joinpath(@__DIR__, "common.jl"))
using Statistics: mean, std, var

const FTM = FiniteTemperatureMPS

quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

# basis state `config` of `basis` as a dense vector, site 1 slowest (as `dense_vector`)
function dense_basis_vector(basis, sites, config)
    blocks = collapse_blocks(basis, length(sites))
    return reduce(kron, [basis_matrix(basis, sites[blk])[:, config[b]] for (b, blk) in enumerate(blocks)])
end

function all_configs(basis, sites)
    blocks = collapse_blocks(basis, length(sites))
    return [collect(c) for c in Iterators.product((1:prod(dim.(sites[blk])) for blk in blocks)...)]
end

# Born probabilities |⟨config|ψ⟩|² of all basis states with nonzero weight
function born_probabilities(psi, basis)
    sites = siteinds(psi)
    v = dense_vector(psi)
    v = v / norm(v)
    P = Dict{Vector{Int}, Float64}()
    for c in all_configs(basis, sites)
        p = abs2(dot(dense_basis_vector(basis, sites, c), v))
        p > 1.0e-14 && (P[c] = p)
    end
    return P
end

# χ² of `nshots` sampled configs against the Born probabilities; cells with < 5 expected counts are
# pooled. Returns (χ², degrees of freedom, number of samples with zero Born probability).
function sampling_chi2(rng, psi, basis, nshots)
    P = born_probabilities(psi, basis)
    rb = FTM._resolve(basis, siteinds(psi))
    counts = Dict{Vector{Int}, Int}()
    for _ in 1:nshots
        c = FTM._sample_config(rng, psi, rb)
        counts[c] = get(counts, c, 0) + 1
    end
    outside = sum((n for (c, n) in counts if !haskey(P, c)); init = 0)
    big = [c for (c, p) in P if nshots * p ≥ 5]
    E = [nshots * P[c] for c in big]
    O = Float64[get(counts, c, 0) for c in big]
    rest = nshots * (1 - sum(P[c] for c in big))
    if rest ≥ 1
        push!(E, rest)
        push!(O, nshots - sum(O))
    end
    return sum((O .- E) .^ 2 ./ E), length(E) - 1, outside
end

# upper χ² quantile at ≈ 4 standard deviations (Wilson–Hilferty), p ≈ 3e-5
chi2_bound(k) = k * (1 - 2 / (9k) + 4 * sqrt(2 / (9k)))^3

random_unitary(rng, d) = Matrix(qr(randn(rng, ComplexF64, d, d)).Q)

# (METTS - ED)/σ of every (case, β, column) with σ > 0, for the coverage test and the summary
const POINTS = NamedTuple{(:label, :beta, :name, :delta, :sigma, :rhat, :tau), Tuple{String, Float64, String, Float64, Float64, Float64, Float64}}[]
const RUNS = Tuple{String, String, Float64, Float64}[]     # label, evolver, time, largest R̂

# elapsed time at the end of each testset (the file must run in ≤ 5 min)
const T0 = time()
progress(name) = (@printf("  %-48s done at %6.1f s\n", name, time() - T0); flush(stdout))

# |METTS - ED| < 4σ + tol for all columns of `met` at all β. tol absorbs the Trotter error at
# dβ = 0.25: exact enumeration of the METTS average gives |bias| ≤ 6e-4 in the energies and ≤ 1.1e-3
# in the observables (Hubbard docc at β = 2) of the chains below.
function check_against_ed(label, met, ed; tol = 1.0e-3, tol_c = 1.0e-2)
    for name in met.names
        t = name == "specific_heat" ? tol_c : tol
        σ = errorbars(met, name)
        for k in eachindex(met.betas)
            Δ = met[name][k] - ed[name][k]
            @test abs(Δ) < 4 * σ[k] + t
            σ[k] > 0 && push!(POINTS, (; label, beta = met.betas[k], name, delta = Δ, sigma = σ[k],
                rhat = met.meta["Rhat"][name][k], tau = met.meta["tau_int_columns"][name][k]))
        end
    end
    return nothing
end

@testset "metts" begin
    @testset "collapse samples the Born distribution" begin
        rng = MersenneTwister(11)
        nshots = 400
        s12 = siteinds("S=1/2", 4)
        s1 = siteinds("S=1", 3)
        # QN states: METTS at β = 2 (the QN-conserving sites of the canonical ensembles; cheaper
        # to compile than random QN MPS, and the same code as the chains below)
        function qn_metts(model, ens, config)
            s = MettsSampler(model, 2.0; ensemble = ens, method = METTS(dbeta = 0.5))
            return first(metts_evolve(s, product_state(s.sites, config, ZBasis())))
        end
        cases = [
            (random_mps(rng, s12; linkdims = 3), [ZBasis(), FourierBasis(), CustomBasis(random_unitary(rng, 2)), PairBasis(offset = 1)]),
            (qn_metts(ref_xxz(4), Canonical(Sz = 0), [1, 2, 1, 2]), [PairBasis(within = ["Sz"])]),
            (random_mps(rng, s1; linkdims = 3), [FourierBasis(real = false)]),    # complex 3×3 Fourier transform
            (qn_metts(ref_hubbard(3), Canonical(Nup = 2, Ndn = 2), [2, 3, 4]), [ZBasis(), PairBasis(within = ["Nup", "Ndn"], offset = 1)]),
            (qn_metts(ref_spinless(4), Canonical(N = 2), [2, 1, 2, 1]), [PairBasis(within = ["N"])]),
        ]
        @test all(psi -> ITensors.hasqns(siteinds(psi)[1]), first.(cases[[2, 4, 5]]))
        for (psi, bases) in cases, basis in bases
            sites = siteinds(psi)
            # product states are the Kronecker products of the block basis states
            for c in all_configs(basis, sites)[[1, 3, end]]
                @test dense_vector(product_state(sites, c, basis)) ≈ dense_basis_vector(basis, sites, c)
            end
            c, state = collapse(rng, 2.0 * psi, basis)
            @test length(c) == length(collapse_blocks(basis, length(sites)))
            @test norm(state) ≈ 1
            @test dense_vector(state) ≈ dense_basis_vector(basis, sites, c)
            χ2, dof, outside = sampling_chi2(rng, psi, basis, nshots)
            @test outside == 0
            @test χ2 < chi2_bound(dof)
        end
        # QN sites cannot hold states that mix Ndn
        @test_throws ArgumentError collapse(rng, cases[4][1], PairBasis(within = ["Nup"]))
        @test collapse_blocks(PairBasis(), 5) == [1:2, 3:4, 5:5]
        @test collapse_blocks(PairBasis(offset = 1), 4) == [1:1, 2:3, 4:4]
        @test basis_matrix(PairBasis(within = ["Sz"]), siteinds("S=1/2", 2)) ≈
            [1 0 0 0; 0 1 1 0; 0 1 -1 0; 0 0 0 1] ./ [1, √2, √2, 1]'
        @test basis_matrix(FourierBasis(within = ["Nup"]), "Electron") ≈ [1 0 1 0; 0 1 0 1; 1 0 -1 0; 0 1 0 -1] / √2
        U, Sx = basis_matrix(EigenBasis("Sx"), "S=1"), [0 1 0; 1 0 1; 0 1 0] / √2
        @test U' * Sx * U ≈ Diagonal([-1, 0, 1])
        for (b, n) in ((FourierBasis(), 1), (FourierBasis(real = false), 1), (PairBasis(), 2))
            V = basis_matrix(b, siteinds("S=1", n))
            @test V' * V ≈ I
        end
        progress("collapse (Born frequencies)")
    end

    @testset "collapse cycles: ensembles and lattices" begin
        hub = ref_hubbard(4)
        @test collapse_cycle(:auto, hub, GrandCanonical()) == [FourierBasis(), ZBasis()]
        @test collapse_cycle(:auto, hub, Canonical(Nup = 2)) ==
            [PairBasis(within = ["Nup"]), ZBasis(), PairBasis(within = ["Nup"], offset = 1), ZBasis()]
        @test collapse_cycle(:pairs, hub, Canonical(Nup = 2, Ndn = 2)) ==
            [PairBasis(within = ["Nup", "Ndn"]), PairBasis(within = ["Nup", "Ndn"], offset = 1)]
        @test collapse_cycle(:z, hub, Canonical(Nup = 2, Ndn = 2)) == [ZBasis()]
        # z collapses keep every charge: never correct if a charge is free
        @test_throws ArgumentError collapse_cycle(:z, hub, Canonical(Nup = 2))
        @test_throws ArgumentError collapse_cycle(:z, ref_xxz(4), GrandCanonical())
        # single-site x collapses leave the sector
        @test_throws ArgumentError collapse_cycle(FourierBasis(), ref_xxz(4), Canonical(Sz = 0))
        # the same cycles on ladders and cylinders (pairs of MPS neighbours along the snake path)
        cyl = Heisenberg(Cylinder(3, 3))
        @test collapse_cycle(:auto, cyl, Canonical(Sz = 1 / 2)) ==
            [PairBasis(within = ["Sz"]), ZBasis(), PairBasis(within = ["Sz"], offset = 1), ZBasis()]
        @test collapse_blocks(PairBasis(offset = 1), nsites(cyl)) == [1:1, 2:3, 4:5, 6:7, 8:9]
        progress("collapse cycles")
    end

    @testset "exact METTS average over rotated product bases ($ev)" for ev in (TEBD(), SwapTEBD(), TDVP())
        # Σᵢ ⟨i|e^{-βH}|i⟩ = Z and Σᵢ P(i)⟨φᵢ|O|φᵢ⟩ = ⟨O⟩ in any orthonormal product basis; for
        # fermions also in bases that mix the parity, e.g. (|Emp⟩ + |Up⟩)/√2 (the MPS lives in the
        # Jordan–Wigner qudit space). TDVP (slower): spinless chain in the Fourier basis, and the
        # ring (periodic chain: a TEBD gate on the bond (1, L) spans all L sites). SwapTEBD: the
        # models with distant sites (t2 terms, rings: swap gates with fermionic signs).
        β = 0.5
        rng = MersenneTwister(5)
        cases = [
            (ref_spinless(4; t2 = 0.5, V = 0.5, mu = 0.2), [FourierBasis(), CustomBasis(Matrix(qr(randn(rng, 2, 2)).Q))]),
            (ref_hubbard(3; mu = 0.4), [PairBasis(offset = 1)]),
            (HeisenbergChain(L = 4, periodic = true, h = 0.2), [ZBasis()]),
            (SpinlessFermions(Chain(4; periodic = true); V = 0.5, mu = 0.2), [FourierBasis()]),
        ]
        selected = ev isa TDVP ? [(cases[1][1], cases[1][2][1:1]), cases[3]] : ev isa SwapTEBD ? cases[[1, 3, 4]] : cases[1:3]
        for (model, bases) in selected
            ed = simulate(ExactDiag(), model, [β])
            s = MettsSampler(model, β; method = METTS(dbeta = 0.125, evolver = ev))
            @test s.evolver == ev && s.nsteps == 4
            for basis in bases
                w, avg = Float64[], Dict(n => Float64[] for n in s.names)
                for c in all_configs(basis, s.sites)
                    phi, ln = metts_evolve(s, product_state(s.sites, c, basis))
                    push!(w, exp(2ln))
                    m = measure(s, phi)
                    foreach(n -> push!(avg[n], m[n]), s.names)
                end
                @test log(sum(w)) / nsites(model) ≈ ed["lnZ"][1] atol = 1.0e-3
                for n in s.names
                    @test dot(w, avg[n]) / sum(w) ≈ ed[n][1] atol = 1.0e-3
                end
            end
        end
        if !(ev isa TDVP)
            # Time-step error. A TEBD or SwapTEBD step is a palindromic product of Hermitian gates,
            # so the evolution Ũ ≈ e^{-βH/2} is Hermitian, the chain samples P(i) ∝ ⟨i|Ũ²|i⟩, and
            # the exact METTS average is Tr(ŨHŨ)/Tr(Ũ²): its bias is a series in dβ², so halving
            # dβ divides it by ≈ 4 (measured: 3.97 for E, 4.01 for ln Z with TEBD; 3.92 and 4.00
            # with SwapTEBD on the ring; header section 7).
            model = ev isa TEBD ? ref_xxz(4; h = 0.2) : HeisenbergChain(L = 4, periodic = true, h = 0.2)
            β = 2.0
            ed = simulate(ExactDiag(), model, [β])
            bias = map((0.5, 0.25)) do dβ
                s = MettsSampler(model, β; method = METTS(dbeta = dβ, evolver = ev))
                w, e = Float64[], Float64[]
                for c in all_configs(ZBasis(), s.sites)
                    phi, ln = metts_evolve(s, product_state(s.sites, c, ZBasis()))
                    push!(w, exp(2ln))
                    push!(e, measure(s, phi)["energy"])
                end
                (dot(w, e) / sum(w) - ed["energy"][1], log(sum(w)) / nsites(model) - ed["lnZ"][1])
            end
            @test 3.6 < bias[1][1] / bias[2][1] < 4.4 && 3.6 < bias[1][2] / bias[2][2] < 4.4
        end
        progress("exact METTS average, $ev")
    end

    @testset "chains vs ED: $label" for (label, model, ens, betas, kw) in [
            ("xxz L=6 canonical Sz=0", ref_xxz(6), Canonical(Sz = 0), [0.5, 2.0], (;)),
            ("xxz L=6 GC h=0.3", ref_xxz(6; h = 0.3), GrandCanonical(), [0.0, 2.0], (;)),
            ("tfim L=6 GC", ref_tfim(6), GrandCanonical(), [1.0, 3.0], (;)),
            ("hubbard L=4 canonical 2+2", ref_hubbard(4), Canonical(Nup = 2, Ndn = 2), [0.0, 0.5, 2.0], (;)),
            ("hubbard L=4 GC mu=0.4", ref_hubbard(4; mu = 0.4), GrandCanonical(), [1.0], (;)),
            ("hubbard L=4 canonical Nup=2 only", ref_hubbard(4; mu = 0.3), Canonical(Nup = 2), [1.0], (;)),
            ("hubbard ladder 3x2 GC mu=0.5", Hubbard(Cylinder(3, 2); U = 4.0, mu = 0.5), GrandCanonical(), [1.0], (;)),
            ("heisenberg cylinder 2x3 GC h=0.2, SwapTEBD", Heisenberg(Cylinder(2, 3); h = 0.2), GrandCanonical(), [1.0], (; evolver = SwapTEBD())),
            ("xxz L=6 GC h=0.3, TDVP", ref_xxz(6; h = 0.3), GrandCanonical(), [1.0], (; evolver = TDVP(), nsamples = 80)),
        ]
        # Canonical ensembles on ladders and cylinders (QN sites with 3- to 5-site gates, slow to
        # compile) are checked against ED in examples/metts_ladder.jl, metts_cylinder.jl and
        # metts_benchmarks.jl; the collapse cycles do not depend on the lattice.
        method = METTS(; nsamples = 100, nwarmup = 5, dbeta = 0.25, seed = 17, kw...)
        t = @elapsed met = quiet(() -> simulate(method, model, betas; ensemble = ens))
        ed = simulate(ExactDiag(), model, betas; ensemble = ens)
        push!(RUNS, (label, met.meta["evolver"], t, FTM._nanmax(met.meta["Rhat_max"])))
        @test met.names[1] == "energy" && met.names[end] == "specific_heat" && issubset(met.names, ed.names)
        @test !haskey(met, "lnZ") && !haskey(met, "entropy")
        @test met.meta["nchains"] == 4 && met.meta["nsamples"] == method.nsamples
        @test met.meta["evolver"] == string(get(kw, :evolver, TEBD()))
        check_against_ed(label, met, ed)
        # decorrelated chains (z-only collapses would give tau_int ≈ 45 at β = 0.5, see below)
        @test all(met.meta["tau_int"][met.betas .> 0] .< 10)
        @test all(met.meta["maxlinkdim"] .≤ method.maxdim)
        if first(betas) == 0      # β = 0: exact independent samples, no evolution
            @test errorbars(met, "specific_heat")[1] == 0 && met["specific_heat"][1] == 0
            @test met.meta["nsteps"][1] == 0 && met.meta["truncerr"][1] == 0
        end
        progress(label)
    end

    @testset "error-bar coverage over all chains vs ED" begin
        # ≥ 20 (case, β, column) points with σ > 0. The points of one run are correlated
        # (e.g. energy and ss_nn), so the fraction scatters more than for independent points.
        n = length(POINTS)
        within2 = count(p -> abs(p.delta) < 2 * p.sigma, POINTS)
        @test n ≥ 20
        @test within2 ≥ 0.8 * n
        @test all(p -> p.rhat < 1.2, POINTS)
        progress("coverage over all chains")
    end

    @testset "error-bar coverage over seeds (tfim L=4 GC, β = 1)" begin
        # 12 independent runs of 4 chains × 25 samples: ≥ 9 of 12 within 2σ
        # (P ≈ 0.996 for 95% coverage)
        model, β = ref_tfim(4), 1.0
        ed = simulate(ExactDiag(), model, [β])
        z = map(1:12) do seed
            met = quiet(() -> simulate(METTS(nsamples = 100, dbeta = 0.25, seed = 100 + seed), model, [β]))
            (met["energy"][1] - ed["energy"][1]) / errorbars(met, "energy")[1]
        end
        @printf("\n  tfim L=4 β=1, (METTS - ED)/σ over 12 seeds: %s\n", join((@sprintf("%+5.2f", x) for x in z), " "))
        @test count(x -> abs(x) < 2, z) ≥ 9
        progress("coverage over seeds")
    end

    @testset "slow chains are flagged (canonical z-only collapses at small β)" begin
        # z-only collapses at β = 0.5: tau_int ≈ 45 samples (exact), far beyond 4 × 50 samples
        model, ens = ref_xxz(6), Canonical(Sz = 0)
        met = @test_logs (:warn, r"unreliable error bars") match_mode = :any simulate(
            METTS(nsamples = 200, dbeta = 0.25, seed = 17, collapse = :z), model, [0.5]; ensemble = ens)
        @test !met.meta["converged"][1]
        @test met.meta["Rhat_max"][1] > 1.05 || met.meta["ess"][1] < 50
        # the default cycle (pairs and z) mixes at the same β
        ok = quiet(() -> simulate(METTS(nsamples = 400, dbeta = 0.25, seed = 17), model, [0.5]; ensemble = ens))
        @test ok.meta["converged"][1] && ok.meta["tau_int"][1] < met.meta["tau_int"][1]
        progress("slow chains flagged")
    end

    @testset "evolver rule" begin
        auto = METTS()
        @test metts_evolver(auto, HeisenbergChain(L = 8)) == TEBD()                    # d^w = 2²
        @test metts_evolver(auto, Heisenberg(Cylinder(4, 4))) == TEBD()                # 2⁵
        @test metts_evolver(auto, Hubbard(Cylinder(4, 2))) == TEBD()                   # 4³ = 64
        @test metts_evolver(auto, Hubbard(Cylinder(4, 3))) == SwapTEBD()               # 4⁴
        @test metts_evolver(auto, HeisenbergChain(L = 8, periodic = true)) == SwapTEBD() # 2⁸
        @test metts_evolver(auto, SpinlessFermions(Cylinder(4, 3); t2 = 0.3)) == TEBD() # 2⁶ = 64
        @test metts_evolver(METTS(evolver = TDVP()), HeisenbergChain(L = 8)) == TDVP()
        progress("evolver rule")
    end

    @testset "entropy_from_energy (thermodynamic integration of ED energies)" begin
        model = ref_xxz(6; h = 0.3)
        betas = collect(0:0.05:2)
        ed = simulate(ExactDiag(), model, betas)
        lnD = log(2) # per site: ln(2^L)/L
        S = entropy_from_energy(betas, ed["energy"], lnD)
        @test maximum(abs.(S .- ed["entropy"])) < 1.0e-3
        Sq = entropy_from_energy(betas, ed["energy"], lnD; rule = :quadratic)
        @test maximum(abs.(Sq .- ed["entropy"])) < 1.0e-4
        S2, dS = entropy_from_energy(betas, ed["energy"], lnD; errors = fill(1.0e-3, length(betas)))
        @test S2 == S && dS[1] == 0 && all(diff(dS) .> 0)
        @test_throws ArgumentError entropy_from_energy([0.5, 1.0], [0.0, 0.0], lnD)
        @test_throws ArgumentError entropy_from_energy([0.0, 1.0], [0.0, 0.0], lnD; rule = :simpson)
        progress("entropy_from_energy")
    end

    @testset "API: chains, reproducibility, meta, input checks" begin
        model = ref_xxz(4; h = 0.2)
        meth = METTS(nsamples = 40, nchains = 2, dbeta = 0.25, seed = 3)
        a = quiet(() -> simulate(meth, model, [0.5, 1.0]))
        b = quiet(() -> simulate(meth, model, [0.5, 1.0]))
        @test a["energy"] == b["energy"] && errorbars(a, "energy") == errorbars(b, "energy")
        @test quiet(() -> simulate(METTS(nsamples = 40, nchains = 2, dbeta = 0.25, seed = 4), model, [0.5, 1.0]))["energy"] != a["energy"]
        # chain c of the k-th β uses metts_rng(seed, k, c)
        s = MettsSampler(model, 1.0; method = meth)
        chains = [metts_chain(s, metts_rng(3, 2, c); callback = (phi, x, basis) -> maxlinkdim(phi)) for c in 1:2]
        @test length(chains[1]) == 20 && length(chains[1].extra) == 20
        @test chains[1].extra == Int.(chains[1]["maxlinkdim"])
        @test chains[1].bases[1] == ZBasis() && chains[1].bases[2] == FourierBasis()
        est = chain_estimates(chains)
        @test est["energy"].value ≈ a["energy"][2] && est["energy"].error ≈ errorbars(a, "energy")[2]
        @test est["specific_heat"].value ≈ a["specific_heat"][2]
        @test est["energy"].rhat == a.meta["Rhat"]["energy"][2]
        @test chains[1]["H"] ≈ nsites(model) .* chains[1]["energy"]
        # every β has its own chains
        @test metts_chain(s, metts_rng(3, 1, 1))["energy"] != chains[1]["energy"]
        # the meta keys of DESIGN.md §2, and METTS's own
        for key in ("evolver", "evolver_rule", "dbeta", "cutoff", "maxdim", "maxlinkdim", "truncerr", "nsamples", "nchains",
                "tau_int", "Rhat", "time_s", "nwarmup", "seed", "collapse", "ess", "Rhat_max", "converged", "tau_int_columns",
                "nsteps", "skewness", "method", "model", "ensemble")
            @test haskey(a.meta, key)
        end
        pooled = reduce(vcat, [c["energy"] for c in chains])
        @test a.meta["skewness"][2] ≈ mean((pooled .- mean(pooled)) .^ 3) / mean((pooled .- mean(pooled)) .^ 2)^1.5
        @test a.meta["evolver"] == "TEBD()" && startswith(a.meta["evolver_rule"], "auto")
        @test a.meta["nsamples"] == 40 && a.meta["nchains"] == 2 && length(a.meta["tau_int"]) == 2
        @test a.meta["Rhat"]["energy"] isa Vector{Float64} && length(a.meta["Rhat"]["energy"]) == 2
        @test all(a.meta["truncerr"] .< 1.0e-6) && a.meta["nsteps"] == [2, 4]
        @test method_label(meth) == "metts"
        ed = simulate(ExactDiag(), model, [0.5, 1.0])
        io = IOBuffer()
        z = metts_report(io, a, ed)
        @test z ≈ [(a[n][k] - ed[n][k]) / errorbars(a, n)[k] for k in 1:2 for n in a.names]
        @test occursin("within 2σ", String(take!(io))) && isempty(metts_report(io, a, nothing))
        # a reference with error bars of its own (cross-method, e.g. purification): added in
        # quadrature
        ref = ThermalData("ref", [0.5, 1.0])
        setcolumn!(ref, "energy", ed["energy"]; errors = [0.01, 0.02])
        @test metts_report(io, a, ref) ≈ (a["energy"] .- ed["energy"]) ./ hypot.(errorbars(a, "energy"), [0.01, 0.02])

        @test_throws ArgumentError METTS(nchains = 0)
        @test_throws ArgumentError METTS(nsamples = 12, nchains = 4)   # < 4 samples per chain
        @test_throws ArgumentError METTS(dbeta = 0)
        @test_throws ArgumentError METTS(evolver = :tebd)
        @test_throws ArgumentError METTS(collapse = :x)
        @test_throws ArgumentError PairBasis(offset = 2)
        @test_throws ArgumentError CustomBasis([1 1; 0 1])
        # z collapses keep Sz: a grand-canonical chain would never leave its initial sector
        @test_throws ArgumentError simulate(METTS(collapse = :z), model, [1.0])
        @test_throws ArgumentError simulate(METTS(collapse = FourierBasis()), model, [1.0]; ensemble = Canonical(Sz = 0))
        @test_throws ArgumentError simulate(METTS(), model, [-1.0])
        progress("API")
    end

    println("\nMETTS - ED in units of σ (dβ = 0.25, 4 chains × 25 samples):")
    for p in POINTS
        @printf("  %-40s β = %3.1f  %-14s Δ = %+.2e  σ = %.2e  Δ/σ = %+5.2f  R̂ = %.3f  tau_int = %5.2f\n",
            p.label, p.beta, p.name, p.delta, p.sigma, p.delta / p.sigma, p.rhat, p.tau)
    end
    @printf("within 1σ: %d/%d, within 2σ: %d/%d\n", count(p -> abs(p.delta) < p.sigma, POINTS), length(POINTS),
        count(p -> abs(p.delta) < 2p.sigma, POINTS), length(POINTS))
    println("runs: evolver, time (s, with compilation), largest R̂")
    for (label, ev, t, r) in RUNS
        @printf("  %-40s %-40s %6.1f  %.3f\n", label, ev, t, r)
    end
end

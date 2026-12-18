# Tests of the shared core: terms → MPO vs ED matrices (Jordan–Wigner conventions), sectors,
# exact diagonalization, Trotter gates (incl. ancilla layout and QN sites), lattices, the TEBD and
# TDVP evolvers vs exact imaginary-time evolution (incl. truncation tracking), ⟨H²⟩, ThermalData
# output, Richardson extrapolation, thermodynamic consistency checks and the Markov-chain
# statistics (`markov_estimate`) on synthetic series with known answers.

include(joinpath(@__DIR__, "common.jl"))
using Statistics: mean, var

@testset "core" begin
    @testset "Term and Observable basics" begin
        t = Term(-1.0, "Cdagup" => 1, "Cup" => 2)
        @test coefficient(t) === -1.0
        @test support(Term(1, "Sz" => 3, "Sz" => 1)) == [1, 3]
        @test coefficient(2.0 * t) == -2.0
        @test_throws ArgumentError Term(1.0, Pair{String, Int}[])
        m = ref_xxz(4)
        e = energy_observable(m)
        @test length(e.terms) == length(hamiltonian_terms(m))
        @test coefficient(e.terms[1]) ≈ 1 / 4
        obs = measurement_list(m, default_observables(m))
        @test first(obs).name == "energy" && length(obs) == 3
        @test_throws ArgumentError check_terms([Term(1.0, "Sz" => 5)], 4)
    end

    @testset "MPO (OpSum) and ED matrices agree, incl. Jordan–Wigner signs" begin
        for m in (ref_hubbard(3; U = 3.0, mu = 0.4), ref_spinless(5; t2 = 0.3, V = 0.7, mu = 0.2),
                  ref_xxz(4; Delta = 0.6, h = 0.3), ref_tfim(4))
            st, L = sitetype(m), nsites(m)
            sites = make_sites(st, L)
            Hmpo = dense_matrix(hamiltonian(m, sites))
            Hed = Matrix(operator_matrix(hamiltonian_terms(m), EDBasis(st, sector_states(st, L, (;)))))
            @test norm(Hmpo - Hed) < 1.0e-12
        end
    end

    @testset "sectors" begin
        @test sector_dimension("Electron", 4, (Nup = 2, Ndn = 2)) == 36
        @test length(sector_states("Electron", 4, (Nup = 2, Ndn = 2))) == 36
        @test sector_dimension("S=1/2", 6, (Sz = 0,)) == 20
        @test sector_dimension("S=1/2", 5, (Sz = 0.5,)) == 10
        @test sector_dimension("Fermion", 6, (N = 2,)) == 15
        @test sector_dimension("S=1", 3, (Sz = 0,)) == 7
        @test sector_dimension("Electron", 3, GrandCanonical()) == 64
        @test sector_dimension("S=1/2", 4, (Sz = 3,)) == 0
        states = sector_states("Electron", 4, (Nup = 2, Ndn = 1))
        @test all(x -> configuration_charges("Electron", ["Nup", "Ndn"], x) == [4, 2], states)
        # uniform sampling: 6 states of S=1/2, L=4, Sz=0
        rng = MersenneTwister(1)
        counts = Dict{Vector{Int}, Int}()
        for _ in 1:6000
            x = random_sector_state(rng, "S=1/2", 4, Canonical(Sz = 0))
            counts[x] = get(counts, x, 0) + 1
        end
        @test length(counts) == 6 && all(c -> abs(c - 1000) < 150, values(counts))
        # charge-counting automaton
        P = sector_prefix_charges(SectorCounter("S=1/2", 4, (Sz = 0,)))
        @test length.(P) == [1, 2, 3, 2, 1]
        # quantum-number rules
        @test qn_conserve_kwargs("Electron", ["Nup", "Ndn"]) == (conserve_qns = true,)
        @test qn_conserve_kwargs("Electron", ["Ntot"]).conserve_nf
        @test qn_conserve_kwargs("S=1/2", String[]) == (conserve_qns = false,)
        @test hasqns(make_sites("Fermion", 3; conserve = ["N"])[1])
        s = make_sites("Electron", 2, AncillaLayout(); conserve = ["Nup", "Ndn"])
        @test length(s) == 4 && hastags(s[1], "P") && hastags(s[2], "A")
        # an empty sector is rejected
        @test_throws ArgumentError check_ensemble(ref_spinless(4), Canonical(N = 5))
        @test_throws ArgumentError check_ensemble(ref_xxz(4), Canonical(Sz = 3))
    end

    @testset "exact diagonalization" begin
        # GC partition function = sum over the canonical sectors
        L, β = 6, 0.7
        m = ref_xxz(L; Delta = 0.5, h = 0.2)
        gc = simulate(ExactDiag(), m, [β])
        Zc = sum(exp(L * simulate(ExactDiag(), m, [β]; ensemble = Canonical(Sz = sz))["lnZ"][1]) for sz in -3:3)
        @test L * gc["lnZ"][1] ≈ log(Zc)
        @test gc.meta["nblocks"] == 7
        @test gc["entropy"][1] ≈ gc["lnZ"][1] + β * gc["energy"][1]
        # U = 0 Hubbard vs free fermions (grand canonical)
        L, μ = 4, 0.3
        h = ref_hubbard(L; U = 0.0, mu = μ)
        td = simulate(ExactDiag(), h, [0.0, 1.0, 2.0])
        for (i, β) in enumerate(td.betas)
            G = free_fermion_G(L, β; mu = μ)
            n = 2 * tr(G) / L                                      # both spins
            @test td["density"][i] ≈ n atol = 1.0e-12
            kin = 2 * sum(-2 * G[j, j + 1] for j in 1:(L - 1)) / L   # -t Σ (c†c + h.c.), both spins
            @test td["energy"][i] ≈ kin - μ * n + μ atol = 1.0e-12
            @test td["docc"][i] ≈ sum(G[j, j]^2 for j in 1:L) / L atol = 1.0e-12
        end
        @test td["lnZ"][1] ≈ log(4)                                 # β = 0
        # spinless fermions with next-nearest-neighbour hopping: ⟨c†_1 c_L⟩ vs one-body formula
        L, β = 5, 1.3
        sp = ref_spinless(L; t2 = 0.4, mu = 0.1)
        tdsp = simulate(ExactDiag(), sp, [β])
        hmat = zeros(L, L)
        for j in 1:(L - 1)
            hmat[j, j + 1] = hmat[j + 1, j] = -1.0
        end
        for j in 1:(L - 2)
            hmat[j, j + 2] = hmat[j + 2, j] = -0.4
        end
        hmat -= 0.1 * I
        F = eigen(Symmetric(hmat))
        G = F.vectors * Diagonal(1 ./ (exp.(β .* F.values) .+ 1)) * F.vectors'
        @test tdsp["cdagc_1_$L"][1] ≈ G[1, L] atol = 1.0e-12
        # a wrong conservation claim is caught
        bad = GenericModel("S=1/2", 3, hamiltonian_terms(ref_tfim(3)); conserved = ["Sz"])
        @test_throws ArgumentError simulate(ExactDiag(), bad, [1.0])
        @test_throws ArgumentError simulate(ExactDiag(), ref_xxz(4), [1.0]; ensemble = Canonical(N = 2))
    end

    @testset "Trotter gates: second order, fermion strings, QN, ancilla layout" begin
        function evolve_error(m, x, T, dτ; conserve = String[], layout = PhysicalLayout())
            st, L = sitetype(m), nsites(m)
            sites = make_sites(st, L, layout; conserve)
            init = layout isa AncillaLayout ?
                   [isodd(k) ? x[(k + 1) ÷ 2] : 1 for k in 1:(2L)] : x       # ancillas in state 1
            psi = MPS(sites, init)
            gates = trotter_gates(hamiltonian_terms(m), sites; tau = dτ, sitemap = sitemap(layout))
            lognrm = 0.0
            for _ in 1:round(Int, T / dτ)
                psi, ln = trotter_step(gates, psi; cutoff = 1.0e-14, maxdim = 1000)
                lognrm += ln
            end
            # exact: e^{-T H}|x⟩ in the full space
            b = EDBasis(st, sector_states(st, L, (;)))
            H = Matrix(operator_matrix(hamiltonian_terms(m), b))
            v = zeros(length(b))
            v[b.index[x]] = 1
            w = exp(-T * Hermitian(H)) * v
            E_exact = real(dot(w, H * w) / dot(w, w))
            E = expectation(psi, hamiltonian(m, sites; sitemap = sitemap(layout)))
            infid = layout isa AncillaLayout ? NaN : 1 - abs(dot(dense_vector(psi), w)) / norm(w)
            return abs(E - E_exact), abs(lognrm - log(norm(w))), infid
        end
        for (m, x, cons) in ((ref_hubbard(4; U = 4.0, mu = 0.3), [2, 3, 4, 1], String[]),
                             (ref_hubbard(4; U = 4.0, mu = 0.3), [2, 3, 4, 1], ["Nup", "Ndn"]),
                             (ref_spinless(6; t2 = 0.5, V = 1.0), [2, 1, 2, 2, 1, 1], ["N"]),
                             (ref_tfim(5), [1, 2, 1, 1, 2], String[]))
            # second order: state error ∝ dτ², so 1 - fidelity ∝ dτ⁴ and ln‖ψ‖ error ∝ dτ².
            # (The energy error can change sign at large dτ; it is only bounded here.)
            e1, l1, f1 = evolve_error(m, x, 0.6, 0.1; conserve = cons)
            e2, l2, f2 = evolve_error(m, x, 0.6, 0.05; conserve = cons)
            @test e2 < 1.0e-3
            @test 12.0 < f1 / f2 < 20.0
            @test 3.0 < l1 / l2 < 5.0
        end
        # ancillas interleaved (in the even-parity state 1) do not change the physical evolution
        m = ref_hubbard(3; U = 2.0, mu = 0.1)
        x = [2, 4, 3]
        ea, la, _ = evolve_error(m, x, 0.4, 0.05; layout = AncillaLayout(), conserve = ["Nup", "Ndn"])
        ep, lp, _ = evolve_error(m, x, 0.4, 0.05; conserve = ["Nup", "Ndn"])
        @test ea ≈ ep rtol = 1.0e-6
        @test la ≈ lp rtol = 1.0e-6
        @test beta_schedule([0.5, 1.0, 1.0, 2.0], 0.3) == [(2, 0.25), (2, 0.25), (0, 0.0), (4, 0.25)]
        # substeps = k: exactly k× the steps on any grid (0.25 is not a multiple of dβ = 0.1)
        b = [0.25, 0.5, 1.0]
        s1, s2 = beta_schedule(b, 0.1), beta_schedule(b, 0.1; substeps = 2)
        @test first.(s2) == 2 .* first.(s1) && last.(s2) ≈ last.(s1) ./ 2
        @test beta_schedule([0.5, 1.0], 0.1; substeps = 2) == beta_schedule([0.5, 1.0], 0.05)
        @test_throws ArgumentError beta_schedule(b, 0.1; substeps = 0)
    end

    @testset "lattices: chains, rings, ladders, cylinders" begin
        c6, p6 = Chain(6), Chain(6; periodic = true)
        @test length(lattice_bonds(c6)) == 5 && length(lattice_bonds(c6, :nnn)) == 4
        @test length(lattice_bonds(p6)) == 6 && length(lattice_bonds(p6, :nnn)) == 6
        @test bond_range(c6) == 1 && bond_range(p6) == 5                 # the wrap bond (1, 6)
        cy = Cylinder(4, 3)                    # 4 columns of 3 sites, periodic around (y)
        @test nsites(cy) == 12
        @test length(lattice_bonds(cy, :nn_x)) == 9 && length(lattice_bonds(cy, :nn_y)) == 12
        @test length(lattice_bonds(cy)) == 21 && length(lattice_bonds(cy, :nnn)) == 18
        @test coordination(cy)[5] == 4 && bond_range(cy) == 3
        @test all(site_index(cy, site_xy(cy, j)...) == j for j in 1:nsites(cy))
        @test all(b -> b.s1 < b.s2, lattice_bonds(cy, :nnn))
        ld = Cylinder(4, 2)                    # Ly = 2 is a ladder: rungs are not doubled
        @test length(lattice_bonds(ld)) == 10 && length(lattice_bonds(ld, :nnn)) == 6
        @test describe(ld) == "Ladder(Lx=4, Ly=2)" && describe(cy) == "Cylinder(Lx=4, Ly=3)"
        @test_throws ArgumentError lattice_bonds(Chain(4; periodic = true), :nnn)
    end

    @testset "evolvers: TEBD and TDVP vs exact e^{-TH}|ψ₀⟩ (cylinder, ring, ladder; QN sites)" begin
        # exact normalized e^{-TH}|v⟩ and ln‖e^{-TH}|v⟩‖ for normalized |v⟩
        function exact_evolution(m, v, T)
            st, L = sitetype(m), nsites(m)
            H = Matrix(operator_matrix(hamiltonian_terms(m), EDBasis(st, sector_states(st, L, (;)))))
            w = exp(-T * Hermitian(H)) * v
            return w / norm(w), log(norm(w))
        end
        # e^{-TH}|ψ₀⟩ in steps τ; returns the state, Σ ln‖·‖, and Σ √truncerr
        function evolve(m, psi0, ev; T = 0.4, tau, maxdim = 400)
            prop = propagator(ev, hamiltonian_terms(m), siteinds(psi0); tau)
            psi, lnsum, sqrt_err = copy(psi0), 0.0, 0.0
            for _ in 1:round(Int, T / tau)
                psi, ln, info = evolve_step(prop, psi; cutoff = 1.0e-12, maxdim)
                lnsum += ln
                sqrt_err += sqrt(info.truncerr)
            end
            return psi, lnsum, sqrt_err
        end
        alternating(a, b, L) = [isodd(j) ? a : b for j in 1:L]
        Random.seed!(7)
        s9 = make_sites("Fermion", 9; conserve = ["N"])
        s4 = make_sites("Electron", 4; conserve = ["Nup", "Ndn"])
        s6 = make_sites("S=1/2", 6)
        cases = (
            # product start on a 3 × 3 cylinder with range-5 hoppings: TDVP needs the global
            # Krylov expansion with enough bond dimension (TDVP krylov_maxdim) to be exact.
            # (TEBD is not tested here: its 6-site QN gates take minutes to compile and run.)
            (SpinlessFermions(Cylinder(3, 3); t2 = 0.3, V = 1.0, mu = 0.2), MPS(s9, alternating("Occ", "Emp", 9)), (TDVP(),)),
            (HubbardChain(L = 4, periodic = true, U = 4.0, mu = 0.3), MPS(s4, alternating("Up", "Dn", 4)), (TEBD(), TDVP())),
            (Heisenberg(Cylinder(3, 2); h = 0.1), random_mps(s6; linkdims = 4), (TEBD(), TDVP())),
        )
        for (m, psi0, evolvers) in cases
            w, lnex = exact_evolution(m, normalize(dense_vector(psi0)), 0.4)
            fidelity_loss(psi) = 1 - abs(dot(dense_vector(psi), w))
            for ev in evolvers
                if ev isa TEBD
                    # Trotter error ∝ τ²: the ln‖·‖ error drops by 4 when τ is halved
                    _, l1, _ = evolve(m, psi0, ev; tau = 0.05)
                    psi, l2, _ = evolve(m, psi0, ev; tau = 0.025)
                    @test 3.7 < (l1 - lnex) / (l2 - lnex) < 4.3
                    @test fidelity_loss(psi) < 1.0e-6
                else
                    # TDVP: no Trotter error, also from product states
                    psi, l, _ = evolve(m, psi0, ev; tau = 0.05)
                    @test fidelity_loss(psi) < 1.0e-10
                    @test abs(l - lnex) < 1.0e-6
                end
                # truncation tracking: 1 - F ≈ ½(Σ√truncerr)² (an estimate: here within a factor 5)
                psi, _, sq = evolve(m, psi0, ev; tau = 0.05, maxdim = 3)
                @test sq > 0
                @test 0.2 < fidelity_loss(psi) / (sq^2 / 2) < 5
            end
        end
    end

    @testset "expectation_squared = ⟨ψ|H²|ψ⟩/⟨ψ|ψ⟩" begin
        Random.seed!(3)
        for (m, cons) in ((ref_hubbard(3; U = 3.0, mu = 0.4), ["Nup", "Ndn"]), (ref_xxz(5; Delta = 0.6, h = 0.3), String[]))
            st, L = sitetype(m), nsites(m)
            sites = make_sites(st, L; conserve = cons)
            psi = st == "Electron" ? random_mps(sites, ["Up", "Dn", "UpDn"]; linkdims = 4) : random_mps(sites; linkdims = 4)
            psi[1] *= 1.7                                    # not normalized
            v, H = dense_vector(psi), dense_matrix(hamiltonian(m, sites))
            @test expectation_squared(psi, hamiltonian(m, sites)) ≈ dot(H * v, H * v) / dot(v, v) rtol = 1.0e-10
        end
    end

    @testset "richardson extrapolation" begin
        β = [0.5, 1.0, 2.0]
        X(dβ) = @. -1.0 - 0.3 * β + 0.7 * β * dβ^2                    # pure O(dβ²) step error
        coarse = ThermalData("purif", β)
        setcolumn!(coarse, "energy", X(0.1); errors = fill(0.02, 3))
        fine = ThermalData("purif", β[1:2])
        setcolumn!(fine, "energy", X(0.05)[1:2]; errors = fill(0.01, 2))
        setcolumn!(fine, "docc", [0.1, 0.2])                           # not in the coarse run
        r = richardson(coarse, fine)
        @test r.betas == β[1:2] && r.names == ["energy"]
        @test r["energy"] ≈ -1.0 .- 0.3 .* β[1:2] atol = 1.0e-14
        @test errorbars(r, "energy") ≈ fill(sqrt((4 * 0.01)^2 + 0.02^2) / 3, 2)
        @test r.meta["richardson_correction"]["energy"] ≈ -0.7 * 0.05^2 .* β[1:2]
        @test_throws ArgumentError richardson(coarse, fine; ratio = 1)
        # the fine run must take exactly ratio× the steps (meta "nsteps"); e.g. β = 0.25 takes 3
        # shortened steps at dβ = 0.1 but 5 at dβ = 0.05, so the extrapolation is biased there
        coarse.meta["nsteps"], fine.meta["nsteps"] = [5, 10, 20], [10, 20]
        @test_logs richardson(coarse, fine)
        coarse.meta["nsteps"] = [3, 10, 20]                          # mismatch at β = 0.5
        @test_logs (:warn, r"at β = \[0\.5\]") richardson(coarse, fine)
    end

    @testset "consistency_check: thermodynamic identities of exact data" begin
        td = simulate(ExactDiag(), Heisenberg(Chain(6)), collect(0.0:0.1:2.0); ensemble = Canonical(Sz = 0))
        cc = consistency_check(td)
        @test cc.betas == td.betas[4:(end - 3)]
        # exact data: residuals are the 7-point differentiation error, far below fd_error (the
        # 5-point error; compared as maxima: it can dip where the 5-point error changes sign)
        @test maximum(abs, cc.energy_residual) ≤ 0.1 * maximum(cc.energy_fd_error)
        @test maximum(abs, cc.specific_heat_residual) ≤ 0.1 * maximum(cc.specific_heat_fd_error)
        @test maximum(cc.energy_fd_error) < 1.0e-5 && maximum(cc.specific_heat_fd_error) < 1.0e-5
        @test cc.min_entropy ≥ 0 && cc.max_energy_increase < 0
        bad = ThermalData("bad", td.betas)                       # ln Z off by 1e-3 β²
        setcolumn!(bad, "energy", td["energy"])
        setcolumn!(bad, "lnZ", td["lnZ"] .+ 1.0e-3 .* td.betas .^ 2)
        cb = consistency_check(bad)
        @test cb.energy_residual .- cc.energy_residual ≈ 2.0e-3 .* cb.betas atol = 1.0e-10
        @test cb.specific_heat_residual === nothing && cb.min_entropy === nothing
        @test_throws ArgumentError consistency_check(td; points = 6)
    end

    @testset "markov_estimate (synthetic series)" begin
        # AR(1) series x_t = ρ x_{t-1} + noise, stationary start: tau_int = (1 + ρ)/(2(1 - ρ))
        ar1(rng, n, ρ) = (x = zeros(n); x[1] = randn(rng) / sqrt(1 - ρ^2); for t in 2:n
            x[t] = ρ * x[t - 1] + randn(rng)
        end; x)
        rng = MersenneTwister(3)
        # 4 AR(1) chains, ρ = 0.8: tau_int = 4.5
        chains = [ar1(rng, 10_000, 0.8) for _ in 1:4]
        a = markov_estimate(chains)
        x = reduce(vcat, chains)
        @test a.value ≈ mean(x)
        @test isapprox(a.tau_int, 4.5; rtol = 0.15)
        @test isapprox(a.error_within, sqrt(2 * 4.5 * var(x) / length(x)); rtol = 0.15)
        @test a.ess ≈ length(x) / (2 * a.tau_int)
        @test a.rhat < 1.01 && a.nchains == 4 && a.n == 10_000
        @test a.error == max(a.error_within, a.error_between)
        # chains that sample different distributions (not mixed): R̂ > 1.05, few effective
        # samples (ρ(t) around the grand mean contains the spread of the chain means), and an
        # error bar at least as large as the spread of the chain means
        b = markov_estimate([randn(rng, 200) .+ 0.5k for k in 1:4])
        @test b.rhat > 1.05 && b.ess < 50 && b.error ≥ b.error_between
        # independent and anticorrelated samples: tau_int ≥ 1/2 (chains assumed not antithetic)
        @test 0.5 ≤ markov_estimate([randn(rng, 1000) for _ in 1:4]).tau_int < 0.6
        e = randn(rng, 1001)
        @test markov_estimate(e[2:end] .- 0.6 .* e[1:(end - 1)]).tau_int == 0.5
        # one chain: no R̂, no between-chain error
        c = markov_estimate(ar1(rng, 4000, 0.5))
        @test isnan(c.rhat) && isnan(c.error_between) && c.error == c.error_within && c.nchains == 1
        @test isapprox(c.tau_int, 1.5; rtol = 0.3)
        # constant up to roundoff (e.g. the density in a canonical ensemble)
        d = markov_estimate([fill(0.5, 10) .+ 1.0e-17 .* randn(rng, 10) for _ in 1:3])
        @test d.error == 0 && isnan(d.tau_int) && isnan(d.rhat)
        @test_throws ArgumentError markov_estimate([1.0, 2.0, 3.0])
        @test_throws DimensionMismatch markov_estimate([randn(10), randn(11)])
    end

    @testset "ThermalData output" begin
        td = ThermalData("purif", [0.5, 1.0])
        setcolumn!(td, "energy", [-1.0, -2.0])
        setcolumn!(td, "x", [0.1, 0.2]; errors = [0.01, 0.02])
        ref = ThermalData("ED", [0.5, 1.0, 2.0])
        setcolumn!(ref, "energy", [-1.0, -2.1, -3.0])
        @test Dict(compare(td, ref))["energy"] ≈ 0.1
        io = IOBuffer()
        write_dat(io, td; reference = ref)
        lines = split(String(take!(io)), '\n'; keepempty = false)
        @test length(lines) == 5
        @test occursin("energy_purif", lines[2]) && occursin("dx_purif", lines[2]) && occursin("energy_ED", lines[2])
        @test startswith(lines[end], "# max |purif - ED|:")
        @test errorbars(td, "x") == [0.01, 0.02] && errorbars(td, "energy") === nothing
    end
end

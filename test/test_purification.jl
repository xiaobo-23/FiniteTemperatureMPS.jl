# Tests of the purification method (src/methods/purification.jl), mostly against exact
# diagonalization (ED) and exact free-fermion results:
#
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. test/test_purification.jl
#
# What is covered: the β = 0 state (amplitudes, ancilla map, Tr_A = Π/D, the pair-creation
# construction, exactness on every lattice, the separate ancilla QN names that protect the
# canonical sector); the evolvers TEBD, SwapTEBD, TDVP and the :auto rule; chains (open and
# periodic), ladders and Ly = 3 cylinders; spin models (Heisenberg with J2, S = 1 XXZ,
# transverse-field Ising) and fermions (Hubbard, spinless with t2/V, Jordan–Wigner strings
# through the ancillas); grand canonical, canonical and partial sectors; every standard column;
# the error control (step error ∝ dβ², Richardson, truncation report, sector-leak report,
# thermodynamic consistency); argument errors.
#
# Cost: ≈ 4–5 min on a quiet machine (≈ 9 min under heavy load), about three quarters of it
# compilation, which grows with every code path. With block-sparse (QN) tensors, TEBD compiles
# anew for each window size (≈ 1 min each for 3- and 5-site windows, more for 7), TDVP takes
# ≈ 35 s, and dense tensors (no QNs) compile everything once more. Hence:
# - TEBD runs here with 3-site windows (nearest-neighbour chains); models whose gates are longer
#   (J2/t2 chains, ladders, cylinders) run TDVP or SwapTEBD (two-site gates, the :auto choice
#   above d^w = 128) here. TEBD with longer windows is the same code with larger gates, checked
#   against ED in examples/purification_ladder.jl (5-site windows: Heisenberg and spinless-
#   fermion ladders, Jordan–Wigner strings through the rung partner and the ancillas) and in
#   examples/purification_benchmarks.jl (B2, B7: 7-site windows);
# - runs without quantum numbers (transverse-field Ising, a model with QNs switched off,
#   observables that break them) are checked at β = 0, where the state and the measurements are
#   exact; their evolution runs the same evolver code as with QNs and is checked against ED in
#   examples/purification_benchmarks.jl (B4).
#
# Tolerances. Purification has two errors, both measured here (see the "error control" sets):
# - Step error ∝ dβ². TEBD at dβ = 0.05 and β ≤ 2: ≲ 1e-5 (spins) and ≲ 1e-4 (Hubbard) for
#   averages, ≲ 3e-4 for lnZ/L and S/L (they accumulate ∝ β). TDVP: ≲ 2e-6 even at dβ = 0.2
#   (20–100× smaller than TEBD at the same dβ). The limits below are about 3× (or more) these
#   errors. SwapTEBD (≈ 1.5× TEBD) is checked against the estimates of convergence_check.
# - Truncation: negligible at the default cutoff 1e-12 for these sizes (≲ 1e-6).

include(joinpath(@__DIR__, "common.jl"))

"""S = 1 XXZ chain `J Σ (SˣSˣ + SʸSʸ + Δ SᶻSᶻ) - h Σ Sᶻ`, the S = 1 analogue of `ref_xxz`."""
function ref_xxz_s1(L; J = 1.0, Delta = 1.0, h = 0.0)
    terms = Term[]
    for j in 1:(L - 1)
        push!(terms, Term(J * Delta, "Sz" => j, "Sz" => j + 1))
        push!(terms, Term(J / 2, "S+" => j, "S-" => j + 1))
        push!(terms, Term(J / 2, "S-" => j, "S+" => j + 1))
    end
    h == 0 || append!(terms, [Term(-h, "Sz" => j) for j in 1:L])
    obs = [bond_average("ss_nn", SS_PAIRS, L; coefs = SS_COEFS), site_average("sz", "Sz", L)]
    return GenericModel("S=1", L, terms; conserved = ["Sz"], name = "ref_xxz_s1",
        params = (J = J, Delta = Delta, h = h), observables = obs)
end

"""
Purification of `model` in `ens` at `betas` (method keywords `kwargs`) and the reference `ref`
(ED by default); prints the max error of each column and tests it against `tol` (`tol_lnZ` for
lnZ and entropy). Returns `(pur, ref)`."""
function check_vs_ed(model, ens, betas; tol = 1.0e-4, tol_lnZ = 3.0e-4,
        ref = simulate(ExactDiag(), model, betas; ensemble = ens), kwargs...)
    t = @elapsed pur = simulate(Purification(; kwargs...), model, betas; ensemble = ens)
    errs = compare(pur, ref)
    @printf("  %-58s %-6s %5.1f s  χ %3d |", describe(model) * " " * describe(ens),
        first(pur.meta["evolver"], 4), t, maximum(pur.meta["maxlinkdim"]))
    println(join([@sprintf(" %s %.1e", n, e) for (n, e) in errs]))
    flush(stdout)
    @test !isempty(errs)
    for (n, e) in errs
        @test e < (n in ("lnZ", "entropy") ? tol_lnZ : tol)
    end
    return pur, ref
end

# The amplitudes of a small MPS as a dense vector, site 1 slowest (the order of `dense_vector`),
# contracted with plain arrays: compiles much faster than `dense_vector`, which contracts
# block-sparse ITensors of every order up to the number of sites.
function mps_vector(psi::MPS)
    psi = dense(psi)
    N = length(psi)
    v = ones(1, 1)                       # (configurations of sites 1 … k-1) × (left link of k)
    for k in 1:N
        l, s, r = linkind(psi, k - 1), siteind(psi, k), linkind(psi, k)     # l, r: nothing at the ends
        χl, χr = isnothing(l) ? 1 : dim(l), isnothing(r) ? 1 : dim(r)
        A = reshape(Array(psi[k], filter(!isnothing, [l, s, r])...), χl, dim(s), χr)
        w = reshape(v * reshape(A, χl, :), size(v, 1), dim(s), χr)
        v = reshape(permutedims(w, (2, 1, 3)), :, χr)           # site k becomes the fastest
    end
    return vec(v)
end

# Position in `mps_vector` (site 1 slowest) of the configuration x₁ f(x₁) x₂ f(x₂) … of the
# 2L sites P₁ A₁ P₂ A₂ …
function copy_index(x, f, d)
    c = collect(Iterators.flatten((s, f[s]) for s in x))
    return 1 + sum((c[k] - 1) * d^(length(c) - k) for k in eachindex(c))
end

# ρ_P = Tr_A |ψ⟩⟨ψ| as a dense dᴸ × dᴸ matrix, basis ordered as `sector_states` (site 1 slowest),
# from the amplitudes `v` on the 2L sites P₁ A₁ P₂ A₂ … (order of `mps_vector`) or from the MPS.
function reduced_density_matrix(v::AbstractVector, d)
    L = round(Int, log(d, length(v))) ÷ 2
    T = reshape(v, ntuple(_ -> d, 2L))                           # axis k ↔ MPS site 2L + 1 - k
    M = reshape(permutedims(T, [2:2:(2L); 1:2:(2L)]), d^L, d^L)  # rows P_L … P₁, columns A_L … A₁
    return M * M'
end
reduced_density_matrix(psi::MPS, d) = reduced_density_matrix(mps_vector(psi), d)

# Π/D for the ensemble, in the same basis.
function sector_density_matrix(st, L, ens)
    d = local_dim(st)
    states = sector_states(st, L, ens)
    ρ = zeros(d^L, d^L)
    for x in states
        i = 1 + sum((x[j] - 1) * d^(L - j) for j in 1:L)
        ρ[i, i] = 1 / length(states)
    end
    return ρ
end

# Independent pair-creation construction of the canonical β = 0 state:
# ∏ₖ (Σ_j o_{k,P_j} o_{k,A_j})^{n_k} |x0⟩ for
# `pairs = [(o₁, n₁), (o₂, n₂), …]` on the 2L sites P₁ A₁ P₂ A₂ …, with the operator algebra of
# the ED code (`operator_matrix`: Jordan–Wigner strings, independent of MPS and OpSum).
# Returns the normalized amplitudes in the order of `mps_vector` (site 1 slowest).
function pair_state(st, x0::Vector{Int}, pairs)
    N, d = length(x0), local_dim(st)
    states = [reverse(collect(c)) for c in Iterators.product(ntuple(_ -> 1:d, N)...)]
    basis = EDBasis(st, vec(states))
    v = zeros(ComplexF64, length(basis))
    v[basis.index[x0]] = 1
    for (o, n) in pairs
        P = operator_matrix([Term(1.0, o => 2j - 1, o => 2j) for j in 1:(N ÷ 2)], basis)
        for _ in 1:n
            v = P * v
        end
    end
    @assert maximum(abs, imag(v)) < 1.0e-12
    return real(v) / norm(v)
end

@testset verbose = true "purification" begin
    @testset "β = 0 state: amplitudes, ancilla map, Tr_A = Π/D" begin
        # (site type, L, ensemble, conserved charges, expected ancilla map f)
        cases = [
            ("Electron", 3, GrandCanonical(), ["Nup", "Ndn"], [4, 3, 2, 1]),
            ("Electron", 3, Canonical(Nup = 2, Ndn = 1), ["Nup", "Ndn"], [1, 2, 3, 4]),
            ("Electron", 3, Canonical(Nup = 2), ["Nup", "Ndn"], [3, 4, 1, 2]),
            ("Electron", 3, Canonical(Nup = 2), String[], [1, 2, 3, 4]),
            ("S=1/2", 4, GrandCanonical(), ["Sz"], [2, 1]),
            ("S=1/2", 4, Canonical(Sz = 0), ["Sz"], [1, 2]),
            ("S=1", 3, GrandCanonical(), ["Sz"], [3, 2, 1]),
            ("S=1", 3, Canonical(Sz = 1), ["Sz"], [1, 2, 3]),
            ("Fermion", 4, GrandCanonical(), ["N"], [2, 1]),
            ("Fermion", 4, GrandCanonical(), String[], [1, 2]),
            ("Fermion", 4, Canonical(N = 2), ["N"], [1, 2]),
        ]
        for (st, L, ens, cons, f) in cases
            b = infinite_temperature_mps(st, L, ens; conserve = cons)
            d = local_dim(st)
            D = sector_dimension(st, L, ens)
            @test exp(b.lnD) ≈ D
            @test b.ancilla_map == f
            @test b.conserve == cons
            @test hasqns(b.psi) == !isempty(cons)
            # exactly D^{-1/2} on every |x⟩_P|f(x)⟩_A with x in the ensemble, 0 elsewhere
            w = zeros(d^(2L))
            for x in sector_states(st, L, ens)
                w[copy_index(x, f, d)] = 1 / sqrt(D)
            end
            @test maximum(abs.(mps_vector(b.psi) .- w)) < 1.0e-12
            @test maximum(abs.(reduced_density_matrix(b.psi, d) .- sector_density_matrix(st, L, ens))) < 1.0e-12
            ens isa GrandCanonical && @test linkdims(b.psi) == [isodd(k) ? d : 1 for k in 1:(2L - 1)]
        end
        @test_throws ArgumentError infinite_temperature_mps("S=1/2", 4, Canonical(Sz = 3); conserve = ["Sz"])
        # sector protection: on the ancillas, the copied charges have their own QN name (several
        # are packed into one), the flipped ones share the physical name (QN values in units of
        # 1/2), so the physical sector is conserved on its own
        flux_of(args...; kw...) = flux(infinite_temperature_mps(args...; kw...).psi)
        @test flux_of("Fermion", 4, Canonical(N = 2); conserve = ["N"]) == QN(("N", 4), ("N_A", 4))
        @test flux_of("S=1/2", 4, Canonical(Sz = 0); conserve = ["Sz"]) == QN(("Sz", 0), ("Sz_A", 0))
        @test flux_of("Electron", 3, Canonical(Nup = 2, Ndn = 1); conserve = ["Nup", "Ndn"]) ==
            QN(("Nup", 4), ("Ndn", 2), ("NupNdn_A", 4 + (2 * 3 + 1) * 2))
        @test flux_of("Electron", 3, Canonical(Nup = 2); conserve = ["Nup", "Ndn"]) ==
            QN(("Nup", 4), ("Ndn", 6), ("Nup_A", 4))
        @test flux_of("S=1/2", 4; conserve = ["Sz"]) == QN("Sz", 0)
    end

    @testset "β = 0 state: pair-creation cross-check" begin
        # ∏_σ (Σ_j c†_{P_jσ} c†_{A_jσ})^{N_σ}|0⟩ = Σ_x ε(x)|x⟩_P|x⟩_A with signs ε(x) = ±1 from
        # reordering the fermion operators: the same |amplitudes| and Tr_A = Π/D as the copy
        # state, hence identical thermal results (ρ(β) ∝ e^{-βH/2} Tr_A|ψ₀⟩⟨ψ₀| e^{-βH/2})
        L = 3
        ens = Canonical(Nup = 2, Ndn = 1)
        v = mps_vector(infinite_temperature_mps("Electron", L, ens; conserve = ["Nup", "Ndn"]).psi)
        pair = pair_state("Electron", fill(1, 2L), [("Cdagup", 2), ("Cdagdn", 1)])     # from |0⟩
        @test abs(dot(pair, v)) < 0.99                    # the signs ε(x) are not all equal
        @test maximum(abs.(abs.(pair) .- abs.(v))) < 1.0e-12
        @test maximum(abs.(reduced_density_matrix(pair, 4) .- sector_density_matrix("Electron", L, ens))) < 1.0e-12
        # spins: (Σ_j S⁺_{P_j} S⁺_{A_j})^n |↓…↓⟩ is the copy state itself
        v = mps_vector(infinite_temperature_mps("S=1/2", 4, Canonical(Sz = 0); conserve = ["Sz"]).psi)
        @test maximum(abs.(pair_state("S=1/2", fill(2, 8), [("S+", 2)]) .- v)) < 1.0e-12
    end

    @testset "β = 0 is exact on every lattice" begin
        # ln Z = ln D, E = Tr(ΠH)/D and every average, with JW strings across ancillas; also
        # without quantum numbers (by choice, or because the model has none)
        for (model, ens, kw) in [
                (ref_hubbard(4; mu = 0.3), GrandCanonical(), NamedTuple()),
                (ref_hubbard(4; mu = 0.3), Canonical(Nup = 2, Ndn = 1), NamedTuple()),
                (ref_hubbard(4; mu = 0.3), Canonical(Nup = 2), NamedTuple()),
                (ref_xxz_s1(3; h = 0.3), Canonical(Sz = 1), NamedTuple()),
                (ref_spinless(6; t2 = 0.4, V = 1.0), GrandCanonical(), NamedTuple()),
                (ref_spinless(6; t2 = 0.4, V = 1.0), Canonical(N = 2), NamedTuple()),
                (Hubbard(Cylinder(2, 2); U = 4.0, mu = 0.3), Canonical(Nup = 2), NamedTuple()),
                (SpinlessFermions(Cylinder(3, 3); t2 = 0.3, V = 1.0, mu = 0.2), Canonical(N = 4), NamedTuple()),
                (SpinlessFermions(Chain(6; periodic = true); V = 1.0, mu = 0.2), GrandCanonical(), NamedTuple()),
                (Heisenberg(Cylinder(2, 3); J2 = 0.5), Canonical(Sz = 1), NamedTuple()),
                (ref_hubbard(4; mu = 0.3), Canonical(Nup = 2), (conserve_qns = false,)),
                (TransverseFieldIsing(Chain(6); hx = 0.7, hz = 0.2), GrandCanonical(), NamedTuple()),
            ]
            pur = simulate(Purification(; kw...), model, [0.0]; ensemble = ens)
            @test isempty(pur.meta["conserve"]) == (!isempty(kw) || model isa TransverseFieldIsing)
            ed = simulate(ExactDiag(), model, [0.0]; ensemble = ens)
            @test maximum(last.(compare(pur, ed))) < 1.0e-12
            L = nsites(model)
            @test pur["lnZ"][1] ≈ log(sector_dimension(sitetype(model), L, ens)) / L atol = 1.0e-12
            @test pur.meta["nsteps"] == [0]
            if model isa GenericModel && sitetype(model) == "Fermion"   # ⟨n⟩ = filling, no coherence
                @test pur["density"][1] ≈ (ens isa Canonical ? 2 / L : 0.5) atol = 1.0e-12
                @test abs(pur["cdagc_1_$L"][1]) < 1.0e-12
            end
        end
    end

    @testset "chains vs ED (TEBD)" begin
        betas = [0.5, 1.0, 2.0]
        pur, _ = check_vs_ed(ref_hubbard(4), Canonical(Nup = 2, Ndn = 2), betas)
        @test pur.names == ["energy", "docc", "density", "ss_nn", "specific_heat", "entropy", "lnZ"]
        @test pur.meta["evolver"] == "TEBD()"
        check_vs_ed(ref_hubbard(4), Canonical(Nup = 2, Ndn = 1), betas)
        check_vs_ed(ref_hubbard(4; mu = 0.3), GrandCanonical(), betas)
        # partial sector: Ndn stays a QN through the ancilla map Emp↔Dn, Up↔UpDn
        model = ref_hubbard(4; mu = 0.3)
        pur, _ = check_vs_ed(model, Canonical(Nup = 2), [0.5, 1.0])
        @test pur.meta["conserve"] == ["Nup", "Ndn"]
        @test pur.meta["ancilla_map"] == [3, 4, 1, 2]
        @test pur.meta["D"] ≈ 6 * 16
        # spins
        tol = (tol = 3.0e-5, tol_lnZ = 3.0e-5)
        check_vs_ed(ref_xxz(8), Canonical(Sz = 0), betas; tol...)
        check_vs_ed(ref_xxz(8; Delta = 0.5), Canonical(Sz = 1), betas; tol...)
        pur, _ = check_vs_ed(ref_xxz(8; h = 0.3), GrandCanonical(), betas; tol...)
        @test pur.meta["conserve"] == ["Sz"]
        check_vs_ed(ref_xxz_s1(4; Delta = 0.7), Canonical(Sz = 0), betas; tol = 5.0e-5, tol_lnZ = 1.0e-4)
        check_vs_ed(ref_xxz_s1(4; h = 0.3), GrandCanonical(), betas; tol = 5.0e-5, tol_lnZ = 1.0e-4)
    end

    @testset "evolvers: TDVP, the :auto rule, switching" begin
        # TDVP on a chain: the same results as TEBD, with a much smaller step error
        pur, _ = check_vs_ed(ref_hubbard(4), Canonical(Nup = 2, Ndn = 2), [0.5, 1.0, 2.0];
            evolver = TDVP(), dbeta = 0.1, tol = 1.0e-5, tol_lnZ = 2.0e-5)
        @test pur.meta["evolver"] == string(TDVP())
        @test pur.meta["evolver_rule"] == "user"
        # next-nearest neighbours: J2, and t2 with Jordan–Wigner strings through the ancillas
        # (TDVP step error ≲ 2e-6 at dβ = 0.2)
        tdvp = (evolver = TDVP(), dbeta = 0.2, tol = 1.0e-5, tol_lnZ = 2.0e-5)
        model = SpinlessFermions(Chain(6); t2 = 0.4, V = 1.0, mu = 0.2)
        check_vs_ed(model, Canonical(N = 2), [0.5, 1.0]; tdvp...)
        check_vs_ed(model, GrandCanonical(), [0.5, 1.0]; tdvp...)
        check_vs_ed(Heisenberg(Chain(8); J2 = 0.5), Canonical(Sz = 1), [0.5, 1.0]; tdvp...)
        # :auto: TEBD while the largest gate (d^w, w MPS sites incl. ancillas) is ≤ 128, else
        # SwapTEBD
        for (model, ev, w) in [
                (Heisenberg(Chain(8)), "TEBD()", 3),                 # 2³
                (Hubbard(Chain(4)), "TEBD()", 3),                    # 4³
                (Heisenberg(Cylinder(4, 2)), "TEBD()", 5),           # 2⁵
                (Heisenberg(Cylinder(4, 3)), "TEBD()", 7),           # 2⁷ = 128
                (Hubbard(Cylinder(2, 2)), "SwapTEBD()", 5),          # 4⁵
                (Heisenberg(Chain(6; periodic = true)), "SwapTEBD()", 11),
            ]
            m = simulate(Purification(), model, [0.0]).meta
            @test m["evolver"] == ev
            @test occursin("(w = $w MPS sites)", m["evolver_rule"])
            @test occursin("evolver=" * ev, m["method"])
        end
        # switching evolvers on the way: TEBD to β = 0.5, then TDVP to β = 1
        model = ref_xxz(6; h = 0.2)
        ps = infinite_temperature_state(model, Canonical(Sz = 1))
        @test ps.evolver == TEBD()
        cool_to!(ps, 0.5)
        cool_to!(ps, 1.0; evolver = TDVP(), dbeta = 0.1)
        @test (ps.beta, ps.nsteps) == (1.0, 15)
        @test length(ps.propagators) == 2
        ed = simulate(ExactDiag(), model, [1.0]; ensemble = Canonical(Sz = 1))
        th = thermodynamics(ps)
        @test th.energy ≈ ed["energy"][1] atol = 1.0e-5
        @test th.lnZ ≈ ed["lnZ"][1] atol = 1.0e-5
    end

    @testset "periodic chains, ladders, cylinders vs ED" begin
        # TDVP (step error ≲ 1e-6 at dβ = 0.2) isolates the lattice handling: terms, wrap bonds,
        # Jordan–Wigner strings, β = 0 states. (:auto would pick SwapTEBD for all but the spin
        # ladder, TEBD with 5-site windows there; SwapTEBD is checked in the next set.)
        betas = [0.5, 1.0]
        tdvp = (evolver = TDVP(), dbeta = 0.2, tol = 1.0e-5, tol_lnZ = 2.0e-5)
        # periodic chain: the wrap bond spans 2L - 1 MPS sites
        check_vs_ed(Heisenberg(Chain(6; periodic = true)), Canonical(Sz = 0), betas; tdvp...)
        # spin ladder
        check_vs_ed(Heisenberg(Cylinder(4, 2)), Canonical(Sz = 0), betas; tdvp...)
        # Hubbard ladder: canonical, partial sector, grand canonical
        model = Hubbard(Cylinder(2, 2); U = 4.0, mu = 0.3)
        for (ens, b) in ((Canonical(Nup = 2, Ndn = 2), betas), (Canonical(Nup = 2), [0.5]), (GrandCanonical(), [0.5]))
            check_vs_ed(model, ens, b; tdvp...)
        end
        # Ly = 3 cylinder with diagonal t2 (range 5); periodic chain of spinless fermions: JW
        # strings through the ancillas across the whole system
        model = SpinlessFermions(Cylinder(3, 3); t2 = 0.3, V = 1.0, mu = 0.2)
        pur, _ = check_vs_ed(model, Canonical(N = 4), [0.5]; tdvp..., dbeta = 0.25)
        @test pur.meta["conserve"] == ["N"]
        model = SpinlessFermions(Chain(6; periodic = true); t2 = 0.3, V = 1.0, mu = 0.2)
        pur, _ = check_vs_ed(model, GrandCanonical(), [0.5]; tdvp...)
        @test pur.meta["conserve"] == ["N"]
    end

    @testset "evolvers: SwapTEBD (the :auto choice for large gates) vs ED" begin
        # Two-site gates and fermionic swaps through the ancillas: Hubbard 2 × 2 (wrap bonds of
        # range 2, both canonical charges copied onto the ancillas, and a partial sector) and a
        # periodic spinless chain with t2 (the wrap bond's swaps cross every other site).
        # Trotter error ∝ dβ², as for TEBD: convergence_check (dβ = 0.1, 0.05) must bound the
        # error of its Richardson extrapolation (+ 1e-6), and 2 × its step error estimate (the
        # Richardson correction) + the truncation estimate must bound the error of the dβ = 0.05
        # run (true whenever halving dβ divides the step error by ≥ 2.5).
        betas = [0.5, 1.0]
        hub = Hubbard(Cylinder(2, 2); U = 4.0, mu = 0.3)
        spl = SpinlessFermions(Chain(6; periodic = true); t2 = 0.3, V = 1.0, mu = 0.2)
        for (model, ens) in ((hub, Canonical(Nup = 2, Ndn = 2)), (hub, Canonical(Nup = 2)), (spl, GrandCanonical()))
            ed = simulate(ExactDiag(), model, betas; ensemble = ens)
            cc = convergence_check(Purification(dbeta = 0.1), model, betas; ensemble = ens,
                maxdim_factor = 0.5, cutoff_factor = 100)
            fine = cc.runs[end]
            @test fine.meta["evolver"] == "SwapTEBD()"
            @test startswith(fine.meta["evolver_rule"], "auto")
            for n in cc.result.names
                @test all(abs.(cc.result[n] .- ed[n]) .≤ errorbars(cc.result, n) .+ 1.0e-6)
                @test all(abs.(fine[n] .- ed[n]) .≤ 2 .* cc.step_error[n] .+ cc.truncation_error[n] .+ 1.0e-6)
            end
            println("  SwapTEBD ", describe(model), " ", describe(ens), ": max error dβ = 0.05 ",
                join((@sprintf("%s %.1e", n, maximum(abs.(fine[n] .- ed[n]))) for n in ("energy", "lnZ")), " "),
                ", Richardson ", join((@sprintf("%s %.1e", n, maximum(abs.(cc.result[n] .- ed[n])))
                    for n in ("energy", "lnZ")), " "), ", χ ", maximum(fine.meta["maxlinkdim"]))
        end
    end

    @testset "free fermions on a ladder vs exact" begin
        # canonical and grand canonical, against the exact free-fermion results (TDVP, as for
        # the spin ladder above)
        model = SpinlessFermions(Cylinder(4, 2); mu = 0.3)
        betas = [0.5, 1.0]
        for ens in (GrandCanonical(), Canonical(N = 4))
            ff = free_fermion_thermodynamics(model, betas; ensemble = ens)
            pur, _ = check_vs_ed(model, ens, betas; ref = ff, evolver = TDVP(), dbeta = 0.2,
                tol = 1.0e-5, tol_lnZ = 2.0e-5)
            @test Set(first.(compare(pur, ff))) == Set(["energy", "density", "specific_heat", "entropy", "lnZ"])
        end
    end

    @testset "error control: step error ∝ dβ², Richardson (convergence_check)" begin
        # no truncation at all (cutoff 0, maxdim above the exact rank 4⁴), so the runs differ only
        # by the step error, which must scale as dβ²; at U = 4 this needs dβ ≤ 0.1 (from dβ = 0.2
        # to 0.1 the error changes only by ≈ 2.8: higher orders still matter)
        model = ref_hubbard(4; mu = 0.3)
        betas = [0.25, 0.5, 1.0]
        ed = simulate(ExactDiag(), model, betas)
        cc = convergence_check(Purification(dbeta = 0.1, cutoff = 0.0, maxdim = 1000), model, betas;
            dbeta_levels = 3, maxdim_factor = 1, cutoff_factor = 1)
        @test length(cc.runs) == 3
        @test [r.meta["dbeta"] for r in cc.runs] == [0.1, 0.05, 0.025]
        # every step is halved exactly, also where β is not a multiple of dbeta (to β = 0.25:
        # 3 steps of 1/12, then 6, then 12, whereas dbeta = 0.05 alone would take 5 steps of 0.05)
        @test [r.meta["nsteps"] for r in cc.runs] == [[3, 6, 11], [6, 12, 22], [12, 24, 44]]
        @test cc.result.meta["dbetas"] == [0.1, 0.05, 0.025]
        @test cc.truncation_run === nothing
        fine = cc.runs[end]
        for n in ("energy", "docc", "entropy", "lnZ")
            @printf("  %-8s ratio %s  |fine - ED| %s  |Richardson - ED| %s  est. %s\n", n,
                join([@sprintf("%.2f", r) for r in cc.ratio[n]], " "),
                join([@sprintf("%.1e", abs(x)) for x in fine[n] .- ed[n]], " "),
                join([@sprintf("%.1e", abs(x)) for x in cc.result[n] .- ed[n]], " "),
                join([@sprintf("%.1e", x) for x in errorbars(cc.result, n)], " "))
            @test all(3.6 .< cc.ratio[n] .< 4.4)
        end
        flush(stdout)
        for n in cc.result.names
            err = abs.(cc.result[n] .- ed[n])
            @test all(err .≤ errorbars(cc.result, n) .+ 1.0e-10)
            @test all(iszero, cc.truncation_error[n])
            # the extrapolation gains a factor ≥ 10 (or is exact to 1e-8)
            fe = abs.(fine[n] .- ed[n])
            @test all((err .< fe ./ 10) .| (err .< 1.0e-8))
        end
        @test_throws ArgumentError convergence_check(Purification(), model, betas; dbeta_levels = 1)
        @test_throws ArgumentError convergence_check(Purification(), model, betas; maxdim_factor = 0)
        @test_throws ArgumentError convergence_check(Purification(), model, betas; maxdim_factor = 2, cutoff_factor = 100)
    end

    @testset "error control: truncation report" begin
        # a deliberately small maxdim: the discarded weight is reported, and the loose/tight
        # comparison of convergence_check sees the error that the truncation causes
        model = ref_xxz(10)
        ens = Canonical(Sz = 0)
        betas = [0.5, 1.0, 2.0]
        ed = simulate(ExactDiag(), model, betas; ensemble = ens)
        cc = convergence_check(Purification(dbeta = 0.1, maxdim = 8), model, betas; ensemble = ens,
            maxdim_factor = 8)
        pur, tight = cc.runs[end], cc.truncation_run
        @test all(pur.meta["maxlinkdim"] .≤ 8)
        @test issorted(pur.meta["truncerr"]) && pur.meta["truncerr"][end] > 1.0e-6
        @test issorted(pur.meta["infidelity_estimate"])
        @test tight.meta["truncerr"][end] < 1.0e-3 * pur.meta["truncerr"][end]
        errE = abs.(pur["energy"] .- ed["energy"])
        @printf("  maxdim 8: Σε %s  ½(Σ√ε)² %s  |ΔE| %s  |ΔlnZ| %s  estimate |E(64) - E(8)| %s\n",
            join([@sprintf("%.1e", x) for x in pur.meta["truncerr"]], " "),
            join([@sprintf("%.1e", x) for x in pur.meta["infidelity_estimate"]], " "),
            join([@sprintf("%.1e", x) for x in errE], " "),
            join([@sprintf("%.1e", abs(x)) for x in pur["lnZ"] .- ed["lnZ"]], " "),
            join([@sprintf("%.1e", x) for x in cc.truncation_error["energy"]], " "))
        @test maximum(errE) > 1.0e-5                       # the truncation is visible …
        # … and bounded by the state error: |Δ⟨h⟩| ≤ 2‖h‖ √(1 - F²) ≈ 2‖h‖ Σ√ε, ‖h‖ ≤ 3/4 per bond
        @test all(errE .≤ 2 * 0.75 .* sqrt.(2 .* pur.meta["infidelity_estimate"]) .+ 1.0e-5)
        # the tightened run estimates the error of the truncated one (up to the step error)
        @test all(abs.(cc.truncation_error["energy"] .- errE) .< 0.2 .* errE .+ 1.0e-5)
        # S = lnZ + βE gets the sum of their estimates, which bounds its error
        @test all(abs.(pur["entropy"] .- ed["entropy"]) .≤ cc.truncation_error["entropy"] .+ 1.0e-5)
    end

    @testset "error control: thermodynamic consistency" begin
        model = ref_xxz(8; h = 0.3)
        td = simulate(Purification(dbeta = 0.05), model, 0:0.1:3)
        cc = consistency_check(td)
        @test cc.betas == td.betas[4:(end - 3)]
        @printf("  max |E + dlnZ/dβ| %.1e (fd %.1e)  max |C + β² dE/dβ| %.1e (fd %.1e)  min S %.3f  max ΔE %.1e\n",
            maximum(abs, cc.energy_residual), maximum(cc.energy_fd_error),
            maximum(abs, cc.specific_heat_residual), maximum(cc.specific_heat_fd_error),
            cc.min_entropy, cc.max_energy_increase)
        # residuals at the level of the step error (≈ 1e-6), not of the columns (≈ 0.1–1)
        @test maximum(abs, cc.energy_residual) < 1.0e-5
        @test maximum(abs, cc.specific_heat_residual) < 1.0e-4
        @test maximum(cc.energy_fd_error) < 1.0e-5
        @test cc.min_entropy > 0
        @test cc.max_energy_increase < 0
        # a broken ln Z (here: off by 1e-3 β²) is detected
        bad = deepcopy(td)
        setcolumn!(bad, "lnZ", td["lnZ"] .+ 1.0e-3 .* td.betas .^ 2)
        @test maximum(abs, consistency_check(bad).energy_residual) > 1.0e-3
        # columns that are missing give nothing; too few or unsorted β values are errors
        nolnz = ThermalData("x", td.betas)
        setcolumn!(nolnz, "energy", td["energy"])
        c2 = consistency_check(nolnz; points = 5)
        @test c2.energy_residual === nothing && c2.specific_heat_residual === nothing
        @test c2.min_entropy === nothing && c2.max_energy_increase < 0
        @test_throws ArgumentError consistency_check(simulate(Purification(), model, [0.0, 0.1, 0.2]))
        @test_throws ArgumentError consistency_check(td; points = 6)
    end

    @testset "building blocks: PurifiedState, cool!, cool_to!, thermodynamics" begin
        L = 6
        model = ref_xxz(L; h = 0.2)
        ens = Canonical(Sz = 1)
        D = binomial(L, 2)
        ps = infinite_temperature_state(model, ens)
        th = thermodynamics(ps)
        @test (ps.beta, ps.nsteps, th.specific_heat) == (0.0, 0, 0.0)
        @test (ps.truncerr, ps.sqrt_truncerr) == (0.0, 0.0)
        @test th.lnZ ≈ log(D) / L atol = 1.0e-14
        @test th.entropy ≈ th.lnZ atol = 1.0e-14
        cool!(ps, 0.5)
        cool_to!(ps, 1.0)
        @test (ps.beta, ps.nsteps) == (1.0, 20)
        @test 0 ≤ ps.truncerr < 1.0e-8
        pur = simulate(Purification(), model, [0.5, 1.0]; ensemble = ens)
        th = thermodynamics(ps)
        for n in ("energy", "specific_heat", "entropy", "lnZ")
            @test getfield(th, Symbol(n)) ≈ pur[n][2] atol = 1.0e-12
        end
        @test ps.truncerr ≈ pur.meta["truncerr"][2] rtol = 1.0e-6
        @test expectation(ps, hamiltonian(ps)) / L ≈ th.energy atol = 1.0e-12
        @test measure(ps, default_observables(model))["ss_nn"] ≈ pur["ss_nn"][2] atol = 1.0e-12
        @test occursin("β = 1.0", sprint(show, ps)) && occursin("TEBD()", sprint(show, ps))
        # a custom observable at the current β
        corr = [correlator("szsz_1_$L", "Sz", 1, "Sz", L)]
        cache = ObservableMPOs(corr, ps)
        ed = simulate(ExactDiag(), model, [1.0]; ensemble = ens, observables = corr)
        @test measure(cache, ps)["szsz_1_$L"] ≈ ed["szsz_1_$L"][1] atol = 1.0e-5
        @test thermodynamics(ps).energy ≈ ed["energy"][1] atol = 1.0e-5
        # copies evolve independently; uneven increments land exactly on the target
        ps2 = cool!(copy(ps), 0.5)
        @test (ps.beta, ps.nsteps, ps2.beta, ps2.nsteps) == (1.0, 20, 1.5, 30)
        @test thermodynamics(ps).energy ≈ th.energy atol = 1.0e-13
        cool_to!(ps2, 1.53)
        @test (ps2.beta, ps2.nsteps) == (1.53, 31)
        cool_to!(ps2, 1.53)
        @test ps2.nsteps == 31
        # substeps: the schedule of dbeta (here 1 step of 0.03 to 1.56), each step split in 3
        cool_to!(ps2, 1.56; substeps = 3)
        @test (ps2.beta, ps2.nsteps) == (1.56, 34)
        @test_throws ArgumentError cool_to!(ps2, 2.0; substeps = 0)
        @test_throws ArgumentError cool_to!(ps, 0.5)
        @test_throws ArgumentError cool!(ps, -0.1)
        @test_throws ArgumentError PurifiedState(model, ens, MPS(siteinds("S=1/2", L), "Up"))
    end

    @testset "simulate: columns, meta, non-conserving observable" begin
        model = ref_xxz(4; h = 0.3)
        pur = simulate(Purification(dbeta = 0.1, specific_heat = false), model, [0.0, 0.3, 0.45])
        @test pur.label == "purif"
        @test pur.names == ["energy", "ss_nn", "sz", "entropy", "lnZ"]
        @test pur.meta["nsteps"] == [0, 3, 5]
        @test pur.meta["D"] ≈ 16
        @test pur.meta["ancilla_map"] == [2, 1]
        for k in ("maxlinkdim", "truncerr", "infidelity_estimate", "sector_leak", "nsteps", "elapsed_s")
            @test length(pur.meta[k]) == 3
        end
        @test pur.meta["sector_leak"] == zeros(3)       # grand canonical: no fixed charge
        @test issorted(pur.meta["truncerr"]) && issorted(pur.meta["elapsed_s"])
        @test (pur.meta["dbeta"], pur.meta["cutoff"], pur.meta["maxdim"]) == (0.1, 1.0e-12, 500)
        @test pur.meta["evolver"] == "TEBD()"
        for k in ("model", "ensemble", "method", "L", "sitetype", "time_s", "lnD", "conserve", "evolver_rule")
            @test haskey(pur.meta, k)
        end
        # Sˣ changes Sz: warn and run without quantum numbers (here at β = 0 only, see the header)
        obs = [site_average("sx", "Sx", 4), site_average("sz", "Sz", 4)]
        pur = @test_logs (:warn, r"does not conserve") simulate(Purification(), model, [0.0]; observables = obs)
        @test isempty(pur.meta["conserve"])
        # ED drops the off-block elements of Sˣ (exact for thermal averages) and says so
        ed = @test_logs (:warn, r"sx") simulate(ExactDiag(), model, [0.0]; observables = obs)
        @test maximum(last.(compare(pur, ed))) < 1.0e-12
        # meta["sector_leak"] = max ⟨(Q - Q₀)²⟩: round-off in a canonical run with QNs (here with
        # strong truncation), and Var N = L/4 for the grand-canonical β = 0 state of L = 4
        # spinless fermions measured against Canonical(N = 2)
        fm = SpinlessFermions(Chain(4); V = 2.0)
        can = simulate(Purification(dbeta = 0.1, maxdim = 4), fm, [0.0, 2.0]; ensemble = Canonical(N = 2))
        @test can.meta["truncerr"][end] > 1.0e-4 && maximum(can.meta["sector_leak"]) < 1.0e-12
        ps = infinite_temperature_state(fm, Canonical(N = 2); conserve_qns = false)
        gc = replace_siteinds(infinite_temperature_state(fm; conserve_qns = false).psi, ps.sites)
        @test FiniteTemperatureMPS._purif_sector_leak(gc, FiniteTemperatureMPS._purif_charge_mpos(ps)) ≈ 1.0
    end

    @testset "argument errors" begin
        @test Purification(0.1, 1.0e-10, 64) == Purification(dbeta = 0.1, cutoff = 1.0e-10, maxdim = 64)
        @test Purification(0.1, 1.0e-10, 64; evolver = TDVP()).evolver == TDVP()
        @test_throws ArgumentError Purification(dbeta = 0)
        @test_throws ArgumentError Purification(dbeta = -0.1)
        @test_throws ArgumentError Purification(cutoff = -1)
        @test_throws ArgumentError Purification(maxdim = 0)
        @test_throws ArgumentError Purification(evolver = :fast)
        @test_throws ArgumentError infinite_temperature_state(ref_xxz(4), Canonical(Sz = 5))
        @test_throws ArgumentError simulate(Purification(), ref_xxz(4), [1.0, 0.5])
        @test_throws ArgumentError simulate(Purification(), ref_xxz(4), [-1.0])
    end
end

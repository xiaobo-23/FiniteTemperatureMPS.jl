# Tests of exact diagonalization: ExactDiag (src/core/ed.jl) and the independent bit-representation
# ED, Lanczos, FTLM and free-fermion references (src/ed/).
#
#     OPENBLAS_NUM_THREADS=2 julia --project=. test/runtests.jl ed
#
# What is checked:
# 1. fermion signs of the bit representation on hand-computed matrix elements;
# 2. the bit-ED matrices (H and observables, built from the models' parameters and the bit ED's
#    own operators) equal ExactDiag's `operator_matrix` element by element, and BitED equals
#    ExactDiag in all columns: all built-in models; open and periodic chains, ladders, cylinders;
#    canonical (full and partial sectors) and grand canonical;
# 3. BondModel (bond lists), incl. a complex hopping;
# 4. exact results: 4-site ring, Majumdar–Ghosh point, 16-site ring, atomic limit of Hubbard,
#    free fermions (all observables, both ensembles), Jordan–Wigner solution of the TFIM;
# 5. Lanczos ground and excited states;
# 6. FTLM: exact when every block is small, error bars cover the ED values (fixed seeds),
#    `nexact` improves low T, meta keys, complex H, observables projected onto the Ritz vectors
#    (many β values) = evaluated at each β, argument checks;
# 7. ExactDiag: eigenvectors not stored by `simulate`, stored expectation values, off-block
#    observables (warning / error / ignore).

include(joinpath(@__DIR__, "common.jl"))
using SparseArrays, Statistics, Logging
using FiniteTemperatureMPS: operator_matrix, EDBasis, eigen_expectations

maxdev(a, b) = maximum(maximum(abs, a[n] .- b[n]) for n in a.names if haskey(b, n))

# Element-wise difference of the bit-ED matrices and operator_matrix in every block.
function matrix_deviation(model, ens; obs = default_observables(model))
    st, L = sitetype(model), nsites(model)
    worst = 0.0
    for b in bit_blocks(model, ens)
        eb = EDBasis(st, [bit_config(b, s) for s in b.states])
        Hb = bit_hamiltonian(model, b)
        He = operator_matrix(hamiltonian_terms(model), eb; strict = true)
        worst = max(worst, maximum(abs, Hb - He; init = 0.0))
        for o in obs
            Ob = bit_matrix(bit_operator(o.terms, st, L), b)
            worst = max(worst, maximum(abs, Ob - operator_matrix(o.terms, eb); init = 0.0))
        end
    end
    return worst
end

# z-scores (FTLM - ED)/σ of all points with a non-zero error bar; deviations of the others.
function zscores(a, ref)
    z, exact = Float64[], 0.0
    for n in ref.names, i in eachindex(ref.betas)
        σ, d = a.errors[n][i], a[n][i] - ref[n][i]
        σ > 1.0e-10 ? push!(z, d / σ) : (exact = max(exact, abs(d)))
    end
    return z, exact
end

const BETAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

@testset "ed" begin
    @testset "fermion signs of the bit representation (worked examples)" begin
        # three spinless fermions modes (sites 1, 2, 3 = bits 0, 1, 2)
        b2 = bit_basis("Fermion", 3, Canonical(N = 2))
        @test b2.states == UInt64[0b011, 0b101, 0b110]
        hop = bit_operator([Term(1.0, "Cdag" => 3, "C" => 1)], "Fermion", 3)
        A = Matrix(bit_matrix(hop, b2))
        @test A[bit_index(b2, UInt64(0b110)), bit_index(b2, UInt64(0b011))] == -1    # passes site 2
        @test count(!iszero, A) == 1
        b1 = bit_basis("Fermion", 3, Canonical(N = 1))
        @test Matrix(bit_matrix(hop, b1))[bit_index(b1, UInt64(0b100)), bit_index(b1, UInt64(0b001))] == 1
        # one Electron site: |UpDn⟩ = c†↑ c†↓ |0⟩, so c†↓ |Up⟩ = -|UpDn⟩ (bits: ↑ = 0, ↓ = 1)
        be = bit_basis("Electron", 1, GrandCanonical())
        C = Matrix(bit_matrix(bit_operator([Term(1.0, "Cdagdn" => 1)], "Electron", 1), be))
        @test C[bit_index(be, UInt64(0b11)), bit_index(be, UInt64(0b01))] == -1
        @test C[bit_index(be, UInt64(0b10)), bit_index(be, UInt64(0b00))] == 1
        # ... and the same element of the ITensors operator (basis Emp, Up, Dn, UpDn)
        @test local_matrix("Electron", "Cdagdn")[4, 2] == -1
        # state conversions
        @test bit_state("Electron", [4, 1, 2, 3]) == UInt64(0b10_01_00_11)
        @test bit_config("Electron", 4, UInt64(0b10_01_00_11)) == [4, 1, 2, 3]
        @test bit_config("S=1/2", 3, bit_state("S=1/2", [1, 2, 1])) == [1, 2, 1]
        @test bit_index(b2, UInt64(0b111)) == 0
        @test_throws ArgumentError bit_basis("S=1", 3, GrandCanonical())
    end

    cases = [
        (Heisenberg(Chain(8); J2 = 0.4, Delta = 0.7, h = 0.3), [Canonical(Sz = 0), GrandCanonical()]),
        (Heisenberg(Chain(8; periodic = true); J2 = 0.3), [Canonical(Sz = 1), GrandCanonical()]),
        (Heisenberg(Cylinder(4, 2); J2 = 0.5), [Canonical(Sz = 0), GrandCanonical()]),
        (Heisenberg(Cylinder(3, 3); Delta = 1.5, h = 0.2), [Canonical(Sz = 1 // 2), GrandCanonical()]),
        (TransverseFieldIsing(Chain(8); hx = 0.7, hz = 0.2), [GrandCanonical()]),
        (TransverseFieldIsing(Chain(8; periodic = true); hx = 0.5), [GrandCanonical()]),
        (TransverseFieldIsing(Cylinder(3, 3); hx = 1.1, hz = 0.1), [GrandCanonical()]),
        (Hubbard(Chain(5); U = 3.0, t2 = 0.4, V = 0.6, mu = 0.3), [Canonical(Nup = 2, Ndn = 3), GrandCanonical()]),
        (Hubbard(Chain(5; periodic = true); U = 4.0, t2 = -0.2), [Canonical(Nup = 2, Ndn = 2), Canonical(Nup = 3), GrandCanonical()]),
        (Hubbard(Cylinder(3, 2); U = 4.0, V = 0.5, mu = 0.2), [Canonical(Nup = 3, Ndn = 3), GrandCanonical()]),
        (Hubbard(Cylinder(2, 3); U = 2.0, t2 = 0.3), [Canonical(Nup = 3, Ndn = 2)]),
        (SpinlessFermions(Chain(8); V = 2.0, t2 = 0.5, mu = 0.4), [Canonical(N = 4), GrandCanonical()]),
        (SpinlessFermions(Chain(8; periodic = true); V = 1.0, t2 = 0.3), [Canonical(N = 3), Canonical(N = 4), GrandCanonical()]),
        (SpinlessFermions(Cylinder(4, 3); V = 2.0, t2 = 0.2), [Canonical(N = 6)]),
    ]

    @testset "bit-ED matrices = operator_matrix (models × lattices × ensembles)" begin
        for (m, enss) in cases, e in enss
            @test matrix_deviation(m, e) < 1.0e-13
        end
    end

    @testset "BitED = ExactDiag (all columns)" begin
        for (m, enss) in cases, e in enss
            a = simulate(BitED(), m, BETAS; ensemble = e)
            b = simulate(ExactDiag(), m, BETAS; ensemble = e)
            @test a.names == b.names
            @test maxdev(a, b) < 1.0e-12
            @test a.meta["E0"] ≈ b.meta["E0"] atol = 1.0e-12
            @test (a.meta["nstates"], a.meta["nblocks"], a.meta["maxblockdim"]) ==
                (b.meta["nstates"], b.meta["nblocks"], b.meta["maxblockdim"])
        end
        @test_throws ArgumentError simulate(BitED(maxblock = 100), Heisenberg(Chain(10)), [1.0]; ensemble = Canonical(Sz = 0))
    end

    @testset "BondModel" begin
        lad = Cylinder(4, 2)
        bonds = [(b.s1, b.s2) for b in lattice_bonds(lad, :nn)]
        bm = BondModel("S=1/2", 8; exchange = [(i, j, 1.0) for (i, j) in bonds], zfield = [(j, -0.2) for j in 1:8])
        @test conserved_quantities(bm) == ["Sz"]
        ref = simulate(ExactDiag(), Heisenberg(lad; h = 0.2), BETAS; ensemble = Canonical(Sz = 1))
        @test maxdev(simulate(BitED(), bm, BETAS; ensemble = Canonical(Sz = 1)), ref) < 1.0e-12
        @test maxdev(simulate(ExactDiag(), bm, BETAS; ensemble = Canonical(Sz = 1)), ref) < 1.0e-12  # via bit_terms
        # the Hubbard model written as in the header of bit_models.jl
        L, U, μ = 4, 4.0, 0.3
        hb = BondModel("Electron", L; hopping = [(j, j + 1, -1.0) for j in 1:(L - 1)], hubbard = [(j, U) for j in 1:L],
            potential = [(j, -U / 2 - μ) for j in 1:L], constant = L * (U / 4 + μ))
        @test conserved_quantities(hb) == ["Nup", "Ndn"]
        @test maxdev(simulate(BitED(), hb, BETAS), simulate(ExactDiag(), Hubbard(Chain(L); U, mu = μ), BETAS)) < 1.0e-12
        # complex hopping (a flux through a ring) and a spin exchange on Electron sites
        cm = BondModel("Electron", 4; hopping = [(1, 2, -1.0), (2, 3, -1.0 + 0.2im), (3, 4, -1.0), (4, 1, -0.5)],
            hubbard = [(j, 4.0) for j in 1:4], potential = [(j, -2.0) for j in 1:4], exchange = [(1, 3, 0.3)],
            observables = [site_average("docc", "Nupdn", 4)])
        @test eltype(bit_hamiltonian(cm, GrandCanonical())) <: Complex
        @test matrix_deviation(cm, GrandCanonical()) < 1.0e-13
        a = simulate(BitED(), cm, BETAS; ensemble = Canonical(Nup = 2, Ndn = 2))
        @test maxdev(a, simulate(ExactDiag(), cm, BETAS; ensemble = Canonical(Nup = 2, Ndn = 2))) < 1.0e-12
        # detection of the conserved charges
        @test conserved_quantities(BondModel("S=1/2", 3; exchange = [(1, 2, 1.0)], xfield = [(3, 0.5)])) == String[]
        @test conserved_quantities(BondModel("Fermion", 3; hopping = [(1, 3, -1.0)])) == ["N"]
        @test_throws ArgumentError BondModel("S=1/2", 3; exchange = [(1, 4, 1.0)])
        @test_throws ArgumentError BondModel("S=1/2", 3; hopping = [(1, 2, 1.0)])
        @test_throws ArgumentError bit_hamiltonian(bit_operator([Term(1.0, "S+" => 1)], "S=1/2", 2), bit_basis("S=1/2", 2, GrandCanonical()))
    end

    @testset "exact results" begin
        # 4-site Heisenberg ring: E0 = -2J; Majumdar–Ghosh (open, even L, J2 = J/2): E0 = -3JL/8
        @test lanczos_ground_state(Heisenberg(Chain(4; periodic = true); J = 1.3), Canonical(Sz = 0)).energy ≈ -2 * 1.3 atol = 1.0e-12
        @test lanczos_ground_state(Heisenberg(Chain(12); J2 = 0.5), Canonical(Sz = 0)).energy ≈ -3 * 12 / 8 atol = 1.0e-9
        @test simulate(BitED(), Heisenberg(Chain(10); J2 = 0.5), [1.0]; ensemble = Canonical(Sz = 0)).meta["E0"] ≈ -3.75 atol = 1.0e-12
        # 16-site ring (literature value), Lanczos in the 12 870-state sector
        gs = lanczos_ground_state(Heisenberg(Chain(16; periodic = true)), Canonical(Sz = 0))
        @test gs.converged && length(gs.basis) == 12870
        @test gs.energy ≈ -7.142296360 atol = 1.0e-8

        # atomic limit t = 0: Z_site = e^{-β(U/4+μ)} + 2 e^{βU/4} + e^{-β(U/4-μ)}
        U, μ, L = 3.0, 0.4, 4
        td = simulate(BitED(), Hubbard(Chain(L); t = 0.0, U, mu = μ), BETAS)
        for (i, β) in enumerate(BETAS)
            w = [exp(-β * (U / 4 + μ)), 2 * exp(β * U / 4), exp(-β * (U / 4 - μ))]
            z = sum(w)
            @test td["lnZ"][i] ≈ log(z) atol = 1.0e-12
            @test td["energy"][i] ≈ dot(w, [U / 4 + μ, -U / 4, U / 4 - μ]) / z atol = 1.0e-12
            @test td["docc"][i] ≈ w[3] / z atol = 1.0e-12
            @test td["density"][i] ≈ (w[2] + 2w[3]) / z atol = 1.0e-12
        end

        # free fermions: every column against ED (small systems, both ensembles) ...
        for (m, e) in [(Hubbard(Chain(6); U = 0.0, mu = 0.3), GrandCanonical()),
                (Hubbard(Cylinder(3, 2); U = 0.0, t2 = 0.3), Canonical(Nup = 3, Ndn = 2)),
                (Hubbard(Cylinder(3, 2); U = 0.0), Canonical(Nup = 3)),
                (SpinlessFermions(Chain(10; periodic = true); t2 = 0.4, mu = 0.2), GrandCanonical()),
                (SpinlessFermions(Chain(10; periodic = true)), Canonical(N = 4)),
                (SpinlessFermions(Cylinder(4, 3)), Canonical(N = 6))]
            a = free_fermion_reference(m, BETAS; ensemble = e)
            @test a.names == simulate(ExactDiag(), m, [1.0]; ensemble = e).names
            @test maxdev(a, simulate(ExactDiag(), m, BETAS; ensemble = e)) < 1.0e-11
        end
        # ... and against free_fermion_thermodynamics on the 32-site benchmark B8
        b8 = Hubbard(Cylinder(8, 4); U = 0.0)
        for e in (GrandCanonical(), Canonical(Nup = 16, Ndn = 16))
            a = free_fermion_reference(b8, [0.25, 1.0, 8.0]; ensemble = e)
            @test maxdev(free_fermion_thermodynamics(b8, [0.25, 1.0, 8.0]; ensemble = e), a) < 1.0e-11
            @test a["docc"] ≈ fill(0.25, 3) atol = 1.0e-12     # ⟨n↑⟩ = ⟨n↓⟩ = 1/2 (particle-hole symmetry)
        end
        @test_throws ArgumentError free_fermion_reference(HeisenbergChain(L = 4), [1.0])

        # transverse-field Ising chain: Jordan–Wigner free fermions = ED, all columns
        tf = TransverseFieldIsing(Chain(10); hx = 0.5)
        a = tfim_free_fermion_thermodynamics(tf, BETAS)
        @test Set(a.names) == Set(simulate(ExactDiag(), tf, [1.0]).names)
        @test maxdev(a, simulate(ExactDiag(), tf, BETAS)) < 1.0e-12
        @test_throws ArgumentError tfim_free_fermion_thermodynamics(TransverseFieldIsing(Chain(6; periodic = true)), [1.0])
        @test_throws ArgumentError tfim_free_fermion_thermodynamics(TransverseFieldIsing(Chain(6); hz = 0.1), [1.0])
    end

    @testset "Lanczos ground and excited states" begin
        for (m, e) in [(Hubbard(Cylinder(3, 2); U = 4.0, t2 = 0.3), Canonical(Nup = 3, Ndn = 3)),
                (SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6)),
                (TransverseFieldIsing(Chain(10); hx = 0.9), GrandCanonical())]
            H = bit_hamiltonian(m, e)
            E = eigvals(Hermitian(Matrix(H)))
            gs = lanczos_ground_state(H)
            @test gs.converged
            @test gs.energy ≈ E[1] atol = 1.0e-10
            @test norm(H * gs.vector - gs.energy * gs.vector) ≤ 1.0e-8
            ex = lanczos_ground_state(H; orthogonal_to = [gs.vector])          # next state
            @test ex.energy ≈ E[2] atol = 1.0e-8
            @test abs(dot(gs.vector, ex.vector)) < 1.0e-8
            @test lanczos_ground_state(m, e).energy ≈ simulate(ExactDiag(), m, [1.0]; ensemble = e).meta["E0"] atol = 1.0e-10
        end
        Hc = bit_hamiltonian(BondModel("Fermion", 6; hopping = [(j, mod1(j + 1, 6), -cis(0.4)) for j in 1:6]), Canonical(N = 3))
        @test lanczos_ground_state(Hc).energy ≈ eigmin(Hermitian(Matrix(Hc))) atol = 1.0e-10
        E, ψ = lanczos_ground_state(Hc; v0 = randn(MersenneTwister(5), ComplexF64, size(Hc, 1)))
        @test E ≈ eigmin(Hermitian(Matrix(Hc))) atol = 1.0e-10
    end

    @testset "FTLM" begin
        # every block small enough for full ED: FTLM = ED, zero error bars
        m = HubbardChain(L = 4, U = 2.0, mu = 0.3)
        a = simulate(FTLM(nvectors = 2), m, BETAS)
        @test maxdev(a, simulate(ExactDiag(), m, BETAS)) < 1.0e-12
        @test all(n -> all(iszero, a.errors[n]), a.names)
        @test a.meta["nsampled_blocks"] == 0

        # error bars: fixed seeds, every block sampled (fulldim = 0) or mixed (GC, fulldim = 30)
        z, exact = Float64[], 0.0
        for (m, e, fd) in [(Heisenberg(Chain(12)), Canonical(Sz = 0), 0),
                (Hubbard(Chain(6); U = 4.0), Canonical(Nup = 3, Ndn = 3), 0),
                (SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6), 0),
                (Heisenberg(Cylinder(3, 3); J2 = 0.3), GrandCanonical(), 30)]
            ref = simulate(ExactDiag(), m, BETAS; ensemble = e)
            for seed in 1:5
                zs, ex = zscores(simulate(FTLM(nvectors = 20, krylovdim = 60, fulldim = fd, seed = seed), m, BETAS; ensemble = e), ref)
                append!(z, zs)
                exact = max(exact, ex)
            end
        end
        @test length(z) ≥ 400
        @test exact < 1.0e-10                       # zero error bar ⇒ exact (β = 0, conserved sz, …)
        f1, f2, f3 = (mean(abs.(z) .≤ k) for k in 1:3)
        println("   FTLM coverage: $(length(z)) points, within 1σ/2σ/3σ: ",
            join((round(100f; digits = 1) for f in (f1, f2, f3)), " / "), " %")
        # Gaussian: 68.3 / 95.4 / 99.7 %. The points of one run share the random vectors (all β and
        # columns are correlated), so these 20 runs fluctuate by a few %; the fixed seeds give
        # 69.7 / 91.8 / 98.9 % (2800 points of 60 runs: 68.5 / 94.4 / 99.2 %, see src/ed/ftlm.jl).
        @test 0.58 ≤ f1 ≤ 0.8
        @test f2 ≥ 0.88
        @test f3 ≥ 0.97

        # nexact: exact low-lying states make low T accurate; same random vectors otherwise
        m, e = Heisenberg(Chain(12)), Canonical(Sz = 0)
        ref = simulate(ExactDiag(), m, [8.0]; ensemble = e)
        p = simulate(FTLM(nvectors = 10, fulldim = 0, seed = 3), m, [8.0]; ensemble = e)
        q = simulate(FTLM(nvectors = 10, fulldim = 0, seed = 3, nexact = 4), m, [8.0]; ensemble = e)
        @test q.meta["E0"] ≈ ref.meta["E0"] atol = 1.0e-9
        @test q.meta["E_exact"] ≈ diagonalize(m, e).energies[1][1:4] atol = 1.0e-9
        @test p.meta["E0"] ≥ ref.meta["E0"] - 1.0e-9
        for n in ("energy", "entropy", "lnZ")
            @test errorbars(q, n)[1] < 0.2 * errorbars(p, n)[1]
            @test abs(q[n][1] - ref[n][1]) < 3 * errorbars(q, n)[1] + 1.0e-12
        end
        # the original (non-symmetric) observable estimator: same energy, worse at low T
        r = simulate(FTLM(nvectors = 10, fulldim = 0, seed = 3, symmetric = false), m, [8.0]; ensemble = e)
        @test r["energy"] ≈ p["energy"] atol = 1.0e-12
        @test errorbars(r, "szsz_nn")[1] > errorbars(p, "szsz_nn")[1]

        # complex H (random phases) and meta keys
        cm = BondModel("Fermion", 10; hopping = [(j, mod1(j + 1, 10), -cis(0.3)) for j in 1:10], density = [(j, mod1(j + 1, 10), 1.0) for j in 1:10],
            observables = [bond_average("nn", [("N", "N")], [(j, mod1(j + 1, 10)) for j in 1:10])])
        ref = simulate(ExactDiag(), cm, BETAS; ensemble = Canonical(N = 5))
        c = simulate(FTLM(nvectors = 20, fulldim = 0, seed = 11), cm, BETAS; ensemble = Canonical(N = 5))
        zs, ex = zscores(c, ref)
        @test mean(abs.(zs) .≤ 3) ≥ 0.9 && ex < 1.0e-10
        for k in ("nstates", "nblocks", "maxblockdim", "nsampled_blocks", "nvectors", "krylovdim", "seed", "E0",
                "nsamples", "nchains", "tau_int", "time_s", "model", "ensemble", "method")
            @test haskey(c.meta, k)
        end
        @test c.meta["nsamples"] == 20 && length(c.meta["tau_int"]) == length(BETAS)
        @test c.label == "FTLM" && c.names == ref.names

        # more β values than Lanczos steps: the observables (diagonal and sparse, real and
        # complex H) are projected onto the Ritz vectors once per vector; same numbers as the
        # evaluation at each β
        few, many = [0.5, 1.0, 2.0, 4.0], collect(0.1:0.1:4.0)
        f = FTLM(nvectors = 4, krylovdim = 30, seed = 5, nexact = 1, fulldim = 0)
        k = [findfirst(≈(β), many) for β in few]
        for (mm, ee, obs) in [(Hubbard(Chain(6); U = 4.0), Canonical(Nup = 3, Ndn = 3), default_observables(Hubbard(Chain(6)))),
                (cm, Canonical(N = 5), default_observables(SpinlessFermions(Chain(10))))]
            a = simulate(f, mm, many; ensemble = ee, observables = obs)
            b = simulate(f, mm, few; ensemble = ee, observables = obs)
            @test maximum(n -> maximum(abs, a[n][k] - b[n]), b.names) < 1.0e-12
            @test maximum(n -> maximum(abs, a.errors[n][k] - b.errors[n]), b.names) < 1.0e-12
        end

        @test_throws ArgumentError FTLM(nvectors = 1)
        @test_throws ArgumentError FTLM(krylovdim = 1)
        @test_logs (:warn, r"different symmetry blocks") simulate(FTLM(nvectors = 2), HeisenbergChain(L = 4), [1.0];
            ensemble = Canonical(Sz = 0), observables = [site_average("sx", "Sx", 4)])
    end

    @testset "ExactDiag: memory and off-block observables" begin
        m, e = Hubbard(Cylinder(3, 2); U = 4.0), GrandCanonical()
        obs = measurement_list(m, default_observables(m))
        spec = diagonalize(m, e; observables = obs, vectors = false)
        @test spec.vectors === nothing                                   # what simulate does
        td = thermal_averages(spec, BETAS, obs, nsites(m))
        @test maxdev(td, simulate(ExactDiag(), m, BETAS; ensemble = e)) < 1.0e-13
        full = diagonalize(m, e)                                         # default: vectors kept
        @test full.vectors !== nothing && length(full.vectors) == length(full.blocks)
        @test maxdev(thermal_averages(full, BETAS, obs, nsites(m)), td) < 1.0e-12
        @test eigen_expectations(full, obs[2]) ≈ eigen_expectations(spec, obs[2]) atol = 1.0e-12
        @test_throws ArgumentError eigen_expectations(spec, site_average("nup", "Nup", nsites(m)))
        @test sum(length, spec.energies) == 4^6
        # off-block observables: Sˣ leaves every Sᶻ block (exactly 0 after dropping)
        h = HeisenbergChain(L = 6)
        sx = site_average("sx", "Sx", 6)
        for ens in (Canonical(Sz = 0), GrandCanonical())
            r = @test_logs (:warn, r"different symmetry blocks") simulate(ExactDiag(), h, [1.0]; ensemble = ens, observables = [sx])
            @test r["sx"] == [0.0]
            @test_logs (:warn, r"different symmetry blocks") simulate(BitED(), h, [1.0]; ensemble = ens, observables = [sx])
        end
        @test_throws ArgumentError diagonalize(h, GrandCanonical(); observables = [sx], offblock = :error)
        @test_logs min_level = Logging.Warn diagonalize(h, GrandCanonical(); observables = [sx], offblock = :ignore)
        @test_logs min_level = Logging.Warn simulate(ExactDiag(), h, [1.0]; ensemble = Canonical(Sz = 0))
        @test_throws ArgumentError diagonalize(h, GrandCanonical(); offblock = :maybe)
    end
end

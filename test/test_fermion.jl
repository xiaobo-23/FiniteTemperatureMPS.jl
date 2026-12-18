# Tests of the fermion models (HubbardChain, SpinlessFermionChain) and of the exact free-fermion
# solver, against the reference GenericModels of common.jl, exact diagonalization, analytic
# limits (atomic limit, particle–hole symmetry, one particle/one hole, β = 0, ground-state
# degeneracy), brute-force enumeration, and validated L = 8 Hubbard numbers of an earlier code
# (values from check_exact_L8_N4_4.dat reproduced below).

include(joinpath(@__DIR__, "common.jl"))

"""Product-state basis of the whole Hilbert space of `m`."""
full_basis(m) = EDBasis(sitetype(m), sector_states(sitetype(m), nsites(m), (;)))
dense_H(m) = Matrix(operator_matrix(hamiltonian_terms(m), full_basis(m)))

"""Largest deviation over the columns shared by `td` and `ref`."""
maxdiff(td, ref) = maximum(last, compare(td, ref))

"""
Thermodynamics of free fermions with levels `ε` by brute-force enumeration of the 2^L
configurations (all of them if `N === nothing`, else those with N particles): per-site values of
`[energy, density, specific_heat, entropy, lnZ]`, the column order of `free_fermion_thermodynamics`.
"""
function enumerate_free(ε, β; N = nothing)
    L = length(ε)
    occ = [[(c >> (k - 1)) & 1 for k in 1:L] for c in 0:(2^L - 1)]
    N === nothing || filter!(o -> sum(o) == N, occ)
    Es = [sum(o .* ε) for o in occ]
    E0 = minimum(Es)
    w = exp.(-β .* (Es .- E0))
    p = w ./ sum(w)
    lnZ = log(sum(w)) - β * E0
    E = sum(p .* Es)
    var = sum(p .* (Es .- E) .^ 2)
    return [E, sum(p .* sum.(occ)), β^2 * var, lnZ + β * E, lnZ] ./ L
end

"""Chemical potential μ at which Σ_k f(ε_k - μ) = N at inverse temperature β (bisection)."""
function tune_mu(ε, N, β)
    lo, hi = minimum(ε) - 50 / β, maximum(ε) + 50 / β
    for _ in 1:200
        mid = (lo + hi) / 2
        sum(1 ./ (exp.(β .* (ε .- mid)) .+ 1)) < N ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

@testset "fermion" begin
    @testset "Hamiltonians: conventions and reference models" begin
        # Compare with the GenericModel references of common.jl in the full Hilbert space.
        for (U, mu) in ((4.0, 0.0), (3.0, 0.4), (0.0, -0.7))
            @test norm(dense_H(HubbardChain(L = 4, t = 0.8, U = U, mu = mu)) -
                dense_H(ref_hubbard(4; t = 0.8, U = U, mu = mu))) < 1.0e-12
        end
        for (t2, V, mu) in ((0.0, 0.0, 0.0), (0.35, 0.0, 0.2), (0.3, 1.1, -0.4))
            @test norm(dense_H(SpinlessFermionChain(L = 6, t = 0.9, t2 = t2, V = V, mu = mu)) -
                dense_H(ref_spinless(6; t = 0.9, t2 = t2, V = V, mu = mu))) < 1.0e-12
        end
        # t = 0: H is diagonal, with the classical energy of each occupation configuration,
        #   Hubbard:  Σ_j [U (n_j↑ - ½)(n_j↓ - ½) - μ (n_j - 1)] + V Σ_j (n_j - 1)(n_{j+1} - 1),
        #   spinless: V Σ_j n_j n_{j+1} - μ Σ_j n_j.
        U, μ, V = 3.0, 0.4, 0.7
        nup, ndn = [0, 1, 0, 1], [0, 0, 1, 1]          # local states Emp, Up, Dn, UpDn
        m = HubbardChain(L = 4, t = 0.0, U = U, mu = μ, V = V)
        Ecl = map(full_basis(m).states) do x
            n = nup[x] .+ ndn[x]
            sum(U .* (nup[x] .- 0.5) .* (ndn[x] .- 0.5) .- μ .* (n .- 1)) +
                V * sum((n[1:(end - 1)] .- 1) .* (n[2:end] .- 1))
        end
        @test norm(dense_H(m) - Diagonal(Ecl)) < 1.0e-12
        s = SpinlessFermionChain(L = 6, t = 0.0, V = V, mu = μ)
        Ecl = [V * sum(n[1:(end - 1)] .* n[2:end]) - μ * sum(n) for n in (x .- 1 for x in full_basis(s).states)]
        @test norm(dense_H(s) - Diagonal(Ecl)) < 1.0e-12
        # zero couplings add no terms: t2 = 0 keeps nearest-neighbour Trotter windows
        @test maximum(t -> maximum(support(t)) - minimum(support(t)), hamiltonian_terms(SpinlessFermionChain(L = 5))) == 1
        @test length(hamiltonian_terms(SpinlessFermionChain(L = 5))) == 2 * 4
    end

    @testset "MPO (OpSum) and ED matrices agree, incl. observables" begin
        for m in (HubbardChain(L = 3, U = 3.0, mu = 0.4, V = 0.6), SpinlessFermionChain(L = 5, t2 = 0.3, V = 0.7, mu = 0.2))
            st, L = sitetype(m), nsites(m)
            sites = make_sites(st, L)
            b = full_basis(m)
            @test norm(dense_matrix(hamiltonian(m, sites)) - dense_H(m)) < 1.0e-12
            for o in default_observables(m)
                @test norm(dense_matrix(to_mpo(o.terms, sites)) - Matrix(operator_matrix(o.terms, b))) < 1.0e-12
            end
        end
    end

    @testset "lattice models: rings, ladders, cylinders" begin
        @test describe(HubbardChain(L = 4, periodic = true)) ==
            "HubbardChain(L=4, periodic=true, t=1.0, U=4.0, mu=0.0, V=0.0, t2=0.0)"
        @test describe(Hubbard(Cylinder(3, 2))) ==
            "Hubbard(L=6, lattice=Ladder(Lx=3, Ly=2), t=1.0, U=4.0, mu=0.0, V=0.0, t2=0.0)"
        @test describe(SpinlessFermions(Cylinder(4, 3); V = 2.0)) ==
            "SpinlessFermions(L=12, lattice=Cylinder(Lx=4, Ly=3), t=1.0, V=2.0, mu=0.0, t2=0.0)"
        @test nsites(Hubbard(Cylinder(3, 2))) == 6 && lattice(HubbardChain(L = 4)) isa Chain
        # MPO vs ED: hoppings across the periodic wrap and around/along cylinders carry
        # Jordan–Wigner strings
        for m in (Hubbard(Cylinder(2, 2); t2 = 0.3, V = 0.5, mu = 0.2),
                  HubbardChain(L = 4, periodic = true, U = 3.0, mu = 0.4),
                  SpinlessFermions(Cylinder(3, 3); t2 = 0.3, V = 0.7, mu = 0.2))
            @test norm(dense_matrix(hamiltonian(m, make_sites(sitetype(m), nsites(m)))) - dense_H(m)) < 1.0e-12
        end
        # U = V = 0: ED (Jordan–Wigner strings) = free fermions (one-body matrix, no strings)
        betas = [0.5, 1.0, 2.0, 4.0]
        for (m, ens) in ((Hubbard(Cylinder(3, 2); U = 0.0, mu = 0.2, t2 = 0.3), GrandCanonical()),
                         (HubbardChain(L = 4, periodic = true, U = 0.0), Canonical(Nup = 2, Ndn = 1)),
                         (SpinlessFermions(Cylinder(4, 3); t2 = 0.3, mu = 0.1), Canonical(N = 6)))
            ed = simulate(ExactDiag(), m, betas; ensemble = ens)
            @test maxdiff(ed, free_fermion_thermodynamics(m, betas; ensemble = ens)) < 1.0e-10
        end
    end

    @testset "observables conserve the quantum numbers" begin
        @test [o.name for o in default_observables(HubbardChain())] == ["docc", "density", "ss_nn", "nn_nn", "kinetic"]
        @test [o.name for o in default_observables(SpinlessFermionChain())] == ["density", "nn_nn", "kinetic"]
        # strict mode throws if a matrix element leaves a symmetry block
        for m in (HubbardChain(L = 4, V = 0.5), SpinlessFermionChain(L = 6, t2 = 0.3, V = 0.8))
            obs = default_observables(m)
            @test all(ed_blocks(m, GrandCanonical())) do b
                all(o -> size(operator_matrix(o.terms, b; strict = true)) == (length(b), length(b)), obs)
            end
        end
        # QN-conserving MPOs on product states
        m = HubbardChain(L = 4, U = 4.0, mu = 0.3, V = 0.5)
        sites = make_sites("Electron", 4; conserve = conserved_quantities(m))
        r = measure(ObservableMPOs(measurement_list(m, default_observables(m)), sites),
            MPS(sites, ["Up", "Dn", "UpDn", "Emp"]))
        # on-site energies -U/4, -U/4, U/4 - μ, U/4 + μ sum to 0; V Σ (n_j - 1)(n_{j+1} - 1) = -V
        @test r["energy"] ≈ -0.5 / 4
        @test r["docc"] ≈ 1 / 4
        @test r["density"] ≈ 1
        @test r["nn_nn"] ≈ (1 * 1 + 1 * 2 + 2 * 0) / 3
        @test r["ss_nn"] ≈ (1 / 2) * (-1 / 2) / 3      # Sᶻ Sᶻ on bond (1, 2) only; no spin flips
        @test abs(r["kinetic"]) < 1.0e-14
        s = SpinlessFermionChain(L = 5, t2 = 0.3, V = 0.7, mu = 0.2)
        sites = make_sites("Fermion", 5; conserve = conserved_quantities(s))
        r = measure(ObservableMPOs(measurement_list(s, default_observables(s)), sites),
            MPS(sites, ["Occ", "Occ", "Emp", "Occ", "Emp"]))
        @test r["energy"] ≈ (0.7 * 1 - 0.2 * 3) / 5
        @test r["density"] ≈ 3 / 5
        @test r["nn_nn"] ≈ 1 / 4
        @test abs(r["kinetic"]) < 1.0e-14
    end

    @testset "ensembles and argument checks" begin
        hub, spl = HubbardChain(L = 2), SpinlessFermionChain(L = 2)
        @test_throws ArgumentError simulate(ExactDiag(), hub, [1.0]; ensemble = Canonical(N = 2))
        @test_throws ArgumentError simulate(ExactDiag(), hub, [1.0]; ensemble = Canonical(Sz = 0))
        @test_throws ArgumentError simulate(ExactDiag(), spl, [1.0]; ensemble = Canonical(Nup = 1))
        @test_throws ArgumentError free_fermion_thermodynamics(HubbardChain(L = 2, U = 0.0), [1.0]; ensemble = Canonical(N = 2))
        @test_throws ArgumentError free_fermion_thermodynamics(spl, [1.0]; ensemble = Canonical(Nup = 1))
        @test_throws ArgumentError free_fermion_thermodynamics(spl, [1.0]; ensemble = Canonical(N = 3))       # N > L
        @test_throws ArgumentError free_fermion_thermodynamics(zeros(3, 3), [1.0]; nspecies = 2, ensemble = 1)
        @test_throws ArgumentError free_fermion_thermodynamics(zeros(3, 3), [1.0]; ensemble = 1.5)
        @test_throws ArgumentError free_fermion_thermodynamics([0.0 1.0; 0.0 0.0], [1.0])                    # not Hermitian
        @test_throws ArgumentError free_fermion_thermodynamics(hub, [1.0])                                    # U ≠ 0
        @test_throws ArgumentError free_fermion_thermodynamics(SpinlessFermionChain(L = 4, V = 1.0), [1.0])
        @test_throws ArgumentError hopping_matrix(HubbardChain(L = 4, U = 0.0, V = 0.5))
        @test_throws ArgumentError HubbardChain(L = 1)
        @test_throws ArgumentError SpinlessFermionChain(L = 1)
    end

    @testset "atomic limit t = 0 (grand canonical)" begin
        # Independent sites with energies Emp U/4 + μ, Up and Dn -U/4, UpDn U/4 - μ:
        #   z = Σ_a e^{-βε_a}, p_a = e^{-βε_a}/z, ln Z/L = ln z, E/L = Σ_a p_a ε_a,
        #   C/L = β² Var(ε), S/L = ln z + β E/L, docc = p_UpDn, density = p_Up + p_Dn + 2 p_UpDn,
        #   nn_nn = density² (uncorrelated sites), ss_nn = 0 (⟨Sᶻ⟩ = 0, no spin flips), kinetic = 0.
        U, μ, L = 3.0, 0.4, 4
        betas = [0.0, 0.5, 1.5, 4.0]
        td = simulate(ExactDiag(), HubbardChain(L = L, t = 0.0, U = U, mu = μ), betas)
        ε = [U / 4 + μ, -U / 4, -U / 4, U / 4 - μ]
        for (i, β) in enumerate(betas)
            w = exp.(-β .* ε)
            z = sum(w)
            p = w ./ z
            E = sum(p .* ε)
            n = p[2] + p[3] + 2p[4]
            @test td["lnZ"][i] ≈ log(z) atol = 1.0e-12
            @test td["energy"][i] ≈ E atol = 1.0e-12
            @test td["specific_heat"][i] ≈ β^2 * (sum(p .* ε .^ 2) - E^2) atol = 1.0e-12
            @test td["entropy"][i] ≈ log(z) + β * E atol = 1.0e-12
            @test td["docc"][i] ≈ p[4] atol = 1.0e-12
            @test td["density"][i] ≈ n atol = 1.0e-12
            @test td["nn_nn"][i] ≈ n^2 atol = 1.0e-12
            @test abs(td["ss_nn"][i]) < 1.0e-12 && abs(td["kinetic"][i]) < 1.0e-12
        end
    end

    @testset "particle–hole symmetry and the role of μ" begin
        # c_{jσ} → (-1)^j c†_{jσ} maps H(μ) to H(-μ): the hopping (bipartite chain), U, V and
        # S_j·S_{j+1} are invariant and n_j - 1 → -(n_j - 1). Hence equal spectra, n(μ) + n(-μ) = 2,
        # docc(-μ) = docc(μ) + 1 - n(μ), and n = 1 at μ = 0 in the grand-canonical ensemble.
        betas = [0.3, 1.0, 3.0]
        td = simulate(ExactDiag(), HubbardChain(L = 5, U = 3.0, V = 0.5), betas)
        @test maximum(abs.(td["density"] .- 1)) < 1.0e-12
        p = simulate(ExactDiag(), HubbardChain(L = 4, U = 3.0, V = 0.5, mu = 0.6), betas)
        q = simulate(ExactDiag(), HubbardChain(L = 4, U = 3.0, V = 0.5, mu = -0.6), betas)
        @test all(>(1.05), p["density"])
        for name in ("lnZ", "energy", "entropy", "specific_heat", "ss_nn", "kinetic")
            @test p[name] ≈ q[name] atol = 1.0e-12
        end
        @test p["density"] .+ q["density"] ≈ fill(2.0, 3) atol = 1.0e-12
        @test q["docc"] ≈ p["docc"] .+ 1 .- p["density"] atol = 1.0e-12
        # In a canonical sector, -μ Σ_j (n_j - 1) = -μ (N - L) is a constant: E/L shifts by
        # -μ(N - L)/L, ln Z/L by βμ(N - L)/L, and nothing else changes (N - L = -1 here).
        ens = Canonical(Nup = 2, Ndn = 1)
        a = simulate(ExactDiag(), HubbardChain(L = 4, U = 3.0, V = 0.5), betas; ensemble = ens)
        b = simulate(ExactDiag(), HubbardChain(L = 4, U = 3.0, V = 0.5, mu = 0.6), betas; ensemble = ens)
        @test b["energy"] ≈ a["energy"] .+ 0.6 / 4 atol = 1.0e-12
        @test b["lnZ"] ≈ a["lnZ"] .- betas .* 0.6 / 4 atol = 1.0e-12
        for name in ("entropy", "specific_heat", "docc", "density", "ss_nn", "nn_nn", "kinetic")
            @test b[name] ≈ a[name] atol = 1.0e-12
        end
    end

    @testset "L = 8, U = 4, half filling: validated ED reference" begin
        # check_exact_L8_N4_4.dat (earlier validated code outside this package;
        # t = 1, U = 4, Canonical(Nup = 4, Ndn = 4)). Columns: β, E/L, docc, ss_nn (bond average),
        # S/L, ln Z/L.
        ref = [
            0.5 -0.87527533 0.1328240 -0.05781069 0.86534639 1.30298405
            1.0 -1.23757272 0.08632131 -0.13400098 0.60934721 1.84691993
            2.0 -1.43022902 0.07915342 -0.25569909 0.3446601 3.20511814
            4.0 -1.50715391 0.08858596 -0.3371748 0.13635691 6.16497256
            8.0 -1.5260674 0.09159933 -0.35883901 0.03733011 12.2458693
        ]
        td = simulate(ExactDiag(), HubbardChain(L = 8, t = 1.0, U = 4.0), ref[:, 1]; ensemble = Canonical(Nup = 4, Ndn = 4))
        @test td.meta["nstates"] == 4900
        for (k, name) in enumerate(("energy", "docc", "ss_nn", "entropy", "lnZ"))
            @test maximum(abs.(td[name] .- ref[:, k + 1])) < 1.0e-7
        end
        @test maximum(abs.(td["density"] .- 1)) < 1.0e-12
        # E/L = kinetic + U (docc - density/2 + 1/4) at μ = V = 0
        @test td["energy"] ≈ td["kinetic"] .+ 4.0 .* (td["docc"] .- td["density"] ./ 2 .+ 0.25) atol = 1.0e-12
    end

    @testset "free fermions vs ED" begin
        betas = [0.0, 0.3, 1.0, 2.5, 6.0]
        # U = 0 Hubbard: two species and the constant μL from -μ Σ_j (n_j - 1)
        L, μ = 6, 0.3
        m = HubbardChain(L = L, U = 0.0, mu = μ)
        eds = Dict{String, ThermalData}()
        for ens in (GrandCanonical(), Canonical(Nup = 3, Ndn = 2), Canonical(Nup = 2))
            ed = simulate(ExactDiag(), m, betas; ensemble = ens)
            ff = free_fermion_thermodynamics(m, betas; ensemble = ens)
            @test ff.label == "exact"
            @test maxdiff(ff, ed) < 1.0e-10
            eds[describe(ens)] = ed
        end
        ed32 = eds["canonical Nup=3 Ndn=2"]
        h = hopping_matrix(m)
        @test maxdiff(free_fermion_thermodynamics(h, betas; nspecies = 2, constant = μ * L, ensemble = (3, 2)), ed32) < 1.0e-10
        @test maxdiff(free_fermion_thermodynamics(h, betas; nspecies = 2, constant = μ * L, ensemble = (nothing, 2)),
            simulate(ExactDiag(), m, betas; ensemble = Canonical(Ndn = 2))) < 1.0e-10
        @test maxdiff(free_fermion_thermodynamics(ref_hubbard(L; U = 0.0, mu = μ), betas; ensemble = Canonical(Nup = 3, Ndn = 2)), ed32) < 1.0e-10
        # spinless fermions with next-nearest-neighbour hopping
        s = SpinlessFermionChain(L = 8, t2 = 0.35, mu = 0.2)
        for ens in (GrandCanonical(), Canonical(N = 3))
            @test maxdiff(free_fermion_thermodynamics(s, betas; ensemble = ens), simulate(ExactDiag(), s, betas; ensemble = ens)) < 1.0e-10
        end
        # Zeeman field: species-dependent one-body matrices
        zterms = [hamiltonian_terms(HubbardChain(L = 5, U = 0.0, mu = 0.2)); [Term(-0.45, "Sz" => j) for j in 1:5]]
        zee = GenericModel("Electron", 5, zterms; conserved = ["Nup", "Ndn"], observables = [site_average("density", "Ntot", 5)])
        @test_throws ArgumentError hopping_matrix(zee)
        for ens in (GrandCanonical(), Canonical(Nup = 3, Ndn = 1))
            @test maxdiff(free_fermion_thermodynamics(zee, betas; ensemble = ens), simulate(ExactDiag(), zee, betas; ensemble = ens)) < 1.0e-10
        end
        # ring with flux φ: complex hopping, Jordan–Wigner string across the closing bond,
        # levels -2 cos(2πm/L + φ/L)
        L, φ = 5, 0.7
        rterms = reduce(vcat, [FiniteTemperatureMPS._fermion_hopping(cis(φ / L), j, mod1(j + 1, L)) for j in 1:L])
        ring = GenericModel("Fermion", L, rterms; conserved = ["N"], observables = [site_average("density", "N", L)])
        hr = hopping_matrix(ring)
        @test eltype(hr) == ComplexF64
        @test eigvals(Hermitian(hr)) ≈ sort(-2 .* cos.(2π .* (0:(L - 1)) ./ L .+ φ / L)) atol = 1.0e-12
        for ens in (GrandCanonical(), Canonical(N = 2))
            @test maxdiff(free_fermion_thermodynamics(ring, betas; ensemble = ens), simulate(ExactDiag(), ring, betas; ensemble = ens)) < 1.0e-10
        end
        # c_i c†_j operator order: c_{j+1} c†_j = -c†_j c_{j+1}, and 0.3 c_j c†_j = 0.3 - 0.3 n_j
        L = 5
        aterms = [[Term(1.0, "C" => j + 1, "Cdag" => j) for j in 1:(L - 1)]; [Term(1.0, "C" => j, "Cdag" => j + 1) for j in 1:(L - 1)];
            [Term(0.3, "C" => j, "Cdag" => j) for j in 1:L]]
        alt = GenericModel("Fermion", L, aterms; conserved = ["N"], observables = [site_average("density", "N", L)])
        @test hopping_matrix(alt) ≈ hopping_matrix(SpinlessFermionChain(L = L, mu = 0.3))
        @test maxdiff(free_fermion_thermodynamics(alt, betas), simulate(ExactDiag(), alt, betas)) < 1.0e-10
    end

    @testset "hopping_matrix" begin
        @test hopping_matrix(HubbardChain(L = 4, t = 0.8, U = 0.0, mu = 0.3)) ==
            [-0.3 -0.8 0 0; -0.8 -0.3 -0.8 0; 0 -0.8 -0.3 -0.8; 0 0 -0.8 -0.3]
        @test hopping_matrix(SpinlessFermionChain(L = 4, t2 = 0.35, mu = 0.2)) ==
            [-0.2 -1 -0.35 0; -1 -0.2 -1 -0.35; -0.35 -1 -0.2 -1; 0 -0.35 -1 -0.2]
    end

    @testset "free-fermion solver: enumeration, sum rules, closed forms" begin
        # all 2^10 configurations of 10 random levels, every N and the grand-canonical ensemble
        A = randn(MersenneTwister(7), 10, 10)
        h = (A + A') / 2
        ε = eigvals(Symmetric(h))
        cols = ["energy", "density", "specific_heat", "entropy", "lnZ"]
        for β in (0.0, 0.7, 3.0, 20.0), N in (nothing, 0:10...)
            td = free_fermion_thermodynamics(h, [β]; ensemble = N === nothing ? GrandCanonical() : N)
            @test [td[c][1] for c in cols] ≈ enumerate_free(ε, β; N) atol = 1.0e-10
        end
        # L = 40: Z_GC = Σ_N Z_N, ⟨H⟩ and Var H of the mixture over N, ⟨N⟩ = Σ_N N P_N
        L = 40
        m = SpinlessFermionChain(L = L, t2 = 0.3, mu = 0.1)
        h = hopping_matrix(m)
        betas = [0.7, 3.0, 50.0]
        gc = free_fermion_thermodynamics(m, betas)
        can = [free_fermion_thermodynamics(h, betas; ensemble = N) for N in 0:L]
        for (i, β) in enumerate(betas)
            lnZN = [L * c["lnZ"][i] for c in can]
            lnZ = maximum(lnZN) + log(sum(exp.(lnZN .- maximum(lnZN))))
            P = exp.(lnZN .- lnZ)
            EN = [L * c["energy"][i] for c in can]
            E = sum(P .* EN)
            var = sum(P .* ([L * c["specific_heat"][i] / β^2 for c in can] .+ (EN .- E) .^ 2))
            @test lnZ / L ≈ gc["lnZ"][i] atol = 1.0e-11
            @test E / L ≈ gc["energy"][i] atol = 1.0e-11
            @test β^2 * var / L ≈ gc["specific_heat"][i] atol = 1.0e-11
            @test (lnZ + β * E) / L ≈ gc["entropy"][i] atol = 1.0e-10
            @test sum(P .* (0:L)) / L ≈ gc["density"][i] atol = 1.0e-11
        end
        # β = 0: Z_N = binom(L, N), ⟨H⟩_N = N tr(h)/L, Z_GC = 2^L
        for N in (0, 1, 13, 39, 40)
            td = free_fermion_thermodynamics(h, [0.0]; ensemble = N)
            @test td["lnZ"][1] ≈ Float64(log(binomial(big(L), N))) / L atol = 1.0e-12
            @test td["energy"][1] ≈ N * tr(h) / L^2 atol = 1.0e-12
            @test td["entropy"][1] ≈ td["lnZ"][1] atol = 1.0e-12
        end
        @test free_fermion_thermodynamics(h, [0.0])["lnZ"][1] ≈ log(2)
        # one particle, Z_1 = Σ_k e^{-βε_k}; one hole, Z_{L-1} = e^{-β Σ_k ε_k} Σ_k e^{βε_k}
        εL = eigvals(Symmetric(h))
        β = 3.0
        w = exp.(-β .* εL)
        t1 = free_fermion_thermodynamics(h, [β]; ensemble = 1)
        @test L * t1["lnZ"][1] ≈ log(sum(w))
        @test L * t1["energy"][1] ≈ sum(w .* εL) / sum(w)
        tL = free_fermion_thermodynamics(h, [β]; ensemble = L - 1)
        @test L * tL["lnZ"][1] ≈ -β * sum(εL) + log(sum(1 ./ w))
        @test L * tL["energy"][1] ≈ sum(εL) - sum(εL ./ w) / sum(1 ./ w)
        # thermodynamic consistency: E = -∂ ln Z/∂β and C = -β² ∂E/∂β (central differences)
        δ = 1.0e-4
        for β in (0.4, 2.0, 7.0), ens in (13, GrandCanonical())
            td = free_fermion_thermodynamics(h, [β - δ, β, β + δ]; ensemble = ens)
            @test td["energy"][2] ≈ -(td["lnZ"][3] - td["lnZ"][1]) / (2δ) atol = 1.0e-7
            @test td["specific_heat"][2] ≈ -β^2 * (td["energy"][3] - td["energy"][1]) / (2δ) atol = 1.0e-7
        end
    end

    @testset "free-fermion solver: canonical vs grand canonical at large L" begin
        # With μ tuned so that ⟨N⟩_GC = N, the two ensembles differ by O(1/L) per site, and
        # ln Z_GC - ln Z_N = -ln P_GC(N) → ½ ln(2πσ²) with σ² = Σ_k f_k (1 - f_k) (Gaussian P_GC).
        β, t2 = 2.0, 0.3
        dE = Float64[]
        for L in (40, 80)
            N = 3L ÷ 10
            ε0 = eigvals(Symmetric(hopping_matrix(SpinlessFermionChain(L = L, t2 = t2))))
            μ = tune_mu(ε0, N, β)
            m = SpinlessFermionChain(L = L, t2 = t2, mu = μ)
            gc = free_fermion_thermodynamics(m, [β])
            ca = free_fermion_thermodynamics(m, [β]; ensemble = Canonical(N = N))
            @test gc["density"][1] ≈ N / L atol = 1.0e-12
            f = 1 ./ (exp.(β .* (ε0 .- μ)) .+ 1)
            @test L * (gc["lnZ"][1] - ca["lnZ"][1]) ≈ 0.5 * log(2π * sum(f .* (1 .- f))) atol = 0.01
            @test abs(ca["energy"][1] - gc["energy"][1]) < 0.01
            push!(dE, ca["energy"][1] - gc["energy"][1])
        end
        @test 0.4 < dE[2] / dE[1] < 0.6
    end

    @testset "free-fermion solver: low temperature" begin
        # Ring of L = 40 sites: levels -2 cos(2πm/L), with two zero modes (m = L/4, 3L/4). At half
        # filling the ground state is 2-fold degenerate in the canonical ensemble (which zero mode
        # is filled), and both zero modes are half filled in the grand-canonical one: residual
        # entropies ln 2 and 2 ln 2; two species at (L/2, L/2): 4-fold, 2 ln 2.
        L = 40
        h = zeros(L, L)
        for j in 1:L
            h[j, mod1(j + 1, L)] = h[mod1(j + 1, L), j] = -1.0
        end
        betas = [1.0, 50.0, 500.0, 1.0e4]
        can = free_fermion_thermodynamics(h, betas; ensemble = L ÷ 2)
        gc = free_fermion_thermodynamics(h, betas)
        two = free_fermion_thermodynamics(h, betas; nspecies = 2, ensemble = (L ÷ 2, L ÷ 2))
        for td in (can, gc, two)
            @test all(n -> all(isfinite, td[n]), td.names)
            @test all(≥(0), td["specific_heat"]) && all(≥(-1.0e-12), td["entropy"])
            @test td["energy"][end] ≈ td.meta["E0"] / L atol = 1.0e-12
        end
        @test L * can["entropy"][end] ≈ log(2) atol = 1.0e-10
        @test L * gc["entropy"][end] ≈ 2 * log(2) atol = 1.0e-10
        @test L * two["entropy"][end] ≈ 2 * log(2) atol = 1.0e-10
        @test can["entropy"][3] ≈ can["entropy"][4] atol = 1.0e-12
    end
end

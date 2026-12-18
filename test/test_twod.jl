# Tests of the 2D tools (src/twod/): triangular and honeycomb cylinders, generic lattices,
# MPS-ordering tools, and the swap-gate TEBD evolver.
#
#     julia --project=. test/test_twod.jl
#
# Lattices are checked against hand-written bond lists and against geometry (every pair of sites
# at distance 1 on the cylinder is a nearest-neighbour bond, and nothing else is); models on them
# against explicit GenericModels; SwapTEBD against exact e^{-TH}|ψ₀⟩ like the core evolvers
# (second-order Trotter error, truncation tracking), with fermions, QN and non-QN sites, and the
# purification (ancilla) layout.

include(joinpath(@__DIR__, "common.jl"))

# (s1, s2) pairs of a bond list
bond_pairs(lat, kind = :nn) = [(b.s1, b.s2) for b in lattice_bonds(lat, kind)]

# All site pairs at distance `d` on the cylinder whose circumference vector is (0, period)
# (`period = Inf`: no periodic direction).
function pairs_at_distance(lat, d, period)
    r = site_coordinates(lat)
    shifts = isfinite(period) ? (-period, 0.0, period) : (0.0,)
    dist(i, j) = minimum(hypot(r[j][1] - r[i][1], r[j][2] - r[i][2] + s) for s in shifts)
    N = nsites(lat)
    return [(i, j) for i in 1:N for j in (i + 1):N if abs(dist(i, j) - d) < 1.0e-9]
end

# H = J Σ_nn S·S + J2 Σ_nnn S·S - h Σ Sᶻ from explicit bond lists
function explicit_heisenberg(N, nn, nnn; J = 1.0, J2 = 0.0, h = 0.0)
    terms = Term[]
    for (c, bonds) in ((J, nn), (J2, nnn)), (i, j) in bonds
        push!(terms, Term(c, "Sz" => i, "Sz" => j))
        push!(terms, Term(c / 2, "S+" => i, "S-" => j))
        push!(terms, Term(c / 2, "S-" => i, "S+" => j))
    end
    append!(terms, [Term(-h, "Sz" => j) for j in 1:N])
    return GenericModel("S=1/2", N, terms)
end

# H = -t Σ_nn (c†c + h.c.) - t2 Σ_nnn (c†c + h.c.) + V Σ_nn n n - μ Σ n from explicit bond lists
function explicit_spinless(N, nn, nnn; t = 1.0, t2 = 0.0, V = 0.0, mu = 0.0)
    terms = Term[]
    for (c, bonds) in ((t, nn), (t2, nnn)), (i, j) in bonds
        push!(terms, Term(-c, "Cdag" => i, "C" => j))
        push!(terms, Term(-c, "Cdag" => j, "C" => i))
    end
    append!(terms, [Term(V, "N" => i, "N" => j) for (i, j) in nn])
    append!(terms, [Term(-mu, "N" => j) for j in 1:N])
    return GenericModel("Fermion", N, terms)
end

full_matrix(m, sec = (;)) =
    operator_matrix(hamiltonian_terms(m), EDBasis(sitetype(m), sector_states(sitetype(m), nsites(m), sec)))

@testset "twod" begin
    @testset "TriangularCylinder: bonds, coordination, geometry" begin
        t23 = TriangularCylinder(2, 3)
        # hand-checked: legs, rungs (+ wrap 1–3, 4–6), diagonals (x,y)–(x+1,y+1) (+ wrap 3–4)
        @test bond_pairs(t23) == [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 5), (2, 6), (3, 4),
                                   (3, 6), (4, 5), (4, 6), (5, 6)]
        @test bond_pairs(t23, :nn_d) == [(1, 5), (2, 6), (3, 4)]
        @test bond_pairs(t23, :nnn) == [(1, 6), (2, 4), (3, 5)]     # (x+1, y+2) ≡ (x+1, y-1) for Ly = 3
        for (Lx, Ly) in ((6, 3), (4, 4), (3, 5))
            lat = TriangularCylinder(Lx, Ly)
            @test length(lattice_bonds(lat)) == (3Lx - 2) * Ly
            @test length(lattice_bonds(lat, :nnn)) == (Ly == 3 ? 2Lx - 3 : 3Lx - 4) * Ly
            z = coordination(lat)
            @test all(z[(Ly + 1):((Lx - 1) * Ly)] .== 6) && all(z[[1:Ly; ((Lx - 1) * Ly + 1):(Lx * Ly)]] .== 4)
            # the square cylinder plus one diagonal per plaquette
            sq = Cylinder(Lx, Ly)
            @test bond_pairs(lat, :nn_x) == bond_pairs(sq, :nn_x) && bond_pairs(lat, :nn_y) == bond_pairs(sq, :nn_y)
            @test issubset(bond_pairs(lat, :nn_d), bond_pairs(sq, :nnn))
            # geometry: the nn (nnn) bonds are exactly the pairs at distance 1 (√3) on the cylinder
            @test bond_pairs(lat) == pairs_at_distance(lat, 1.0, Ly)
            @test bond_pairs(lat, :nnn) == pairs_at_distance(lat, sqrt(3), Ly)
            @test bond_range(lat) == Ly + 1
            @test all(site_index(lat, site_xy(lat, j)...) == j for j in 1:nsites(lat))
        end
        ladder = TriangularCylinder(4, 2)                  # zigzag ladder, open in y
        @test describe(ladder) == "TriangularLadder(Lx=4, Ly=2)"
        @test length(lattice_bonds(ladder)) == 6 + 4 + 3
        @test bond_pairs(ladder) == pairs_at_distance(ladder, 1.0, Inf)
        strip = TriangularCylinder(3, 4; periodic_y = false)
        @test bond_pairs(strip) == pairs_at_distance(strip, 1.0, Inf)
        @test bond_pairs(strip, :nnn) == pairs_at_distance(strip, sqrt(3), Inf)
        @test_throws ArgumentError TriangularCylinder(3, 1)
        @test_throws ArgumentError lattice_bonds(t23, :nn_z)
    end

    @testset "HoneycombCylinder: bonds, coordination, geometry" begin
        h24 = HoneycombCylinder(2, 4)
        # hand-checked: two zigzag rings 1–2–3–4–1, 5–6–7–8–5, horizontal bonds at even x + y
        @test bond_pairs(h24) == [(1, 2), (1, 4), (1, 5), (2, 3), (3, 4), (3, 7), (5, 6), (5, 8), (6, 7), (7, 8)]
        @test bond_pairs(h24, :nnn) == [(1, 3), (1, 6), (1, 8), (2, 4), (2, 5), (2, 7), (3, 6), (3, 8),
                                         (4, 5), (4, 7), (5, 7), (6, 8)]
        for (Lx, Ly) in ((4, 4), (3, 6), (2, 8))
            lat = HoneycombCylinder(Lx, Ly)
            @test length(lattice_bonds(lat)) == Lx * Ly + (Lx - 1) * Ly ÷ 2
            z = coordination(lat)
            @test count(==(2), z) == Ly && all(z[(Ly + 1):((Lx - 1) * Ly)] .== 3)  # zigzag edges
            # bipartite: every bond joins the two sublattices iseven(x + y)
            sub(j) = iseven(sum(site_xy(lat, j)))
            @test all(b -> sub(b.s1) != sub(b.s2), lattice_bonds(lat))
            @test all(b -> sub(b.s1) == sub(b.s2), lattice_bonds(lat, :nnn))
            period = Ly * sqrt(3) / 2
            @test bond_pairs(lat) == pairs_at_distance(lat, 1.0, period)
            @test bond_pairs(lat, :nnn) == pairs_at_distance(lat, sqrt(3), period)
        end
        strip = HoneycombCylinder(3, 3; periodic_y = false)    # armchair edges at y = 1, 3
        @test bond_pairs(strip) == pairs_at_distance(strip, 1.0, Inf)
        @test bond_pairs(strip, :nnn) == pairs_at_distance(strip, sqrt(3), Inf)
        @test_throws ArgumentError HoneycombCylinder(3, 5)     # odd ring: not bipartite
    end

    @testset "GenericLattice and models on the new lattices" begin
        plaq = GenericLattice([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            nn = [(1, 2), (2, 3), (3, 4), (4, 1)], d = [(1, 3)], name = "plaquette")
        @test bond_pairs(plaq) == [(1, 2), (1, 4), (2, 3), (3, 4)]
        @test bond_pairs(plaq, :d) == [(1, 3)] && lattice_bonds(plaq, :d)[1].type == "d"
        @test bond_kinds(plaq) == (:nn, :d) && describe(plaq) == "plaquette"
        @test_throws ArgumentError GenericLattice([(0.0, 0.0), (1.0, 0.0)]; d = [(1, 2)])   # no :nn
        @test_throws ArgumentError GenericLattice([(0.0, 0.0), (1.0, 0.0)]; nn = [(1, 3)])

        # built-in models on the new lattices = the same Hamiltonians written out by hand
        t23 = TriangularCylinder(2, 3)
        @test full_matrix(Heisenberg(t23; J2 = 0.3, h = 0.2)) ≈
              full_matrix(explicit_heisenberg(6, bond_pairs(t23), [(1, 6), (2, 4), (3, 5)]; J2 = 0.3, h = 0.2))
        h24 = HoneycombCylinder(2, 4)
        m = SpinlessFermions(h24; t2 = 0.3, V = 0.7, mu = 0.1)
        @test full_matrix(m) ≈ full_matrix(explicit_spinless(8, bond_pairs(h24), bond_pairs(h24, :nnn);
            t2 = 0.3, V = 0.7, mu = 0.1))
        # every model only uses the lattice interface: same model on a GenericLattice copy
        copy_of(lat) = GenericLattice(site_coordinates(lat); nn = lattice_bonds(lat), nnn = lattice_bonds(lat, :nnn))
        @test full_matrix(Hubbard(t23; U = 4.0, mu = 0.3, t2 = 0.2, V = 0.5), (; Nup = 2, Ndn = 2)) ≈
              full_matrix(Hubbard(copy_of(t23); U = 4.0, mu = 0.3, t2 = 0.2, V = 0.5), (; Nup = 2, Ndn = 2))
        @test full_matrix(TransverseFieldIsing(h24; hx = 0.8, hz = 0.1)) ≈
              full_matrix(TransverseFieldIsing(copy_of(h24); hx = 0.8, hz = 0.1))
        # one particle hops with -t times the adjacency matrix: spectrum of the honeycomb graph
        A = zeros(8, 8)
        foreach(((i, j),) -> (A[i, j] = A[j, i] = 1), bond_pairs(h24))
        H1 = Matrix(full_matrix(SpinlessFermions(h24), (; N = 1)))
        @test eigvals(Hermitian(H1)) ≈ eigvals(Symmetric(-A))
        @test model_params(Heisenberg(t23)).lattice == "TriangularCylinder(Lx=2, Ly=3)"
    end

    @testset "MPS orderings: cuts, ranges, reorder" begin
        # Cylinder(3, 4): y + 2 bonds cross a cut after site y of the first column, Ly + 2 = 6
        # inside a middle column, Ly = 4 between columns
        @test cut_bonds(Cylinder(3, 4)) == [3, 4, 5, 4, 6, 6, 6, 4, 5, 4, 3]
        @test cut_bonds(Chain(6)) == fill(1, 5) && cut_bonds(Chain(6; periodic = true)) == fill(2, 5)
        @test cut_bonds(Cylinder(3, 4), (:nn, :nnn)) == cut_bonds(Cylinder(3, 4)) .+ cut_bonds(Cylinder(3, 4), :nnn)
        ring = Chain(10; periodic = true)
        c = ordering_cost(ring)
        @test (c.max_cut, c.max_range, c.mean_range, c.swaps) == (2, 9, 1.8, 16)
        @test folded_order(8) == [1, 8, 2, 7, 3, 6, 4, 5]
        folded = reorder(ring, folded_order(10))
        @test bond_range(folded) == 2 && maximum(cut_bonds(folded)) == 2
        @test bond_range(folded, :nnn) == 4
        # a 2 × 6 grid numbered along its long side (range 6): RCM finds the short direction
        grid = GenericLattice([(Float64(x), Float64(y)) for y in 1:2 for x in 1:6];
            nn = [[((y - 1) * 6 + x, (y - 1) * 6 + x + 1) for y in 1:2 for x in 1:5]; [(x, 6 + x) for x in 1:6]])
        @test bond_range(grid) == 6
        @test isperm(rcm_order(grid)) && bond_range(reorder(grid, rcm_order(grid))) == 2
        @test snake_order(3, 2) == [1, 2, 4, 3, 5, 6]
        @test bond_range(reorder(Cylinder(4, 3; periodic_y = false), snake_order(4, 3)), :nn_y) == 1
        # reordering relabels sites; the physics is unchanged (spins and fermions)
        tri = TriangularCylinder(2, 3)
        perm = [4, 1, 6, 2, 5, 3]
        rtri = reorder(tri, perm)
        @test nsites(rtri) == 6 && site_coordinates(rtri) == site_coordinates(tri)[perm]
        @test sort([minmax(perm[b.s1], perm[b.s2]) for b in lattice_bonds(rtri, :nnn)]) == bond_pairs(tri, :nnn)
        @test all(b -> b.type in ("nn_x", "nn_y", "nn_d"), lattice_bonds(rtri))
        ev(m) = eigvals(Hermitian(Matrix(full_matrix(m))))
        @test ev(Heisenberg(rtri; J2 = 0.3)) ≈ ev(Heisenberg(tri; J2 = 0.3))
        hc = HoneycombCylinder(2, 4)
        @test ev(SpinlessFermions(reorder(hc, rcm_order(hc)); t2 = 0.3, V = 1.0)) ≈ ev(SpinlessFermions(hc; t2 = 0.3, V = 1.0))
        @test_throws ArgumentError reorder(tri, [1, 2, 3])
    end

    @testset "SwapTEBD vs exact e^{-TH}|ψ₀⟩ (fermionic swaps; QN or not; ancilla layout)" begin
        # e^{-TH} v for sparse H: Taylor series of order 14 in substeps with ‖dt H‖ ≤ 0.25
        # (truncation error < 1e-16 per substep)
        function expmv(H, v, T)
            n = max(1, ceil(Int, T * maximum(sum(abs, H; dims = 2)) / 0.25))
            w = complex(v)
            for _ in 1:n
                term, acc = w, copy(w)
                for k in 1:14
                    term = (-(T / n) / k) * (H * term)
                    acc += term
                end
                w = acc
            end
            return w
        end
        # exact normalized e^{-TH}|v⟩ and ln‖e^{-TH}|v⟩‖ (|v⟩ normalized) on `nmps` MPS sites, with
        # physical site j at MPS site map(j) (the ancilla layout: map = sitemap(AncillaLayout()))
        function exact_evolution(terms, st, nmps, v, T; map = identity)
            mterms = [Term(coefficient(t), [o => map(j) for (o, j) in t.ops]) for t in terms]
            w = expmv(operator_matrix(mterms, EDBasis(st, sector_states(st, nmps, (;)))), v, T)
            return w / norm(w), log(norm(w))
        end
        # e^{-TH}|ψ₀⟩ in steps τ: the state, Σ ln‖·‖, Σ √truncerr, swaps per step
        function evolve(terms, psi0, ev; T = 0.4, tau, cutoff = 1.0e-12, maxdim = 400, map = identity)
            prop = propagator(ev, terms, siteinds(psi0); tau, sitemap = map)
            psi, lnsum, sqrt_err, nswaps = copy(psi0), 0.0, 0.0, 0
            for _ in 1:round(Int, T / tau)
                psi, ln, info = evolve_step(prop, psi; cutoff, maxdim)
                lnsum += ln
                sqrt_err += sqrt(info.truncerr)
                nswaps = info.nswaps
            end
            return psi, lnsum, sqrt_err, nswaps
        end
        alternating(a, b, n) = [isodd(j) ? a : b for j in 1:n]
        anc = sitemap(AncillaLayout())
        # a 3-site fermionic term (correlated hopping across site 3) and a site (4) with a field
        # only: gates on k ≥ 3 sites and on one site
        corr = [Term(-1.0, "Cdag" => 1, "N" => 3, "C" => 5), Term(-1.0, "Cdag" => 5, "N" => 3, "C" => 1),
            Term(-0.7, "Cdag" => 1, "C" => 2), Term(-0.7, "Cdag" => 2, "C" => 1), Term(0.5, "N" => 2, "N" => 3),
            Term(-0.4, "Cdag" => 3, "C" => 5), Term(-0.4, "Cdag" => 5, "C" => 3), Term(0.6, "N" => 4)]
        Random.seed!(11)
        spinless = hamiltonian_terms(SpinlessFermions(Cylinder(3, 3); t2 = 0.3, V = 1.0, mu = 0.2))
        cases = (
            # (name, terms, site type, ψ₀, sitemap)
            ("spinless 3×3 cylinder, t2, QN", spinless, "Fermion",
                MPS(make_sites("Fermion", 9; conserve = ["N"]), alternating("Occ", "Emp", 9)), identity),
            ("spinless 3×3 cylinder, t2, no QN", spinless, "Fermion",
                random_mps(make_sites("Fermion", 9); linkdims = 4), identity),
            ("Hubbard triangular ladder, QN", hamiltonian_terms(Hubbard(TriangularCylinder(2, 2); U = 4.0, mu = 0.3)),
                "Electron", MPS(make_sites("Electron", 4; conserve = ["Nup", "Ndn"]), ["Up", "UpDn", "Emp", "Dn"]), identity),
            ("Heisenberg triangular 3×3, QN", hamiltonian_terms(Heisenberg(TriangularCylinder(3, 3); h = 0.1)), "S=1/2",
                random_mps(make_sites("S=1/2", 9; conserve = ["Sz"]), alternating("Up", "Dn", 9); linkdims = 4), identity),
            ("spinless 2×3 cylinder, ancillas, no QN", hamiltonian_terms(SpinlessFermions(Cylinder(2, 3); t2 = 0.3, V = 1.0)),
                "Fermion", random_mps(make_sites("Fermion", 12); linkdims = 4), anc),
            # odd-parity ancillas between the physical sites: their Jordan–Wigner signs matter
            ("Hubbard ring 3, ancillas, QN", hamiltonian_terms(HubbardChain(L = 3, periodic = true, U = 4.0, mu = 0.3)),
                "Electron", MPS(make_sites("Electron", 6; conserve = ["Nup", "Ndn"]), ["Up", "Up", "Dn", "Dn", "Up", "UpDn"]), anc),
            ("3-site fermion term, no QN", corr, "Fermion", random_mps(make_sites("Fermion", 5); linkdims = 4), identity),
        )
        for (name, terms, st, psi0, map) in cases
            @testset "$name" begin
                w, lnex = exact_evolution(terms, st, length(psi0), normalize(dense_vector(psi0)), 0.4; map)
                fidelity_loss(psi) = 1 - abs(dot(dense_vector(psi), w))
                # second-order Trotter: the ln‖·‖ error drops by 4 when τ is halved
                _, l1, _, _ = evolve(terms, psi0, SwapTEBD(); tau = 0.05, map)
                psi2, l2, _, _ = evolve(terms, psi0, SwapTEBD(); tau = 0.025, map)
                @test 3.7 < (l1 - lnex) / (l2 - lnex) < 4.3
                @test fidelity_loss(psi2) < 1.0e-6
                # carrying a site on to its next gate changes only the number of swaps (compared
                # without truncation: cutoff = 0)
                pc, lc, _, nc = evolve(terms, psi0, SwapTEBD(); tau = 0.05, cutoff = 0.0, map)
                pn, lnn, _, nn = evolve(terms, psi0, SwapTEBD(carry = false); tau = 0.05, cutoff = 0.0, map)
                @test abs(lc - lnn) < 1.0e-10 && 1 - abs(inner(pc, pn)) < 1.0e-10
                @test nc ≤ nn
                # truncation tracking (swaps included): 1 - F ≈ ½(Σ√truncerr)², an upper estimate
                # (here within a factor 10 below; errors of successive swaps partly cancel)
                psit, _, sq, _ = evolve(terms, psi0, SwapTEBD(); tau = 0.05, maxdim = 3, map)
                @test sq > 0
                @test 0.1 < fidelity_loss(psit) / (sq^2 / 2) < 5
            end
        end
        # without carrying, a step applies every bond twice (Strang), each with 2(range - 1) swaps
        tri = TriangularCylinder(3, 3)
        s9 = make_sites("S=1/2", 9)
        prop = propagator(SwapTEBD(carry = false), hamiltonian_terms(Heisenberg(tri)), s9; tau = 0.1)
        _, _, info = evolve_step(prop, random_mps(s9; linkdims = 4))
        @test info.nswaps == 2 * ordering_cost(tri).swaps      # the middle gate (8, 9) needs none
        # normalize = false: the unnormalized state
        psi0 = random_mps(s9; linkdims = 4)
        p1, ln1, _ = evolve_step(prop, psi0)
        p2, ln2, _ = evolve_step(prop, psi0; normalize = false)
        @test ln2 == 0.0 && log(norm(p2)) ≈ ln1 && abs(inner(p1, p2) / norm(p2)) ≈ 1
        # terms must be parity-even
        @test_throws ArgumentError propagator(SwapTEBD(), [Term(1.0, "C" => 1, "N" => 2)],
            make_sites("Fermion", 3); tau = 0.1)
    end
end

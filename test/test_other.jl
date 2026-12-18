# Tests of XTRG, Typicality and their shared MPO helpers (src/methods/).
#
# * helpers: the sector projector MPO equals the dense projector (spins, electrons with a
#   partial sector, spinless fermions; with and without quantum numbers), the trace of an MPO
#   product equals the dense trace, and the spectral bounds enclose the exact spectrum.
# * XTRG against exact diagonalization: chains and cylinders, spins and fermions (Jordan–Wigner
#   strings inside windows and across cylinder bonds), canonical (full and partial sectors) and
#   grand canonical, geometric and non-geometric β grids. XTRG has no Trotter error, and at these
#   sizes `maxdim` is (nearly) the exact MPO rank, so the tolerances are small (observed errors
#   ≤ 3e-9, series bound 1e-12). The 3×3 cylinder at the exact rank guards the variational MPO
#   product: the bare zip-up product is off by up to 3e-5 there (β ≤ 1).
# * Typicality: the random-state samplers satisfy E[w |r⟩⟨r|] = c Π (batch z-scores of every
#   matrix entry); the autocorrelation time follows DESIGN.md §3.2 (½ for independent samples) and
#   the random streams of different seeds are disjoint (§3.4); ln Z(β = 0) is exact, and the
#   results agree with ED within their jackknife error bars at the expected rate (pooled over
#   columns and β; DESIGN.md §3). The Trotter error (dβ = 0.1, ≲ 1e-3) is far below the
#   statistical errors (~1e-2).
# * Input checks.
#
# All random numbers come from fixed seeds. Runtime ≈ 4–5 min on 2 BLAS threads (4m55s with three
# other Julia jobs on the machine; about half of it compilation; the Heisenberg chain L = 8, which
# compiles XTRG, and the 3×3 cylinder at maxdim 256 are the most expensive cases).

include(joinpath(@__DIR__, "common.jl"))
using Statistics: mean

const FTM = FiniteTemperatureMPS

# --- models on cylinders (GenericModel, so the test does not depend on src/models/) ----------

function cyl_xxz(Lx, Ly)
    lat = Cylinder(Lx, Ly)
    bonds = lattice_bonds(lat)
    terms = Term[]
    for b in bonds
        push!(terms, Term(1.0, "Sz" => b.s1, "Sz" => b.s2))
        push!(terms, Term(0.5, "S+" => b.s1, "S-" => b.s2))
        push!(terms, Term(0.5, "S-" => b.s1, "S+" => b.s2))
    end
    L = nsites(lat)
    obs = [bond_average("ss_nn", SS_PAIRS, bonds; coefs = SS_COEFS), site_average("sz", "Sz", L)]
    return GenericModel("S=1/2", L, terms; conserved = ["Sz"], lattice = lat, name = "cyl_xxz",
        observables = obs)
end

# spinless fermions with hopping t and repulsion V on the bonds of a cylinder: the x bonds
# (range Ly) and the y wrap bond (range Ly - 1) carry Jordan–Wigner strings
function cyl_spinless(Lx, Ly; t = 1.0, V = 1.0, mu = 0.3)
    lat = Cylinder(Lx, Ly)
    bonds = lattice_bonds(lat)
    terms = Term[]
    for b in bonds
        push!(terms, Term(-t, "Cdag" => b.s1, "C" => b.s2))
        push!(terms, Term(-t, "Cdag" => b.s2, "C" => b.s1))
        push!(terms, Term(V, "N" => b.s1, "N" => b.s2))
    end
    L = nsites(lat)
    append!(terms, [Term(-mu, "N" => j) for j in 1:L])
    obs = [site_average("density", "N", L), correlator("cdagc_1_$(Ly + 1)", "Cdag", 1, "C", Ly + 1)]
    return GenericModel("Fermion", L, terms; conserved = ["N"], lattice = lat, name = "cyl_spinless",
        observables = obs)
end

function cyl_hubbard(Lx, Ly; t = 1.0, U = 4.0, mu = 0.4)
    lat = Cylinder(Lx, Ly)
    bonds = lattice_bonds(lat)
    terms = Term[]
    for b in bonds, σ in ("up", "dn")
        push!(terms, Term(-t, "Cdag$σ" => b.s1, "C$σ" => b.s2))
        push!(terms, Term(-t, "Cdag$σ" => b.s2, "C$σ" => b.s1))
    end
    L = nsites(lat)
    for j in 1:L
        push!(terms, Term(U, "Nupdn" => j))
        push!(terms, Term(-(U / 2 + mu), "Ntot" => j))
    end
    obs = [site_average("docc", "Nupdn", L), site_average("density", "Ntot", L),
        bond_average("ss_nn", SS_PAIRS, bonds; coefs = SS_COEFS)]
    return GenericModel("Electron", L, terms; conserved = ["Nup", "Ndn"], lattice = lat,
        name = "cyl_hubbard", observables = obs)
end

# --- helpers --------------------------------------------------------------------------------

# position of configuration `c` in the ED order of `dense_vector`/`dense_matrix` (site 1 slowest)
config_index(c, d) = 1 + sum((c[j] - 1) * d^(length(c) - j) for j in eachindex(c))

function dense_projector(st, L, sec)
    d = local_dim(st)
    p = zeros(d^L)
    for c in sector_states(st, L, sec)
        p[config_index(c, d)] = 1
    end
    return Diagonal(p)
end

# largest |MPS - ED| over all columns and β
function max_deviation(td, ed)
    return maximum(maximum(abs.(td[n] .- ed[n])) for n in td.names if haskey(ed, n))
end

function check_xtrg(label, model, ens, betas; tol = 1.0e-6, tol_c = 1.0e-5, kwargs...)
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    xt = simulate(XTRG(; kwargs...), model, betas; ensemble = ens)
    @test xt.names == ed.names || Set(xt.names) == Set(ed.names)
    worst = 0.0
    for n in xt.names
        haskey(ed, n) || continue
        dev = maximum(abs.(xt[n] .- ed[n]))
        @test dev < (n == "specific_heat" ? tol_c : tol)
        n == "specific_heat" || (worst = max(worst, dev))
    end
    @test all(xt.meta["series_error_bound"] .≤ 1.0e-12)
    @test length(xt.meta["maxlinkdim"]) == length(betas) == length(xt.meta["truncerr"])
    @printf("   xtrg %-44s max dev %.1e (C %.1e)  D ≤ %3d  runs %d  %5.1f s\n", label, worst,
        maximum(abs.(xt["specific_heat"] .- ed["specific_heat"])), maximum(xt.meta["maxlinkdim"]),
        xt.meta["nruns"], xt.meta["time_s"])
    flush(stdout)
    return xt, ed
end

# z-scores (Typicality - ED)/σ of all columns and β with a nonzero error bar, and the largest
# deviation of the entries without one (exact in every sample: β = 0, conserved densities, ...)
function zscores(td, ed)
    z, exact = Float64[], 0.0
    for n in td.names
        haskey(ed, n) || continue
        σ = errorbars(td, n)
        for k in eachindex(td.betas)
            dev = td[n][k] - ed[n][k]
            σ[k] > 1.0e-10 ? push!(z, dev / σ[k]) : (exact = max(exact, abs(dev)))
        end
    end
    return z, exact
end

# batch z-scores of the entries of E[e^{lw} v v†] against c Π for an initial-state sampler
function sampler_zscores(st, L, sec, names, c; initial = :random, chi0 = 2, nbatch = 20, per = 150, seed = 3)
    sites = make_sites(st, L; conserve = names)
    sample = FTM._typ_sampler(Typicality(; initial, chi0, nsamples = 2, nchains = 1), sites, st, sec, names)
    rng = MersenneTwister(seed)
    n = local_dim(st)^L
    batches = [zeros(n, n) for _ in 1:nbatch]
    for b in 1:nbatch, _ in 1:per
        psi, lw = sample(rng)
        @assert abs(norm(psi) - 1) < 1.0e-10
        v = dense_vector(psi)
        batches[b] .+= exp(lw) .* (v * v') ./ per
    end
    M = sum(batches) / nbatch
    S = sqrt.(sum(B -> (B .- M) .^ 2, batches) / (nbatch - 1) / nbatch)
    target = c .* Matrix(dense_projector(st, L, sec))
    keep = S .> 1.0e-12 * maximum(S)
    z = (M .- target)[keep] ./ S[keep]
    # entries that never fluctuate must be exact (zero outside the sector)
    exact = maximum(abs.((M .- target)[.!keep]); init = 0.0)
    return z, exact
end

@testset "other" begin
    @testset "helpers" begin
        for (st, L, sec, names) in (
                ("S=1/2", 4, (; Sz = 0), ["Sz"]), ("S=1/2", 4, (; Sz = 1), String[]),
                ("Electron", 3, (; Nup = 1), ["Nup", "Ndn"]), ("Electron", 3, (; Nup = 2, Ndn = 1), String[]),
                ("Fermion", 5, (; N = 2), ["N"]),
            )
            sites = make_sites(st, L; conserve = names)
            Π = FTM._oth_projector_mpo(sites, st, sec)
            @test dense_matrix(Π) ≈ Matrix(dense_projector(st, L, sec)) atol = 1.0e-14
            @test FTM._oth_log_dimension(st, L, sec) ≈ log(length(sector_states(st, L, sec)))
            # normalized projector: Frobenius norm 1, i.e. Tr(Π̃ Π̃†) = 1
            Pt = FTM._oth_normalized_projector(sites, st, sec)
            @test FTM._oth_trace_product(Pt, FTM._oth_adjoint(Pt)) ≈ 1 atol = 1.0e-12
        end

        # Tr(M₁M₂M₃M₄) and Tr(M₁M₂) with MPOs of different bond dimensions, against dense matrices
        model = ref_hubbard(3; U = 3.0, mu = 0.2)
        sites = make_sites("Electron", 3; conserve = ["Nup", "Ndn"])
        H = to_mpo(hamiltonian_terms(model), sites)
        Π = FTM._oth_projector_mpo(sites, "Electron", (; Nup = 1, Ndn = 2))
        O = to_mpo(default_observables(model)[end].terms, sites)
        Hd, Πd, Od = dense_matrix(H), dense_matrix(Π), dense_matrix(O)
        @test FTM._oth_trace_product(H, Π, O, H) ≈ tr(Hd * Πd * Od * Hd) rtol = 1.0e-12
        @test FTM._oth_trace_product(H, H) ≈ tr(Hd * Hd) rtol = 1.0e-12
        @test FTM._oth_trace_product(Π, H) ≈ tr(Πd * Hd) rtol = 1.0e-12
        @test dense_matrix(FTM._oth_adjoint(O)) ≈ Od'

        # rigorous spectral bounds (Weyl), also with Jordan–Wigner strings in the windows
        for model in (ref_xxz(6; h = 0.3), ref_hubbard(3), ref_spinless(6; t2 = 0.5, V = 1.0), cyl_spinless(2, 3))
            st, L = sitetype(model), nsites(model)
            lo, hi = FTM._oth_spectral_bounds(st, L, hamiltonian_terms(model))
            ev = eigvals(Hermitian(dense_matrix(to_mpo(hamiltonian_terms(model), siteinds(st, L)))))
            @test lo ≤ first(ev) + 1.0e-10
            @test last(ev) ≤ hi + 1.0e-10
        end
    end

    @testset "XTRG vs ED" begin
        geo = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]        # one doubling run
        nongeo = [0.3, 1.0, 2.5, 6.0]                     # one run per β
        xt, _ = check_xtrg("xxz L=8 Sz=0", ref_xxz(8), Canonical(Sz = 0), geo; maxdim = 128)
        @test xt.meta["nruns"] == 1
        @test xt.meta["ndoublings"][end] == round(Int, log2(8.0 / 2 / xt.meta["tau0_used"][end]))
        xt, _ = check_xtrg("xxz L=6 h=0.3 GC (non-geometric β)", ref_xxz(6; h = 0.3), GrandCanonical(), nongeo;
            maxdim = 64)
        @test xt.meta["nruns"] == length(nongeo)
        check_xtrg("tfim L=8 GC (no QNs)", ref_tfim(8; hx = 0.7), GrandCanonical(), geo; maxdim = 64)
        check_xtrg("spinless L=6 t2=0.5 V=1 N=3", ref_spinless(6; t2 = 0.5, V = 1.0), Canonical(N = 3), geo;
            maxdim = 64)
        check_xtrg("hubbard L=4 Nup=Ndn=2", ref_hubbard(4; U = 4.0), Canonical(Nup = 2, Ndn = 2), geo;
            maxdim = 256)
        # a partial sector (only Nup fixed), with and without quantum numbers
        for qns in (true, false)
            check_xtrg("hubbard L=3 mu=0.3 Nup=1 qns=$qns", ref_hubbard(3; U = 4.0, mu = 0.3), Canonical(Nup = 1),
                [0.0, 0.5, 1.0, 2.0, 4.0]; maxdim = 256, conserve_qns = qns)
        end
        check_xtrg("xxz ladder Cyl(3,2) Sz=0", cyl_xxz(3, 2), Canonical(Sz = 0), geo; maxdim = 64)
        # maxdim = 256 is the exact operator rank of 9 sites: the bare zip-up product
        # (fit_sweeps = 0) is off by 1.3e-5 in E and 2.7e-5 in ⟨c†c⟩ at β = 1 here (above
        # tol = 1e-6), the variational fit by < 1e-10 (src/methods/xtrg.jl header)
        check_xtrg("spinless Cyl(3,3) N=4", cyl_spinless(3, 3), Canonical(N = 4), [0.0, 0.5, 1.0];
            maxdim = 256)
        check_xtrg("hubbard Cyl(2,2) GC", cyl_hubbard(2, 2), GrandCanonical(), geo; maxdim = 256)
        # explicit Taylor order and larger tau0 give the same results (no Trotter error)
        check_xtrg("xxz L=6 Sz=0 tau0=1/16 order=12", ref_xxz(6), Canonical(Sz = 0), geo;
            tau0 = 1 / 16, order = 12, maxdim = 64)
    end

    @testset "Typicality samplers" begin
        # E[e^{lw} |r⟩⟨r|] = c Π with c = chi0^(L-1) (one automaton), chi0^(L-1)/D (grand canonical
        # with QNs: sectors Q drawn ∝ D_Q, weight 1/D_Q), 1/D_sector (:basis)
        for (st, L, sec, names, c, initial) in (
                ("S=1/2", 4, (; Sz = 0), ["Sz"], 2.0^3, :random),
                ("S=1/2", 4, (;), String[], 2.0^3, :random),
                ("Electron", 2, (;), ["Nup", "Ndn"], 2.0 / 16, :random),
                ("Electron", 3, (; Ntot = 2), ["Nup", "Ndn"], 2.0^2 / sector_dimension("Electron", 3, (; Ntot = 2)), :random),
                ("Fermion", 4, (; N = 2), ["N"], 1 / 6, :basis),
            )
            z, exact = sampler_zscores(st, L, sec, names, c; initial)
            @test exact < 1.0e-12
            # unbiased: mean z² ≈ 19/17 (t distribution with 19 dof), a little more for the
            # heavy-tailed norm weights of random MPS; a bias of a few percent (σ ≈ 1%) gives z ≫ 1
            @test mean(abs2, z) < 2
            @test maximum(abs.(z)) < 6
        end
    end

    @testset "Typicality statistics" begin
        # τ_int = 1/2 + Σ ρ(t) (DESIGN.md §3.2, core `markov_estimate`): ≈ 1/2 for independent
        # samples (never below), (1 + φ)/(2(1 - φ)) = 4.5 for AR(1) chains with φ = 0.8; NaN for a
        # constant series and for chains shorter than 4; chains of unequal length are cut
        rng = MersenneTwister(5)
        tau(chains) = FTM._typ_chain_stats(chains).tau_int
        @test 0.5 ≤ tau([randn(rng, 500) for _ in 1:4]) < 0.8
        function ar1(n, φ)
            x = zeros(n)
            x[1] = randn(rng) / sqrt(1 - φ^2)
            for t in 2:n
                x[t] = φ * x[t - 1] + randn(rng)
            end
            return x
        end
        @test tau([ar1(5000, 0.8) for _ in 1:4]) ≈ 4.5 rtol = 0.2
        @test isnan(tau([fill(0.3, 8) for _ in 1:4]))
        @test all(isnan, FTM._typ_chain_stats([randn(rng, 3) for _ in 1:4]))
        st = FTM._typ_chain_stats([randn(rng, 9), randn(rng, 8), randn(rng, 8)])
        @test 0.5 ≤ st.tau_int && st.rhat > 0
        # random streams keyed by (seed, chain): seeds 1 and 2 share no chain
        draws(seed) = Set(rand(FTM._typ_rng(seed, c)) for c in 1:4)
        @test isempty(intersect(draws(1), draws(2)))
        @test rand(FTM._typ_rng(1, 2)) == rand(FTM._typ_rng(1, 2))
    end

    @testset "Typicality vs ED" begin
        betas = [0.0, 0.5, 1.0, 2.0, 4.0]
        zall = Float64[]
        for (model, ens, kw) in (
                (ref_xxz(8), Canonical(Sz = 0), (; seed = 11)),
                (ref_tfim(8; hx = 0.7), GrandCanonical(), (; seed = 12)),
                (ref_spinless(6; V = 1.0), Canonical(N = 3), (; seed = 13, initial = :basis)),
                (cyl_xxz(3, 2), Canonical(Sz = 0), (; seed = 14)),
            )
            ed = simulate(ExactDiag(), model, betas; ensemble = ens)
            typ = simulate(Typicality(; nsamples = 32, dbeta = 0.1, maxdim = 64, kw...), model, betas; ensemble = ens)
            @test Set(typ.names) == Set(ed.names)
            @test typ["lnZ"][1] ≈ ed["lnZ"][1] atol = 1.0e-12      # β = 0: exact
            @test errorbars(typ, "lnZ")[1] < 1.0e-12
            @test all(errorbars(typ, "energy")[2:end] .> 0)
            @test all(isfinite, typ.meta["Rhat"]["energy"]) && all(isfinite, typ.meta["Rhat_max"])
            τs = filter(isfinite, reduce(vcat, values(typ.meta["tau_int_columns"])))
            @test all(≥(0.5), τs) && mean(τs) < 0.8    # independent samples: τ_int ≈ 1/2 (R̂ ≈ 1)
            @test all(≥(0.5), filter(isfinite, typ.meta["tau_int"]))
            @test all(1 .≤ typ.meta["ess"] .≤ 32 + 1.0e-9)
            @test typ.meta["nsamples"] == 32
            z, exact = zscores(typ, ed)
            @test exact < 1.0e-10
            append!(zall, z)
            @printf("   typ %-36s %2d/%2d within 2σ  max|z| %.2f  ess(β=4) %4.1f  τ̄ %.2f  %5.1f s\n", model_name(model) * " " * describe(ens),
                count(x -> abs(x) < 2, z), length(z), maximum(abs.(z)), typ.meta["ess"][end], mean(τs), typ.meta["time_s"])
            flush(stdout)
        end
        # DESIGN.md §3: ≈ 95% within 2σ; the pooled z-scores are correlated (columns share samples)
        # and the jackknife error is itself uncertain at 32 samples, so require ≥ 80%.
        @test length(zall) ≥ 20
        @test count(x -> abs(x) < 2, zall) ≥ 0.8 * length(zall)
        @test maximum(abs.(zall)) < 5
    end

    @testset "input checks" begin
        @test_throws ArgumentError XTRG(tau0 = 0)
        @test_throws ArgumentError XTRG(maxdim = 0)
        @test_throws ArgumentError XTRG(cutoff = -1)
        @test_throws ArgumentError XTRG(zipup_factor = 0.5)
        @test_throws ArgumentError XTRG(fit_sweeps = -1)
        @test_throws ArgumentError XTRG(order = -1)
        @test_throws ArgumentError Typicality(nsamples = 3, nchains = 2)
        @test_throws ArgumentError Typicality(dbeta = 0)
        @test_throws ArgumentError Typicality(initial = :haar)
        @test_throws ArgumentError Typicality(chi0 = 0)
        @test method_label(XTRG()) == "xtrg"
        @test method_label(Typicality()) == "typ"
        # an ensemble the model does not conserve
        @test_throws ArgumentError simulate(XTRG(), ref_tfim(4), [1.0]; ensemble = Canonical(Sz = 0))
    end
end

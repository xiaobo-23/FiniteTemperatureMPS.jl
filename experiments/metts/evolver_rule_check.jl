# Which evolver should METTS use by default (`evolver = :auto`)?
# Part 1: one METTS evolution |φ⟩ = e^{-βH/2}|i⟩/‖⋅‖ from a random product state |i⟩ of the sector
#   (dβ = 0.1, cutoff 1e-10, maxdim 300), through `metts_evolve` (the METTS code path), by TEBD,
#   SwapTEBD and TDVP; compared with the exact evolution in the sector (sparse Taylor series).
#   Times after compilation (a one-step evolution compiles first).
# Part 2: METTS chains on B2 (Heisenberg Cylinder(4, 3), Sz = 0) with TEBD and SwapTEBD and the
#   same random numbers (`metts_rng`): time, (METTS - ED)/σ, paired difference SwapTEBD - TEBD.
#
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 timeout 3000 \
#     julia --project=. experiments/metts/evolver_rule_check.jl > experiments/metts/evolver_rule_check.log 2>&1
using FiniteTemperatureMPS
using ITensors, ITensorMPS, LinearAlgebra, Random, Printf
using Statistics: mean
const FTM = FiniteTemperatureMPS
const PART = isempty(ARGS) ? "12" : ARGS[1]

function dense_vector(psi::MPS)
    T = psi[1]
    ITensors.@disable_warn_order for k in 2:length(psi)
        T *= psi[k]
    end
    return vec(Array(T, reverse(siteinds(psi))...))
end
linear_index(x, d) = 1 + sum((x[j] - 1) * d^(length(x) - j) for j in eachindex(x))

# e^{-tH}v for sparse Hermitian H: Taylor series in substeps with ‖H‖τ ≤ 0.5; returns the
# normalized vector and ln of its norm.
function expv_taylor(H, v, t)
    bound = maximum(sum(abs.(H); dims = 2))
    n = max(1, ceil(Int, bound * t / 0.5))
    τ, ln = t / n, 0.0
    for _ in 1:n
        w, term = copy(v), copy(v)
        for k in 1:40
            term = (-τ / k) .* (H * term)
            w .+= term
            norm(term) < 1.0e-16 * norm(w) && break
        end
        s = norm(w)
        ln += log(s)
        v = w ./ s
    end
    return v, ln
end

function part1(label, model, ens; β = 2.0, dβ = 0.1, evolvers = (TEBD(), SwapTEBD(), TDVP()), seed = 1)
    st, L = sitetype(model), nsites(model)
    d = FTM.local_dim(st)
    w, gate = FTM._metts_max_gate(model)
    texact = @elapsed begin
        basis = FTM.EDBasis(st, sector_states(st, L, ens))
        Hs = FTM.operator_matrix(hamiltonian_terms(model), basis)
        x = random_sector_state(MersenneTwister(seed), st, L, ens)
        v0 = zeros(ComplexF64, length(basis))
        v0[basis.index[x]] = 1
        v, lnex = expv_taylor(Hs, v0, β / 2)
        Eex = real(dot(v, Hs * v)) / L
        idx = [linear_index(y, d) for y in basis.states]
    end
    @printf("\n== %s, %s (D = %d), w = %d, d^w = %d, β = %g, dβ = %g (exact: %.0f s)\n", label, describe(ens),
        length(basis), w, Int(gate), β, dβ, texact)
    @printf("   %-34s %8s %9s %10s %10s %9s %5s\n", "evolver", "time/s", "1-F", "Δln‖φ‖", "ΔE/L", "truncerr", "χ")
    flush(stdout)
    for ev in evolvers
        method = METTS(dbeta = dβ, cutoff = 1.0e-10, maxdim = 300, evolver = ev)
        s1 = MettsSampler(model, dβ; ensemble = ens, method)                 # one step: compile
        metts_evolve(s1, product_state(s1.sites, x, ZBasis()))
        s = MettsSampler(model, β; ensemble = ens, method)                   # own site indices
        psi0 = product_state(s.sites, x, ZBasis())
        t = @elapsed (phi, ln, info) = metts_evolve(s, psi0)
        u = dense_vector(phi)[idx]
        fid = abs2(dot(v, u)) / norm(u)^2
        E = real(inner(phi', s.H, phi)) / L
        @printf("   %-34s %8.2f %9.1e %+10.1e %+10.1e %9.1e %5d\n", string(ev), t, max(1 - fid, 0.0), ln - lnex, E - Eex,
            info.truncerr, maxlinkdim(phi))
        flush(stdout)
    end
    return nothing
end

function part2(; betas = (2.0, 8.0), nsamples = (15, 6), nwarmup = (5, 2), seed = 31)
    model, ens = Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0)
    ed = simulate(ExactDiag(), model, collect(betas); ensemble = ens)
    println("\n== METTS chains, B2 = Heisenberg Cylinder(4,3), Sz = 0: 4 chains, dβ = 0.1, cutoff 1e-10, same seed")
    for (k, β) in enumerate(betas)
        res = Dict{String, Any}()
        for ev in (TEBD(), SwapTEBD())
            m = METTS(nchains = 4, nwarmup = nwarmup[k], dbeta = 0.1, cutoff = 1.0e-10, maxdim = 300, evolver = ev, seed = seed)
            s = MettsSampler(model, β; ensemble = ens, method = m)
            metts_chain(MettsSampler(model, 0.1; ensemble = ens, method = m), metts_rng(seed, 1, 1); nsamples = 4)  # compile
            t = @elapsed chains = [metts_chain(s, metts_rng(seed, k, c); nsamples = nsamples[k]) for c in 1:4]
            est = chain_estimates(chains)
            res[string(ev)] = chains
            parts = [@sprintf("%s %+.5f ± %.5f (%+.2fσ)", n, est[n].value, est[n].error, (est[n].value - ed[n][k]) / est[n].error)
                     for n in ("energy", "ss_nn", "specific_heat")]
            @printf("   β = %g  %-12s %5.0f s (%d METTS): %s; truncerr %.1e, χ ≤ %d\n", β, string(ev), t,
                4 * (nsamples[k] + nwarmup[k]), join(parts, ", "), mean(mean(c["truncerr"]) for c in chains),
                maximum(maximum(c["maxlinkdim"]) for c in chains))
            flush(stdout)
        end
        a, b = res["TEBD()"], res["SwapTEBD()"]
        same = mean(mean(x.configs .== y.configs) for (x, y) in zip(a, b))
        diffs = [@sprintf("Δ%s = %+.1e ± %.1e", n, e.value, e.error)
                 for (n, e) in ((n, markov_estimate([y[n] .- x[n] for (x, y) in zip(a, b)])) for n in ("energy", "ss_nn"))]
        @printf("   β = %g  SwapTEBD - TEBD (paired, same collapse outcomes %.0f%%): %s\n", β, 100same, join(diffs, ", "))
        flush(stdout)
    end
end

if occursin('1', PART)
    # first the cases with d^w > 64, where the rule decides between TEBD, SwapTEBD and TDVP
    part1("periodic Heisenberg L=10", Heisenberg(Chain(10; periodic = true)), Canonical(Sz = 0))
    part1("Hubbard U=4 Cyl(3,3)", Hubbard(Cylinder(3, 3); U = 4.0), Canonical(Nup = 4, Ndn = 4))
    part1("Heisenberg Cyl(3,6)", Heisenberg(Cylinder(3, 6)), Canonical(Sz = 0))
    # TEBD with 8-site gates (experiments/2d/tebd_gate_cost.jl: 63 s per step at χ = 128 for
    # 9-site gates): skipped
    part1("B3 J1-J2 Cyl(4,4)", Heisenberg(Cylinder(4, 4); J2 = 0.5), Canonical(Sz = 0); evolvers = (SwapTEBD(), TDVP()))
    # d^w ≤ 64: TEBD (current rule) vs SwapTEBD
    part1("B2 Heisenberg Cyl(4,3)", Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0))
    part1("B7 spinless V=2 Cyl(4,3)", SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6))
    part1("B6 Hubbard U=4 Cyl(4,2)", Hubbard(Cylinder(4, 2); U = 4.0), Canonical(Nup = 4, Ndn = 4))
    part1("Heisenberg Cyl(4,5)", Heisenberg(Cylinder(4, 5)), Canonical(Sz = 0))
    part1("B2 Heisenberg Cyl(4,3)", Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0); β = 8.0)
end
occursin('2', PART) && part2()

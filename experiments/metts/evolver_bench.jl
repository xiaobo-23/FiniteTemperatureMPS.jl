# METTS evolver benchmark: e^{-βH/2}|i⟩ from a random product state |i⟩ of the sector, by TEBD,
# TDVP (global Krylov expansion every step), TDVP expanding only while the bond dimension is small,
# and TDVP without expansion. Compared with exact evolution in the sector (dense ED).
#
# Run: OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#      timeout 3000 julia --project=. experiments/metts/evolver_bench.jl > experiments/metts/evolver_bench.log 2>&1
using FiniteTemperatureMPS
using ITensors, ITensorMPS, LinearAlgebra, Random, Printf
const FTM = FiniteTemperatureMPS

function dense_vector(psi::MPS)
    T = psi[1]
    ITensors.@disable_warn_order for k in 2:length(psi)
        T *= psi[k]
    end
    return vec(Array(T, reverse(siteinds(psi))...))
end
linear_index(x, d) = 1 + sum((x[j] - 1) * d^(length(x) - j) for j in eachindex(x))

# evolve with `nsteps` steps; mode = :always (prop_expand every step), :small (expand while
# maxlinkdim < thr), :never (prop_plain only)
function evolve(props, psi, nsteps; mode = :always, thr = 0, cutoff = 1e-10, maxdim = 300)
    ln, terr = 0.0, 0.0
    for _ in 1:nsteps
        p = mode === :always ? props[1] : mode === :never ? props[2] : (maxlinkdim(psi) < thr ? props[1] : props[2])
        psi, l, info = evolve_step(p, psi; cutoff, maxdim)
        ln += l; terr += info.truncerr
    end
    return psi, ln, terr
end

function run_case(name, model, ens; β = 2.0, dbetas = (0.1, 0.05), seed = 1, thrs = (16, 64))
    st, L = sitetype(model), nsites(model)
    d = FTM.local_dim(st)
    terms = hamiltonian_terms(model)
    w = maximum(length(first(win)) for win in FTM.term_windows(terms))
    conserve = String[string(k) for k in keys(sector(ens))]
    sites = make_sites(st, L; conserve)
    # exact
    basis = FTM.EDBasis(st, sector_states(st, L, ens))
    Hs = Matrix(FTM.operator_matrix(terms, basis))
    F = eigen(Hermitian(Hs))
    x = random_sector_state(MersenneTwister(seed), st, L, ens)
    i0 = basis.index[x]
    c = F.vectors' * [k == i0 ? 1.0 : 0.0 for k in 1:length(basis)]
    v = F.vectors * (exp.(-β / 2 .* F.values) .* c)
    lnex = log(norm(v)); v ./= norm(v)
    Eex = real(dot(v, Hs * v)) / L
    idx = [linear_index(y, d) for y in basis.states]
    H = hamiltonian(model, sites)
    @printf("\n== %s, %s (D = %d), TEBD window w = %d sites, d^w = %d, β = %g\n", name, describe(ens), length(basis), w, d^w, β)
    @printf("   %-22s %6s %10s %10s %10s %9s %6s %8s\n", "evolver", "dβ", "1-F", "Δlnnorm", "ΔE/L", "truncerr", "χmax", "time/s")
    flush(stdout)
    for dβ in dbetas
        nsteps, step = beta_schedule([β], dβ)[1]
        tau = step / 2
        variants = Any[("TEBD", (propagator(TEBD(), terms, sites; tau),), :always, 0)]
        pe = propagator(TDVP(), terms, sites; tau)
        pn = propagator(TDVP(expand = false), terms, sites; tau)
        push!(variants, ("TDVP expand always", (pe, pn), :always, 0))
        for thr in thrs
            push!(variants, ("TDVP expand χ<$thr", (pe, pn), :small, thr))
        end
        push!(variants, ("TDVP no expansion", (pe, pn), :never, 0))
        for (vname, props, mode, thr) in variants
            psi0 = MPS(sites, x)
            evolve(props, psi0, 1; mode, thr)                  # compile / warm up
            t = @elapsed (psi, ln, terr) = evolve(props, psi0, nsteps; mode, thr)
            u = dense_vector(psi)[idx]
            fid = abs2(dot(v, u)) / (norm(u)^2)
            E = real(inner(psi', H, psi)) / L
            @printf("   %-22s %6.3f %10.2e %+10.2e %+10.2e %9.1e %6d %8.2f\n", vname, dβ, max(1 - fid, 0.0), ln - lnex, E - Eex,
                terr, maxlinkdim(psi), t)
            flush(stdout)
        end
    end
end

cases = [
    ("Heisenberg Chain(12)", Heisenberg(Chain(12)), Canonical(Sz = 0)),
    ("Heisenberg Chain(10, periodic)", Heisenberg(Chain(10; periodic = true)), Canonical(Sz = 0)),
    ("Heisenberg Cylinder(4,3)", Heisenberg(Cylinder(4, 3)), Canonical(Sz = 0)),
    ("Hubbard U=4 Chain(8)", Hubbard(Chain(8); U = 4.0), Canonical(Nup = 4, Ndn = 4)),
    ("Hubbard U=4 Cylinder(4,2)", Hubbard(Cylinder(4, 2); U = 4.0), Canonical(Nup = 4, Ndn = 4)),
    ("Spinless V=2 Cylinder(4,3)", SpinlessFermions(Cylinder(4, 3); V = 2.0), Canonical(N = 6)),
]
for (name, model, ens) in cases
    for β in (2.0, 8.0)
        run_case(name, model, ens; β, dbetas = β == 2.0 ? (0.1, 0.05) : (0.1,))
    end
end

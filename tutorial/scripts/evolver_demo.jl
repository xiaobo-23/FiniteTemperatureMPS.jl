# Evolver demo for the purification and METTS decks: TEBD vs TDVP, and why TDVP needs the global
# Krylov expansion when it starts from a product state. Uses the package (ITensors backend):
#
#   cd finite_temperature
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#       julia --project=. tutorial/scripts/evolver_demo.jl                  # ~5 min
#
# Output (also written to tutorial/scripts/output/evolver_demo.txt):
#   [1] Heisenberg 3x3 cylinder (9 sites, periodic y): the MPS bond ranges and TEBD gate sizes
#   [2] a product state |↑↓↑↓…⟩ evolved to τ = 0.5 with e^{-τH}: infidelity and log-norm error
#       vs the exact dense result, for TEBD, TDVP without and with the expansion, steps 0.05/0.025
#   [3] purification of the Heisenberg 4x3 cylinder (benchmark B2, Sz = 0) at β = 0.5, 1 with
#       dβ = 0.1: energy error vs ED and wall time for the three evolvers
using FiniteTemperatureMPS
using ITensors, ITensorMPS
ITensors.disable_warn_order()           # the dense reference contracts the whole MPO (up to 18 indices)
include(joinpath(@__DIR__, "common.jl"))

const out, save = tee("evolver_demo")

function section1(model)
    lat = lattice(model)
    out("[1] ", describe(model))
    for kind in (:nn_x, :nn_y)
        bs = lattice_bonds(lat, kind)
        r = bond_range(lat, kind)
        out(@sprintf("    bonds %-5s: %2d, largest MPS range %d: a TEBD gate spans %d sites (%d x %d matrix);",
            kind, length(bs), r, r + 1, 2^(r + 1), 2^(r + 1)),
            @sprintf(" with ancillas %d MPS sites (%d x %d)", 2r + 1, 2^(2r + 1), 2^(2r + 1)))
    end
end

"Dense matrix of the MPO `H` on `sites` (site 1 = fastest index, as for the MPS vector)."
dense(H::MPO, sites) = (n = 2^length(sites); reshape(Array(prod(H), prime.(sites)..., sites...), n, n))
dense(psi::MPS, sites) = vec(Array(prod(psi), sites...))

function section2(model)
    out("\n[2] product state |up dn up dn ...> evolved with e^{-tau H} to tau = 0.5 (maxdim 256, cutoff 1e-12)")
    N = nsites(model)
    sites = siteinds("S=1/2", N)
    terms = hamiltonian_terms(model)
    F = eigen(Hermitian(dense(to_mpo(terms, sites), sites)))
    psi0 = MPS(sites, [isodd(j) ? "Up" : "Dn" for j in 1:N])
    v0 = dense(psi0, sites)
    total = 0.5
    w = F.vectors * (exp.(-total .* (F.values .- F.values[1])) .* (F.vectors' * v0))
    lnexact = log(norm(w)) - total * F.values[1]
    vexact = w / norm(w)
    out(@sprintf("    %-38s %6s %8s %12s %12s %8s %8s", "evolver", "tau", "steps", "1 - F", "lognorm err", "max chi",
        "time_s"))
    for ev in (TEBD(), TDVP(expand = false), TDVP())
        for tau in (0.05, 0.025)
            prop = propagator(ev, terms, sites; tau)
            evolve_step(prop, psi0; maxdim = 256)                                  # compile
            nsteps = round(Int, total / tau)
            psi, ln = psi0, 0.0
            t = @elapsed for _ in 1:nsteps
                psi, l, _ = evolve_step(prop, psi; cutoff = 1.0e-12, maxdim = 256)
                ln += l
            end
            infid = 1 - abs2(dot(vexact, dense(psi, sites)))
            out(@sprintf("    %-38s %6.3f %8d %12.2e %12.2e %8d %8.2f", string(ev), tau, nsteps, max(infid, 0.0),
                ln - lnexact, maxlinkdim(psi), t))
        end
    end
end

function section3(model)
    out("\n[3] purification of ", describe(model), ", Sz = 0, dbeta = 0.1, maxdim 400, cutoff 1e-10")
    betas = [0.5, 1.0]
    ens = Canonical(Sz = 0)
    ed = simulate(ExactDiag(), model, betas; ensemble = ens)
    out(@sprintf("    ED energy per site: beta = 0.5: %.8f, beta = 1: %.8f", ed["energy"][1], ed["energy"][2]))
    out(@sprintf("    %-38s %14s %14s %8s %10s %10s", "evolver", "dE (b=0.5)", "dE (b=1)", "max chi", "time_s",
        "per step"))
    for ev in (TEBD(), TDVP(expand = false), TDVP())
        m = Purification(dbeta = 0.1, cutoff = 1.0e-10, maxdim = 400, evolver = ev)
        simulate(m, model, [0.1]; ensemble = ens)                                  # compile
        t = @elapsed (td = simulate(m, model, betas; ensemble = ens))
        dE = abs.(td["energy"] .- ed["energy"])
        nst = last(td.meta["nsteps"])
        out(@sprintf("    %-38s %14.2e %14.2e %8d %10.1f %10.2f", string(ev), dE[1], dE[2], maximum(td.meta["maxlinkdim"]), t,
            t / nst))
    end
    auto = Purification(dbeta = 0.1, cutoff = 1.0e-10, maxdim = 400)
    td = simulate(auto, model, [0.1]; ensemble = ens)
    out("    evolver = :auto chooses ", td.meta["evolver"], " (", td.meta["evolver_rule"], ")")
end

section1(Heisenberg(Cylinder(3, 3)))
section2(Heisenberg(Cylinder(3, 3)))
section3(Heisenberg(Cylinder(4, 3)))
save()

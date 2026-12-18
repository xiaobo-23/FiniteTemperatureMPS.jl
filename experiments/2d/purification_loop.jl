# Helpers shared by the experiments in experiments/2d/: a minimal purification loop with full
# control over what is measured (bond dimension, entanglement, time per step), independent of
# src/methods/purification.jl. Include this file after loading the package:
#
#     using FiniteTemperatureMPS
#     include(joinpath(pwd(), "experiments/2d/purification_loop.jl"))
#
# Purification in one paragraph. Each physical site P_j gets an ancilla A_j (MPS order
# P1 A1 P2 A2 …, `AncillaLayout()`). At β = 0 every pair is in the maximally entangled state
# Σ_s |s⟩_P |s̄⟩_A / √d, so tracing out the ancillas leaves the infinite-temperature state I/d^N.
# Then |ψ(β)⟩ = e^{-βH/2} |ψ(0)⟩ (H acting on the physical sites only) gives
# ⟨O⟩_β = ⟨ψ(β)|O|ψ(β)⟩ / ⟨ψ(β)|ψ(β)⟩ and Z(β)/d^N = ⟨ψ(β)|ψ(β)⟩. We pair s with s̄ = d + 1 - s
# (↑↓, Emp-Occ, Emp-UpDn): every pair then has the same charge, so the total Sz (spins) or
# particle number (fermions) of the MPS is conserved and QN-conserving sites can be used, while
# the physical system is grand canonical. For fermions the pair states have a fixed parity and
# the reduced state of the physical modes is still I/d^N (a Gaussian state with ⟨c†_i c_j⟩ = δ_ij/2).

using ITensors, ITensorMPS, LinearAlgebra, Printf

"""
    infinite_temperature_state(sites) -> MPS

The β = 0 purification on the 2N MPS sites `sites` of the ancilla layout (P1 A1 P2 A2 …):
the product of the pair states Σ_s |s⟩_P |d + 1 - s⟩_A / √d. Works with and without QNs."""
function infinite_temperature_state(sites)
    n = length(sites)
    iseven(n) || throw(ArgumentError("ancilla layout needs an even number of MPS sites"))
    d = dim(sites[1])
    psi = MPS(sites, [isodd(k) ? 1 : d for k in 1:n])          # |1⟩_P |d⟩_A on every pair
    gates = ITensor[]
    for j in 1:(n ÷ 2)
        sP, sA = sites[2j - 1], sites[2j]
        G = ITensor(prime(sP), prime(sA), dag(sP), dag(sA))   # |s, d+1-s⟩⟨1, d| / √d
        for s in 1:d
            G[prime(sP) => s, prime(sA) => d + 1 - s, dag(sP) => 1, dag(sA) => d] = 1 / sqrt(d)
        end
        push!(gates, G)
    end
    psi = apply(gates, psi; cutoff = 1.0e-15)
    normalize!(psi)
    return psi
end

"""Von Neumann entropy of the Schmidt spectrum at MPS bond `b` (between sites b and b+1)."""
function bond_entropy(psi::MPS, b::Int)
    psi = orthogonalize(psi, b)
    linds = b > 1 ? (linkind(psi, b - 1), siteind(psi, b)) : (siteind(psi, b),)
    _, S, _ = svd(psi[b], linds...)
    p = [S[k, k]^2 for k in 1:dim(S, 1)]
    p ./= sum(p)
    return -sum(x -> x > 0 ? x * log(x) : 0.0, p)
end

"""
    run_purification(model, ev, betas_out; dbeta, maxdim, cutoff, conserve, io = nothing)

Cool the β = 0 purification of `model` with evolver `ev` in steps `dbeta` (τ = dbeta/2 per
step) and measure at the β values `betas_out` (multiples of `dbeta`). Returns a vector of named
tuples `(beta, energy, specific_heat, S_mid, chi, truncerr, t_step)`, all per site except
`S_mid` (entropy at the middle MPS bond), `chi` (largest bond dimension), `truncerr`
(Σ discarded weight so far) and `t_step` (mean seconds per step since the last measurement).
"""
function run_purification(model, ev, betas_out; dbeta, maxdim, cutoff = 1.0e-12, conserve = String[],
        io = nothing, label = "")
    N = nsites(model)
    sites = make_sites(sitetype(model), N, AncillaLayout(); conserve)
    smap = sitemap(AncillaLayout())
    psi = infinite_temperature_state(sites)
    prop = propagator(ev, hamiltonian_terms(model), sites; tau = dbeta / 2, sitemap = smap)
    H = hamiltonian(model, sites; sitemap = smap)
    nsteps = [round(Int, b / dbeta) for b in betas_out]
    all(abs(k * dbeta - b) < 1.0e-9 for (k, b) in zip(nsteps, betas_out)) ||
        throw(ArgumentError("betas_out must be multiples of dbeta"))
    rows = NamedTuple[]
    step, truncerr, tsum, tcount = 0, 0.0, 0.0, 0
    for (k, β) in zip(nsteps, betas_out)
        while step < k
            t = @elapsed begin
                psi, _, info = evolve_step(prop, psi; cutoff, maxdim)
            end
            step += 1
            truncerr += info.truncerr
            # the first step includes compilation: leave it out of the timing
            step > 1 && (tsum += t; tcount += 1)
        end
        E = real(inner(psi', H, psi))
        H2 = expectation_squared(psi, H)
        row = (beta = β, energy = E / N, specific_heat = β^2 * (H2 - E^2) / N,
            S_mid = bond_entropy(psi, N), chi = maxlinkdim(psi), truncerr = truncerr,
            t_step = tcount > 0 ? tsum / tcount : NaN)
        push!(rows, row)
        tsum, tcount = 0.0, 0
        if io !== nothing
            @printf(io, "%s β=%.2f  e=%.8f  c=%.6f  S_mid=%.4f  χ=%d  Σtrunc=%.2e  t/step=%.2fs\n", label, β,
                row.energy, row.specific_heat, row.S_mid, row.chi, row.truncerr, row.t_step)
            flush(io)
        end
    end
    return rows
end

# Purification (ancilla) method with dense matrices: a reproducible illustration for purification_tutorial.tex.
#
# Model: Heisenberg chain, L = 10, J = 1, Delta = 1, h = 0, open boundaries (H in common.jl).
# The purified state |psi> = sum_{x,a} Psi[x, a] |x>_P |a>_A is stored as the 2^L x 2^L matrix Psi, so that
#     Tr_A |psi><psi| = Psi Psi',   <psi|O|psi> = tr(Psi' O Psi),   ||psi||^2 = sum(abs2, Psi).
# beta = 0: Psi0 = Pi / sqrt(D), with Pi = 1 (grand canonical, D = 2^L) or the projector on S^z = 0
# (canonical, D = C(L, L/2)). Here the ancilla holds a copy of x. The S^z-conserving choice (the spin-flipped
# partner on every ancilla) differs by a local unitary on A: same energies and same entanglement.
# One step d <= dbeta applies the second-order Trotter sweep
#     U(d) = g_1 g_2 ... g_{L-1} g_{L-1} ... g_1,   g_k = exp(-d h_k / 4),   U(d) = exp(-d H / 2) + O(d^3),
# then normalizes; ln Z = ln D + sum_k ln ||psi_k||^2 and S = ln Z + beta E.
#
# Sections of the output:
#   [1] beta = 0 checks       [2] cooling vs exact diagonalization (ED)   [3] Trotter error vs dbeta
#   [4] entanglement and bond dimension of the purified MPS vs beta
#
# Run (about 1 min):
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --startup-file=no purification_demo.jl
# Output: output/purification_demo.txt
include("common.jl")

const out, save = tee("purification_demo")
const t_start = time()

const L = 10
const PARAMS = (J = 1.0, Delta = 1.0, h = 0.0)
const H = heisenberg(L; PARAMS...)
const E, V = eigen(Symmetric(H))
const SEC = sector(L, 0)                                     # S^z = 0 sector
const ES, VS = eigen(Symmetric(H[SEC, SEC]))
const O12 = embed(bond_terms(L; PARAMS...)[1], 1, L)             # S_1 . S_2 (h = 0): a local, non-conserved observable
const D_GC, D_C = 2^L, length(SEC)

"beta = 0 purification Psi0 (2^L x number of ancilla states kept) and ln D."
function beta0_state(ens)
    if ens == :grand
        return eye(D_GC) ./ sqrt(D_GC), log(D_GC)
    else
        P = zeros(D_GC, D_C)                                  # ancilla restricted to the sector it can hold
        for (c, x) in enumerate(SEC)
            P[x, c] = 1.0
        end
        return P ./ sqrt(D_C), log(D_C)
    end
end

"Embed a canonical Psi (2^L x D_C) into the full 2^L x 2^L matrix (ancilla index = copy of x)."
function full_psi(Psi)
    size(Psi, 2) == D_GC && return Psi
    F = zeros(D_GC, D_GC)
    F[:, SEC] = Psi
    return F
end

"Dense Trotter step U(d) ~ exp(-d H/2): order 2 (symmetric sweep of exp(-d h_k/4)) or 1 (one sweep of exp(-d h_k/2))."
function trotter_step(d; order = 2)
    hb = bond_terms(L; PARAMS...)
    seq, f = order == 2 ? ([1:(L - 1); (L - 1):-1:1], d / 4) : (collect(1:(L - 1)), d / 2)
    U = eye(2^L)
    for k in seq
        U = apply_gate(U, Matrix(exp(-f * Symmetric(hb[k]))), k, L)
    end
    return U
end

"Cool Psi0 through `betas` in steps of at most dbeta, measuring at each beta (as the package does)."
function cool(Psi0, lnD, betas, dbeta; order = 2)
    Psi, lnZ, beta = copy(Psi0), lnD, 0.0
    rows = []
    for bk in betas
        n = ceil(Int, (bk - beta) / dbeta - 1.0e-9)
        if n > 0
            U = trotter_step((bk - beta) / n; order)
            for _ in 1:n
                Psi = U * Psi
                nrm = norm(Psi)
                Psi ./= nrm
                lnZ += 2 * log(nrm)                           # ln Z = ln D + sum_k ln ||psi_k||^2
            end
        end
        beta = bk
        Eb = dot(Psi, H * Psi)                                # <psi|H|psi> = tr(Psi' H Psi)
        push!(rows, (beta = beta, E = Eb / L, S = (lnZ + beta * Eb) / L, lnZ = lnZ / L))
    end
    return rows, Psi
end

ed_row(ens, beta) = (s = thermo(ens == :grand ? E : ES, beta); (E = s[1] / L, S = s[2] / L, lnZ = s[3] / L))

"Exact thermal expectation value Tr(O e^{-beta H}) / Z in the chosen ensemble."
function ed_obs(ens, beta, O)
    Ev, Vv, Ov = ens == :grand ? (E, V, O) : (ES, VS, O[SEC, SEC])
    w = exp.(-beta .* (Ev .- minimum(Ev)))
    return sum(w .* diag(Vv' * Ov * Vv)) / sum(w)
end

out("# purification_demo.jl: Heisenberg chain L=$L, J=$(PARAMS.J), Delta=$(PARAMS.Delta), h=$(PARAMS.h), open")
out("# ensembles: grand = all S^z (D = 2^L = $D_GC), canonical = S^z = 0 (D = C($L,$(L ÷ 2)) = $D_C)")
out(@sprintf("# ground-state energy per site E0/L = %.6f", E[1] / L))

# ---------------------------------------------------------------------------------------------------------
out("\n[1] beta = 0: Tr_A |psi0><psi0| = Pi / D")
for ens in (:grand, :canonical)
    Psi0, lnD = beta0_state(ens)
    rho = Psi0 * Psi0'
    target = ens == :grand ? eye(D_GC) ./ D_GC : (P = zeros(D_GC, D_GC); for x in SEC; P[x, x] = 1 / D_C; end; P)
    out(@sprintf("  %-9s  max|rho_P - Pi/D| = %.1e   ln D / L = %.6f", ens, maximum(abs.(rho - target)), lnD / L))
end

# ---------------------------------------------------------------------------------------------------------
betas = [0.5, 1.0, 2.0, 4.0, 8.0]
dbeta = 0.05
out("\n[2] cooling with dbeta = $dbeta (second order) vs ED; per site")
for ens in (:grand, :canonical)
    Psi0, lnD = beta0_state(ens)
    rows, _ = cool(Psi0, lnD, betas, dbeta)
    out("  ensemble = $ens")
    out(@sprintf("  %6s %12s %12s %9s %10s %10s %9s %10s %10s %9s",
        "beta", "E/L_pur", "E/L_ED", "|dE|", "S/L_pur", "S/L_ED", "|dS|", "lnZ/L_pur", "lnZ/L_ED", "|dlnZ|"))
    for r in rows
        x = ed_row(ens, r.beta)
        out(@sprintf("  %6.2f %12.7f %12.7f %9.1e %10.6f %10.6f %9.1e %10.6f %10.6f %9.1e",
            r.beta, r.E, x.E, abs(r.E - x.E), r.S, x.S, abs(r.S - x.S), r.lnZ, x.lnZ, abs(r.lnZ - x.lnZ)))
    end
    errs = [(abs(r.E - ed_row(ens, r.beta).E), abs(r.S - ed_row(ens, r.beta).S)) for r in rows]
    out(@sprintf("  max |pur - ED|: E/L %.1e, S/L %.1e", maximum(first.(errs)), maximum(last.(errs))))
end
out("  canonical minus grand (ED), E/L:  " *
    join([@sprintf("beta=%g: %+.4f", b, ed_row(:canonical, b).E - ed_row(:grand, b).E) for b in betas], ",  "))

# ---------------------------------------------------------------------------------------------------------
beta_t = 4.0
dbetas = [0.2, 0.1, 0.05, 0.025]
out("\n[3] Trotter error at beta = $beta_t vs dbeta (per site; ratio = error(2 dbeta) / error(dbeta))")
out("    E, S, ln Z commute with H; <S_1.S_2> (bond 1, at the chain end) does not")
for (ens, order) in ((:grand, 2), (:canonical, 2), (:grand, 1))
    Psi0, lnD = beta0_state(ens)
    x = ed_row(ens, beta_t)
    o12 = ed_obs(ens, beta_t, O12)
    out("  ensemble = $ens, order = $order   (exact <S_1.S_2> = $(@sprintf("%.6f", o12)))")
    out(@sprintf("  %7s %10s %7s %10s %7s %10s %7s %11s %7s", "dbeta", "|dE/L|", "ratio", "|dS/L|", "ratio",
        "|dlnZ/L|", "ratio", "|d<S1.S2>|", "ratio"))
    prev = nothing
    for db in dbetas
        rows, Psi = cool(Psi0, lnD, [beta_t], db; order)
        r = rows[1]
        e = (abs(r.E - x.E), abs(r.S - x.S), abs(r.lnZ - x.lnZ), abs(dot(Psi, O12 * Psi) - o12))
        rat = prev === nothing ? ("", "", "", "") : Tuple(@sprintf("%.2f", prev[i] / e[i]) for i in 1:4)
        out(@sprintf("  %7.3f %10.2e %7s %10.2e %7s %10.2e %7s %11.2e %7s", db, e[1], rat[1], e[2], rat[2],
            e[3], rat[3], e[4], rat[4]))
        prev = e
    end
end

# ---------------------------------------------------------------------------------------------------------
cut = L ÷ 2
out("\n[4] exact purified state vs beta: entanglement S_mid across the bond A_$cut | P_$(cut + 1)")
out("    and the bond dimension chi needed for a discarded weight <= 1e-12 (and <= 1e-8) on that bond")
gs = V[:, 1]
pg = chain_cut(gs, L, cut)
out(@sprintf("  ground state (half chain, bond %d|%d): S = %.4f, chi(1e-12) = %d, chi(1e-8) = %d; 2 S = %.4f",
    cut, cut + 1, vn_entropy(pg), chi_needed(pg, 1.0e-12), chi_needed(pg, 1.0e-8), 2 * vn_entropy(pg)))
out(@sprintf("  %8s | %8s %11s %10s | %8s %11s %10s", "beta", "S_grand", "chi(1e-12)", "chi(1e-8)",
    "S_canon", "chi(1e-12)", "chi(1e-8)"))
for beta in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, Inf]
    cols = String[]
    for ens in (:grand, :canonical)
        Psi0, _ = beta0_state(ens)
        if isinf(beta)
            Psi = gs * (gs' * Psi0)                           # e^{-beta H/2} -> projector on the ground state
        else
            Psi = expH(E, V, beta / 2) * Psi0
        end
        Psi ./= norm(Psi)
        p = purification_cut(full_psi(Psi), L, cut)
        push!(cols, @sprintf("%8.4f %11d %10d", vn_entropy(p), chi_needed(p, 1.0e-12), chi_needed(p, 1.0e-8)))
    end
    out(@sprintf("  %8s | %s | %s", isinf(beta) ? "Inf" : @sprintf("%.1f", beta), cols[1], cols[2]))
end
pc = [binomial(cut, k) * binomial(L - cut, L ÷ 2 - k) / D_C for k in 0:cut]
out(@sprintf("  canonical beta = 0 check: p_k = C(%d,k) C(%d,%d-k) / C(%d,%d) gives S = %.4f with %d Schmidt values",
    cut, L - cut, L ÷ 2, L, L ÷ 2, vn_entropy(pc), count(>(0), pc)))

out(@sprintf("\n# wall time %.1f s", time() - t_start))
save()

# Lindblad dynamics towards the Gibbs state with dense matrices: a reproducible illustration for lindblad_tutorial.tex.
#
#     d rho / dt = L(rho) = -i [H, rho] + sum_k ( L_k rho L_k^dag - 1/2 { L_k^dag L_k, rho } )
#
# Superoperators act on vec(rho) (column major): vec(X rho Y) = (transpose(Y) kron X) vec(rho).
# Davies generator: for each Hermitian A (here Pauli X_j and Z_j on every site), the Bohr components
#     A(nu) = sum_{E_m - E_n = nu} |m><m| A |n><n|      (nu = E_final - E_initial; nu < 0 cools)
# are jump operators with rates gamma(nu), and gamma(nu) = exp(-beta nu) gamma(-nu) (detailed balance):
#     Metropolis gamma(nu) = min(1, exp(-beta nu)),   Glauber gamma(nu) = 1 / (1 + exp(beta nu))   (gamma_0 = 1).
# Mixing: D(t) = (1/2) ||rho(t) - sigma||_1 <= (1/2) exp(-lambda t) / sqrt(sigma_min)  (lambda = Liouvillian gap)
#     => t_mix(eps) <= (1/lambda) ln( 1 / (2 eps sqrt(sigma_min)) ).
#
# Sections of the output:
#   [1] one qubit with gamma_up = exp(-beta omega) gamma_dn: spectrum and steady state
#   [2] Davies (Metropolis and Glauber), Heisenberg L = 4, h = 0.5: gap, fixed point, mixing time vs bound
#   [3] D(t) at beta = 2 from three initial states
#   [4] pitfall: a naive local bath (spin flips with rates set by the Zeeman energy only)
#   [5] quantum trajectories (Davies, Metropolis, beta = 2) from the Neel state vs the exact rho(t)
#
# Run (about 30 s):
#   OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 julia --startup-file=no lindblad_demo.jl
# Output: output/lindblad_demo.txt
include("common.jl")

const out, save = tee("lindblad_demo")
const t_start = time()

"Superoperator of rho -> X rho Y acting on vec(rho)."
lr(X, Y) = kron(transpose(Y), X)

"Lindbladian superoperator for the Hamiltonian H and jump operators Ls."
function lindbladian(H, Ls)
    d = size(H, 1)
    Id = Matrix{ComplexF64}(I, d, d)
    G = zeros(ComplexF64, d, d)
    Lsup = -im * (lr(H, Id) - lr(Id, H))
    for Lk in Ls
        Lsup += kron(conj(Lk), Lk)                # L rho L^dag
        G += Lk' * Lk
    end
    return Lsup - 0.5 * (lr(G, Id) + lr(Id, G))
end

trace_distance(A, B) = 0.5 * sum(abs, eigvals(Hermitian((A - B + (A - B)') / 2)))

"Steady state (eigenvector of the eigenvalue closest to 0) and the gap = smallest nonzero -Re(eigenvalue)."
function spectrum_info(Lsup, d)
    F = eigen(Lsup)
    k = argmin(abs.(F.values))
    rho = reshape(F.vectors[:, k], d, d)
    rho = rho / tr(rho)
    lams = sort(-real.(F.values))
    return (rho + rho') / 2, lams[2], lams[1], F.values
end

# ---------------------------------------------------------------------------------------------------------
out("# lindblad_demo.jl")
out("\n[1] one qubit: H = (omega/2) Z, L_dn = sqrt(g_dn) S^-, L_up = sqrt(g_up) S^+, g_up = exp(-beta omega) g_dn")
let omega = 1.0, beta = 2.0, gdn = 1.0
    gup = gdn * exp(-beta * omega)
    Hq = ComplexF64[omega / 2 0; 0 -omega / 2]                  # basis (up, dn): up is the excited state
    Lq = lindbladian(Hq, [sqrt(gdn) * SM, sqrt(gup) * SP])
    rho, lam, _, vals = spectrum_info(Lq, 2)
    out(@sprintf("  omega = %g, beta = %g, g_dn = %g, g_up = %.4f", omega, beta, gdn, gup))
    out("  eigenvalues of the Liouvillian: " * join([@sprintf("%.4f%+.4fi", real(v), imag(v)) for v in sort(vals; by = v -> (-real(v), imag(v)))], ", "))
    out(@sprintf("  expected: 0, -(g_up+g_dn)/2 -+ i omega = %.4f -+ %.4fi, -(g_up+g_dn) = %.4f", -(gup + gdn) / 2, omega, -(gup + gdn)))
    out(@sprintf("  steady state p_up/p_dn = %.6f, exp(-beta omega) = %.6f; gap = %.4f = (g_up+g_dn)/2", real(rho[1, 1] / rho[2, 2]),
        exp(-beta * omega), lam))
    # population relaxation from the excited state: p_up(t) - p_up(inf) = (1 - p_up(inf)) exp(-(g_up + g_dn) t)
    P1 = exp(1.0 * Lq)
    r1 = reshape(P1 * vec(ComplexF64[1 0; 0 0]), 2, 2)
    pinf = gup / (gup + gdn)
    out(@sprintf("  from |up>: p_up(t=1) = %.6f, formula p_inf + (1 - p_inf) exp(-(g_up+g_dn)) = %.6f", real(r1[1, 1]),
        pinf + (1 - pinf) * exp(-(gup + gdn))))
end

# ---------------------------------------------------------------------------------------------------------
const L = 4
const PARAMS = (J = 1.0, Delta = 1.0, h = 0.5)
const H = heisenberg(L; PARAMS...)
const E, V = eigen(Symmetric(H))
const d = 2^L
const HD = ComplexF64.(Diagonal(E))                       # work in the energy eigenbasis
const AS = vcat([V' * embed(2 * SX, j, L) * V for j in 1:L], [V' * embed(2 * SZ, j, L) * V for j in 1:L])

"Bohr frequencies nu_g (grouped within tol) and the group index G[m, n] of E_m - E_n."
function bohr_groups(E; tol = 1.0e-8)
    Nu = E .- E'
    vals = sort(vec(Nu))
    reps = [vals[1]]
    for v in vals[2:end]
        v - reps[end] > tol && push!(reps, v)
    end
    G = [findfirst(r -> abs(r - Nu[m, n]) <= tol, reps) for m in eachindex(E), n in eachindex(E)]
    return reps, G
end
const NUS, GRP = bohr_groups(E)

metropolis(nu, beta) = min(1.0, exp(-beta * nu))
glauber(nu, beta) = 1 / (1 + exp(beta * nu))

"Davies jump operators sqrt(gamma(nu)) A(nu) for all A in AS and all Bohr frequencies (eigenbasis)."
function davies_jumps(rate, beta)
    Ls = Matrix{ComplexF64}[]
    for A in AS, g in eachindex(NUS)
        Ag = A .* (GRP .== g)
        norm(Ag) > 1.0e-12 && push!(Ls, sqrt(rate(NUS[g], beta)) * Ag)
    end
    return Ls
end

gibbs(beta) = (w = exp.(-beta .* (E .- E[1])); Diagonal(w ./ sum(w)))
E_exact(beta) = thermo(E, beta)[1] / L

psi_neel = V' * eye(d)[:, neel(L)]
psi_up = V' * eye(d)[:, 1]                                     # all up (x = 1)
const RHO0 = [("1/d", Matrix{ComplexF64}(I, d, d) ./ d), ("Neel", ComplexF64.(psi_neel * psi_neel')),
    ("all up", ComplexF64.(psi_up * psi_up'))]

"Propagate rho0 with exp(dt L); return the times and trace distances to sigma until D < eps (or t > tmax)."
function mix_curve(P, dt, rho0, sigma; eps = 1.0e-3, tmax = 400.0)
    v = vec(copy(rho0))
    ts, Ds = [0.0], [trace_distance(rho0, sigma)]
    t = 0.0
    while Ds[end] > eps && t < tmax
        v = P * v
        t += dt
        push!(ts, t)
        push!(Ds, trace_distance(reshape(v, d, d), sigma))
    end
    return ts, Ds
end

out("\n[2] Davies generator, Heisenberg chain L = $L, J = $(PARAMS.J), Delta = $(PARAMS.Delta), h = $(PARAMS.h), open;")
out("    jumps A in {X_j, Z_j}, j = 1..$L; $(length(NUS)) distinct Bohr frequencies; Liouvillian $(d^2) x $(d^2)")
out("    t_mix = first t with D(t) <= 1e-3 (dt = 0.05); bound = (1/gap) ln(1/(2 eps sqrt(sigma_min)))")
out(@sprintf("  %5s %10s | %7s %9s %9s %9s %9s | %8s %8s | %7s %7s %7s", "beta", "rate", "gap", "D(ss,sig)", "E_ss/L",
    "E_exact/L", "sig_min", "bound", "crude", "t:1/d", "t:Neel", "t:up"))
const DT = 0.05
const KEEP = Dict{Tuple{Float64, String}, Any}()
for beta in (0.5, 1.0, 2.0, 4.0), (rname, rate) in (("Metropolis", metropolis), ("Glauber", glauber))
    Lsup = lindbladian(HD, davies_jumps(rate, beta))
    rho_ss, lam, lam0, _ = spectrum_info(Lsup, d)
    sigma = gibbs(beta)
    smin = minimum(diag(sigma))
    bound = log(1 / (2 * 1.0e-3 * sqrt(smin))) / lam
    crude = log(1 / (1.0e-3 * smin)) / lam
    P = exp(DT * Lsup)
    tmix = [mix_curve(P, DT, r0, sigma)[1][end] for (_, r0) in RHO0]
    out(@sprintf("  %5.1f %10s | %7.4f %9.1e %9.5f %9.5f %9.1e | %8.1f %8.1f | %7.2f %7.2f %7.2f", beta, rname, lam,
        trace_distance(rho_ss, sigma), real(tr(HD * rho_ss)) / L, E_exact(beta), smin, bound, crude, tmix...))
    KEEP[(beta, rname)] = (; Lsup, lam, sigma, P)
end

# ---------------------------------------------------------------------------------------------------------
out("\n[3] D(t) = (1/2)||rho(t) - sigma||_1 at beta = 2, Metropolis, and the late-time decay rate -d ln D / dt")
let k = KEEP[(2.0, "Metropolis")]
    tshow = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
    out(@sprintf("  %8s | %s | %s", "rho(0)", join([@sprintf("t=%-6g", t) for t in tshow], " "), "rate(t=12..16)"))
    for (name, r0) in RHO0
        ts, Ds = mix_curve(k.P, DT, r0, k.sigma; eps = 0.0, tmax = 16.0)
        vals = [Ds[argmin(abs.(ts .- t))] for t in tshow]
        rate = -log(vals[end] / vals[end - 1]) / (tshow[end] - tshow[end - 1])
        out(@sprintf("  %8s | %s | %.4f", name, join([@sprintf("%8.1e", v) for v in vals], " "), rate))
    end
    out(@sprintf("  gap lambda = %.4f; bound (1/2) exp(-lambda t)/sqrt(sigma_min) at t = 8: %.1e", k.lam,
        0.5 * exp(-k.lam * 8) / sqrt(minimum(diag(k.sigma)))))
end

# ---------------------------------------------------------------------------------------------------------
out("\n[4] naive local bath: L = sqrt(g0) S^+_j and sqrt(g0 e^{-beta h}) S^-_j (each flip only sees the Zeeman energy)")
out("    its fixed point is exp(beta h S^z_tot)/Z: it ignores J")
out(@sprintf("  %5s | %10s %10s %10s | %10s %12s", "beta", "E_naive/L", "E_exact/L", "difference", "D(ss,sig)",
    "|ss - e^bhSz|"))
for beta in (0.5, 1.0, 2.0, 4.0)
    h = PARAMS.h
    Ls = vcat([V' * embed(SP, j, L) * V for j in 1:L], [sqrt(exp(-beta * h)) * V' * embed(SM, j, L) * V for j in 1:L])
    rho_ss, _, _, _ = spectrum_info(lindbladian(HD, Ls), d)
    sigma = gibbs(beta)
    Sz = V' * sum(embed(SZ, j, L) for j in 1:L) * V
    Fz = eigen(Symmetric(Sz))
    rz = Fz.vectors * Diagonal(exp.(beta * h .* Fz.values)) * Fz.vectors'
    rz ./= tr(rz)
    En, Ee = real(tr(HD * rho_ss)) / L, E_exact(beta)
    out(@sprintf("  %5.1f | %10.5f %10.5f %+10.5f | %10.4f %12.1e", beta, En, Ee, En - Ee, trace_distance(rho_ss, sigma),
        maximum(abs.(rho_ss - rz))))
end

# ---------------------------------------------------------------------------------------------------------
"""
Waiting-time (Monte Carlo wave function) trajectories in the energy eigenbasis. Between jumps psi evolves with
Ueff = exp(-i dt (H - i Gamma/2)), Gamma = sum_k L_k^dag L_k; when ||psi||^2 drops below a uniform random r, a jump
sqrt(gamma(nu)) A(nu) is applied with probability proportional to gamma(nu) ||A(nu) phi||^2. Returns E/L at the
steps `smeas` for every trajectory and the mean number of jumps.
"""
function trajectories(psi0::Vector{ComplexF64}, Ueff::Matrix{ComplexF64}, rates::Vector{Float64},
        As::Vector{Matrix{Float64}}, G::Matrix{Int}, En::Vector{Float64}, M::Int, smeas::Vector{Int}, rng)
    dim, ng = length(psi0), length(rates)
    Es = zeros(M, length(smeas))
    amp = zeros(ComplexF64, dim, ng, length(As))
    w = zeros(length(As) * ng)
    psi, tmp = similar(psi0), similar(psi0)
    njumps = 0
    for traj in 1:M
        psi .= psi0
        r = rand(rng)
        for s in 0:smeas[end]
            if s > 0
                mul!(tmp, Ueff, psi)
                psi, tmp = tmp, psi
                if real(dot(psi, psi)) < r
                    psi ./= norm(psi)
                    fill!(amp, 0)
                    for (a, A) in enumerate(As), n in 1:dim, m in 1:dim
                        amp[m, G[m, n], a] += A[m, n] * psi[n]
                    end
                    for a in eachindex(As), g in 1:ng
                        w[(a - 1) * ng + g] = rates[g] * sum(abs2, view(amp, :, g, a))
                    end
                    k = min(searchsortedfirst(cumsum(w), rand(rng) * sum(w)), length(w))
                    a, g = divrem(k - 1, ng) .+ (1, 1)
                    psi .= view(amp, :, g, a)
                    psi ./= norm(psi)
                    r = rand(rng)
                    njumps += 1
                end
            end
            j = findfirst(==(s), smeas)
            j === nothing || (Es[traj, j] = sum(En .* abs2.(psi)) / sum(abs2, psi))
        end
    end
    return Es, njumps / M
end

out("\n[5] quantum trajectories: Davies (Metropolis) at beta = 2 from the Neel state; waiting-time algorithm, dt = 0.005")
let beta = 2.0, dt = 0.005, tmeas = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
    rates = [metropolis(nu, beta) for nu in NUS]
    Gam = sum(Lk' * Lk for Lk in davies_jumps(metropolis, beta))
    Ueff = exp(-im * dt * (HD - 0.5im * Gam))
    smeas = round.(Int, tmeas ./ dt)
    # exact E(t) from the Liouvillian
    Pd = exp(dt * KEEP[(2.0, "Metropolis")].Lsup)
    v = vec(ComplexF64.(psi_neel * psi_neel'))
    Eex = Float64[]
    for s in 0:smeas[end]
        s > 0 && (v = Pd * v)
        s in smeas && push!(Eex, real(tr(HD * reshape(v, d, d))) / L)
    end
    for M in (1000, 4000)
        Es, nj = trajectories(ComplexF64.(psi_neel), Ueff, rates, AS, GRP, E ./ L, M, smeas, MersenneTwister(7))
        out(@sprintf("  M = %d trajectories, %.1f jumps per trajectory on average", M, nj))
        out(@sprintf("  %6s %12s %10s %12s %10s", "t", "E/L traj", "std.err", "E/L exact", "|dev|/err"))
        for (j, t) in enumerate(tmeas)
            m, e = mean(Es[:, j]), std(Es[:, j]) / sqrt(M)
            out(@sprintf("  %6.1f %12.5f %10.5f %12.5f %10s", t, m, e, Eex[j], e > 1.0e-12 ? @sprintf("%.2f", abs(m - Eex[j]) / e) : "-"))
        end
    end
    out(@sprintf("  thermal E/L at beta = 2: %.5f", E_exact(beta)))
end

out(@sprintf("\n# wall time %.1f s", time() - t_start))
save()

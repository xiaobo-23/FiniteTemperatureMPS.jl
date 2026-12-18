# B2 (Heisenberg Cylinder(4, 3), Sz = 0) at low temperature: METTS gave E/L 4.4σ below ED at
# β = 8 (dβ = 0.1, 4 chains × 25 samples, σ = 2.9e-5). Two hypotheses, checked with dense matrices
# in the sector (924 states):
#   1. time-step bias: the exact METTS average with the Trotterized evolution Ũ (the core's TEBD
#      splitting: windows of terms with the same leftmost MPS site, Strang order) is
#      Tr(ŨOŨ)/Tr(Ũ²) in any basis; compare with ED at dβ = 0.1 and 0.05;
#   2. statistics: exact METTS chains (exact e^{-βH/2}, the :auto cycle pair, z, pair', z), many
#      runs of 4 chains × 25 samples (nwarmup 10), error bars from the package's markov_estimate:
#      coverage of E and C at β = 4, 8, and the skewness of the per-sample energies.
#
#   OPENBLAS_NUM_THREADS=2 timeout 600 julia --startup-file=no experiments/metts/lab_lowT.jl
include("lab_lowT_defs.jl")

# --- 1. time-step bias --------------------------------------------------------------------------
function trotter_U(β, dβ)
    n = ceil(Int, β / dβ - 1.0e-9)
    τ = β / (2n)
    windows = sort!(unique(first.(BONDS)))
    hs = [sum(bond_matrix(i, j) for (i, j) in BONDS if i == w) for w in windows]
    expm(h, t) = (F = eigen(Symmetric(h)); F.vectors * Diagonal(exp.(-t .* F.values)) * F.vectors')
    half = [expm(h, τ / 2) for h in hs[1:(end - 1)]]
    S = reduce(*, half) * expm(hs[end], τ) * reduce(*, reverse(half))
    return S^n
end
function trotter_avg(β, dβ)
    U = trotter_U(β, dβ)
    U = (U + U') / 2
    Z = tr(U * U)
    E = tr(U * H * U) / Z
    C = β^2 * (tr(U * H * H * U) / Z - E^2) / L
    return (E = E / L, C, szsz = tr(U * SZSZ * U) / Z)
end
println("1. time-step bias of the exact METTS average (Trotterized e^{-βH/2}), per site")
@printf("   %4s %6s %12s %12s %12s\n", "β", "dβ", "ΔE/L", "ΔC", "Δszsz_nn")
for β in (2.0, 4.0, 8.0)
    ex = exact_avg(β)
    for dβ in (0.1, 0.05)
        t = trotter_avg(β, dβ)
        @printf("   %4g %6g %+12.3e %+12.3e %+12.3e\n", β, dβ, t.E - ex.E, t.C - ex.C, t.szsz - ex.szsz)
    end
    @printf("   ED: E/L = %.6f, C = %.6f, szsz_nn = %.6f\n", ex.E, ex.C, ex.szsz)
    flush(stdout)
end

# --- 2. statistics of exact chains ----------------------------------------------------------
function phase_stats(data, b)
    P = data[b].r ./ sum(data[b].r)
    x = data[b].e ./ L
    m = dot(P, x); sd = sqrt(dot(P, (x .- m) .^ 2))
    return (m = m, sd = sd, skew = dot(P, ((x .- m) ./ sd) .^ 3), kurt = dot(P, ((x .- m) ./ sd) .^ 4) - 3,
        tail = sum(P[x .> m + 3sd]))
end
println("\n2. per-phase distribution of the METTS energies e_i/L (exact stationary distribution)")
for β in (1.0, 4.0, 8.0)
    data, T = chains_setup(β)
    for b in (:z, :A, :B)
        s = phase_stats(data, b)
        @printf("   β = %g %s: mean %.6f sd %.2e skewness %6.2f excess kurtosis %8.1f P(> mean+3sd) %.4f\n",
            β, b, s.m, s.sd, s.skew, s.kurt, s.tail)
    end
end
flush(stdout)

println("\n3. exact chains, 4 chains × n samples (nwarmup 10), 2000 runs. z = Δ/σ of E/L; skewness diagnostic")
println("   k = g1²/ESS (g1: sample skewness of all samples, ESS: effective samples); coverage = |z| < 2")
for (β, cyc) in ((1.0, (:A, :z, :B, :z)), (4.0, (:A, :z, :B, :z)), (8.0, (:A, :z, :B, :z)), (8.0, (:A, :B)))
    ex = exact_avg(β)
    data, T = chains_setup(β; cycle = cyc)
    for n in (25, 100, 400)
        rng = MersenneTwister(2)
        zs, ks, gs = Float64[], Float64[], Float64[]
        for run in 1:2000
            ch = [run_chain(data, T, rng; n, cycle = cyc) for _ in 1:4]
            hs = [h ./ L for h in first.(ch)]
            a = markov_estimate(hs)
            push!(zs, (a.value - ex.E) / a.error)
            g = g1(reduce(vcat, hs))
            push!(gs, g); push!(ks, g^2 / a.ess)
        end
        cov(sel) = count(sel) == 0 ? NaN : 100 * mean(abs.(zs[sel]) .< 2)
        @printf("   β = %g %-12s n = %3d: within 2σ %.1f%%, P(|z|>4) %.3f, median g1 %.1f, median k %.3f\n",
            β, join(string.(cyc)), n, 100 * mean(abs.(zs) .< 2), mean(abs.(zs) .> 4), median(gs), median(ks))
        for thr in (0.05, 0.1, 0.2, 0.5)
            sel = ks .> thr
            @printf("        k > %.2f: %5.1f%% of runs flagged, coverage flagged %.1f%%, unflagged %.1f%%\n",
                thr, 100 * mean(sel), cov(sel), cov(.!sel))
        end
        flush(stdout)
    end
end

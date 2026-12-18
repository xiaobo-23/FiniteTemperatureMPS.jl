# Exact-chain laboratory for METTS error bars (no MPS: dense e^{-βH/2}, exact collapse probabilities).
# Heisenberg chain L = 10, open, Sz = 0 sector (252 states) for the canonical cycles; full space for xz.
# Generates many independent runs (C chains × n kept samples after nwarmup) exactly as the package
# does (random z product state of the sector, then collapse k into cycle[mod1(k, end)]), applies
# several error estimators and reports their coverage against the exact thermal value.
#
# Run: OPENBLAS_NUM_THREADS=2 julia --startup-file=no experiments/metts/lab_errorbars.jl
include("lab_errorbars_defs.jl")

function analyse(name, cycle, idx, β; C = 4, n = 100, nwarm = 10, R = 2000, seed = 1)
    st, T = tables(cycle, idx, β)
    rng = MersenneTwister(seed)
    ex = st.exact_e
    devs_multi = Float64[]; est = Dict{Symbol, Vector{Float64}}(k => Float64[] for k in (:stan, :sokal, :binmulti, :binlast, :between, :r1multi))
    rh, rhs = Float64[], Float64[]
    devs_single = Float64[]; est_r1 = Float64[]; conv_r1 = Bool[]
    taus = Float64[]
    for r in 1:R
        chs = [run_chain(st, T, cycle, nwarm, n, rng)[1] for _ in 1:C]
        m = mean(mean.(chs))
        push!(devs_multi, m - ex)
        a = stan_estimate(chs)
        push!(est[:stan], a.err); push!(taus, a.tau); push!(rh, a.rhat); push!(rhs, rhat_split(chs))
        push!(est[:sokal], sokal_estimate(chs).err)
        bm = binmulti_estimate(chs)
        push!(est[:binmulti], bm.err); push!(est[:binlast], bm.errlast)
        push!(est[:between], between_estimate(chs).err)
        # single-chain binning applied to the concatenation of the 4 chains (as if one chain)
        push!(est[:r1multi], binning_r1(reduce(vcat, chs); minbins = 20).err)
        # for comparison: one chain of C n samples, single-chain binning
        x = run_chain(st, T, cycle, nwarm, C * n, rng)[1]
        push!(devs_single, mean(x) - ex)
        b1 = binning_r1(x; minbins = 20)
        push!(est_r1, b1.err); push!(conv_r1, b1.conv)
    end
    σm = sqrt(mean(abs2, devs_multi)); σs = sqrt(mean(abs2, devs_single))
    cov(d, e, k) = mean(abs.(d) .≤ k .* e)
    q(v) = quantile(v, [0.1, 0.5, 0.9])
    @printf("%-5s β=%4.2f  true err: single %.5f, %d×%d %.5f (bias %+.1e) | median τ̂(stan) %.2f  R̂ med %.3f p90 %.3f >1.05: %.2f | split R̂ med %.3f >1.05: %.2f\n",
        name, β, σs, C, n, σm, mean(devs_multi), median(taus), median(rh), quantile(rh, 0.9), mean(rh .> 1.05), median(rhs), mean(rhs .> 1.05))
    @printf("      %-9s r10 %.2f r50 %.2f r90 %.2f  cov1σ %.3f cov2σ %.3f  (flag nonconv %.2f)\n", "r1-single", q(est_r1 ./ σs)..., cov(devs_single, est_r1, 1), cov(devs_single, est_r1, 2), mean(.!conv_r1))
    for k in (:r1multi, :stan, :sokal, :binmulti, :binlast, :between)
        @printf("      %-9s r10 %.2f r50 %.2f r90 %.2f  cov1σ %.3f cov2σ %.3f\n", k, q(est[k] ./ σm)..., cov(devs_multi, est[k], 1), cov(devs_multi, est[k], 2))
    end
    flush(stdout)
end

const ALL = collect(1:D)
for β in (0.25, 1.0, 4.0)
    analyse("auto", [:A, :z, :B, :z], SEC, β)
    analyse("pair", [:A, :B], SEC, β)
    analyse("xz", [:x, :z], ALL, β)
end

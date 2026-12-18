# Error-estimator variants on exact METTS chains (see lab_errorbars.jl): chain layout C × n,
# Stan ESS (Geyer), cycle pre-binning, combination with the between-chain spread.
include("lab_errorbars_defs.jl")

prebin(x, p) = p == 1 ? x : bins(x, p)
# Stan on series pre-binned by p (whole cycles)
stan_p(chs, p) = stan_estimate([prebin(c, p) for c in chs])
# pooled: combine Stan variance (dof ≈ ESS-ish, but we use weight from n) and between-chain variance
function pooled(chs)
    a = stan_estimate(chs); C = length(chs)
    vb = var(mean.(chs)) / C
    return sqrt(max(a.err^2, vb))
end
function analyse2(name, cycle, idx, β; layouts = ((4, 100), (2, 200), (1, 400), (8, 50)), nwarm = 10, R = 2000, seed = 3, obs = :e)
    st, T = tables(cycle, idx, β)
    ex = obs == :e ? st.exact_e : obs == :s ? st.exact_s : st.exact_c
    p = length(cycle)
    for (C, n) in layouts
        rng = MersenneTwister(seed)
        devs = Float64[]; E = Dict(k => Float64[] for k in (:stan, :stanp, :pooled, :between)); rh = Float64[]
        for r in 1:R
            raw = [run_chain(st, T, cycle, nwarm, n, rng) for _ in 1:C]
            if obs == :c
                # specific heat: delta method on u = β²/L (h2 - 2 H̄ h), H = L e
                Hs = [L .* c[1] for c in raw]; H2 = [c[2] for c in raw]
                Hbar = mean(mean.(Hs))
                us = [β^2 / L .* (h2 .- 2Hbar .* h) for (h, h2) in zip(Hs, H2)]
                a = stan_estimate(us)
                val = β^2 / L * (mean(mean.(H2)) - Hbar^2) + β^2 / L * stan_estimate(Hs).err^2
                push!(devs, val - ex)
                push!(E[:stan], a.err); push!(rh, a.rhat)
                push!(E[:stanp], stan_p(us, p).err); push!(E[:pooled], C > 1 ? pooled(us) : a.err)
                push!(E[:between], C > 1 ? between_estimate(us).err : NaN)
                continue
            end
            chs = [obs == :e ? c[1] : c[3] for c in raw]
            push!(devs, mean(mean.(chs)) - ex)
            a = stan_estimate(chs)
            push!(E[:stan], a.err); push!(rh, a.rhat)
            push!(E[:stanp], stan_p(chs, p).err)
            push!(E[:pooled], C > 1 ? pooled(chs) : a.err)
            push!(E[:between], C > 1 ? between_estimate(chs).err : NaN)
        end
        σ = sqrt(mean(abs2, devs))
        @printf("%-5s %s β=%4.2f %d×%-3d true %.5f bias %+.1e R̂>1.05 %.2f |", name, obs, β, C, n, σ, mean(devs), mean(rh .> 1.05))
        for k in (:stan, :stanp, :pooled, :between)
            e = E[k]
            all(isnan, e) && continue
            @printf(" %s r50 %.2f c2 %.3f;", k, median(e ./ σ), mean(abs.(devs) .≤ 2 .* e))
        end
        println(); flush(stdout)
    end
end
for β in (0.25, 1.0)
    analyse2("auto", [:A, :z, :B, :z], SEC, β)
    analyse2("pair", [:A, :B], SEC, β)
end
analyse2("auto", [:A, :z, :B, :z], SEC, 1.0; obs = :s, layouts = ((4, 100), (2, 200)))
analyse2("auto", [:A, :z, :B, :z], SEC, 1.0; obs = :c, layouts = ((4, 100), (2, 200)))
analyse2("auto", [:A, :z, :B, :z], SEC, 4.0; obs = :c, layouts = ((4, 100),))
analyse2("xz", [:x, :z], collect(1:D), 1.0; obs = :c, layouts = ((4, 100),))
analyse2("auto", [:A, :z, :B, :z], SEC, 0.25; layouts = ((4, 400), (4, 1000)), R = 800)

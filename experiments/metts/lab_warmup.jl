# Does the warm-up (nwarmup samples discarded per chain) explain the residual undercoverage of the
# METTS error bars at high temperature? Exact METTS chains (Heisenberg L = 10 OBC, Sz = 0, dense
# e^{-βH/2}; lab_errorbars_defs.jl), :auto cycle (P0 z P1 z), 4 chains × 100 samples, error bars
# from markov_estimate (src/core/statistics.jl), nwarmup = 0, 10, 40.
#
# Run: OPENBLAS_NUM_THREADS=2 julia --startup-file=no experiments/metts/lab_warmup.jl [R]
include("lab_errorbars_defs.jl")

function warmcase(cycle, β; C = 4, n = 100, nwarms = (0, 10, 40), R = 2000, seed = 1)
    st, T = tables(cycle, SEC, β)
    for nwarm in nwarms
        rng = MersenneTwister(seed)
        dev = Dict(k => Float64[] for k in (:e, :s, :c))
        err = Dict(k => Float64[] for k in (:e, :s, :c))
        for r in 1:R
            runs = [run_chain(st, T, cycle, nwarm, n, rng) for _ in 1:C]
            es, h2s, ss = [x[1] for x in runs], [x[2] for x in runs], [x[3] for x in runs]
            a = Dict(:e => markov_estimate(es), :s => markov_estimate(ss),
                :c => _specific_heat_estimate([L .* e for e in es], h2s, β, L))
            exact = Dict(:e => st.exact_e, :s => st.exact_s, :c => st.exact_c)
            for k in (:e, :s, :c)
                push!(dev[k], a[k].value - exact[k]); push!(err[k], a[k].error)
            end
        end
        @printf("β = %4.2f nwarmup = %3d (%d × %d, R = %d):", β, nwarm, C, n, R)
        for (k, lab) in ((:e, "E"), (:s, "m²"), (:c, "C"))
            d, e = dev[k], err[k]
            @printf("  %s: 2σ %.3f, 1σ %.3f, bias/rms %+.3f", lab, mean(abs.(d) .≤ 2e), mean(abs.(d) .≤ e),
                mean(d) / sqrt(mean(abs2, d)))
        end
        println()
        flush(stdout)
    end
end

const R = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2000
for β in (0.25, 1.0)
    warmcase([:A, :z, :B, :z], β; R)
end

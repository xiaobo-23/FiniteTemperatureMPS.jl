# Split-R̂ vs unsplit R̂ as the convergence flag of `markov_estimate`, on exact METTS chains
# (Heisenberg L = 10 OBC, Sz = 0, dense e^{-βH/2}; definitions in lab_errorbars_defs.jl).
# Flag: some column (E, staggered s, specific heat C) with R̂ > 1.05 or ESS < 50 (as `simulate`).
# Per case: flagged fractions, and the 2σ coverage of the energy in flagged/unflagged runs.
#
# Run: OPENBLAS_NUM_THREADS=2 julia --startup-file=no experiments/metts/lab_splitrhat.jl [R]
include("lab_errorbars_defs.jl")

const RMHAT, ESSMIN = 1.05, 50

function case(name, cycle, idx, β; C = 4, n = 100, nwarm = 10, R = 2000, seed = 1)
    st, T = tables(cycle, idx, β)
    rng = MersenneTwister(seed)
    fl_plain, fl_split, fl_ess = falses(R), falses(R), falses(R)
    inside, dev = falses(R), zeros(R)
    for r in 1:R
        runs = [run_chain(st, T, cycle, nwarm, n, rng) for _ in 1:C]
        es, h2s, ss = [x[1] for x in runs], [x[2] for x in runs], [x[3] for x in runs]
        hs = [L .* e for e in es]
        hbar = mean(mean.(hs))
        us = [β^2 / L .* (h2 .- 2hbar .* h) for (h, h2) in zip(hs, h2s)]
        a = Dict(:e => markov_estimate(es), :s => markov_estimate(ss), :c => _specific_heat_estimate(hs, h2s, β, L))
        fl_plain[r] = any(a[k].rhat > RMHAT for k in (:e, :s, :c))
        fl_split[r] = any(rhat_split(x) > RMHAT for x in (es, ss, us))
        fl_ess[r] = any(a[k].ess < ESSMIN for k in (:e, :s, :c))
        dev[r] = (a[:e].value - st.exact_e) / a[:e].error
        inside[r] = abs(dev[r]) < 2
    end
    covg(m) = count(m) == 0 ? NaN : mean(inside[m])
    old, new = fl_plain .| fl_ess, fl_split .| fl_ess
    @printf("%-5s β=%4.2f nwarm=%2d | flagged: R̂ plain %.2f split %.2f, ESS %.2f, any(plain) %.2f any(split) %.2f | ",
        name, β, nwarm, mean(fl_plain), mean(fl_split), mean(fl_ess), mean(old), mean(new))
    @printf("E 2σ coverage: all %.3f, unflagged(plain) %.3f, unflagged(split) %.3f, flagged only by split %.3f (%d runs), mean Δ/σ %+.2f\n",
        mean(inside), covg(.!old), covg(.!new), covg(new .& .!old), count(new .& .!old), mean(dev))
    flush(stdout)
end

const R = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2000
@printf("exact METTS chains, Heisenberg L = %d OBC, 4 chains × 100 samples; %d repetitions per case\n", L, R)
t0 = time()
for β in (0.25, 1.0, 4.0)
    case("auto", [:A, :z, :B, :z], SEC, β; R)
end
for β in (0.25, 1.0)
    case("pair", [:A, :B], SEC, β; R)
end
case("xz", [:x, :z], collect(1:D), 1.0; R)
case("z", [:z], SEC, 1.0; R = R ÷ 4)
# too short warm-up: the start (β = 0 distribution) biases the first samples
for β in (1.0, 4.0)
    case("auto", [:A, :z, :B, :z], SEC, β; nwarm = 0, R)
end
case("z", [:z], SEC, 4.0; nwarm = 0, R)
@printf("time %.0f s\n", time() - t0)

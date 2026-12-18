# Analysis of the width-scaling and evolver-cost data of experiments/2d/ (no plotting library is
# needed: this script prints the tables quoted in docs/2D_ROADMAP.md and writes the small data
# files read by the pgfplots figure experiments/2d/width_scaling.tex).
#
#     cd finite_temperature
#     julia --project=. experiments/2d/analyze.jl
#
# Inputs (experiments/2d/data/):
#   width_<model>_swaptebd_dbeta0.100.dat   purification runs (width_scaling.jl)
#   ref_<model>_Lx4_Ly<Ly>.dat              exact references (ed_reference.jl)
#   ref_<model>_ftlm_Lx4_Ly<Ly>.dat         FTLM references with error bars, used where no exact
#                                           reference exists (Heisenberg, Ly = 5, 6)
#   evolver_cost_<model>_<layout>.dat       cost per step (evolver_cost.jl)
# Outputs: experiments/2d/data/fig_*.dat and tables on stdout.
#
# Error measure. err(χ) = |O(χ) - O_ref| for O = E/N and C/N at fixed β, where O_ref is the exact
# value when available (it then also contains the Trotter error of dβ = 0.1, which is quoted
# separately and is far below the accuracy targets), else the FTLM value (statistical error σ,
# printed with the table), and otherwise the run with the largest χ (then err is the truncation
# error only, and is only available for χ < χ_max).
# χ*(ε) is the bond dimension beyond which err(χ) stays below ε, interpolating log err linearly in
# log χ between the grid points; "≤χmin" / ">χmax" when the target is met at every χ / not met at
# the largest χ (these bounds are left out of the exponential fits χ* ∝ exp(c Ly) and of the
# figure). "Stays below" rather than "first drops below": an error that changes sign can dip below
# ε at one χ by accident.

using Printf

const DATA = joinpath(@__DIR__, "data")
const DBETA_TAG = "0.100"

function readtable(file)
    rows = Vector{Vector{String}}()
    for line in eachline(file)
        s = strip(line)
        (isempty(s) || startswith(s, "#")) && continue
        push!(rows, split(s))
    end
    return rows
end

# width data: Dict (Ly, chi, beta) => (e, c, S, chi_reached, truncerr, t_step)
function read_width(model, ev = "swaptebd")
    file = joinpath(DATA, "width_$(model)_$(ev)_dbeta$(DBETA_TAG).dat")
    isfile(file) || return nothing
    d = Dict{Tuple{Int, Int, Float64}, NTuple{6, Float64}}()
    for r in readtable(file)
        Ly, chi, β = parse(Int, r[1]), parse(Int, r[2]), parse(Float64, r[3])
        d[(Ly, chi, β)] = Tuple(parse.(Float64, r[4:9]))
    end
    return d
end

# reference at β: (e, c, σe, σc, kind) with kind = "exact" or "FTLM" (σ = 0 for exact), or nothing.
# The exact file is preferred; `kind = "FTLM"` forces the FTLM file (used to validate FTLM).
function read_ref(model, Ly, β; kind = nothing)
    for (k, tag) in (("exact", ""), ("FTLM", "_ftlm"))
        (kind === nothing || kind == k) || continue
        file = joinpath(DATA, "ref_$(model)$(tag)_Lx4_Ly$(Ly).dat")
        isfile(file) || continue
        for r in readtable(file)
            abs(parse(Float64, r[1]) - β) < 1e-9 || continue
            v = parse.(Float64, r)
            return (v[2], v[3], length(v) ≥ 6 ? v[5] : 0.0, length(v) ≥ 6 ? v[6] : 0.0, k)
        end
    end
    return nothing
end
fmt_ref(ref) = ref[5] == "exact" ? "exact" : @sprintf("FTLM (σE %.0e, σC %.0e)", ref[3], ref[4])

function chistar(chis, errs, ε)
    isempty(chis) && return (NaN, "–")
    errs[end] ≤ ε || return (Inf, ">$(chis[end])")
    k = findlast(>(ε), errs)                     # last grid point above the target
    k === nothing && return (NaN, "≤$(chis[1])")  # only an upper bound: not used in fits or figures
    k += 1
    x1, x2 = log(chis[k - 1]), log(chis[k])
    y1, y2 = log(errs[k - 1]), log(max(errs[k], 1e-300))
    x = x1 + (log(ε) - y1) * (x2 - x1) / (y2 - y1)
    return (exp(x), @sprintf("%.0f", exp(x)))
end

const TARGET_E = 1.0e-3
const TARGET_E2 = 1.0e-2
const TARGET_C = 1.0e-2
const TARGET_TR = 1.0e-3
const BETAS_TAB = [0.5, 1.0, 2.0, 3.0, 4.0]

# reach[(model, Ly, ε)] = (largest β of BETAS_TAB with |ΔE|/N ≤ ε within the χ grid, χ* there);
# only widths with an exact or FTLM reference
const REACH = Dict{Tuple{String, Int, Float64}, Tuple{Float64, String}}()

fmt_chistar(x) = isfinite(x) ? @sprintf("%.2f", x) : "nan"

# least-squares fit ln y = a + b Ly over the finite points; prints the result
function fit_exp(label, pts)
    pts = [(x, y) for (x, y) in pts if isfinite(y) && y > 0]
    length(pts) ≥ 2 || return nothing
    xs, ys = first.(pts), log.(last.(pts))
    xm, ym = sum(xs) / length(xs), sum(ys) / length(ys)
    b = sum((xs .- xm) .* (ys .- ym)) / sum((xs .- xm) .^ 2)
    @printf("fit %s ∝ exp(%.2f Ly)  (factor %.2f per unit of width; Ly = %s)\n", label, b, exp(b), join(first.(pts), ","))
    return b
end

for model in ("freefermion", "heisenberg")
    d = read_width(model)
    d === nothing && continue
    Lys = sort(unique(k[1] for k in keys(d)))
    println("\n## $model on Cylinder(4, Ly), SwapTEBD, dβ = 0.1")
    for β in BETAS_TAB
        any(k -> k[3] == β, keys(d)) || continue
        println("\n### β = $β")
        println("| Ly | ref | χ: err(E/N) / err(C/N) / Σtruncerr | χ*(E, $(TARGET_E2)) | χ*(E, $(TARGET_E)) | χ*(C, $(TARGET_C)) | χ*(Σtrunc, $(TARGET_TR)) | S_mid | t/step (χmax) |")
        println("|---|---|---|---|---|---|---|---|---|")
        lines = String[]
        fits = Dict(:E2 => Tuple{Int, Float64}[], :E => Tuple{Int, Float64}[], :C => Tuple{Int, Float64}[],
            :TR => Tuple{Int, Float64}[])
        for Ly in Lys
            chis = sort(unique(k[2] for k in keys(d) if k[1] == Ly && k[3] == β))
            isempty(chis) && continue
            ref = read_ref(model, Ly, β)
            exact = ref !== nothing                       # exact or FTLM reference
            if !exact
                top = d[(Ly, chis[end], β)]
                ref = (top[1], top[2], 0.0, 0.0, "χ=$(chis[end])")
                chis_err = chis[1:(end - 1)]
            else
                chis_err = chis
            end
            eE = [abs(d[(Ly, χ, β)][1] - ref[1]) for χ in chis_err]
            eC = [abs(d[(Ly, χ, β)][2] - ref[2]) for χ in chis_err]
            tr = [d[(Ly, χ, β)][5] for χ in chis_err]
            trall = [d[(Ly, χ, β)][5] for χ in chis]
            cell = join([@sprintf("%d: %.1e/%.1e/%.0e", χ, a, b, t) for (χ, a, b, t) in zip(chis_err, eE, eC, tr)], "; ")
            (xE2, sE2) = chistar(chis_err, eE, TARGET_E2)
            (xE, sE) = chistar(chis_err, eE, TARGET_E)
            (xC, sC) = chistar(chis_err, eC, TARGET_C)
            (xT, sT) = chistar(chis, trall, TARGET_TR)
            top = d[(Ly, chis[end], β)]
            @printf("| %d | %s | %s | %s | %s | %s | %s | %.3f | %.2f s (χ=%d) |\n", Ly, exact ? fmt_ref(ref) : ref[5],
                cell, sE2, sE, sC, sT, top[3], top[6], chis[end])
            # χ* measured against the largest-χ run (no exact reference) underestimates the error:
            # it is printed above, but neither fitted nor written to the figure data
            exact || ((xE2, xE, xC) = (NaN, NaN, NaN))
            for (ε, s) in ((TARGET_E, sE), (TARGET_E2, sE2))
                exact && !startswith(s, ">") && s != "–" && (REACH[(model, Ly, ε)] = (β, s))
            end
            # last column: 1 = exact reference, 2 = FTLM reference, 0 = none
            push!(lines, @sprintf("%d %s %s %s %s %s %.6f %d", Ly, fmt_chistar(xE2), fmt_chistar(xE), fmt_chistar(xC),
                fmt_chistar(xT), fmt_chistar(Float64(chis[end])), top[3], exact ? (ref[5] == "exact" ? 1 : 2) : 0))
            push!(fits[:E2], (Ly, xE2)); push!(fits[:E], (Ly, xE)); push!(fits[:C], (Ly, xC)); push!(fits[:TR], (Ly, xT))
            # error-vs-χ curve for the figure
            open(joinpath(DATA, @sprintf("fig_err_%s_beta%g_Ly%d.dat", model, β, Ly)), "w") do io
                println(io, "chi errE errC truncerr")
                for (χ, a, b, t) in zip(chis_err, eE, eC, tr)
                    @printf(io, "%d %.4e %.4e %.4e\n", χ, max(a, 1e-12), max(b, 1e-12), max(t, 1e-16))
                end
            end
        end
        open(joinpath(DATA, @sprintf("fig_chistar_%s_beta%g.dat", model, β)), "w") do io
            println(io, "Ly chistarE2 chistarE chistarC chistarTR chimax Smid exact")
            foreach(l -> println(io, l), lines)
        end
        fit_exp("χ*(E, $(TARGET_E2))", fits[:E2])
        fit_exp("χ*(E, $(TARGET_E))", fits[:E])
        fit_exp("χ*(Σtrunc, $(TARGET_TR))", fits[:TR])
    end
    # truncation error and entanglement at fixed χ vs Ly
    chis_all = sort(unique(k[2] for k in keys(d)))
    betas_all = sort(unique(k[3] for k in keys(d)))
    for χ in filter(in((64, 128, 256)), chis_all)
        println("\nΣtruncerr / S_mid at χ = $χ")
        println("| Ly | " * join(["β = $β" for β in betas_all], " | ") * " |")
        println("|---|" * repeat("---|", length(betas_all)))
        for Ly in Lys
            cells = [haskey(d, (Ly, χ, β)) ? @sprintf("%.1e / %.2f", d[(Ly, χ, β)][5], d[(Ly, χ, β)][3]) : "–"
                     for β in betas_all]
            println("| $Ly | " * join(cells, " | ") * " |")
        end
        # Σtruncerr vs Ly at this χ, one column per β, for the figure
        open(joinpath(DATA, "fig_trunc_$(model)_chi$(χ).dat"), "w") do io
            println(io, "Ly " * join([@sprintf("b%g", β) for β in betas_all], " "))
            for Ly in Lys
                vals = [haskey(d, (Ly, χ, β)) ? @sprintf("%.4e", max(d[(Ly, χ, β)][5], 1e-16)) : "nan" for β in betas_all]
                println(io, "$Ly " * join(vals, " "))
            end
        end
    end
end

# what runs: per width, the lowest temperature (largest β of BETAS_TAB) reached at each accuracy
println("\n## reach: largest β of $(BETAS_TAB) with |ΔE|/N ≤ ε within the χ grid (χ* there)")
println("| model | Ly | χmax | ε = $(TARGET_E) | ε = $(TARGET_E2) |")
println("|---|---|---|---|---|")
for model in ("heisenberg", "freefermion")
    d = read_width(model)
    d === nothing && continue
    for Ly in sort(unique(k[1] for k in keys(d)))
        cells = map((TARGET_E, TARGET_E2)) do ε
            r = get(REACH, (model, Ly, ε), nothing)
            r === nothing ? "not at β = $(BETAS_TAB[1])" : @sprintf("β = %g (χ* %s)", r...)
        end
        χmax = maximum(k[2] for k in keys(d) if k[1] == Ly)
        println("| $model | $Ly | $χmax | " * join(cells, " | ") * " |")
    end
end

# Truncation-error extrapolation. To leading order the energy error of a truncated purification is
# proportional to the discarded weight, E(χ) ≈ E_∞ + a Σε(χ). A straight line through the two
# largest χ estimates E_∞, and |E(χmax) - E_∞| estimates the error of the largest-χ run, also where
# no exact reference exists (Heisenberg, Ly ≥ 5). Where a reference exists, both are checked.
# Rows with Σε < 1e-6 (Trotter error dominates) are skipped. The straight line is only meaningful
# when doubling χ reduces Σε substantially. Rows where Σε(χmax)/Σε(χprev) > RATIO_MAX are marked
# "(unreliable)": deep truncation, where Σε barely changes, or even grows, with χ and the slope is
# noise. The threshold is empirical; the summary line after each table checks it on the rows with
# a reference where truncation dominates (estimate > EST_MIN, far above the Trotter error of
# dβ = 0.1, and true error > 3σ of FTLM): true error / estimate, and how often E_extrap is closer
# to the reference than E(χmax), for ratio ≤ RATIO_MAX and > RATIO_MAX (docs/2D_ROADMAP.md §5.2).
const RATIO_MAX = 0.7
const EST_MIN = 1.0e-4
for model in ("heisenberg", "freefermion")
    d = read_width(model)
    d === nothing && continue
    # (true error / estimate, true error of E(χmax) / true error of E_extrap)
    checks = Dict(true => Tuple{Float64, Float64}[], false => Tuple{Float64, Float64}[])
    println("\n## truncation-error extrapolation: $model, E/N linear in Σtrunc through the two largest χ")
    println("| Ly | β | χ | Σε(χmax)/Σε(χprev) | E(χmax) | E_extrap | est. err = abs(E(χmax) - E_extrap) | true err(χmax) | true err(E_extrap) |")
    println("|---|---|---|---|---|---|---|---|---|")
    for Ly in sort(unique(k[1] for k in keys(d))), β in BETAS_TAB
        chis = sort([k[2] for k in keys(d) if k[1] == Ly && k[3] == β])
        length(chis) ≥ 2 || continue
        c1, c2 = chis[end - 1], chis[end]
        e1, s1 = d[(Ly, c1, β)][1], d[(Ly, c1, β)][5]
        e2, s2 = d[(Ly, c2, β)][1], d[(Ly, c2, β)][5]
        s1 > 1e-6 || continue
        ref = read_ref(model, Ly, β)
        σ = ref === nothing || ref[5] == "exact" ? "" : @sprintf(" ± %.0e", ref[3])
        t1 = ref === nothing ? "–" : @sprintf("%.1e%s", abs(e2 - ref[1]), σ)
        if s2 ≥ s1                                   # Σε does not decrease with χ: no extrapolation
            @printf("| %d | %.1f | %d,%d | %.2f (unreliable) | %.6f | – | – | %s | – |\n", Ly, β, c1, c2, s2 / s1, e2, t1)
            continue
        end
        e∞ = e2 - (e1 - e2) / (s1 - s2) * s2
        t2 = ref === nothing ? "–" : @sprintf("%.1e%s", abs(e∞ - ref[1]), σ)
        mark = s2 / s1 > RATIO_MAX ? " (unreliable)" : ""
        @printf("| %d | %.1f | %d,%d | %.2f%s | %.6f | %.6f | %.1e | %s | %s |\n", Ly, β, c1, c2, s2 / s1, mark, e2, e∞,
            abs(e2 - e∞), t1, t2)
        if ref !== nothing && abs(e2 - e∞) > EST_MIN && abs(e2 - ref[1]) > 3 * ref[3]
            push!(checks[s2 / s1 ≤ RATIO_MAX], (abs(e2 - ref[1]) / abs(e2 - e∞), abs(e2 - ref[1]) / abs(e∞ - ref[1])))
        end
    end
    for ok in (true, false)
        c = checks[ok]
        isempty(c) && continue
        g = sort(last.(c))
        @printf("ratio %s %.2f, estimate > %.0e: %d rows; true err / estimate %.2f–%.2f; E_extrap closer to the reference in %d (gain err(E(χmax))/err(E_extrap): min %.2f, median %.2f, max %.3g)\n",
            ok ? "≤" : ">", RATIO_MAX, EST_MIN, length(c), minimum(first.(c)), maximum(first.(c)), count(>(1), g),
            g[1], g[(length(g) + 1) ÷ 2], g[end])
    end
end

# Σε as an error proxy: |ΔE|/N / Σε over all runs with a reference where truncation dominates
# (Σε > 1e-5, i.e. far above the Trotter error) and the error is resolved (> 3σ of FTLM)
for model in ("heisenberg", "freefermion")
    d = read_width(model)
    d === nothing && continue
    rs = Tuple{Float64, Int, Int, Float64}[]
    for ((Ly, χ, β), r) in d
        ref = read_ref(model, Ly, β)
        (ref === nothing || r[5] < 1e-5 || abs(r[1] - ref[1]) ≤ 3 * ref[3]) && continue
        push!(rs, (abs(r[1] - ref[1]) / r[5], Ly, χ, β))
    end
    isempty(rs) && continue
    sort!(rs)
    q(p) = rs[clamp(round(Int, p * length(rs)), 1, length(rs))][1]
    @printf("\nΣε as error proxy, %s: |ΔE|/N / Σε over %d runs with Σε > 1e-5: min %.2f (Ly=%d χ=%d β=%g), 10%% %.2f, median %.2f, 90%% %.2f, max %.2f (Ly=%d χ=%d β=%g)\n",
        model, length(rs), rs[1]..., q(0.1), q(0.5), q(0.9), rs[end]...)
end

# FTLM vs exact where both exist: validates the FTLM error bars that are used for Ly = 5, 6
for model in ("heisenberg", "freefermion"), Ly in 2:8
    (isfile(joinpath(DATA, "ref_$(model)_Lx4_Ly$(Ly).dat")) && isfile(joinpath(DATA, "ref_$(model)_ftlm_Lx4_Ly$(Ly).dat"))) ||
        continue
    zs = NTuple{2, Float64}[]
    for r in readtable(joinpath(DATA, "ref_$(model)_Lx4_Ly$(Ly).dat"))
        β = parse(Float64, r[1])
        ex, ft = read_ref(model, Ly, β; kind = "exact"), read_ref(model, Ly, β; kind = "FTLM")
        (ft === nothing || ft[3] == 0 || ft[4] == 0) && continue
        push!(zs, (abs(ft[1] - ex[1]) / ft[3], abs(ft[2] - ex[2]) / ft[4]))
    end
    isempty(zs) && continue
    rms(x) = sqrt(sum(abs2, x) / length(x))
    @printf("\nFTLM vs exact, %s Ly = %d (%d β values): max |z| E %.2f, C %.2f; rms z E %.2f, C %.2f\n", model, Ly,
        length(zs), maximum(first.(zs)), maximum(last.(zs)), rms(first.(zs)), rms(last.(zs)))
end

# evolver comparison at fixed χ (same model and width, all evolvers that were run)
for model in ("heisenberg", "freefermion")
    evs = [ev for ev in ("swaptebd", "tdvp", "tebd") if read_width(model, ev) !== nothing]
    length(evs) ≥ 2 || continue
    ds = Dict(ev => read_width(model, ev) for ev in evs)
    # points run with SwapTEBD and with at least one other evolver ("–" where an evolver is missing)
    others = union([Set((k[1], k[2], k[3]) for k in keys(ds[ev])) for ev in evs if ev != "swaptebd"]...)
    common = intersect(Set((k[1], k[2], k[3]) for k in keys(ds["swaptebd"])), others)
    isempty(common) && continue
    println("\n## evolver comparison: $model, error vs exact at fixed (Ly, χ, β); t/step in s")
    println("| Ly | χ | β | " * join(["$ev: err E / err C / Σtrunc / t/step" for ev in evs], " | ") * " |")
    println("|---|---|---|" * repeat("---|", length(evs)))
    for (Ly, χ, β) in sort(collect(common))
        ref = read_ref(model, Ly, β)
        ref === nothing && continue
        cells = map(evs) do ev
            haskey(ds[ev], (Ly, χ, β)) || return "–"
            r = ds[ev][(Ly, χ, β)]
            @sprintf("%.1e / %.1e / %.0e / %.2f", abs(r[1] - ref[1]), abs(r[2] - ref[2]), r[5], r[6])
        end
        println("| $Ly | $χ | $β | " * join(cells, " | ") * " |")
    end
end

# cost tables (time per step vs Ly at each χ, all evolvers)
for (model, layout) in (("heisenberg", "ancilla"), ("spinless", "ancilla"), ("heisenberg", "physical"))
    file = joinpath(DATA, "evolver_cost_$(model)_$(layout).dat")
    isfile(file) || continue
    rows = readtable(file)
    println("\n## cost per step: $model, $layout layout, Cylinder(4, Ly)")
    evs = unique(r[1] for r in rows)
    chis = sort(unique(parse(Int, r[6]) for r in rows))
    Lys = sort(unique(parse(Int, r[2]) for r in rows))
    for χ in chis
        println("\nχ = $χ: t/step [s] (GB allocated/step) [swaps/step]")
        println("| Ly | " * join(evs, " | ") * " |")
        println("|---|" * repeat("---|", length(evs)))
        for Ly in Lys
            cells = String[]
            for ev in evs
                k = findfirst(r -> r[1] == ev && parse(Int, r[2]) == Ly && parse(Int, r[6]) == χ, rows)
                if k === nothing
                    push!(cells, "–")
                else
                    r = rows[k]
                    s = @sprintf("%.2f (%.1f)", parse(Float64, r[8]), parse(Float64, r[9]))
                    ev == "SwapTEBD" && (s *= " [$(r[10])]")
                    push!(cells, s)
                end
            end
            println("| $Ly | " * join(cells, " | ") * " |")
        end
        open(joinpath(DATA, "fig_cost_$(model)_$(layout)_chi$(χ).dat"), "w") do io
            println(io, "Ly " * join(evs, " "))
            for Ly in Lys
                vals = map(evs) do ev
                    k = findfirst(r -> r[1] == ev && parse(Int, r[2]) == Ly && parse(Int, r[6]) == χ, rows)
                    k === nothing ? "nan" : rows[k][8]
                end
                println(io, "$Ly " * join(vals, " "))
            end
        end
    end
end

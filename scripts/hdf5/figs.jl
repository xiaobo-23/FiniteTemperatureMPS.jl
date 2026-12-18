# figs.jl — the figure tables of experiments/2d (included by export_hdf5.jl, run after collecting).
#
# experiments/2d/analyze.jl derives small tables for the pgfplots figure width_scaling.tex from the
# purification width scans (width_<model>_swaptebd_dbeta0.100.dat), the exact or FTLM references
# (ref_<model>[_ftlm]_Lx4_Ly<Ly>.dat) and the evolver costs (evolver_cost_heisenberg_ancilla.dat):
#
#   fig_err_<model>_beta<β>_Ly<Ly>.dat       error of E/N and C/N vs χ at fixed (β, Ly)
#   fig_chistar_<model>_beta<β>.dat          χ*(ε), the χ beyond which the error stays below ε, vs Ly
#   fig_trunc_<model>_chi<χ>.dat             Σε vs Ly and β at fixed χ (the width table reshaped)
#   fig_cost_heisenberg_ancilla_chi<χ>.dat   time per step vs Ly and evolver (evolver_cost reshaped)
#
# `consolidate_figs!` recomputes every file from the exported runs with the formulas of analyze.jl
# and compares it line by line; the files found must be exactly the files analyze.jl writes. The
# error and χ* tables are then exported as one table per model (width_error_vs_chi, width_chistar),
# with the reference used and the meaning of each "nan". The reshaped tables hold no data beyond the
# width and evolver_cost runs and are listed as consumed.

"The fig_* files found by the source scan, as (path, collection); handled by consolidate_figs!."
const FIG_FILES = Tuple{String, String}[]

"A fig_* file of experiments/2d/data: deferred, because its check needs the width and reference runs."
defer_fig(path, collection) = (push!(FIG_FILES, (String(path), String(collection))); Run[])

"""
Accuracy targets of analyze.jl in the column order of fig_chistar:
(source column, dataset name, error measured, ε)."""
const FIG_TARGETS = [
    ("chistarE2", "chistar_energy_1e-2", "|ΔE/N|", 1.0e-2),
    ("chistarE", "chistar_energy_1e-3", "|ΔE/N|", 1.0e-3),
    ("chistarC", "chistar_specific_heat_1e-2", "|ΔC/N|", 1.0e-2),
    ("chistarTR", "chistar_truncerr_1e-3", "Σε (the discarded weight up to β)", 1.0e-3)]

const FIG_STATUS = "how χ* was obtained: \"interpolated\" (log err linear in log χ between the last χ " *
    "above ε and the next one); \"<= chi_min\" (below ε at every χ, so only χ* ≤ the smallest χ is known; " *
    "NaN); \"> chi_max\" (above ε at the largest χ; NaN); \"no reference\" (no exact or FTLM reference, so " *
    "analyze.jl leaves out the energy and specific-heat χ*; NaN)"

const FIG_REFERENCE = "reference of the errors: \"exact\" (full ED or the free-fermion spectrum; preferred), " *
    "\"FTLM\" (finite-temperature Lanczos with error bars, used where no exact reference exists) or " *
    "\"chi_max\" (none: the largest-χ run, whose own row is then left out)"

fig_src(name) = "experiments/2d/data/" * name

"""
    fig_chistar(chis, errs, ε) -> (χ*, status)

`chistar` of analyze.jl: the bond dimension beyond which the error stays below ε ("stays below", not
"first drops below": an error that changes sign can dip below ε at one χ by accident)."""
function fig_chistar(chis, errs, ε)
    isempty(chis) && return (NaN, "no data")
    errs[end] ≤ ε || return (Inf, "> chi_max")
    k = findlast(>(ε), errs)                         # the last χ above the target
    k === nothing && return (NaN, "<= chi_min")
    x1, x2 = log(chis[k]), log(chis[k + 1])
    y1, y2 = log(errs[k]), log(max(errs[k + 1], 1.0e-300))
    return (exp(x1 + (log(ε) - y1) * (x2 - x1) / (y2 - y1)), "interpolated")
end

"χ* as analyze.jl prints it (fmt_chistar): 2 decimals, nan if not finite."
fig_fmt(x) = isfinite(x) ? @sprintf("%.2f", x) : "nan"

"A width run as analyze.jl reads it: (Ly, χ, β) → (E/N, C/N, S_mid, chi_reached, Σε, t_step)."
function fig_width(W::Run)
    Ly, chi, beta = dataset(W, "Ly"), dataset(W, "maxdim"), dataset(W, "beta")
    vals = [dataset(W, n) for n in ("energy", "specific_heat", "S_mid", "chi_reached", "sum_truncerr", "t_step_s")]
    return Dict((Ly[k], chi[k], beta[k]) => ntuple(j -> Float64(vals[j][k]), 6) for k in eachindex(Ly))
end

"""
`read_ref` of analyze.jl at (Ly, β): the exact reference if its file has β (within 1e-9), else the
FTLM reference, else nothing. Returns (E/N, C/N, kind, run)."""
function fig_ref(srcmap, tag, Ly, β)
    for (kind, ftlm) in (("exact", ""), ("FTLM", "_ftlm"))
        r = get(srcmap, fig_src("ref_$(tag)$(ftlm)_Lx4_Ly$(Ly).dat"), nothing)
        r === nothing && continue
        i = findfirst(b -> abs(b - β) < 1.0e-9, dataset(r, "beta"))
        i === nothing || return (dataset(r, "energy")[i], dataset(r, "specific_heat")[i], kind, r)
    end
    return nothing
end

"""
The fig_err, fig_chistar and fig_trunc files of one model as analyze.jl writes them (file name → lines),
the rows of the consolidated tables — (β, Ly, χ, reference kind, reference path) per fig_err row and
(β, Ly, statuses, reference kind, reference path) per fig_chistar row — and the reference files used."""
function fig_expected_width(tag, W, srcmap)
    d = fig_width(W)
    Lys = sort(unique(k[1] for k in keys(d)))
    files = Dict{String, Vector{String}}()
    errrows, chirows, refs = Any[], Any[], Set{String}()
    for β in SCALING_BETAS
        any(k -> k[3] == β, keys(d)) || continue
        lines = ["Ly chistarE2 chistarE chistarC chistarTR chimax Smid exact"]
        for Ly in Lys
            chis = sort(unique(k[2] for k in keys(d) if k[1] == Ly && k[3] == β))
            isempty(chis) && continue
            top = d[(Ly, chis[end], β)]
            ref = fig_ref(srcmap, tag, Ly, β)
            if ref === nothing           # the largest-χ run is the reference; its own error is left out
                e0, c0, kind, path, chis_err = top[1], top[2], "chi_max", h5path(W), chis[1:(end - 1)]
            else
                e0, c0, kind, path, chis_err = ref[1], ref[2], ref[3], h5path(ref[4]), chis
                push!(refs, ref[4].source)
            end
            eE = [abs(d[(Ly, χ, β)][1] - e0) for χ in chis_err]
            eC = [abs(d[(Ly, χ, β)][2] - c0) for χ in chis_err]
            tr = [d[(Ly, χ, β)][5] for χ in chis_err]
            trall = [d[(Ly, χ, β)][5] for χ in chis]
            xs = [fig_chistar(chis_err, eE, FIG_TARGETS[1][4]), fig_chistar(chis_err, eE, FIG_TARGETS[2][4]),
                fig_chistar(chis_err, eC, FIG_TARGETS[3][4]), fig_chistar(chis, trall, FIG_TARGETS[4][4])]
            if ref === nothing
                for j in 1:3
                    xs[j] = (NaN, "no reference")
                end
            end
            code = ref === nothing ? 0 : kind == "exact" ? 1 : 2
            push!(lines, @sprintf("%d %s %s %s %s %s %.6f %d", Ly, fig_fmt(xs[1][1]), fig_fmt(xs[2][1]),
                fig_fmt(xs[3][1]), fig_fmt(xs[4][1]), fig_fmt(Float64(chis[end])), top[3], code))
            push!(chirows, (β, Ly, last.(xs), kind, path))
            rows = [@sprintf("%d %.4e %.4e %.4e", χ, max(a, 1.0e-12), max(b, 1.0e-12), max(t, 1.0e-16))
                    for (χ, a, b, t) in zip(chis_err, eE, eC, tr)]
            files[@sprintf("fig_err_%s_beta%g_Ly%d.dat", tag, β, Ly)] = ["chi errE errC truncerr"; rows]
            append!(errrows, [(β, Ly, χ, kind, path) for χ in chis_err])
        end
        files[@sprintf("fig_chistar_%s_beta%g.dat", tag, β)] = lines
    end
    betas = sort(unique(k[3] for k in keys(d)))
    for χ in filter(in((64, 128, 256)), sort(unique(k[2] for k in keys(d))))
        cell(Ly, β) = haskey(d, (Ly, χ, β)) ? @sprintf("%.4e", max(d[(Ly, χ, β)][5], 1.0e-16)) : "nan"
        files["fig_trunc_$(tag)_chi$(χ).dat"] = ["Ly " * join([@sprintf("b%g", β) for β in betas], " ");
            ["$Ly " * join([cell(Ly, β) for β in betas], " ") for Ly in Lys]]
    end
    return files, errrows, chirows, sort!(collect(refs))
end

"""
The fig_cost files as analyze.jl writes them, from the strings of each evolver_cost file (file name →
lines), and the run and χ each file reshapes."""
function fig_expected_cost(srcmap)
    files, pivots = Dict{String, Vector{String}}(), Dict{String, Tuple{Run, Int}}()
    for (model, layout) in (("heisenberg", "ancilla"), ("spinless", "ancilla"), ("heisenberg", "physical"))
        R = get(srcmap, fig_src("evolver_cost_$(model)_$(layout).dat"), nothing)
        R === nothing && continue
        _, cols, raw, _ = read_table(joinpath(ROOT, R.source); header = :comment)
        isequal(cols[8], dataset(R, "t_step_s")) || fail(R.source, ": t_step differs from the exported run")
        ev, Ly, chi, t = raw[1], cols[2], cols[6], raw[8]
        evs = unique(ev)                                         # order of first appearance
        for χ in sort(unique(chi))
            function cell(l, e)
                k = findfirst(i -> ev[i] == e && Ly[i] == l && chi[i] == χ, eachindex(ev))
                return k === nothing ? "nan" : t[k]
            end
            f = "fig_cost_$(model)_$(layout)_chi$(χ).dat"
            files[f] = ["Ly " * join(evs, " "); ["$l " * join([cell(l, e) for e in evs], " ") for l in sort(unique(Ly))]]
            pivots[f] = (R, χ)
        end
    end
    return files, pivots
end

"Compare a file with the lines analyze.jl writes (string equality, line by line)."
function fig_compare(path, want)
    have = filter(!isempty ∘ strip, readsource(path))
    for k in 1:max(length(have), length(want))
        get(have, k, nothing) == get(want, k, nothing) && continue
        fail(rel(path), ": line ", k, " is ", repr(get(have, k, "(none)")), "; analyze.jl, recomputed from the ",
            "exported runs, writes ", repr(get(want, k, "(none)")))
    end
    return nothing
end

"Attributes shared by the consolidated tables of a model."
function fig_attrs!(r::Run, W::Run, refs, header, files, precision)
    a = r.attrs
    a["header"], a["columns_original"] = header, String.(split(header))
    a["model"], a["ensemble"], a["method"] = W.attrs["model"], W.attrs["ensemble"], W.attrs["method"]
    a["derived"], a["derived_from"] = true, [W.source; refs]
    a["precision"], a["beta_source"] = precision, "file name (β = 0.5, 1, 2, 3, 4 printed with %g: exact)"
    a["derived_by"], a["source_files"] = "experiments/2d/analyze.jl", files
    return r
end

"The error-vs-χ table of a model: the rows of its fig_err files, in the order β, Ly, χ."
function fig_error_table(tag, W, coll, errrows, chirows, refs, found)
    r = newrun(coll, "width_error_vs_chi", fig_src("fig_err_$(tag)_beta*_Ly*.dat"); system = W.system,
        description = "error of the purification energy and specific heat per site vs the bond dimension χ at " *
            "β = 0.5, 1, 2, 3, 4 and each width Ly (the fig_err files of experiments/2d/analyze.jl); against an " *
            "exact reference the error includes the Trotter error of dbeta = 0.1, far below the accuracy targets")
    χ, eE, eC, tr, files = Int[], Float64[], Float64[], Float64[], String[]
    for (β, Ly) in ((c[1], c[2]) for c in chirows)
        f = @sprintf("fig_err_%s_beta%g_Ly%d.dat", tag, β, Ly)
        _, cols, _, _ = read_table(found[f][1]; header = :line)
        append!(χ, cols[1]); append!(eE, cols[2]); append!(eC, cols[3]); append!(tr, cols[4])
        push!(files, f)
        push!(CONSUMED, (fig_src(f), "consolidated into $(h5path(r)) (rows beta = $(fmtg(β)), Ly = $Ly)"))
    end
    χ == [e[3] for e in errrows] || fail(r.source, ": the χ of the files are not the recomputed ones")
    add!(r, "beta", Float64[e[1] for e in errrows], "inverse temperature β (from the file name)")
    add!(r, "Ly", Int[e[2] for e in errrows], "cylinder width (Lx = 4, L = 4 Ly sites; Ly = 2 is a ladder)")
    add!(r, "maxdim", χ, "maximal bond dimension χ of the purification (maxdim)", "chi")
    add!(r, "err_energy", eE, "|E/N(χ) − E/N_ref| at this β; values below 1e-12 are printed as 1e-12", "errE")
    add!(r, "err_specific_heat", eC, "|C/N(χ) − C/N_ref| at this β; values below 1e-12 are printed as 1e-12", "errC")
    add!(r, "sum_truncerr", tr, "discarded weight Σε summed over all truncations up to β (sum_truncerr of the " *
        "width run); values below 1e-16 are printed as 1e-16", "truncerr")
    add!(r, "reference_kind", String[e[4] for e in errrows], FIG_REFERENCE)
    add!(r, "reference", String[e[5] for e in errrows], "HDF5 path of the reference run (for chi_max: the width run)")
    return fig_attrs!(r, W, refs, "chi errE errC truncerr", files, "5 significant digits (%.4e)")
end

"The χ* table of a model: the rows of its fig_chistar files, in the order β, Ly."
function fig_chistar_table(tag, W, coll, chirows, refs, found)
    r = newrun(coll, "width_chistar", fig_src("fig_chistar_$(tag)_beta*.dat"); system = W.system,
        description = "χ*(ε), the bond dimension beyond which the error of the purification stays below ε, vs the " *
            "width Ly at β = 0.5, 1, 2, 3, 4 (the fig_chistar files of experiments/2d/analyze.jl; the errors vs χ " *
            "are in width_error_vs_chi)")
    v, files = [Float64[] for _ in 1:7], String[]       # chistarE2 chistarE chistarC chistarTR chimax Smid exact
    for β in unique(c[1] for c in chirows)
        f = @sprintf("fig_chistar_%s_beta%g.dat", tag, β)
        _, cols, _, _ = read_table(found[f][1]; header = :line)
        foreach(j -> append!(v[j], Float64.(cols[j + 1])), 1:7)
        push!(files, f)
        push!(CONSUMED, (fig_src(f), "consolidated into $(h5path(r)) (rows beta = $(fmtg(β)))"))
    end
    code = Dict(1.0 => "exact", 2.0 => "FTLM", 0.0 => "chi_max")
    [get(code, x, "") for x in v[7]] == [c[4] for c in chirows] ||
        fail(r.source, ": the column exact is not the recomputed reference")
    all(isinteger, v[5]) || fail(r.source, ": chimax is not an integer")
    add!(r, "beta", Float64[c[1] for c in chirows], "inverse temperature β (from the file name)")
    add!(r, "Ly", Int[c[2] for c in chirows], "cylinder width (Lx = 4, L = 4 Ly sites; Ly = 2 is a ladder)")
    for (j, (col, name, what, ε)) in enumerate(FIG_TARGETS)
        add!(r, name, v[j], "χ*(ε = $(fmtg(ε))) of $what: the χ beyond which it stays below ε; NaN unless " *
            "$(name)_status is \"interpolated\"", col)
        add!(r, name * "_status", String[c[3][j] for c in chirows], FIG_STATUS)
    end
    add!(r, "chi_max", Int.(v[5]), "largest χ (maxdim) run at this (Ly, β)", "chimax")
    add!(r, "S_mid", v[6], "entanglement entropy of the purified state at the middle bond, largest-χ run", "Smid")
    add!(r, "reference_kind", String[c[4] for c in chirows], FIG_REFERENCE * " (source column exact: 1, 2, 0)", "exact")
    add!(r, "reference", String[c[5] for c in chirows], "HDF5 path of the reference run (for chi_max: the width run)")
    return fig_attrs!(r, W, refs, "Ly chistarE2 chistarE chistarC chistarTR chimax Smid exact", files,
        "χ* 2 decimals (%.2f); S_mid 6 decimals")
end

"""
    consolidate_figs!(runs) -> runs

Check every fig_* file against its recomputation by analyze.jl from the exported runs, append the
consolidated error and χ* tables of each model to `runs`, and list every fig file as consumed."""
function consolidate_figs!(runs)
    isempty(FIG_FILES) && return runs
    srcmap = Dict{String, Run}()
    for r in runs
        occursin(r"^experiments/2d/data/(ref|width|evolver_cost)_", r.source) || continue
        haskey(srcmap, r.source) && fail("two runs from ", r.source)
        srcmap[r.source] = r
    end
    found = Dict(basename(p) => (p, c) for (p, c) in FIG_FILES)
    length(found) == length(FIG_FILES) || fail("experiments/2d/data: a fig file is listed twice")
    want, pivots = fig_expected_cost(srcmap)
    models = Any[]
    for tag in ("freefermion", "heisenberg")
        W = get(srcmap, fig_src("width_$(tag)_swaptebd_dbeta0.100.dat"), nothing)
        W === nothing && continue
        files, errrows, chirows, refs = fig_expected_width(tag, W, srcmap)
        merge!(want, files)
        for f in keys(files)
            m = match(r"^fig_trunc_\w+_chi(\d+)\.dat$", f)
            m === nothing || (pivots[f] = (W, parse(Int, m[1])))
        end
        push!(models, (tag, W, errrows, chirows, refs))
    end
    extra, absent = setdiff(keys(found), keys(want)), setdiff(keys(want), keys(found))
    (isempty(extra) && isempty(absent)) || fail("experiments/2d/data: fig files that analyze.jl does not write ",
        "from the current data: ", sort!(collect(extra)), "; files it writes that are missing: ", sort!(collect(absent)))
    for f in sort!(collect(keys(want)); by = natkey)
        fig_compare(found[f][1], want[f])
    end
    n(prefix) = count(startswith(prefix), keys(want))
    passed!("experiments/2d/data: the $(length(want)) fig_* files are exactly those experiments/2d/analyze.jl " *
        "writes, and each equals, line by line, its recomputation with the formulas of analyze.jl from the exported " *
        "width, reference and evolver_cost runs ($(n("fig_err_")) fig_err, $(n("fig_chistar_")) fig_chistar, " *
        "$(n("fig_trunc_")) fig_trunc, $(n("fig_cost_")) fig_cost)")
    coll = only(unique(last.(FIG_FILES)))
    for (tag, W, errrows, chirows, refs) in models
        push!(runs, fig_error_table(tag, W, coll, errrows, chirows, refs, found),
            fig_chistar_table(tag, W, coll, chirows, refs, found))
    end
    for (f, (R, χ)) in sort!(collect(pivots); by = natkey ∘ first)
        X = startswith(f, "fig_trunc_") ? "sum_truncerr (floor 1e-16)" : "t_step_s"
        push!(CONSUMED, (fig_src(f), "verified reshaped copy of $(h5path(R)): $X at maxdim = $χ, one row per Ly " *
            "(not exported again)"))
    end
    return runs
end

# @@END-FIGS@@

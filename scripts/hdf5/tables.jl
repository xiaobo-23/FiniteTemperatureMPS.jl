# tables.jl — sources that are not records (included by export_hdf5.jl).
#
# Every handler has the signature (path, collection) -> Vector{Run}, reads its files with `readsource`,
# and checks the format strictly. Column names become HDF5-friendly (err_E → err_energy,
# t_step[s] → t_step_s); the original name is kept in the dataset attribute `source_column`.

"""
    table_run(collection, name, src, names, cols, specs; system, description, title, comments) -> Run

A run of kind "table". Column `names[j]` becomes the dataset `specs[names[j]][1]` with the
description `specs[names[j]][2]`; a column without a spec stops the export."""
function table_run(collection, name, src, names, cols, specs; system = "", description = "", title = "",
        comments = String[])
    r = newrun(collection, name, src; system, description)
    for (n, c) in zip(names, cols)
        haskey(specs, n) || fail(src, ": unexpected column ", n)
        add!(r, specs[n][1], c, specs[n][2], n)
    end
    r.attrs["title"], r.attrs["comments"], r.attrs["columns_original"] = title, comments, names
    r.attrs["header"] = join(names, " ")
    return r
end

"Replace the data of an existing dataset (used to fill cross-references after collecting)."
function setdataset!(r::Run, name, data)
    k = findfirst(d -> d[1] == name, r.datasets)
    k === nothing && fail(r.source, ": no dataset ", name)
    d = r.datasets[k]
    size(data) == size(d[2]) || fail(r.source, ": new data for ", name, " has another size")
    r.datasets[k] = (d[1], data, d[3], d[4])
    return r
end

# ------------------------------------------------------------------------------------------------
# benchmarks/results/summary.txt: one fixed-width line per benchmark run
# ------------------------------------------------------------------------------------------------

const SUMMARY_COLUMNS = ["run", "time_s", "chi", "truncerr", "err_E", "floor_E", "err_max", "check", "unres", "method"]

"""
The summary is fixed-width, written by `summary_line` of benchmarks/collect.jl with the format
`%-34s %8.1f %6s %9.1e %9.1e %9s %9.1e %-12s %7s  %s`: the numeric columns and unres are
right-aligned (they end where their header name ends), check (12 characters) and method are
left-aligned (they start where their header name starts). Empty numeric fields are NaN. Every field
is validated, and the fields of every line must add up to the whole line."""
function parse_summary(path, collection)
    src = rel(path)
    lines = readsource(path)
    h = findfirst(l -> startswith(l, "# run "), lines)
    h === nothing && fail(src, ": no header line `# run …`")
    hdr = lines[h]
    (isascii(hdr) && split(hdr)[2:end] == SUMMARY_COLUMNS) || fail(src, ": unexpected header ", repr(hdr))
    span = Dict(String(m.match) => (m.offset, m.offset + ncodeunits(m.match) - 1) for m in eachmatch(r"\S+", hdr))
    span["method"][1] == span["unres"][2] + 3 || fail(src, ": unexpected header layout")
    rows = filter(l -> !isempty(strip(l)), lines[(h + 1):end])
    any(l -> startswith(lstrip(l), "#"), rows) && fail(src, ": a comment after the header")
    fields = Dict(c => String[] for c in SUMMARY_COLUMNS)
    for l in rows
        ch = collect(l)                                   # by character: rows contain σ and ≤
        seg(a, b) = String(strip(String(ch[max(a, 1):min(b, length(ch))])))
        run = String(split(l)[1])
        a = findfirst(!isspace, ch) + length(run)
        f = [run]
        for c in SUMMARY_COLUMNS[2:7]
            push!(f, seg(a, span[c][2]))
            a = span[c][2] + 1
        end
        c0, u = span["check"][1], span["unres"][2]
        all(isspace, ch[a:(c0 - 1)]) || fail(src, ": the check column does not start under its header: ", repr(l))
        push!(f, seg(c0, u - 7), seg(u - 6, u), seg(u + 1, length(ch)))
        replace(join(f), r"\s" => "") == replace(l, r"\s" => "") ||
            fail(src, ": the fixed-width fields do not cover the line ", repr(l))
        occursin(r"^(\d+/\d+)?$", f[9]) || fail(src, ": unexpected unres ", repr(f[9]), " in ", repr(l))
        occursin(r"^\w+\(.*\)$", f[10]) || fail(src, ": unexpected method ", repr(f[10]))
        foreach((c, x) -> push!(fields[c], x), SUMMARY_COLUMNS, f)
    end
    num(s) = isempty(s) ? NaN : parse(Float64, s)
    check = fields["check"]
    cm = [isempty(s) ? nothing : match(r"^(≤dX|2σ) (\d+)%/(\d+)(\*?)$", s) for s in check]
    for (s, m) in zip(check, cm)
        isempty(s) || m !== nothing || fail(src, ": unexpected check ", repr(s))
        m !== nothing && m[1] == "≤dX" && m[4] == "*" && fail(src, ": a flagged systematic check ", repr(s))
    end
    runs = fields["run"]
    case = [(m = match(CASE_RE, r); m === nothing ? fail(src, ": no case in run ", r) : String(m[1])) for r in runs]
    r = newrun(collection, "benchmark_summary", src; system = "summary",
        description = "one row per benchmark run of benchmarks/results: cost, accuracy against the reference, " *
            "and how well the run's error bars cover its actual errors (benchmarks/collect.jl)")
    add!(r, "run", runs, "benchmark run; its record is benchmarks/results/<run>.dat", "run")
    add!(r, "case", case, "benchmark case (B1–B9, W1–W4)")
    add!(r, "h5_path", fill("", length(runs)), "HDF5 path of the run's record (\"\" if not exported: B4 is the " *
        "transverse-field Ising chain)")
    add!(r, "time_s", num.(fields["time_s"]), "the method's own timing (s)", "time_s")
    add!(r, "chi", num.(fields["chi"]), "maximum bond dimension", "chi")
    add!(r, "truncerr", num.(fields["truncerr"]), "discarded weight at the largest β", "truncerr")
    add!(r, "err_energy", num.(fields["err_E"]), "max over β of |E − E_ref| (energy per site)", "err_E")
    add!(r, "floor_energy", num.(fields["floor_E"]), "max over β of 2σ_ref of the energy, for references with " *
        "error bars (FTLM: W3, W4); an err_energy below it is not resolved by the reference (NaN: exact reference)", "floor_E")
    add!(r, "err_max", num.(fields["err_max"]), "max over β and over all columns of |X − X_ref|", "err_max")
    add!(r, "check", check, "error-bar check as printed (see check_kind, check_percent, check_npoints, check_flagged)", "check")
    add!(r, "check_kind", [m === nothing ? "" : m[1] == "≤dX" ? "systematic" : "statistical" for m in cm],
        "systematic (≤dX: fraction of (β, column) points with |X − X_ref| ≤ dX (+ 2σ_ref), 100% expected) or " *
        "statistical (2σ: fraction with |X − X_ref| < 2√(σ² + σ_ref²), 95% expected); \"\" if the run has no error bars")
    add!(r, "check_percent", [m === nothing ? NaN : parse(Float64, m[2]) for m in cm], "percent of points that pass (NaN: no check)")
    add!(r, "check_npoints", [m === nothing ? 0 : parse(Int, m[3]) for m in cm], "number of (β, column) points checked")
    add!(r, "check_flagged", [m !== nothing && m[4] == "*" for m in cm], "1 if the method flags its error bars as " *
        "unreliable at some β (meta converged = false; METTS: R̂ > 1.05 or ESS < 50)")
    add!(r, "unres", fields["unres"], "columns without error bars vs σ_ref > 0: points with |X − X_ref| < 2σ_ref " *
        "(not resolved) / points; \"\" if none", "unres")
    add!(r, "method", fields["method"], "method call of the run", "method")
    r.attrs["header"] = uncomment(hdr)
    r.attrs["comments"] = [uncomment(l) for l in lines[1:(h - 1)] if !isempty(strip(uncomment(l)))]
    r.attrs["columns_original"] = SUMMARY_COLUMNS
    return [r]
end

# ------------------------------------------------------------------------------------------------
# benchmarks/plots/data: z-scores, width references, scans
# ------------------------------------------------------------------------------------------------

"zscores_<method>.txt with its zscores_<method>_cases.txt (case of each icase)."
function parse_zscores(path, collection)
    src = rel(path)
    method = match(r"^zscores_(\w+)\.txt$", basename(path))[1]
    names, cols, _, comments = read_table(path; header = :line)
    names == ["icase", "x", "beta", "z", "flagged", "kind", "column"] || fail(src, ": unexpected header ", names)
    cn, cc, _, _ = read_table(joinpath(dirname(path), "zscores_$(method)_cases.txt"); header = :line)
    cn == ["icase", "case"] || fail(src, ": unexpected cases header ", cn)
    casemap = Dict(zip(cc[1], cc[2]))
    icase, x, beta, z, flagged, kind, column = cols
    for (i, xi, b, k, c, f) in zip(icase, x, beta, kind, column, flagged)
        haskey(casemap, i) || fail(src, ": icase ", i, " is not in the cases file")
        abs(xi - (i + clamp(0.13 * (log2(b) - 0.5), -0.42, 0.42))) ≤ 5.0001e-5 || fail(src, ": x ≠ the formula of collect.jl")
        k == (c == "energy" ? 0 : c == "specific_heat" ? 1 : 2) || fail(src, ": kind ", k, " for column ", c)
        f in (0, 1) || fail(src, ": flagged = ", f)
    end
    passed!("$src: x = icase + clamp(0.13 (log2 β − 0.5), −0.42, 0.42) and kind ↔ column on every row")
    case = [casemap[i] for i in icase]
    r = newrun(collection, "zscores_$method", src; system = "summary",
        description = "z-scores of the $method benchmark runs against the references: one row per (case, β, column)")
    add!(r, "case", case, "benchmark case")
    add!(r, "run", case .* "_$method", "benchmark run (benchmarks/results/<run>.dat)")
    add!(r, "h5_path", fill("", length(case)), "HDF5 path of the run's record (\"\" if not exported: B4 is the " *
        "transverse-field Ising chain)")
    add!(r, "beta", Float64.(beta), "inverse temperature β", "beta")
    add!(r, "column", column, "observable", "column")
    add!(r, "z", z, "z = (X − X_ref)/√(σ² + σ_ref²); NaN where both error bars are 0", "z")
    add!(r, "flagged", flagged .== 1, "1 if the run's meta has converged = false at this β", "flagged")
    add!(r, "kind", kind, "0 energy, 1 specific heat, 2 other columns (plot symbol)", "kind")
    add!(r, "icase", icase, "case position on the plot's x axis", "icase")
    add!(r, "x", x, "plot x position: icase + clamp(0.13 (log2 β − 0.5), −0.42, 0.42)", "x")
    r.attrs["header"], r.attrs["comments"], r.attrs["columns_original"] = join(names, " "), comments, names
    return [r]
end

"width_reference.txt: the largest reference error bar of each width case W<Ly>."
function parse_width_reference(path, collection)
    src = rel(path)
    names, cols, _, comments = read_table(path; header = :line)
    names == ["Ly", "referrmax_energy"] || fail(src, ": unexpected header ", names)
    r = table_run(collection, "width_reference", src, names, cols, Dict(
            "Ly" => ("Ly", "width of the width cases W<Ly> (Lx × Ly lattices, benchmarks/cases.jl)"),
            "referrmax_energy" => ("referrmax_energy", "largest error bar of the reference energy per site over " *
                "β = 0.5, 1, 2, 4 (0: exact reference)"));
        system = "summary", comments, description = "reference error bars of the width cases W1–W4")
    add!(r, "case", ["W$l" for l in cols[1]], "width case")
    add!(r, "system", fill("", length(cols[1])), "HDF5 path of the case's system")
    return [r]
end

const SCAN_KEYS = Dict("maxdim" => "maximal bond dimension maxdim", "cutoff" => "SVD cutoff",
    "dbeta" => "imaginary-time step dbeta", "nsamples" => "number of samples")

"The observable X of a scan or Richardson column `<prefix>_X` (X must be a known observable)."
function scan_base(src, n, prefix)
    m = match(Regex("^$(prefix)_(.+)\$"), n)
    m === nothing && return nothing
    describe_base(m[1]) === nothing && fail(src, ": unknown observable in column ", n)
    return String(m[1])
end

"""
<case>_<name>[_<tag>]_scan_<key>.txt (one row per run of a parameter scan) and
<case>_<name>[_<tag>]_richardson.txt (per β: errors of the two finest runs of a dbeta scan and of
their Richardson extrapolation). Both are derived from the scan's records, which are checked to exist."""
function parse_scan(path, collection)
    src = rel(path)
    stem = splitext(basename(path))[1]
    names, cols, _, comments = read_table(path; header = :line)
    cm = match(CASE_RE, stem)
    cm === nothing && fail(src, ": no case in the file name")
    case = String(cm[1])
    results = joinpath(ROOT, "benchmarks", "results")
    m = match(r"^(.+)_scan_(\w+)$", stem)
    if m !== nothing
        prefix, key = m[1], m[2]
        haskey(SCAN_KEYS, key) || fail(src, ": unknown scan key ", key)
        names[1] == "value" || fail(src, ": the first column must be `value`")
        bm = match(r"^beta_i: (.+)$", comments[findfirst(c -> startswith(c, "beta_i:"), comments)])
        betas_i = Dict(String(p[1]) => p[2] for p in eachmatch(r"(b\d+) = ([\d.]+)", bm[1]))
        specs = Dict{String, Tuple{String, String}}(
            "value" => (key, SCAN_KEYS[key] * " of the run"), "time_s" => ("time_s", "wall time of the run (s)"),
            "maxlinkdim" => ("maxlinkdim", "largest bond dimension reached"),
            "truncerr" => ("truncerr", "discarded weight at the largest β"))
        for n in names[5:end]
            if (X = scan_base(src, n, "errmax")) !== nothing
                specs[n] = (n, "max over β of |X − X_ref|, X = $X")
            elseif (X = scan_base(src, n, "errlast")) !== nothing
                specs[n] = (n, "|X − X_ref| at the largest β, X = $X")
            elseif (X = scan_base(src, n, "diff")) !== nothing
                specs[n] = (n, "max over β of |X − X_best|, the change relative to the most accurate run of the scan, X = $X")
            elseif (X = scan_base(src, n, "guide")) !== nothing
                specs[n] = (n, "dbeta² guide: errmax of the finest run × (dbeta/finest dbeta)², X = $X")
            elseif (X = scan_base(src, n, "errrich")) !== nothing
                specs[n] = (n, "max over β of the error of richardson(two finest runs), finest row only (NaN elsewhere), X = $X")
            elseif (bm = match(r"^err_(.+)_(b\d+)$", n)) !== nothing && describe_base(bm[1]) !== nothing
                specs[n] = (n, "|X − X_ref| at β = $(betas_i[bm[2]]), X = $(bm[1])")
            else
                fail(src, ": unexpected column ", n)
            end
        end
        r = table_run(collection, stem, src, names, cols, specs; comments,
            description = "scan of $key: one row per run ($(SCAN_KEYS[key])), errors against the reference")
        files = [f for f in readdir(results) if startswith(f, "$(prefix)_$(key)") && endswith(f, ".dat")]
        value(f) = tryparse(Float64, f[(ncodeunits("$(prefix)_$(key)") + 1):(end - 4)])
        derived = map(cols[1]) do v
            k = findall(f -> value(f) == v, files)
            length(k) == 1 || fail(src, ": no unique record for $key = $v")
            "benchmarks/results/" * files[k[1]]
        end
        r.attrs["scan_key"] = key
        r.attrs["beta_i"] = [parse(Float64, betas_i["b$i"]) for i in 1:length(betas_i)]
    else
        m = match(r"^(.+)_richardson$", stem)
        m === nothing && fail(src, ": not a scan or Richardson file")
        names[1:2] == ["beta", "T"] || fail(src, ": the header must start with `beta T`")
        rm = match(r"^richardson\(dbeta = ([\d.]+), dbeta = ([\d.]+)\), ratio ([\d.]+)$", comments[1])
        rm === nothing && fail(src, ": unexpected first comment ", repr(comments[1]))
        coarse, fine = rm[1], rm[2]
        specs = Dict("beta" => ("beta", "inverse temperature β"), "T" => ("T", "temperature T = 1/β"))
        for n in names[3:end]
            X = something(scan_base(src, n, "errcoarse"), scan_base(src, n, "errfine"), scan_base(src, n, "errrich"),
                scan_base(src, n, "corr"), Some(nothing))
            X === nothing && fail(src, ": unexpected column ", n)
            specs[n] = (n, startswith(n, "errcoarse") ? "|X − X_ref| of the dbeta = $coarse run, X = $X" :
                startswith(n, "errfine") ? "|X − X_ref| of the dbeta = $fine run, X = $X" :
                startswith(n, "errrich") ? "|X_rich − X_ref|, X_rich = X_fine + (X_fine − X_coarse)/(ratio² − 1), X = $X" :
                "|X_rich − X_fine|, the Richardson correction (estimated remaining error of the fine run), X = $X")
        end
        r = table_run(collection, stem, src, names, cols, specs; comments,
            description = "Richardson extrapolation of the two finest runs of a dbeta scan (dbeta = $coarse, $fine)")
        derived = ["benchmarks/results/$(m[1])_dbeta$(d).dat" for d in (coarse, fine)]
        foreach(f -> isfile(joinpath(ROOT, f)) || fail(src, ": missing record ", f), derived)
    end
    r.attrs["case"], r.attrs["derived"] = case, true
    r.attrs["derived_from"] = [derived; "data/reference/$case.dat"]
    return [r]
end

# ------------------------------------------------------------------------------------------------
# Copies of records in benchmarks/plots/data (checked against the records, not exported again)
# ------------------------------------------------------------------------------------------------

"""
Checks that need the runs of other files: (source, check). `crosscheck.jl` runs them after all
files are collected, with a Dict source → run of the record runs."""
const POSTCHECKS = Tuple{String, Function}[]

"""
benchmarks/plots/data/<run>.txt (from benchmarks/results/<run>.dat) and <case>_reference.txt (from
the reference record named in its comment) are tables that benchmarks/collect.jl derives from records
for pgfplots. They are not exported again: `verify_copy` (crosscheck.jl) compares every column with
the record, and the file is then listed as consumed."""
function parse_copy(path, collection)
    src = rel(path)
    stem = splitext(basename(path))[1]
    names, cols, _, comments = read_table(path; header = :line)
    if endswith(stem, "_reference")
        m = match(r"^(\S+) reference \(([^)]+)\): ", comments[1])
        (m !== nothing && m[1] == stem[1:(end - 10)]) || fail(src, ": unexpected first comment ", repr(comments[1]))
        record, kind = String(m[2]), :reference
    else
        record, kind = "benchmarks/results/$stem.dat", :run
        length(comments) == 3 && startswith(comments[2], "method: ") && startswith(comments[3], "reference: ") ||
            fail(src, ": unexpected comments ", comments)
    end
    isfile(joinpath(ROOT, record)) || fail(src, ": its record ", record, " does not exist")
    push!(POSTCHECKS, (src, bysource -> verify_copy(src, kind, record, names, cols, comments, bysource)))
    return Run[]
end

# ------------------------------------------------------------------------------------------------
# examples/output
# ------------------------------------------------------------------------------------------------

"examples/output/ed_ftlm_validation.dat: coverage of the FTLM error bars against full ED."
function parse_ftlm_validation(path, collection)
    src = rel(path)
    names, cols, _, comments = read_table(path; header = :line)
    names == ["case", "points", "within_1sigma", "within_2sigma", "within_3sigma", "mean_z2", "max_abs_z"] ||
        fail(src, ": unexpected header ", names)
    startswith(comments[1], "FTLM error-bar coverage vs full ED (examples/ed_ftlm_validation.jl): ") ||
        fail(src, ": unexpected title ", repr(comments[1]))
    cases = map(comments[2:end]) do c
        m = match(r"^case (\d+): (.+)$", c)
        m === nothing && fail(src, ": unexpected comment ", repr(c))
        parse(Int, m[1]) => String(m[2])
    end
    (first.(cases) == cols[1] == collect(1:length(cols[1])) && last(cases[end]) == "all cases") ||
        fail(src, ": the case comments do not match the rows")
    # the last row pools the points of all cases
    p, rows = cols[2], 1:(length(cols[1]) - 1)
    p[end] == sum(p[rows]) || fail(src, ": the pooled row does not have all points")
    for k in (3, 4, 5, 6)
        close_to(cols[k][end], sum(p[rows] .* cols[k][rows]) / p[end]; rtol = 1.0e-8) ||
            fail(src, ": pooled ", names[k], " is not the point-weighted mean of the cases")
    end
    cols[7][end] == maximum(cols[7][rows]) || fail(src, ": pooled max_abs_z is not the largest")
    passed!("$src: the pooled row (all cases) has the sum of the points, the point-weighted fractions and ⟨z²⟩, and the largest |z|")
    r = table_run(collection, "ftlm_validation", src, names, cols, Dict(
            "case" => ("case", "row number (case_name: the model; the last row pools all cases)"),
            "points" => ("points", "number of z-scores: (β, observable, seed) points with σ > 1e-10 (points with " *
                "σ ≤ 1e-10 must agree with ED, and do)"),
            "within_1sigma" => ("within_1sigma", "fraction of points with |z| ≤ 1, z = (FTLM − ED)/σ (Gaussian: 0.683)"),
            "within_2sigma" => ("within_2sigma", "fraction of points with |z| ≤ 2 (Gaussian: 0.954)"),
            "within_3sigma" => ("within_3sigma", "fraction of points with |z| ≤ 3 (Gaussian: 0.997)"),
            "mean_z2" => ("mean_z2", "mean of z² (1 if the error bars are right)"),
            "max_abs_z" => ("max_abs_z", "largest |z|"));
        system = "summary", title = comments[1], comments = comments[2:end],
        description = "are the FTLM error bars right? z-scores of FTLM (R = 20 random vectors, M = 100 Lanczos steps, " *
            "seeds 1–10) against full ED, all observables, β = 0.1–8, six models (examples/ed_ftlm_validation.jl)")
    add!(r, "case_name", last.(cases), "model, lattice and ensemble of the case (4/4: Nup/Ndn; GC: grand canonical)")
    return [r]
end

"examples/output/ed_bondmodel_flux_ring.dat: ground-state energy of a Hubbard ring threaded by a flux."
function parse_flux_ring(path, collection)
    src = rel(path)
    names, cols, _, comments = read_table(path; header = :line)
    names == ["phi", "E0_U0_lanczos", "E0_U0_exact", "E0_U4_lanczos"] || fail(src, ": unexpected header ", names)
    comments == ["Hubbard ring L = 6 with flux phi, Nup = Ndn = 3, t = 1 (examples/ed_bondmodel.jl)"] ||
        fail(src, ": unexpected comments ", comments)
    phi = Float64.(cols[1])
    allclose(phi, collect(range(0, 2π; length = 9)); atol = 1.0e-9) || fail(src, ": φ is not 0, π/4, …, 2π")
    levels(φ) = 2 * sum(sort([-2cos((2π * n - φ) / 6) for n in 0:5])[1:3])     # 3 lowest levels per spin
    allclose(cols[3], levels.(phi); atol = 1.0e-8) || fail(src, ": E0_U0_exact ≠ the free-fermion levels")
    allclose(cols[2], cols[3]; atol = 1.0e-8) || fail(src, ": Lanczos and exact E0 differ at U = 0")
    passed!("$src: E0_U0_lanczos = E0_U0_exact = 2 Σ of the 3 lowest −2cos((2πn − φ)/6) within 1e-8")
    r = table_run(collection, "flux_ring_E0", src, names, cols, Dict(
            "phi" => ("phi", "flux φ through the ring (one flux quantum: 2π)"),
            "E0_U0_lanczos" => ("E0_U0_lanczos", "ground-state energy (total, not per site) at U = 0, Lanczos on the BondModel"),
            "E0_U0_exact" => ("E0_U0_exact", "ground-state energy at U = 0 from the single-particle levels " *
                "ε_n = −2t cos((2πn − φ)/L), the 3 lowest for each spin"),
            "E0_U4_lanczos" => ("E0_U4_lanczos", "ground-state energy (total) at U = 4, Lanczos"));
        title = comments[1], description = "ground-state energy of the L = 6 Hubbard ring vs the flux φ (complex " *
            "hopping; BondModel of examples/ed_bondmodel.jl): periodic in φ with period 2π and even in φ")
    sys = "hubbard_1d/L6_ring_flux_Nup3_Ndn3"
    r.attrs["model"], r.attrs["ensemble"] = system_attr(sys, "model"), system_attr(sys, "ensemble")
    r.system = manual_system(sys)
    return [r]
end

"examples/output/purification_convergence_{cutoff,maxdim}.dat (examples/purification_convergence.jl, B1)."
function parse_convergence(path, collection)
    src = rel(path)
    stem = splitext(basename(path))[1]
    names, cols, _, comments = read_table(path; header = :comment)
    (length(comments) == 1 && startswith(comments[1], B1_MODEL * ", canonical Sz=0, ")) ||
        fail(src, ": unexpected title ", comments)
    if stem == "purification_convergence_cutoff"
        names == ["cutoff", "chi", "dE", "dC", "dlnZ"] || fail(src, ": unexpected header ", names)
        specs = Dict("cutoff" => ("cutoff", "SVD cutoff of both runs (maxdim = 2000: not limiting)"),
            "chi" => ("chi", "largest bond dimension of the dbeta = 0.05 run"),
            "dE" => ("err_energy", "max over β of |E_rich − E_ED| per site; E_rich: Richardson extrapolation of " *
                "dbeta = 0.1, 0.05"),
            "dC" => ("err_specific_heat", "max over β of |C_rich − C_ED| per site"),
            "dlnZ" => ("err_lnZ", "max over β of |lnZ_rich − lnZ_ED| per site"))
        desc = "accuracy floor set by the SVD cutoff: Richardson-extrapolated purification (dbeta = 0.1, 0.05) " *
            "vs ED at β = 0.5, 1, 2, 4; the error follows √cutoff"
    elseif stem == "purification_convergence_maxdim"
        names == ["maxdim", "chi", "truncerr", "infidelity", "dE", "dlnZ"] || fail(src, ": unexpected header ", names)
        specs = Dict("maxdim" => ("maxdim", "maximal bond dimension"),
            "chi" => ("chi", "bond dimension reached at β = 4"),
            "truncerr" => ("truncerr", "discarded weight Σε, summed over all truncations up to β = 4"),
            "infidelity" => ("infidelity", "infidelity estimate ½(Σ√ε)² at β = 4"),
            "dE" => ("err_energy", "|E − E_ED| per site at β = 4"),
            "dlnZ" => ("err_lnZ", "|lnZ − lnZ_ED| per site at β = 4"))
        desc = "truncation error vs maxdim at β = 4 (dbeta = 0.1, cutoff = 1e-12) against ED; at large maxdim the " *
            "error saturates at the step error of dbeta = 0.1"
    else
        fail(src, ": unknown convergence table")
    end
    r = table_run(collection, stem, src, names, cols, specs; title = comments[1], description = desc)
    r.attrs["model"], r.attrs["ensemble"], r.attrs["case"] = B1_MODEL, "canonical Sz=0", "B1"
    r.system = register_system!(system_of(B1_MODEL, "canonical Sz=0")...)
    return [r]
end

# ------------------------------------------------------------------------------------------------
# experiments/2d/data: purification on cylinders Cylinder(Lx = 4, Ly)
# ------------------------------------------------------------------------------------------------

"System group of a model tag of experiments/2d."
const WIDTH_SYSTEMS = Dict("heisenberg" => "quasi_1d/heisenberg_cyl4xLy_gc",
    "freefermion" => "quasi_1d/spinless_cyl4xLy_V0_gc")

"Model and parameters of a model tag of experiments/2d (every model call is checked against them)."
const WIDTH_MODELS = Dict(
    "heisenberg" => ("Heisenberg", Dict{String, Any}("J" => 1.0, "Delta" => 1.0, "h" => 0.0, "J2" => 0.0, "S" => "1//2")),
    "freefermion" => ("SpinlessFermions", Dict{String, Any}("t" => 1.0, "V" => 0.0, "mu" => 0.0, "t2" => 0.0)))

"The lattice of width Ly as the package prints it (Cylinder(4, 2) is a ladder: no doubled y bonds)."
width_lattice(Ly) = Ly == 2 ? "Ladder(Lx=4, Ly=2)" : "Cylinder(Lx=4, Ly=$Ly)"

"Check a model call of experiments/2d, e.g. `Heisenberg(L=16, lattice=Cylinder(Lx=4, Ly=4), J=1.0, …)`."
function check_width_model(src, tag, call, Ly)
    name, kw = parse_call(call)
    want, params = WIDTH_MODELS[tag]
    lat = parse_call(width_lattice(Ly))
    ok = name == want && get(kw, "L", 0) == 4Ly && get(kw, "lattice", nothing) == lat &&
        Set(keys(kw)) == union(Set(["L", "lattice"]), keys(params)) && all(kw[k] == v for (k, v) in params)
    ok || fail(src, ": unexpected model ", repr(call), " for ", tag, " at Ly = ", Ly)
    return nothing
end

"""
experiments/2d/data/ref_<model>[_ftlm]_Lx4_Ly<Ly>.dat (experiments/2d/ed_reference.jl): energy,
specific heat and entropy per site on β = 0.05, 0.10, …, 6 from full ED of the grand-canonical
spectrum (Heisenberg, Ly ≤ 4), the single-particle spectrum (free fermions) or FTLM (Heisenberg,
Ly ≥ 4, with standard errors)."""
function parse_2d_reference(path, collection)
    src = rel(path)
    fm = match(r"^ref_(heisenberg|freefermion)(_ftlm)?_Lx4_Ly(\d+)\.dat$", basename(path))
    fm === nothing && fail(src, ": unexpected file name")
    tag, ftlm, Ly = String(fm[1]), fm[2] !== nothing, parse(Int, fm[3])
    L = 4Ly
    names, cols, _, comments = read_table(path; header = :comment)
    names == (ftlm ? ["beta", "e", "c", "s", "de", "dc", "ds"] : ["beta", "e", "c", "s"]) ||
        fail(src, ": unexpected header ", names)
    length(comments) == 1 || fail(src, ": unexpected comments ", comments)
    title = comments[1]
    tm = match(r"^(exact )?reference: (.+)$", title)
    (tm !== nothing && (tm[1] === nothing) == ftlm) || fail(src, ": unexpected title ", repr(title))
    call, rest = something(leading_call(tm[2]), ("", ""))
    check_width_model(src, tag, call, Ly)
    rm = match(r"^on (\w+\(Lx=4, Ly=\d+\)); (.+); per site$", rest)
    (rm !== nothing && rm[1] == width_lattice(Ly)) || fail(src, ": unexpected title ", repr(title))
    note = String(rm[2])
    if ftlm
        nm = match(r"^(FTLM \(R = (\d+), M = (\d+), nexact = (\d+); seed (\d+)\)), (\d+) states; columns de dc ds = standard errors$", note)
        (tag == "heisenberg" && nm !== nothing && parse(Int, nm[6]) == 2^L) || fail(src, ": unexpected note ", repr(note))
        method = "$(nm[1]), all Sz blocks of the 2^$L states"
        label, desc = "FTLM", "finite-temperature Lanczos method, $(nm[1]) (grand canonical: all Sz blocks)"
    elseif tag == "heisenberg"
        nm = match(r"^full ED, (\d+) states$", note)
        (nm !== nothing && parse(Int, nm[1]) == 2^L) || fail(src, ": unexpected note ", repr(note))
        method = "full ED: all eigenvalues of all Sz blocks ($(nm[1]) states)"
        label, desc = "ED", "exact diagonalization of the full grand-canonical spectrum ($(nm[1]) states)"
    else
        note == "single-particle spectrum" || fail(src, ": unexpected note ", repr(note))
        method = "single-particle spectrum (free_fermion_thermodynamics)"
        label, desc = "exact", "free fermions, exact grand-canonical thermodynamics from the single-particle spectrum"
    end
    beta = Float64.(cols[1])
    allclose(beta, 0.05 .* (1:120); atol = 1.0e-12) || fail(src, ": β is not 0.05, 0.10, …, 6")
    r = newrun(collection, ftlm ? "ref_ftlm_Ly$Ly" : "ref_Ly$Ly", src; kind = "record",
        description = "reference for the width study on $(width_lattice(Ly)), L = $L: " * desc)
    add!(r, "beta", beta, "inverse temperature β = 0.05, 0.10, …, 6 (printed with 2 decimals: exact)", "beta")
    add!(r, "T", 1 ./ beta, "temperature T = 1/β")
    for (k, X) in ((2, "energy"), (3, "specific_heat"), (4, "entropy"))
        add!(r, X, Float64.(cols[k]), OBSERVABLES[X] * "; " * desc, names[k])
        ftlm && add!(r, X * "_err", Float64.(cols[k + 3]), "error bar of $X (statistical, one standard error; " *
            "see the run attribute error_description)", names[k + 3])
    end
    a = r.attrs
    a["title"], a["header"], a["columns_original"] = title, join(names, " "), names
    a["label"], a["model"], a["ensemble"], a["method"] = label, call, "grand canonical", method
    a["error_kind"], a["error_description"] = ftlm ? ("statistical", ERROR_TEXT["FTLM"]) : ("none", "")
    a["precision"] = "12 decimals (printed)" * (ftlm ? "; error bars 4 significant digits" : "")
    a["beta_source"] = "printed (2 decimals; exact for this grid)"
    a["Lx"], a["Ly"], a["L"], a["lattice"] = 4, Ly, L, width_lattice(Ly)
    r.system = manual_system(WIDTH_SYSTEMS[tag])
    return [r]
end

"β values measured by the width study (experiments/2d/width_scaling.jl and analyze.jl)."
const SCALING_BETAS = [0.5, 1.0, 2.0, 3.0, 4.0]

"An attribute of a manual system (records.jl), e.g. its model description."
system_attr(path, key) = Dict(MANUAL_SYSTEMS[path])[key]

"""
experiments/2d/data/width_<model>_<evolver>_dbeta<dβ>.dat (experiments/2d/width_scaling.jl): purification of
Cylinder(4, Ly) with maxdim χ; one row per (Ly, χ, β). The rows of a run (Ly, χ) are consecutive and
measured at the first values of β = 0.5, 1, 2, 3, 4 (runs can stop earlier)."""
function parse_width(path, collection)
    src = rel(path)
    fm = match(r"^width_(heisenberg|freefermion)_(swaptebd|tdvp|tebd)_dbeta(\d+\.\d+)\.dat$", basename(path))
    fm === nothing && fail(src, ": unexpected file name")
    tag, ev, dbeta = String(fm[1]), String(fm[2]), parse(Float64, fm[3])
    names, cols, _, comments = read_table(path; header = :comment)
    names == ["Ly", "chi", "beta", "e", "c", "S_mid", "chi_reached", "sum_truncerr", "t_step"] ||
        fail(src, ": unexpected header ", names)
    tm = length(comments) == 1 ? match(r"^purification width scaling: (\w+) on Cylinder\(4, Ly\), evolver ((\w+)\(.*\)), dbeta=([\d.]+), cutoff=(\S+)$",
        comments[1]) : nothing
    (tm !== nothing && tm[1] == tag && lowercase(tm[3]) == ev && parse(Float64, tm[4]) == dbeta) ||
        fail(src, ": unexpected title ", comments)
    evolver, cutoff = String(tm[2]), parse(Float64, tm[5])
    Ly, chi, beta, chir, trunc = cols[1], cols[2], Float64.(cols[3]), cols[7], cols[8]
    starts = [k for k in eachindex(Ly) if k == 1 || (Ly[k], chi[k]) != (Ly[k - 1], chi[k - 1])]
    allunique(zip(Ly[starts], chi[starts])) || fail(src, ": the rows of a (Ly, χ) run are not consecutive")
    for (i, s) in enumerate(starts)
        e = i < length(starts) ? starts[i + 1] - 1 : length(Ly)
        (e - s < length(SCALING_BETAS) && beta[s:e] == SCALING_BETAS[1:(e - s + 1)]) ||
            fail(src, ": run Ly = ", Ly[s], ", χ = ", chi[s], " has β = ", beta[s:e])
        issorted(trunc[s:e]) || fail(src, ": sum_truncerr decreases within the run Ly = ", Ly[s], ", χ = ", chi[s])
    end
    all(chir .≤ chi) || fail(src, ": chi_reached > chi")
    passed!("$src: $(length(starts)) runs (Ly, χ), each at the first β of 0.5, 1, 2, 3, 4, with chi_reached ≤ χ " *
        "and a non-decreasing sum_truncerr")
    r = table_run(collection, "width_$(ev)_dbeta$(fm[3])", src, names, cols, Dict(
            "Ly" => ("Ly", "cylinder width (Lx = 4, L = 4 Ly sites; Ly = 2 is a ladder)"),
            "chi" => ("maxdim", "maximal bond dimension χ of the purification (maxdim)"),
            "beta" => ("beta", "inverse temperature β"),
            "e" => ("energy", OBSERVABLES["energy"]),
            "c" => ("specific_heat", OBSERVABLES["specific_heat"]),
            "S_mid" => ("S_mid", "entanglement entropy (natural log) of the purified state at the middle MPS bond, " *
                "between columns 2 and 3 of the cylinder (physical and ancilla sites on each side)"),
            "chi_reached" => ("chi_reached", "largest bond dimension of the purification at this β"),
            "sum_truncerr" => ("sum_truncerr", "discarded weight Σε summed over all truncations up to this β"),
            "t_step" => ("t_step_s", "mean wall time per imaginary-time step since the previous β (s); the first " *
                "step (compilation) is left out"));
        title = comments[1], description = "purification of $tag on Cylinder(4, Ly) at fixed maxdim χ: energy, " *
            "specific heat, entanglement and cost vs width Ly and χ (evolver $evolver, dbeta = $dbeta, cutoff = $(fmtg(cutoff)))")
    a, sys = r.attrs, WIDTH_SYSTEMS[tag]
    a["evolver"], a["dbeta"], a["cutoff"] = evolver, dbeta, cutoff
    a["model"], a["ensemble"] = system_attr(sys, "model"), "grand canonical"
    a["method"] = "purification (experiments/2d/purification_loop.jl), evolver $evolver, dbeta = $dbeta, " *
        "cutoff = $(fmtg(cutoff)), maxdim = χ"
    r.system = manual_system(sys)
    return [r]
end

"experiments/2d/data/evolver_cost_heisenberg_ancilla.dat (experiments/2d/evolver_cost.jl): cost of one step."
function parse_evolver_cost(path, collection)
    src = rel(path)
    names, cols, _, comments = read_table(path; header = :comment)
    names == ["evolver", "Ly", "N", "nmps", "window", "chi", "chi_reached", "t_step[s]", "alloc_step[GB]", "nswaps",
        "t_prop[s]"] || fail(src, ": unexpected header ", names)
    comments == ["evolver cost per imaginary-time step; model=heisenberg layout=ancilla Lx=4 tau=0.05 cutoff=1e-14 " *
                 "random saturated QN MPS; ntimed=2; host threads: BLAS=2 julia=1"] || fail(src, ": unexpected title ", comments)
    ev, Ly, N, nmps, w, chi, chir, _, _, nsw, _ = cols
    for k in eachindex(ev)
        ev[k] in ("SwapTEBD", "TDVP", "TDVP_noexp", "TEBD") || fail(src, ": unknown evolver ", ev[k])
        (N[k] == 4Ly[k] && nmps[k] == 2N[k] && w[k] == 2Ly[k] + 1 && chir[k] ≤ chi[k] && (ev[k] == "SwapTEBD" || nsw[k] == 0)) ||
            fail(src, ": inconsistent row ", k)
    end
    passed!("$src: N = 4 Ly, nmps = 2N, window = 2 Ly + 1, chi_reached ≤ χ, and nswaps = 0 except for SwapTEBD on every row")
    r = table_run(collection, "evolver_cost", src, names, cols, Dict(
            "evolver" => ("evolver", "SwapTEBD (SwapTEBD()), TDVP (TDVP(): two-site TDVP with basis expansion), " *
                "TDVP_noexp (TDVP(expand = false)) or TEBD (TEBD(): one gate per term on its whole window)"),
            "Ly" => ("Ly", "cylinder width (Lx = 4; Ly = 2 is a ladder)"),
            "N" => ("N", "number of physical sites, 4 Ly"),
            "nmps" => ("nmps", "number of MPS sites, 2N (ancilla layout P1 A1 P2 A2 …)"),
            "window" => ("window", "MPS sites spanned by the longest Hamiltonian term, 2 Ly + 1 (the gate window of TEBD())"),
            "chi" => ("maxdim", "bond dimension χ of the random MPS (saturated at χ) and maxdim of the steps"),
            "chi_reached" => ("chi_reached", "largest bond dimension after the timed steps"),
            "t_step[s]" => ("t_step_s", "mean wall time per step over ntimed = 2 steps, after one untimed step (s)"),
            "alloc_step[GB]" => ("alloc_step_GB", "memory allocated per step (@timed bytes / 2^30, i.e. GiB; a proxy " *
                "for the memory traffic, not the peak memory)"),
            "nswaps" => ("nswaps", "swap gates per step (SwapTEBD; 0 for the other evolvers)"),
            "t_prop[s]" => ("t_prop_s", "time to build the propagator (s): Trotter gates (TEBD, SwapTEBD) or MPO (TDVP); " *
                "includes the compilation for a new TEBD window size"));
        title = comments[1], description = "cost of one imaginary-time step (τ = 0.05) of each evolver for the Heisenberg " *
            "purification on Cylinder(4, Ly) (ancilla layout) at fixed χ, on a random MPS saturated at χ")
    sys = WIDTH_SYSTEMS["heisenberg"]
    r.attrs["model"] = system_attr(sys, "model")
    r.system = manual_system(sys)
    return [r]
end

"""
experiments/2d/data/tebd_gate_cost.out (console output of experiments/2d/tebd_gate_cost.jl): the time to
build the window gates of TEBD() (twice per case: the first build of a new window size includes the
compilation) and, in the physical layout, the time of one step of TEBD(), SwapTEBD() and TDVP()."""
function parse_tebd_gate_cost(path, collection)
    src = rel(path)
    progress = r"^Ly=(\d+) (ancilla|physical)\s+rep (\d+): building TEBD gates \(window (\d+) MPS sites\) \.\.\.$"
    build = r"^Ly=(\d+) (ancilla|physical)\s+build\s+([\d.]+) s \(rep (\d+)\)\s+max blocks/gate\s+(\d+)\s+gates (\d+)$"
    step = r"^Ly=(\d+) (ancilla|physical)\s+χ=(\d+) step: TEBD ([\d.]+) s\s+SwapTEBD ([\d.]+) s\s+TDVP ([\d.]+) s$"
    B = [Int[], String[], Int[], Int[], Float64[], Int[], Int[]]      # Ly layout rep window build_s max_blocks gates
    S = [Int[], String[], Int[], Float64[], Float64[], Float64[]]    # Ly layout chi TEBD_s SwapTEBD_s TDVP_s
    pending = nothing
    for l in filter(!isempty ∘ strip, readsource(path))
        if (m = match(progress, l)) !== nothing
            pending === nothing || fail(src, ": no build line after ", repr(pending.match))
            pending = m
        elseif (m = match(build, l)) !== nothing
            p = pending
            (p !== nothing && (p[1], p[2], p[3]) == (m[1], m[2], m[4])) || fail(src, ": a build line without its progress line: ", repr(l))
            Ly, w, nb = parse(Int, m[1]), parse(Int, p[4]), parse(Int, m[5])
            w == (m[2] == "ancilla" ? 2Ly + 1 : Ly + 1) || fail(src, ": unexpected window in ", repr(p.match))
            nb == binomial(2w, w) || fail(src, ": max blocks/gate ≠ C(2w, w) in ", repr(l))
            foreach(push!, B, (Ly, String(m[2]), parse(Int, m[4]), w, parse(Float64, m[3]), nb, parse(Int, m[6])))
            pending = nothing
        elseif (m = match(step, l)) !== nothing
            m[2] == "physical" || fail(src, ": a step line in the ancilla layout")
            foreach(push!, S, (parse(Int, m[1]), String(m[2]), parse(Int, m[3]), parse.(Float64, (m[4], m[5], m[6]))...))
        else
            fail(src, ": unexpected line ", repr(l))
        end
    end
    pending === nothing || fail(src, ": the last progress line has no build line")
    passed!("$src: every build line follows its progress line; window = 2 Ly + 1 (ancilla) or Ly + 1 (physical); " *
        "max blocks/gate = C(2w, w) on every build line")
    sys = WIDTH_SYSTEMS["heisenberg"]
    title = "console output of experiments/2d/tebd_gate_cost.jl (Heisenberg on Cylinder(4, Ly), Sz conserved)"
    rb = newrun(collection, "tebd_gate_build", src; description = "time to build the window gates of TEBD() " *
        "(propagator(TEBD(), …), τ = 0.05) on Cylinder(4, Ly): rep 1 of a new window size includes the compilation " *
        "of the block-sparse code (≈ 30–100 s), rep 2 is the actual cost")
    for (k, (n, d)) in enumerate((("Ly", "cylinder width (Lx = 4)"), ("layout", "MPS layout: ancilla (purification) or " *
            "physical (METTS)"), ("rep", "repetition (1: includes the compilation for a new window size)"),
            ("window", "gate window w in MPS sites: 2 Ly + 1 (ancilla) or Ly + 1 (physical)"),
            ("build_s", "time to build all gates (s)"), ("max_blocks", "largest number of QN blocks of a gate, C(2w, w)"),
            ("gates", "number of gates")))
        add!(rb, n, B[k], d)
    end
    rs = newrun(collection, "tebd_gate_step", src; description = "time of one step (s) of TEBD(), SwapTEBD() and TDVP() " *
        "in the physical layout on the same random MPS saturated at χ (seed 1; after one untimed warm-up step)")
    for (k, (n, d)) in enumerate((("Ly", "cylinder width (Lx = 4)"), ("layout", "MPS layout (physical)"),
            ("maxdim", "bond dimension χ of the random MPS and maxdim of the step"), ("TEBD_s", "time of one TEBD() step (s)"),
            ("SwapTEBD_s", "time of one SwapTEBD() step (s)"), ("TDVP_s", "time of one TDVP() step (s)")))
        add!(rs, n, S[k], d)
    end
    for r in (rb, rs)
        r.attrs["title"], r.attrs["model"] = title, system_attr(sys, "model")
        r.system = manual_system(sys)
    end
    return [rb, rs]
end

# ------------------------------------------------------------------------------------------------
# experiments/metts: the B9 METTS time series
# ------------------------------------------------------------------------------------------------

const B9_MODEL = "HeisenbergChain(L=32, J=1.0, Delta=1.0, h=0.0, J2=0.0, S=1//2)"

"""
experiments/metts/check_b9_series.txt (experiments/metts/check_b9.jl): E/L of every METTS sample at β = 4
for B9 (Heisenberg chain L = 32, Sz = 0), 8 chains × 75 samples from the first sample (no warm-up).
Chains 1–4 use the RNG streams of the benchmark runs (seed 905), so their samples 11–35 are the samples
of the original benchmark run (nwarmup = 10) and samples 41–65 those of the current record
benchmarks/results/B9_metts.dat at β = 4 (nwarmup = 40). All 40 means printed in check_b9.log are
recomputed from the series."""
function parse_b9_series(path, collection)
    src = rel(path)
    lines = readsource(path)
    comments = [uncomment(l) for l in lines if startswith(lstrip(l), "#")]
    comments == ["B9 β = 4, E/L of every sample from the first (nwarmup = 0); one chain per line; chain c uses " *
                 "metts_rng(905, 1, c)"] || fail(src, ": unexpected comments ", comments)
    rows = [parse.(Float64, split(l)) for l in lines if isdata(l)]
    (length(rows) == 8 && all(r -> length(r) == 75, rows)) || fail(src, ": expected 8 chains × 75 samples")
    E = permutedims(reduce(hcat, rows))                         # E[chain, sample]
    logpath = joinpath(dirname(path), "check_b9.log")
    log = readsource(logpath)
    (log[1] == B9_MODEL * ", canonical Sz=0, β = 4.0" && startswith(log[2], "METTS(nsamples=100, nchains=4, nwarmup=10, " *
        "dbeta=0.1, cutoff=1.0e-10, maxdim=300, evolver=auto, seed=905")) || fail(rel(logpath), ": unexpected first lines")
    method = String(log[2])
    nchecked = 0
    check(what, x, printed) = (close_to(x, parse(Float64, printed); atol = 5.0e-6 + 1.0e-12) ||
        fail(src, ": ", what, " = ", x, " but check_b9.log prints ", printed); nchecked += 1)
    for l in log
        if (m = match(r"^chain (\d+): \d+ s, mean E/L of samples 1-10 / 11-35 / 36-end: (\S+) (\S+) (\S+), max χ \d+$", l)) !== nothing
            c = parse(Int, m[1])
            foreach(k -> check("mean of chain $c, samples $((1:10, 11:35, 36:75)[k])", mean(E[c, (1:10, 11:35, 36:75)[k]]), m[k + 1]), 1:3)
        elseif (m = match(r"^\s+samples\s+(\d+)-\s*(\d+)\s+(\S+) ± ", l)) !== nothing
            a, b = parse(Int, m[1]), parse(Int, m[2])
            check("mean of samples $a-$b", mean(E[:, a:b]), m[3])
        elseif (m = match(r"^\s+(?:benchmark: )?(?:chains (\d+)-(\d+)|all chains), samples (\d+)-(\d+)\s+(\S+) ± ", l)) !== nothing
            ch = m[1] === nothing ? (1:8) : (parse(Int, m[1]):parse(Int, m[2]))
            check("mean of chains $ch, samples $(m[3])-$(m[4])", mean(E[ch, parse(Int, m[3]):parse(Int, m[4])]), m[5])
        end
    end
    nchecked == 40 || fail(src, ": expected 40 means in check_b9.log, found ", nchecked)
    passed!("$src: all 40 means printed in experiments/metts/check_b9.log (chain means, window means, estimates) " *
        "are recomputed from the series within 5e-6")
    original, current = falses(8, 75), falses(8, 75)
    original[1:4, 11:35] .= true
    current[1:4, 41:65] .= true
    push!(POSTCHECKS, (src, bysource -> begin
        rec = "benchmarks/results/B9_metts.dat"
        r9 = get(bysource, rec, nothing)
        r9 === nothing && fail(src, ": no run for ", rec)
        k = findfirst(==(4.0), dataset(r9, "beta"))
        m = r9.meta
        (k !== nothing && m["nchains"] == 4 && m["nwarmup"] == 40 && m["nsamples_per_chain"][k] == 25 && m["seed"][k] == 905) ||
            fail(src, ": ", rec, " at β = 4 is not 4 chains × 25 samples after nwarmup = 40 with seed 905")
        close_to(mean(E[current]), dataset(r9, "energy")[k]; rtol = 1.0e-12) ||
            fail(src, ": the mean of chains 1–4, samples 41–65 ≠ the energy of ", rec, " at β = 4")
        passed!("$src: the mean of chains 1–4, samples 41–65 equals the β = 4 energy of $rec (full precision, rtol 1e-12)")
    end))
    r = newrun(collection, "check_b9_series", src; description = "B9 at β = 4: energy per site of every METTS sample " *
        "of 8 Markov chains × 75 samples, recorded from the first sample, to study the relaxation from the random start")
    add!(r, "energy", E, "energy per site E/L of each METTS sample, energy[chain, sample] (h5py shape (8, 75); " *
        "Julia HDF5.jl reads it as 75 × 8)")
    add!(r, "chain", collect(1:8), "chain c (RNG stream metts_rng(905, 1, c); chains 1–4 are those of the benchmark runs)")
    add!(r, "sample", collect(1:75), "sample number within a chain (1: the first sample after the random start)";
        same_rows = false)
    add!(r, "in_original_benchmark", original, "1 for the samples kept by the original benchmark run (chains 1–4, " *
        "samples 11–35: nwarmup = 10, 25 per chain), which gave E/L = −0.41109 ± 0.00207, flagged (check_b9.jl)")
    add!(r, "in_record", current, "1 for the samples of the current record benchmarks/results/B9_metts.dat at β = 4 " *
        "(chains 1–4, samples 41–65: nwarmup = 40, 25 per chain)")
    a = r.attrs
    a["title"], a["comments"] = comments[1], comments
    a["model"], a["ensemble"], a["method"], a["case"] = B9_MODEL, "canonical Sz=0", method, "B9"
    a["beta"], a["nwarmup"] = 4.0, 0
    a["purification_energy"] = -0.41635225
    a["purification_source"] = "examples/output/purification_B9.dat at β = 4 (error 2.7e-5), as in check_b9.jl"
    a["derived_from"] = ["experiments/metts/check_b9.log (verification only)"]
    r.system = register_system!(system_of(B9_MODEL, "canonical Sz=0")...)
    return [r]
end

# ------------------------------------------------------------------------------------------------
# data/purification_check/: results from the original standalone Hubbard purification code
# ------------------------------------------------------------------------------------------------

const CHECK_EXACT_MODEL = "HubbardChain(L=8, t=1.0, U=4.0, mu=0.0, V=0.0, t2=0.0)"

"""
data/purification_check/check_exact_L8_N4_4.dat: standalone purification vs ED for the Hubbard
chain L = 8, U = 4, Nup = Ndn = 4 (B5's model and sector). Check the ED columns against
data/reference/B5.dat and keep the original script names in the metadata."""
function parse_check_exact(path, collection)
    src = rel(path)
    names, cols, _, comments = read_table(path; header = :comment)
    obs = ["E/L" => "energy", "docc" => "docc", "SS_nn" => "ss_nn", "S/L" => "entropy", "lnZ/L" => "lnZ"]
    names == ["beta"; "T"; [o * s for (o, _) in obs for s in ("_purif", "_ED")]] || fail(src, ": unexpected header ", names)
    length(comments) == 2 || fail(src, ": unexpected comments ", comments)
    tm = match(r"^purification vs exact diagonalization \(ED\): L=8 t=1\.0 U=4\.0 mu=0\.0 canonical Nup=4 Ndn=4 dbeta=(\S+) cutoff=(\S+) maxdim=(\d+)$",
        comments[1])
    tm === nothing && fail(src, ": unexpected title ", repr(comments[1]))
    mm = match(r"^max \|purif - ED\|:  E/L (\S+)  docc (\S+)  SS_nn (\S+)  S/L (\S+)  lnZ/L (\S+)$", comments[2])
    mm === nothing && fail(src, ": unexpected last comment ", repr(comments[2]))
    for k in eachindex(obs)
        d = maximum(abs.(cols[2k + 1] .- cols[2k + 2]))
        close_to(d, parse(Float64, mm[k]); rtol = 0.051, atol = 1.0e-8) ||
            fail(src, ": max |purif − ED| of ", obs[k][1], " is ", d, ", the file prints ", mm[k])
    end
    beta = Float64.(cols[1])
    allclose(Float64.(cols[2]), 1 ./ beta; atol = 5.0e-5) || fail(src, ": T ≠ 1/β")
    passed!("$src: the printed max |purif − ED| of every quantity matches the columns (2 significant digits)")
    method = "purify (purification/hubbard_purification.jl): dbeta=$(tm[1]), cutoff=$(tm[2]), maxdim=$(tm[3])"
    refdesc = "exact diagonalization of the Nup = Ndn = 4 sector (C(8, 4)² = 4900 states; purification/check_exact.jl)"
    r = newrun(collection, "check_exact_L8_N4_4", src; kind = "record", description = "purification with the standalone " *
        "Hubbard code (purification/hubbard_purification.jl) vs ED; reference: " * refdesc)
    add!(r, "beta", beta, "inverse temperature β (printed with 4 decimals: exact)", "beta")
    add!(r, "T", 1 ./ beta, "temperature T = 1/β", "T")
    for (k, (o, X)) in enumerate(obs)
        add!(r, X, Float64.(cols[2k + 1]), OBSERVABLES[X] * "; purification (purification/hubbard_purification.jl)", names[2k + 1])
        add!(r, X * "_ref", Float64.(cols[2k + 2]), OBSERVABLES[X] * "; reference: " * refdesc, names[2k + 2])
    end
    a = r.attrs
    a["title"], a["header"], a["comments"], a["columns_original"] = comments[1], join(names, " "), comments[2:2], names
    a["label"], a["reference_label"], a["reference_description"] = "purif", "ED", refdesc
    a["model"], a["ensemble"], a["method"] = CHECK_EXACT_MODEL, "canonical Nup=4 Ndn=4", method
    a["precision"], a["beta_source"] = "8 decimals (printed)", "printed (4 decimals; exact for these β)"
    a["dbeta"], a["cutoff"], a["maxdim"] = parse(Float64, tm[1]), parse(Float64, tm[2]), parse(Int, tm[3])
    push!(POSTCHECKS, (src, bysource -> begin
        rec = "data/reference/B5.dat"
        r5 = get(bysource, rec, nothing)
        r5 === nothing && fail(src, ": no run for ", rec)
        r5.attrs["model"] == CHECK_EXACT_MODEL && r5.attrs["ensemble"] == a["ensemble"] || fail(src, ": ", rec, " is another system")
        idx = [findfirst(b5 -> abs(b5 - b) < 1.0e-9, dataset(r5, "beta")) for b in beta]
        any(isnothing, idx) && fail(src, ": a β is not on the grid of ", rec)
        for (_, X) in obs
            allclose(dataset(r, X * "_ref"), dataset(r5, X)[idx]; atol = 1.01e-8) || fail(src, ": ED ", X, " ≠ ", rec)
        end
        passed!("$src: its ED columns (energy, docc, ss_nn, entropy, lnZ) equal $rec at β = 0.5, 1, 2, 4, 8 within 1e-8")
    end))
    r.system = register_system!(system_of(CHECK_EXACT_MODEL, "canonical Nup=4 Ndn=4")...)
    return [r]
end

# @@END-TABLES@@

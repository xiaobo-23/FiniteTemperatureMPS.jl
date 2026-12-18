# records.jl — β-resolved records and the systems they belong to (included by export_hdf5.jl).
#
# A record is a file written by `write_dat`/`write_record` (scripts/datfiles.jl):
#
#     # metts vs ED: HeisenbergChain(L=12, J=1.0, …) canonical Sz=0 METTS(nsamples=400, …)
#     # beta T energy_metts denergy_metts energy_ED …
#        0.5000   2.0000  -0.12345678 …
#     # meta model = "HeisenbergChain(…)"          (TOML, after the rows)
#     # data values.energy = [ … ]                 (full precision, after the rows)
#
# The title names the method (label), the reference (reference label), the model call, the ensemble,
# and the method call. The model call and ensemble determine the system group, e.g.
# HeisenbergChain(L=12, …) canonical Sz=0 → heisenberg_1d/L12_obc_Sz0.

# ------------------------------------------------------------------------------------------------
# Model calls → systems
# ------------------------------------------------------------------------------------------------

"The leading call `Name(…)` of `s` (balanced parentheses) and the rest of `s`, or `nothing`."
function leading_call(s::AbstractString)
    occursin(r"^\w+\(", s) || return nothing
    depth = 0
    for (i, c) in pairs(s)
        if c == '('
            depth += 1
        elseif c == ')'
            depth -= 1
            depth == 0 && return String(s[1:i]), String(strip(s[nextind(s, i):end]))
        end
    end
    fail("unbalanced parentheses in ", repr(s))
end

"Split at the commas outside parentheses."
function split_top(s::AbstractString)
    parts, depth, start = String[], 0, firstindex(s)
    for (i, c) in pairs(s)
        c == '(' && (depth += 1)
        c == ')' && (depth -= 1)
        if c == ',' && depth == 0
            push!(parts, strip(s[start:prevind(s, i)]))
            start = nextind(s, i)
        end
    end
    push!(parts, strip(s[start:end]))
    return filter(!isempty, parts)
end

function parse_value(s::AbstractString)
    occursin(r"^\w+\(.*\)$", s) && return parse_call(s)
    s in ("true", "false") && return s == "true"
    x = tryparse(Int, s)
    x === nothing || return x
    x = tryparse(Float64, s)
    x === nothing || return x
    return String(s)                                  # e.g. S=1//2
end

"`Name(k1=v1, k2=v2, …)` → (\"Name\", Dict(k => value)); a value may be a call itself."
function parse_call(s::AbstractString)
    m = match(r"^(\w+)\((.*)\)$", s)
    m === nothing && fail("not a call: ", repr(s))
    kw = Dict{String, Any}()
    for part in split_top(m[2])
        a = match(r"^(\w+)\s*=\s*(.+)$", part)
        a === nothing && fail("positional argument ", repr(part), " in ", repr(s))
        haskey(kw, a[1]) && fail("repeated argument ", a[1], " in ", repr(s))
        kw[a[1]] = parse_value(strip(a[2]))
    end
    return String(m[1]), kw
end

const CHAIN_MODELS = Dict("HeisenbergChain" => "Heisenberg", "HubbardChain" => "Hubbard")
const LATTICE_MODELS = ("Heisenberg", "Hubbard", "SpinlessFermions")    # with lattice=Cylinder/Ladder
const EXCLUDED_MODELS = Dict(
    "TransverseFieldIsingChain" => "transverse-field Ising chain (case B4): not one of the exported models",
    "SpinlessFermionChain" => "free spinless-fermion chain: not one of the exported models",
)
const MODEL_TITLES = Dict("Heisenberg" => "spin-1/2 Heisenberg", "Hubbard" => "Hubbard",
    "SpinlessFermions" => "spinless-fermion")

"""
Name prefix and parameters (name, default) of each model. A parameter enters the system name when it
differs from its default; a default of `nothing` means it always does (e.g. U8, V2)."""
const MODEL_PARAMS = Dict(
    "Heisenberg" => ("heisenberg", [("J", 1.0), ("J2", 0.0), ("Delta", 1.0), ("h", 0.0)]),
    "Hubbard" => ("hubbard", [("t", 1.0), ("U", nothing), ("mu", 0.0), ("V", 0.0), ("t2", 0.0)]),
    "SpinlessFermions" => ("spinless", [("t", 1.0), ("V", nothing), ("mu", 0.0), ("t2", 0.0)]),
)

"\"grand canonical\" → \"gc\"; \"canonical Nup=3 Ndn=3\" → \"Nup3_Ndn3\"."
function sector_of(ensemble::AbstractString)
    ensemble == "grand canonical" && return "gc"
    m = match(r"^canonical((?: \w+=-?\d+)+)$", ensemble)
    m === nothing && fail("unknown ensemble ", repr(ensemble))
    return join([replace(q, "=" => "") for q in split(m[1])], "_")
end

"""
    system_of(model, ensemble) -> (path, attributes) or nothing

The system group of a model call and an ensemble:

    HeisenbergChain(L=12, …) canonical Sz=0                         → heisenberg_1d/L12_obc_Sz0
    HubbardChain(L=6, t=1.0, U=4.0, mu=0.5, …) grand canonical       → hubbard_1d/L6_obc_U4_mu0.5_gc
    Heisenberg(L=16, lattice=Cylinder(Lx=4, Ly=4), J2=0.5, …) …      → quasi_1d/heisenberg_cyl4x4_J2_0.5_Sz0

`nothing` for models that are not exported (EXCLUDED_MODELS)."""
function system_of(model::AbstractString, ensemble::AbstractString)
    name, kw = parse_call(model)
    haskey(EXCLUDED_MODELS, name) && return nothing
    kind = get(CHAIN_MODELS, name, name)
    kind in LATTICE_MODELS || fail("unknown model ", repr(model))
    prefix, params = MODEL_PARAMS[kind]
    known = Set(["L", "lattice", "periodic", "S", first.(params)...])
    for k in keys(kw)
        k in known || fail(repr(model), ": unknown parameter ", k)
    end
    (kind == "Heisenberg") == (get(kw, "S", "") == "1//2") || fail(repr(model), ": expected S=1//2 for spins only")
    values = Dict{String, Float64}()
    for (k, default) in params
        v = get(kw, k, default)
        v isa Real || fail(repr(model), ": parameter ", k, " is missing or not a number")
        values[k] = v
    end
    parts = [k * (isdigit(k[end]) ? "_" : "") * fmtg(values[k])
             for (k, default) in params if default === nothing || values[k] != default]
    L = kw["L"]
    if haskey(CHAIN_MODELS, name)
        haskey(kw, "lattice") && fail(repr(model), ": a chain model with a lattice")
        periodic = get(kw, "periodic", false)
        family = kind == "Heisenberg" ? "heisenberg_1d" : "hubbard_1d"
        sysname = join(["L$L", periodic ? "pbc" : "obc", parts..., sector_of(ensemble)], "_")
        lattice, Lx, Ly, boundary = "chain", L, 1, periodic ? "periodic" : "open"
        where = "chain, L = $L ($boundary boundary)"
    else
        haskey(kw, "lattice") || fail(repr(model), ": no lattice")
        haskey(kw, "periodic") && fail(repr(model), ": `periodic` on a lattice model")
        lat, lkw = kw["lattice"]
        lat in ("Cylinder", "Ladder") || fail(repr(model), ": unknown lattice ", lat)
        Lx, Ly = lkw["Lx"], lkw["Ly"]
        Lx * Ly == L || fail(repr(model), ": L ≠ Lx·Ly")
        family, lattice = "quasi_1d", lowercase(lat)
        short = lat == "Cylinder" ? "cyl" : "ladder"
        sysname = join(["$(prefix)_$(short)$(Lx)x$(Ly)", parts..., sector_of(ensemble)], "_")
        boundary = lat == "Cylinder" ? "open in x, periodic in y" : "open"
        where = "$lattice Lx × Ly = $Lx × $Ly, L = $L ($boundary)"
    end
    pdesc = join(["$k = $(fmtg(values[k]))" for (k, _) in params], ", ")
    attributes = Pair{String, Any}[
        "description" => "$(MODEL_TITLES[kind]) $where; $pdesc; $ensemble",
        "model" => String(model), "model_type" => kind, "lattice" => lattice,
        "L" => L, "Lx" => Lx, "Ly" => Ly, "boundary" => boundary, "parameters" => pdesc,
    ]
    append!(attributes, [k => values[k] for (k, _) in params])
    kind == "Heisenberg" && push!(attributes, "S" => 0.5)
    append!(attributes, ["ensemble" => String(ensemble), "sector" => sector_of(ensemble)])
    return "$family/$sysname", attributes
end

"""
Systems that no record describes: the flux ring of examples/ed_bondmodel.jl, and the width scans of
experiments/2d, whose runs cover Cylinder(4, Ly) for several Ly (attributes Lx, Ly, L of each run)."""
const MANUAL_SYSTEMS = Dict{String, Vector{Pair{String, Any}}}(
    "hubbard_1d/L6_ring_flux_Nup3_Ndn3" => [
        "description" => "Hubbard ring, L = 6, threaded by a flux φ: H = −t Σ_jσ (e^{iφ/L} c†_{j+1,σ} c_{j,σ} " *
            "+ h.c.) + U Σ_j n_j↑ n_j↓; t = 1, U = 0 and 4; canonical Nup=3 Ndn=3",
        "model" => "Hubbard ring with flux φ (examples/ed_bondmodel.jl)", "model_type" => "Hubbard",
        "lattice" => "ring", "L" => 6, "Lx" => 6, "Ly" => 1, "boundary" => "periodic, twisted by the flux φ",
        "parameters" => "t = 1, U = 0 and 4", "t" => 1.0, "U" => [0.0, 4.0],
        "ensemble" => "canonical Nup=3 Ndn=3", "sector" => "Nup3_Ndn3"],
    "quasi_1d/heisenberg_cyl4xLy_gc" => [
        "description" => "spin-1/2 Heisenberg model on Cylinder(Lx = 4, Ly), Ly = 2–6 (Ly = 2 is a ladder), " *
            "L = 8–24; J = 1; grand canonical (the purification conserves only the U(1) of system + ancilla)",
        "model" => "Heisenberg S=1/2 on Cylinder(4, Ly) (experiments/2d)", "model_type" => "Heisenberg",
        "lattice" => "cylinder", "L" => [8, 12, 16, 20, 24], "Lx" => 4, "Ly" => [2, 3, 4, 5, 6],
        "boundary" => "open in x, periodic in y (Ly = 2: open)", "parameters" => "J = 1, J2 = 0, Delta = 1, h = 0",
        "J" => 1.0, "J2" => 0.0, "Delta" => 1.0, "h" => 0.0, "S" => 0.5,
        "ensemble" => "grand canonical", "sector" => "gc"],
    "quasi_1d/spinless_cyl4xLy_V0_gc" => [
        "description" => "free spinless fermions on Cylinder(Lx = 4, Ly), Ly = 2–6 (Ly = 2 is a ladder), " *
            "L = 8–24; t = 1, V = 0, mu = 0; grand canonical",
        "model" => "free spinless fermions on Cylinder(4, Ly) (experiments/2d)", "model_type" => "SpinlessFermions",
        "lattice" => "cylinder", "L" => [8, 12, 16, 20, 24], "Lx" => 4, "Ly" => [2, 3, 4, 5, 6],
        "boundary" => "open in x, periodic in y (Ly = 2: open)", "parameters" => "t = 1, V = 0, mu = 0, t2 = 0",
        "t" => 1.0, "V" => 0.0, "mu" => 0.0, "t2" => 0.0, "ensemble" => "grand canonical", "sector" => "gc"],
)
manual_system(path) = register_system!(path, MANUAL_SYSTEMS[path])

# ------------------------------------------------------------------------------------------------
# β values
# ------------------------------------------------------------------------------------------------
# Records print β with 4 decimals (%9.4f). The full values are recovered from the grid that produced
# them (BETA_GRIDS), or from the numeric `betas` of the meta block; otherwise the printed values are
# exact (0.5, 1, 2, …). Every β is checked against the printed T = 1/β (%8.4f).

"The dense β grid of benchmarks/run.jl (61 log-spaced points from 0.05, plus the benchmark βs)."
dense_betas(b) = sort!(unique!([round.(exp.(range(log(0.05), log(max(16.0, 2 * maximum(b))); length = 61));
    sigdigits = 6); b]))

const BETA_GRIDS = Dict(
    "benchmarks/results/B1_reference.dat" =>
        ("dense grid of benchmarks/run.jl, dense_betas([0.25, 0.5, 1, 2, 4, 8])", dense_betas([0.25, 0.5, 1, 2, 4, 8.0])),
    "benchmarks/results/B5_reference.dat" =>
        ("dense grid of benchmarks/run.jl, dense_betas([0.25, 0.5, 1, 2, 4, 8])", dense_betas([0.25, 0.5, 1, 2, 4, 8.0])),
    "benchmarks/results/W1_reference.dat" =>
        ("dense grid of benchmarks/run.jl, dense_betas([0.5, 1, 2, 4])", dense_betas([0.5, 1, 2, 4.0])),
    "benchmarks/results/W2_reference.dat" =>
        ("dense grid of benchmarks/run.jl, dense_betas([0.5, 1, 2, 4])", dense_betas([0.5, 1, 2, 4.0])),
    "examples/output/other_xtrg_B1_sqrt2grid.dat" =>
        ("XTRG grid β = 0.25 × 2^(k/2), k = 0, …, 10 (examples/xtrg.jl)", collect(0.25 .* 2.0 .^ (0:0.5:5))),
)

"Full-precision β of a record from its printed β: (β, description of the source)."
function reconstruct_betas(src, printed::Vector{Float64}, meta)
    if haskey(BETA_GRIDS, src)
        desc, grid = BETA_GRIDS[src]
        allclose(grid, printed; atol = 5.0e-5) || fail(src, ": the printed β are not the grid ", desc)
        return copy(grid), desc
    end
    mb = get(meta, "betas", nothing)
    if mb isa AbstractVector && !isempty(mb) && all(x -> x isa Real, mb)
        betas = map(printed) do p
            k = findall(b -> abs(b - p) ≤ 5.0e-5, mb)
            length(k) == 1 || fail(src, ": printed β = ", p, " matches ", length(k), " entries of meta betas")
            Float64(mb[k[1]])
        end
        return betas, "meta betas (full precision)"
    end
    return copy(printed), "printed (4 decimals; exact for these β)"
end

# ------------------------------------------------------------------------------------------------
# Records
# ------------------------------------------------------------------------------------------------

const TITLE_RE = r"^#\s*(\S+?)(?:\s+vs\s+(\S+?))?:"                  # as in read_record
const ENSEMBLE_RE = r"^(grand canonical|canonical(?: \w+=-?\d+)*)(?:\s+(.*))?$"
const CASE_RE = r"(?:^|_)(B\d+c?|W\d+)(?:_|$)"                       # benchmark case in a file name
const B1_MODEL = "HeisenbergChain(L=12, J=1.0, Delta=1.0, h=0.0, J2=0.0, S=1//2)"

"Records whose title names no model: (model, ensemble, method, comment added to the run)."
const NO_MODEL = Dict(
    "examples/output/purification_convergence_dbeta.dat" => (B1_MODEL, "canonical Sz=0",
        "Purification(dbeta = 0.5, 0.25, 0.125; cutoff=1.0e-14, maxdim=1000)",
        "X_richardson = (4 X(dbeta = 0.125) − X(dbeta = 0.25))/3 removes the dbeta² Trotter error " *
        "(examples/purification_convergence.jl)"),
)

"Notes on references that are not plain exact references."
const REFERENCE_NOTES = Dict(
    "examples/output/fermion_hubbard_L8_grand.dat" =>
        "exact diagonalization in the canonical ensemble Nup = Ndn = 4: a different ensemble, for comparison only",
)

"The value of `key` agreed by the title and the meta block (the title may omit it)."
function agree(src, key, title_value, meta)
    haskey(meta, key) || return title_value
    m = string(meta[key])
    isempty(title_value) && return m
    m == title_value || fail(src, ": meta ", key, " = ", repr(m), " but the title has ", repr(title_value))
    return title_value
end

"""
    parse_record(path, collection) -> Vector{Run}

Parse a record like `read_record` (scripts/datfiles.jl), but strictly: every column must carry the
label or the reference label, every observable must be known, printed values must agree with the
`# data` block, and the title must agree with the meta block. Records of models outside the export
are listed in EXCLUDED and return no run."""
function parse_record(path, collection)
    src = rel(path)
    lines = readsource(path)
    first = findfirst(isdata, lines)
    first === nothing && fail(src, ": no data rows")
    h = findlast(i -> startswith(lstrip(lines[i]), "#") && occursin(r"\bbeta\b", lines[i]), 1:(first - 1))
    h === nothing && fail(src, ": no header line with `beta` before the data")
    cols = String.(split(lstrip(lines[h], ['#', ' '])))
    (length(cols) ≥ 2 && cols[1:2] == ["beta", "T"]) || fail(src, ": the header must start with `beta T`")
    last = something(findnext(!isdata, lines, first), length(lines) + 1) - 1
    any(isdata, lines[(last + 1):end]) && fail(src, ": a second block of data rows")
    rows = [split(l) for l in lines[first:last]]
    all(r -> length(r) == length(cols), rows) || fail(src, ": rows and header differ in length")
    raw = [String[r[c] for r in rows] for c in eachindex(cols)]
    printed = [parse.(Float64, raw[c]) for c in eachindex(cols)]

    m = match(TITLE_RE, lines[1])
    m === nothing && fail(src, ": no title `# label[ vs reference label]: …` on line 1")
    label, reflabel = String(m[1]), m[2] === nothing ? "" : String(m[2])
    rest = String(strip(lines[1][(m.offset + ncodeunits(m.match)):end]))

    mlines = [l[8:end] for l in lines if startswith(l, "# meta ")]
    dlines = [l[8:end] for l in lines if startswith(l, "# data ")]
    meta_toml = join(mlines, "\n")
    meta = TOML.parse(meta_toml)
    full = TOML.parse(join(dlines, "\n"))
    comments = [uncomment(lstrip(l)) for (i, l) in enumerate(lines)
                if i ∉ (1, h) && startswith(lstrip(l), "#") && !startswith(l, "# meta ") && !startswith(l, "# data ")]
    filter!(c -> !isempty(strip(c)), comments)

    # columns: <X>_<label> values, d<X>_<label> their error bars, <X>_<reflabel> reference values
    bases, vcol, ecol, rcol, previous = String[], Dict{String, Int}(), Dict{String, Int}(), Dict{String, Int}(), ""
    for c in 3:length(cols)
        name = cols[c]
        isval = endswith(name, "_" * label)
        isref = !isempty(reflabel) && endswith(name, "_" * reflabel)
        isval == isref && fail(src, ": column ", name, " carries ", isval ? "both labels" : "neither label")
        if isval
            base = name[1:(end - length(label) - 1)]
            if base == "d" * previous
                ecol[previous] = c
            else
                haskey(vcol, base) && fail(src, ": repeated column ", name)
                describe_base(base) === nothing && fail(src, ": unknown observable ", repr(base), " (add it to OBSERVABLES)")
                vcol[base] = c
                push!(bases, base)
                previous = base
            end
        else
            base = name[1:(end - length(reflabel) - 1)]
            (haskey(vcol, base) && !haskey(rcol, base)) || fail(src, ": reference column ", name, " without its value column")
            rcol[base] = c
        end
    end

    # full precision: the `# data` block must hold exactly the printed columns
    for k in keys(full)
        k in ("values", "errors", "reference", "reference_errors") || fail(src, ": unknown `# data` table ", k)
    end
    hasfull = !isempty(dlines)
    if hasfull
        Set(keys(get(full, "values", Dict()))) == Set(bases) || fail(src, ": `# data` values ≠ printed columns")
        Set(keys(get(full, "errors", Dict()))) == Set(keys(ecol)) || fail(src, ": `# data` errors ≠ printed columns")
        Set(keys(get(full, "reference", Dict()))) == Set(keys(rcol)) || fail(src, ": `# data` reference ≠ printed columns")
        issubset(keys(get(full, "reference_errors", Dict())), keys(rcol)) || fail(src, ": reference_errors without reference")
    end
    function column(table, base, c)
        hasfull || return printed[c]
        v = Float64.(full[table][base])
        length(v) == length(printed[c]) || fail(src, ": `# data` ", table, ".", base, " has another length")
        for (a, b) in zip(printed[c], v)
            close_to(a, b; atol = 5.0e-9, rtol = 1.0e-14) ||
                fail(src, ": printed ", cols[c], " = ", a, " differs from the full value ", b)
        end
        return v
    end

    # model, ensemble, method from the title, checked against the meta block
    model = ensemble = method = ""
    if !isempty(rest)
        lc = leading_call(rest)
        lc === nothing && fail(src, ": the title has no model call: ", repr(rest))
        model, after = lc
        em = match(ENSEMBLE_RE, after)
        em === nothing && fail(src, ": no ensemble after the model call: ", repr(after))
        ensemble, method = String(em[1]), em[2] === nothing ? "" : String(em[2])
    elseif haskey(NO_MODEL, src)
        model, ensemble, method, note = NO_MODEL[src]
        push!(comments, note)
    end
    model, ensemble, method = agree(src, "model", model, meta), agree(src, "ensemble", ensemble, meta),
        agree(src, "method", method, meta)
    isempty(model) && fail(src, ": no model (title or meta)")
    sys = system_of(model, ensemble)
    if sys === nothing
        push!(EXCLUDED, (src, EXCLUDED_MODELS[parse_call(model)[1]]))
        return Run[]
    end

    stem = splitext(basename(path))[1]
    cm = match(CASE_RE, stem)
    case = cm === nothing ? "" : String(cm[1])
    if haskey(meta, "case")
        isempty(case) || meta["case"] == case || fail(src, ": meta case ", meta["case"], " ≠ file name case ", case)
        case = string(meta["case"])
    end

    ekind, edesc = error_kind(src, label, method, meta, comments, !isempty(ecol))
    referr = Dict(String(b) => Float64.(e) for (b, e) in get(full, "reference_errors", Dict()))
    rekind = isempty(referr) ? "none" : reference_error_kind(src, reflabel)
    precision = if haskey(meta, "resolution")
        meta["resolution"] == 1.0e-8 || fail(src, ": unexpected resolution ", meta["resolution"])
        "8 decimals (imported from $(get(meta, "source", "?")))"
    else
        hasfull ? "full float64" : "8 decimals (printed)"
    end

    betas, beta_source = reconstruct_betas(src, printed[1], meta)
    for (β, T) in zip(betas, printed[2])
        close_to(1 / β, T; atol = 5.0e-5 + 1.0e-12) || fail(src, ": printed T = ", T, " is not 1/β for β = ", β)
    end

    refdesc = if isempty(reflabel)
        ""
    elseif haskey(REFERENCE_NOTES, src)
        REFERENCE_NOTES[src]
    else
        labeldesc(reflabel) * (haskey(meta, "reference_source") ? " ($(meta["reference_source"]))" : "")
    end
    r = newrun(collection, stem, src; kind = "record",
        description = labeldesc(label) * (isempty(reflabel) ? "" : "; reference: " * refdesc))
    add!(r, "beta", betas, "inverse temperature β (k_B = 1); full values from: " * beta_source, "beta")
    add!(r, "T", 1 ./ betas, "temperature T = 1/β", "T")
    for b in bases
        add!(r, b, column("values", b, vcol[b]), describe_base(b) * "; " * labeldesc(label), cols[vcol[b]])
        haskey(ecol, b) && add!(r, b * "_err", column("errors", b, ecol[b]),
            "error bar of $b ($ekind; see the run attribute error_description)", cols[ecol[b]])
        haskey(rcol, b) && add!(r, b * "_ref", column("reference", b, rcol[b]),
            describe_base(b) * "; reference: " * refdesc, cols[rcol[b]])
        haskey(referr, b) && add!(r, b * "_ref_err", referr[b],
            "error bar of $(b)_ref ($rekind; from the `# data` block)", "")
    end
    a = r.attrs
    a["title"], a["header"], a["comments"], a["columns_original"] = uncomment(lines[1]), uncomment(lines[h]), comments, cols
    a["label"], a["reference_label"], a["reference_description"] = label, reflabel, refdesc
    a["model"], a["ensemble"], a["method"], a["case"] = model, ensemble, method, case
    a["error_kind"], a["error_description"], a["reference_error_kind"] = ekind, edesc, rekind
    a["precision"], a["beta_source"], a["meta_toml"] = precision, beta_source, meta_toml
    r.meta = meta
    r.dupkey = (raw[1], [(b, raw[vcol[b]], haskey(ecol, b) ? raw[ecol[b]] : String[]) for b in bases])
    r.system = register_system!(sys...)
    return [r]
end

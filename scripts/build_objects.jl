# From names to objects: lattices, models, ensembles, evolvers and methods given by name in a
# TOML file or on the command line, with keyword pass-through. Nothing here knows a specific
# method, model or lattice, so new ones (and new keywords) work without changing this file.
#
# A lattice, model, ensemble or method can be given in two equivalent forms:
#
#     lattice = "Cylinder(4, 3; periodic_y = true)"     a constructor call (literals only)
#
#     [lattice]                                         a table: `type` plus arguments by name
#     type = "Cylinder"                                 (positional arguments either by their
#     Lx = 4                                             names, as here, or as `args = [4, 3]`)
#     Ly = 3
#
# Values of keywords are converted by `config_value`:
#     "TDVP"                           →  TDVP()
#     "TDVP(krylovdim = 3)"            →  TDVP(krylovdim = 3)
#     {type = "TDVP", krylovdim = 3}   →  TDVP(krylovdim = 3)
#     ":auto"                          →  :auto
#     "nothing"                        →  nothing
#     other strings, numbers, booleans, arrays: unchanged
#
# Strings are never `eval`uated: `interpret` walks the parsed expression and only accepts
# literals, vectors and calls of names defined in FiniteTemperatureMPS.

const FTMPS = FiniteTemperatureMPS

_public_names() = filter(s -> !startswith(string(s), r"[_#@]"), names(FTMPS; all = true))

# Only types defined in FiniteTemperatureMPS qualify (not functions, not names from Base such
# as `rm`), so a configuration value can construct objects but never run arbitrary code.
_owned(b) = b isa Type && parentmodule(Base.unwrap_unionall(b)) === FTMPS
_owned(s::Symbol) = isdefined(FTMPS, s) && _owned(getfield(FTMPS, s))
_matches(b, supertype) = _owned(b) && b <: supertype

"""
    lookup(name; supertype = Any, what = "name")

The type called `name` in FiniteTemperatureMPS: exact match first, then a unique
case-insensitive match (`"tdvp"` → `TDVP`). With `supertype`, only subtypes of it qualify."""
function lookup(name::AbstractString; supertype = Any, what = "name")
    sym = Symbol(name)
    if isdefined(FTMPS, sym) && _matches(getfield(FTMPS, sym), supertype)
        return getfield(FTMPS, sym)
    end
    cands = [s for s in _public_names() if lowercase(string(s)) == lowercase(name) &&
                 _matches(getfield(FTMPS, s), supertype)]
    length(cands) == 1 && return getfield(FTMPS, only(cands))
    known = supertype === Any ? "" : "; known: " * join(available(supertype), ", ")
    throw(ArgumentError("unknown $what \"$name\"$known"))
end

"""    available(supertype) -> Vector{String}

Exported concrete (or parametric) subtypes of `supertype`, e.g. `available(ThermalMethod)`."""
available(supertype) =
    sort!([string(s) for s in names(FTMPS) if (b = getfield(FTMPS, s)) isa Type && b <: supertype &&
               !isabstracttype(Base.unwrap_unionall(b))])

"""    method_types() -> Vector{Type}

All exported concrete `ThermalMethod` types (ExactDiag, Purification, METTS, …)."""
method_types() = [getfield(FTMPS, Symbol(s)) for s in available(ThermalMethod)]

"""
    find_method(name) -> Type

A method by type name (`"Purification"`, `"purification"`) or by its `method_label`
(`"ED"`, `"purif"`, `"metts"`)."""
function find_method(name::AbstractString)
    for T in method_types()
        lowercase(string(nameof(T))) == lowercase(name) && return T
    end
    for T in method_types()
        label = try
            method_label(T())
        catch
            nothing
        end
        label !== nothing && lowercase(label) == lowercase(name) && return T
    end
    throw(ArgumentError("unknown method \"$name\"; known: " * join(available(ThermalMethod), ", ")))
end

# ---------------------------------------------------------------------------------------------
# Values

"""    config_value(x)

Convert a TOML value to the Julia value passed as a keyword (see the top of this file)."""
config_value(x) = x
config_value(x::AbstractVector) = _narrow(Any[config_value(v) for v in x])
config_value(x::AbstractDict) =
    haskey(x, "type") ? build(x) : Dict{String, Any}(k => config_value(v) for (k, v) in x)
function config_value(s::AbstractString)
    s == "nothing" && return nothing
    occursin(r"^:[A-Za-z_]\w*$", s) && return Symbol(s[2:end])
    ex = try
        Meta.parse(s)
    catch
        return String(s)
    end
    if ex isa Symbol && _owned(ex)
        return getfield(FTMPS, ex)()                                    # "TDVP" → TDVP()
    elseif ex isa Expr && ex.head === :call && ex.args[1] isa Symbol && _owned(ex.args[1])
        return interpret(ex)                                            # "TDVP(krylovdim = 3)"
    end
    return String(s)
end

# [1, 2.5] → Vector{Float64}, ["a", "b"] → Vector{String}, mixed → Vector{Any}
function _narrow(v::Vector{Any})
    isempty(v) && return v
    all(x -> x isa Integer && !(x isa Bool), v) && return Int[x for x in v]
    all(x -> x isa Real && !(x isa Bool), v) && return Float64[x for x in v]
    return identity.(v)
end

"""    cli_value(s) -> value

A `key=value` command-line value: parsed as a TOML value (`0.1`, `[1, 2]`, `"x"`,
`{type = "TDVP"}`), otherwise kept as a string (`TDVP`, `TDVP(krylovdim=3)`)."""
function cli_value(s::AbstractString)
    v = try
        TOML.parse("v = " * s)["v"]
    catch
        String(s)
    end
    return config_value(v)
end

# ---------------------------------------------------------------------------------------------
# Expressions such as "Cylinder(4, 3; periodic_y = false)" or "Heisenberg(Chain(12); J2 = 0.5)"

"""    interpret(ex)

Value of a parsed constructor expression. Accepts numbers, strings, booleans, `nothing`,
`:symbols`, `1//2`, `-x`, vectors, tuples and calls `Name(args...; kwargs...)` of names defined
in FiniteTemperatureMPS (a bare type name `TDVP` means `TDVP()`). Everything else is an
error."""
interpret(x::Union{Number, AbstractString}) = x
interpret(x::QuoteNode) = x.value
function interpret(s::Symbol)
    s === :nothing && return nothing
    s in (:Inf, :NaN) && return getfield(Base, s)
    s in (:π, :pi) && return float(π)
    return lookup(string(s))()
end
function interpret(ex::Expr)
    if ex.head === :call
        f, args = ex.args[1], ex.args[2:end]
        f === :// && length(args) == 2 && return interpret(args[1]) // interpret(args[2])
        f === :- && length(args) == 1 && return -interpret(args[1])
        f isa Symbol || throw(ArgumentError("unsupported call $(ex)"))
        return construct(lookup(string(f)), _call_args(ex)...)
    elseif ex.head === :vect
        return _narrow(Any[interpret(a) for a in ex.args])
    elseif ex.head === :tuple
        return Tuple(interpret(a) for a in ex.args)
    end
    throw(ArgumentError("unsupported expression `$(ex)`: use literals and constructor calls"))
end
# positional and keyword arguments of a call expression, interpreted
function _call_args(ex::Expr)
    pos, kws = Any[], Pair{Symbol, Any}[]
    for a in ex.args[2:end]
        if a isa Expr && a.head === :parameters
            append!(kws, _kwpair.(a.args))
        elseif a isa Expr && a.head === :kw
            push!(kws, _kwpair(a))
        else
            push!(pos, interpret(a))
        end
    end
    return pos, kws
end
_kwpair(a::Expr) = a.head === :kw ? (Symbol(a.args[1]) => interpret(a.args[2])) :
    throw(ArgumentError("unsupported keyword argument `$(a)`"))
_kwpair(a) = throw(ArgumentError("unsupported keyword argument `$(a)`"))

# ---------------------------------------------------------------------------------------------
# Constructing objects

"""
    construct(T, positional, keywords)

`T(positional...; keywords...)`. If that has no method, keywords named like positional
arguments of a constructor (`Cylinder(Lx, Ly)` from `Lx = 4, Ly = 3`) are moved to positions."""
function construct(T, pos::AbstractVector, kws::AbstractVector{<:Pair{Symbol}})
    try
        return T(pos...; kws...)
    catch e
        e isa MethodError && (e.f === T || e.f === Core.kwcall) || rethrow()
        moved = _positional_by_name(T, pos, kws)
        moved === nothing || return T(moved[1]...; moved[2]...)
        throw(ArgumentError("cannot construct $(T)(" * join(repr.(pos), ", ") * "; " *
            join(("$k = $(repr(v))" for (k, v) in kws), ", ") * "): " * sprint(showerror, e)))
    end
end

function _positional_by_name(T, pos, kws)
    given = Dict(kws)
    for m in sort(collect(methods(T)); by = m -> m.nargs)
        argnames = Base.method_argnames(m)[2:end]
        length(argnames) > length(pos) || continue
        rest = argnames[(length(pos) + 1):end]
        all(n -> haskey(given, n), rest) || continue
        positional = Any[pos...; [given[n] for n in rest]...]
        return (positional, [k => v for (k, v) in kws if !(k in rest)])
    end
    return nothing
end

"""
    build(spec; supertype = Any, what = "object", prepend = ())

An object from a constructor string (`"Cylinder(4, 3)"`, or just a name: `"GrandCanonical"`)
or a table (`Dict` with `type`, optional `args`, other keys = arguments by name). `prepend` is
put before the positional arguments (the lattice of a model)."""
function build(spec::AbstractString; supertype = Any, what = "object", prepend = ())
    ex = Meta.parse(spec)
    obj = if ex isa Symbol
        construct(lookup(spec; supertype, what), Any[prepend...], Pair{Symbol, Any}[])
    elseif ex isa Expr && ex.head === :call && ex.args[1] isa Symbol
        pos, kws = _call_args(ex)
        construct(lookup(string(ex.args[1]); supertype, what), Any[prepend...; pos...], kws)
    else
        throw(ArgumentError("cannot read the $what `$spec`"))
    end
    return _check(obj, supertype, what, spec)
end
function build(spec::AbstractDict; supertype = Any, what = "object", prepend = ())
    d = Dict{String, Any}(spec)
    haskey(d, "type") || throw(ArgumentError("the $what table needs a `type` entry: $spec"))
    T = lookup(string(pop!(d, "type")); supertype, what)
    pos = Any[prepend...; config_value.(pop!(d, "args", Any[]))...]
    return _check(construct(T, pos, _config_keywords(d)), supertype, what, spec)
end

# The entries of a table as keyword arguments (sorted by name, values through `config_value`).
_config_keywords(d) =
    Pair{Symbol, Any}[Symbol(k) => config_value(v) for (k, v) in sort!(collect(d); by = first)]

function _check(obj, supertype, what, spec)
    obj isa supertype ||
        throw(ArgumentError("the $what `$spec` is a $(typeof(obj)), not a $supertype"))
    return obj
end

"""    make_lattice(spec) -> AbstractLattice"""
make_lattice(spec) = build(spec; supertype = AbstractLattice, what = "lattice")

"""    make_model(spec, lattice = nothing) -> AbstractModel

With a lattice, it is the first argument: `make_model("Heisenberg(J2 = 0.5)", Chain(12))`."""
function make_model(spec, lattice = nothing)
    prepend = lattice === nothing ? () : (lattice,)
    return build(spec; supertype = AbstractModel, what = "model", prepend)
end

"""    make_ensemble(spec) -> AbstractEnsemble

`nothing` or an empty table → `GrandCanonical()`; a table without `type` (`{Sz = 0}`) →
`Canonical(Sz = 0)`; otherwise as `build` (`"Canonical(Nup = 4, Ndn = 4)"`)."""
function make_ensemble(spec)
    spec === nothing && return GrandCanonical()
    if spec isa AbstractDict && !haskey(spec, "type")
        isempty(spec) && return GrandCanonical()
        return Canonical(; (Symbol(k) => v for (k, v) in spec)...)
    end
    return build(spec; supertype = AbstractEnsemble, what = "ensemble")
end

"""    make_method(name, params = Dict()) -> ThermalMethod

`find_method(name)` constructed with the keywords `params` (values through `config_value`)."""
function make_method(name::AbstractString, params::AbstractDict = Dict{String, Any}())
    return construct(find_method(name), Any[], _config_keywords(params))
end

"""
    parse_betas(spec) -> Vector{Float64}

- `[0.5, 1, 2]` or `"0.5, 1, 2"`;
- `{start = 0.25, stop = 8, length = 6, spacing = "log"}` (`"linear"` is the default);
- `{values = [...]}`."""
function parse_betas(spec)
    b = if spec isa AbstractString
        parse.(Float64, split(spec, r"[,\s]+"; keepempty = false))
    elseif spec isa AbstractVector
        Float64.(spec)
    elseif spec isa AbstractDict && haskey(spec, "values")
        Float64.(spec["values"])
    elseif spec isa AbstractDict
        a, z, n = Float64(spec["start"]), Float64(spec["stop"]), Int(spec["length"])
        sp = get(spec, "spacing", "linear")
        sp == "log" ? round.(exp.(range(log(a), log(z); length = n)); sigdigits = 12) :
            sp == "linear" ? collect(range(a, z; length = n)) :
            throw(ArgumentError("spacing must be \"log\" or \"linear\", got \"$sp\""))
    else
        throw(ArgumentError("cannot read betas from $(repr(spec))"))
    end
    return check_betas(b)
end

"""
    check_commensurate(betas, dbeta) -> Bool

Warn if a β of the grid is not reached in whole steps of `dbeta`. The methods then shorten the
steps to land on that β (core `beta_schedule`: `ceil(Δβ/dbeta)` equal steps), so the steps of a
`dbeta` scan do not halve exactly there and the step error does not fall by `2^order`: dβ² fits
and `richardson` are biased (core `richardson` warns too, after the runs). Example: β = 0.25
takes 2 steps of 0.125 with `dbeta = 0.2` and 3 steps of 0.0833 with `dbeta = 0.1`: the step
error falls by `(0.125/0.0833)² = 2.25`, not 4."""
function check_commensurate(betas, dbeta)
    Δ = diff(vcat(0.0, collect(float.(betas))))
    bad = [β for (β, d) in zip(betas, Δ) if abs(d / dbeta - round(d / dbeta)) > 1.0e-9]
    isempty(bad) || @warn "β = $(join(bad, ", ")) not reached in whole steps of dbeta = $dbeta: " *
        "the steps are shortened there, so the step error does not scale as dbeta² between runs " *
        "(dbeta scans, Richardson); use β steps that are multiples of the largest dbeta"
    return isempty(bad)
end

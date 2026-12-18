# Cost of one imaginary-time step for the three evolvers TEBD(), TDVP() and SwapTEBD() on
# cylinders of growing width, at fixed bond dimension χ.
#
#     cd finite_temperature
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. experiments/2d/evolver_cost.jl heisenberg ancilla 2,3,4,5,6 64,128,256
#
# Arguments: model (heisenberg | spinless), layout (ancilla | physical), list of Ly, list of χ,
# optional time budget in s (default 1100) and optional list of evolvers (default
# SwapTEBD,TDVP,TDVP_noexp,TEBD).
# Output (appended): experiments/2d/data/evolver_cost_<model>_<layout>.dat, one line per
# (evolver, Ly, χ).
#
# What is measured. The state is a random QN-conserving MPS whose bonds are saturated at χ (a
# random state has a flat Schmidt spectrum, so the truncation keeps exactly χ states and every
# step does the full work of a step at bond dimension χ). One untimed step is followed by
# `NTIMED` timed steps; we record the mean wall time per step, the memory allocated per step
# (`@timed` bytes; a proxy for the memory traffic, not the peak memory) and, for SwapTEBD, the
# number of swap gates per step, and the time to build the propagator (`t_prop`: Trotter gates
# for TEBD/SwapTEBD, the MPO for TDVP). The step size τ = 0.05 (dβ = 0.1 for a purification) does
# not matter for the cost. TEBD() is skipped when its gate windows exceed `TEBD_MAXWINDOW` MPS
# sites (default 7; environment variable FTMPS_TEBD_MAXWINDOW). The window of a bond of range r
# is r + 1 sites (2r + 1 with ancillas), and its gate is a d^w × d^w matrix with up to C(2w, w) QN
# blocks; `t_prop` includes the compilation for a new window size (tebd_gate_cost.jl separates
# the two). An evolver is not run at larger χ once one step took longer than `MAXSTEP` s, and the
# run stops after `BUDGET` s (optional 5th argument).

using FiniteTemperatureMPS
using ITensors, ITensorMPS, Printf, Random
ITensors.disable_warn_order()       # the TEBD gates of wide windows have ≥ 14 indices

const NTIMED = 2
const TEBD_MAXWINDOW = parse(Int, get(ENV, "FTMPS_TEBD_MAXWINDOW", "7"))
const MAXSTEP = 90.0
const LX = 4
const T_START = time()

model_name = length(ARGS) ≥ 1 ? ARGS[1] : "heisenberg"
layout_name = length(ARGS) ≥ 2 ? ARGS[2] : "ancilla"
Lys = length(ARGS) ≥ 3 ? parse.(Int, split(ARGS[3], ",")) : [2, 3, 4]
chis = length(ARGS) ≥ 4 ? parse.(Int, split(ARGS[4], ",")) : [64, 128]
const BUDGET = length(ARGS) ≥ 5 ? parse(Float64, ARGS[5]) : 1100.0
selected = length(ARGS) ≥ 6 ? split(ARGS[6], ",") : ["SwapTEBD", "TDVP", "TDVP_noexp", "TEBD"]

function make_model(name, lat)
    name == "heisenberg" && return Heisenberg(lat), ["Sz"], ["Up", "Dn"]
    name == "spinless" && return SpinlessFermions(lat; V = 1.0), ["N"], ["Emp", "Occ"]
    error("unknown model $name")
end

# MPS-site range of the longest Hamiltonian term in the chosen layout.
function window(model, smap)
    r = 0
    for t in hamiltonian_terms(model)
        js = [smap(j) for (_, j) in t.ops]
        r = max(r, maximum(js) - minimum(js))
    end
    return r + 1
end

function random_saturated_mps(sites, states, chi; seed = 1)
    Random.seed!(seed)
    return random_mps(sites, states; linkdims = chi)
end

function time_steps(prop, psi, chi)
    psi, _, _ = evolve_step(prop, psi; cutoff = 1.0e-14, maxdim = chi)   # untimed
    ts, bytes, nsw, chis = 0.0, 0.0, 0, Int[]
    for _ in 1:NTIMED
        st = @timed evolve_step(prop, psi; cutoff = 1.0e-14, maxdim = chi)
        psi, _, info = st.value
        ts += st.time
        bytes += st.bytes
        nsw += hasproperty(info, :nswaps) ? info.nswaps : 0
        push!(chis, maxlinkdim(psi))
    end
    return ts / NTIMED, bytes / NTIMED, nsw ÷ NTIMED, maximum(chis)
end

mkpath(joinpath(@__DIR__, "data"))
outfile = joinpath(@__DIR__, "data", "evolver_cost_$(model_name)_$(layout_name).dat")
newfile = !isfile(outfile)
io = open(outfile, "a")                     # appended, so that runs can be split by Ly
if newfile
    println(io, "# evolver cost per imaginary-time step; model=$model_name layout=$layout_name Lx=$LX ",
        "tau=0.05 cutoff=1e-14 random saturated QN MPS; ntimed=$NTIMED; host threads: BLAS=2 julia=1")
    println(io, "# evolver Ly N nmps window chi chi_reached t_step[s] alloc_step[GB] nswaps t_prop[s]")
end
flush(io)

evolvers = [("SwapTEBD", SwapTEBD()), ("TDVP", TDVP()), ("TDVP_noexp", TDVP(expand = false)), ("TEBD", TEBD())]
filter!(e -> e[1] in selected, evolvers)

# compile everything on a small system first
let
    model, cons, st = make_model(model_name, Cylinder(2, 2))
    layout = layout_name == "ancilla" ? AncillaLayout() : PhysicalLayout()
    sites = make_sites(sitetype(model), nsites(model), layout; conserve = cons)
    smap = sitemap(layout)
    states = [isodd(k) ? st[1] : st[2] for k in eachindex(sites)]
    for (_, ev) in evolvers
        prop = propagator(ev, hamiltonian_terms(model), sites; tau = 0.05, sitemap = smap)
        time_steps(prop, random_saturated_mps(sites, states, 8), 8)
    end
end

for Ly in Lys
    lat = Cylinder(LX, Ly)
    model, cons, st = make_model(model_name, lat)
    layout = layout_name == "ancilla" ? AncillaLayout() : PhysicalLayout()
    N = nsites(model)
    sites = make_sites(sitetype(model), N, layout; conserve = cons)
    smap = sitemap(layout)
    w = window(model, smap)
    # Sz = 0 / half filling in both layouts (alternating states)
    states = [isodd(k) ? st[1] : st[2] for k in eachindex(sites)]
    for (ename, ev) in evolvers
        if ename == "TEBD" && w > TEBD_MAXWINDOW
            @printf("%-10s Ly=%d: skipped (window %d MPS sites)\n", ename, Ly, w)
            flush(stdout)
            continue
        end
        tprop = @elapsed prop = propagator(ev, hamiltonian_terms(model), sites; tau = 0.05, sitemap = smap)
        for chi in chis
            if time() - T_START > BUDGET
                println("time budget exhausted")
                break
            end
            psi = random_saturated_mps(sites, states, chi)
            t, b, nsw, chir = time_steps(prop, psi, chi)
            @printf(io, "%-10s %2d %3d %3d %3d %4d %4d %10.4f %9.4f %6d %8.2f\n", ename, Ly, N, length(sites), w, chi,
                chir, t, b / 2^30, nsw, tprop)
            flush(io)
            @printf("%-10s Ly=%d χ=%d (reached %d): %.3f s/step, %.3f GB/step, %d swaps, propagator %.2f s\n", ename,
                Ly, chi, chir, t, b / 2^30, nsw, tprop)
            flush(stdout)
            t > MAXSTEP && break
        end
    end
end
close(io)
println("wrote ", outfile)

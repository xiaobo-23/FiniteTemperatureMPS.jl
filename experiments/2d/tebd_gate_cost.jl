# Cost of the window gates of core `TEBD()` on cylinders, and the cost of one step of the three
# evolvers in the physical layout (the METTS case).
#
#     cd finite_temperature
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. experiments/2d/tebd_gate_cost.jl > experiments/2d/data/tebd_gate_cost.out
#
# Model: Heisenberg on Cylinder(4, Ly), Sz conserved. A bond of range r needs a `TEBD()` gate on
# a window of w = r + 1 MPS sites (physical layout) or 2r + 1 (ancilla layout), i.e. a QN
# operator with up to C(2w, w) blocks (252, 924, 3432, 48620 for w = 5, 6, 7, 9).
#
# What is printed:
# - the time to build the gates (`propagator(TEBD(), …)`), twice per case: the first call of a
#   new window size includes the compilation of the block-sparse code for that number of indices
#   (≈ 30–100 s), the second is the actual cost;
# - the largest number of blocks of a gate and the number of gates;
# - physical layout only: the time of one step at χ = 64 and 128 for `TEBD()`, `SwapTEBD()` and
#   `TDVP()` on the same random QN MPS (saturated at χ; one untimed warm-up step first).
#
# The cases run in order of growing cost; the last one (ancilla layout, Ly = 4, w = 9) may not
# finish within a 20-minute budget.

using FiniteTemperatureMPS, ITensors, ITensorMPS, Printf, Random
ITensors.disable_warn_order()

function setup(Ly, layout)
    model = Heisenberg(Cylinder(4, Ly))
    sites = make_sites(sitetype(model), nsites(model), layout; conserve = ["Sz"])
    return hamiltonian_terms(model), sites, sitemap(layout)
end

function build(ev, terms, sites, smap)
    t = @elapsed prop = propagator(ev, terms, sites; tau = 0.05, sitemap = smap)
    return t, prop
end

function step_time(prop, sites, χ)
    Random.seed!(1)
    states = [isodd(k) ? "Up" : "Dn" for k in eachindex(sites)]
    psi = random_mps(sites, states; linkdims = χ)
    psi, _, _ = evolve_step(prop, psi; cutoff = 1e-14, maxdim = χ)     # warm-up (compilation)
    return @elapsed evolve_step(prop, psi; cutoff = 1e-14, maxdim = χ)
end

# (Ly, layout, label, number of builds)
cases = ((2, AncillaLayout(), "ancilla", 2), (3, AncillaLayout(), "ancilla", 2), (4, PhysicalLayout(), "physical", 2),
    (5, PhysicalLayout(), "physical", 2), (6, PhysicalLayout(), "physical", 2), (4, AncillaLayout(), "ancilla", 1))
for (Ly, lay, name, reps) in cases
    terms, sites, smap = setup(Ly, lay)
    local prop
    for rep in 1:reps
        @printf("Ly=%d %-8s rep %d: building TEBD gates (window %d MPS sites) ...\n", Ly, name, rep,
            lay isa AncillaLayout ? 2Ly + 1 : Ly + 1)
        flush(stdout)
        t, prop = build(TEBD(), terms, sites, smap)
        nb = maximum(nnzblocks(g) for g in prop.gates)
        @printf("Ly=%d %-8s build %8.2f s (rep %d)  max blocks/gate %7d  gates %d\n", Ly, name, t, rep, nb, length(prop.gates))
        flush(stdout)
    end
    lay isa PhysicalLayout || continue
    for χ in (64, 128)
        ts = step_time(prop, sites, χ)
        _, psw = build(SwapTEBD(), terms, sites, smap)
        tsw = step_time(psw, sites, χ)
        _, ptd = build(TDVP(), terms, sites, smap)
        ttd = step_time(ptd, sites, χ)
        @printf("Ly=%d %-8s χ=%d step: TEBD %.2f s  SwapTEBD %.2f s  TDVP %.2f s\n", Ly, name, χ, ts, tsw, ttd)
        flush(stdout)
    end
end

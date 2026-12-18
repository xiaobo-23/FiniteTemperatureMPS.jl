# Exact reference thermodynamics for the width-scaling study (experiments/2d/width_scaling.jl).
#
#     cd finite_temperature
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. experiments/2d/ed_reference.jl heisenberg 2,3,4
#     … ed_reference.jl freefermion 2,3,4,5,6
#     … ed_reference.jl heisenberg 5 ftlm 20 100 4
#
# Writes experiments/2d/data/ref_<model>_Lx4_Ly<Ly>.dat with columns `beta e c s` (energy,
# specific heat and entropy per site) on the grid β = 0.05, 0.10, …, 6.
#
# - heisenberg: full ED of the grand-canonical spectrum. Only eigenvalues are needed for E, C and
#   S, so each Sz block is diagonalized with `eigvals!` (≈ 3× faster than with eigenvectors).
#   Cylinder(4, 4) has blocks up to C(16, 8) = 12 870 states: ≈ 1.3 GB and a few minutes.
# - heisenberg … ftlm [R M K]: beyond full ED (Ly ≥ 5), the finite-temperature Lanczos method of
#   src/ed/ftlm.jl (`FTLM(nvectors = R, krylovdim = M, nexact = K)`, all Sz blocks). Writes
#   ref_<model>_ftlm_Lx4_Ly<Ly>.dat, with three more columns `de dc ds`, the statistical errors
#   (one standard error). Cylinder(4, 5), 2^20 states: R = 20, M = 100, K = 4 take 2.5 min and
#   1.3 GB; Cylinder(4, 6), 2^24 states: R = 6, M = 50, K = 2 take 13 min and up to 5.5 GB. Both
#   settings agree with full ED at Ly = 4 within 1.5σ.
# - freefermion: SpinlessFermions(V = 0) from the single-particle spectrum, any width
#   (`free_fermion_thermodynamics` of the package).

using FiniteTemperatureMPS
using LinearAlgebra, Printf

const LX = 4
const BETAS = collect(0.05:0.05:6.0)

model_name = length(ARGS) ≥ 1 ? ARGS[1] : "heisenberg"
Lys = length(ARGS) ≥ 2 ? parse.(Int, split(ARGS[2], ",")) : [2, 3]
use_ftlm = length(ARGS) ≥ 3 && ARGS[3] == "ftlm"
ftlm_args = parse.(Int, ARGS[4:end])                       # R, M, K (optional)

# E, C, S per site from the full spectrum (all blocks), shifted by the ground-state energy.
function spectrum_thermo(E::Vector{Float64}, betas, N)
    E0 = minimum(E)
    rows = NTuple{4, Float64}[]
    for β in betas
        w = exp.(-β .* (E .- E0))
        Z = sum(w)
        e1 = sum(w .* E) / Z
        e2 = sum(w .* E .^ 2) / Z
        lnZ = log(Z) - β * E0
        push!(rows, (β, e1 / N, β^2 * (e2 - e1^2) / N, (lnZ + β * e1) / N))
    end
    return rows
end

mkpath(joinpath(@__DIR__, "data"))
for Ly in Lys
    lat = Cylinder(LX, Ly)
    t0 = time()
    errs = nothing
    if model_name == "heisenberg" && use_ftlm
        model = Heisenberg(lat)
        R, M, K = length(ftlm_args) ≥ 3 ? ftlm_args[1:3] : (20, 100, 4)
        td = simulate(FTLM(nvectors = R, krylovdim = M, nexact = K, seed = 2026, verbose = true), model, BETAS;
            ensemble = GrandCanonical(), observables = Observable[])
        cols = ("energy", "specific_heat", "entropy")
        rows = [(β, (td[c][k] for c in cols)...) for (k, β) in enumerate(BETAS)]
        errs = [Tuple(errorbars(td, c)[k] for c in cols) for k in eachindex(BETAS)]
        note = "FTLM (R = $R, M = $M, nexact = $K; seed 2026), $(td.meta["nstates"]) states; columns de dc ds = standard errors"
    elseif model_name == "heisenberg"
        model = Heisenberg(lat)
        terms = hamiltonian_terms(model)
        E = Float64[]
        for b in ed_blocks(model, GrandCanonical())
            H = Matrix(real(operator_matrix(terms, b; strict = true)))
            append!(E, eigvals!(Symmetric(H)))
            H = nothing
            GC.gc()
        end
        rows = spectrum_thermo(E, BETAS, nsites(model))
        note = "full ED, $(length(E)) states"
    elseif model_name == "freefermion"
        model = SpinlessFermions(lat)
        td = free_fermion_thermodynamics(model, BETAS)
        rows = [(β, td["energy"][k], td["specific_heat"][k], td["entropy"][k]) for (k, β) in enumerate(BETAS)]
        note = "single-particle spectrum"
    else
        error("unknown model $model_name")
    end
    file = joinpath(@__DIR__, "data", "ref_$(model_name)$(errs === nothing ? "" : "_ftlm")_Lx$(LX)_Ly$(Ly).dat")
    open(file, "w") do io
        println(io, "# $(errs === nothing ? "exact " : "")reference: $(describe(model)) on $(describe(lat)); $note; per site")
        println(io, errs === nothing ? "# beta e c s" : "# beta e c s de dc ds")
        for (k, r) in enumerate(rows)
            @printf(io, "%.2f %.12f %.12f %.12f", r...)
            errs === nothing || @printf(io, " %.3e %.3e %.3e", errs[k]...)
            println(io)
        end
    end
    @printf("%s Ly=%d: %s (%.1f s) → %s\n", model_name, Ly, note, time() - t0, file)
    flush(stdout)
end

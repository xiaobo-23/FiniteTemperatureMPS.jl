# Width scaling of purification on cylinders: how the bond dimension χ needed for a given
# accuracy, the truncation error at fixed χ, the entanglement and the cost grow with the width Ly.
#
#     cd finite_temperature
#     OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
#         julia --project=. experiments/2d/width_scaling.jl heisenberg 2,3,4 32,64,128,256
#
# Arguments: model (heisenberg | freefermion), list of Ly, list of χ, optional evolver
# (swaptebd | tdvp | tebd, default swaptebd), dβ (default 0.1) and largest β (default 4).
# Systems: Heisenberg (J = 1) and spinless free fermions (t = 1, μ = 0, V = 0) on
# Cylinder(4, Ly) (Ly = 2 is a ladder; Ly ≥ 3 periodic in y), grand canonical, with the U(1)
# charge of the purification conserved (Sz or N). Purification with the loop of
# purification_loop.jl, cutoff 1e-12, maxdim χ, measured at β = 0.5, 1, 2, 3, 4.
# Output (appended): experiments/2d/data/width_<model>_<evolver>_dbeta<dβ>.dat, one line per
# (Ly, χ, β): Ly chi beta e c S_mid chi_reached sum_truncerr t_step[s] (e, c per site; S_mid is
# the entanglement entropy of the purification across the middle of the cylinder, between
# columns 2 and 3; t_step is the mean time per step of the last segment).
# A width is not run at larger χ once one run took longer than MAXRUN seconds.

using FiniteTemperatureMPS
include(joinpath(@__DIR__, "purification_loop.jl"))
using Printf

const LX = 4
const BETAS = [0.5, 1.0, 2.0, 3.0, 4.0]
const MAXRUN = 600.0

model_name = length(ARGS) ≥ 1 ? ARGS[1] : "heisenberg"
Lys = length(ARGS) ≥ 2 ? parse.(Int, split(ARGS[2], ",")) : [2, 3]
chis = length(ARGS) ≥ 3 ? parse.(Int, split(ARGS[3], ",")) : [32, 64]
ev_name = length(ARGS) ≥ 4 ? ARGS[4] : "swaptebd"
dbeta = length(ARGS) ≥ 5 ? parse(Float64, ARGS[5]) : 0.1
betamax = length(ARGS) ≥ 6 ? parse(Float64, ARGS[6]) : 4.0
betas = filter(≤(betamax), BETAS)

ev = Dict("swaptebd" => SwapTEBD(), "tdvp" => TDVP(), "tebd" => TEBD())[ev_name]

function make_model(name, lat)
    name == "heisenberg" && return Heisenberg(lat), ["Sz"]
    name == "freefermion" && return SpinlessFermions(lat), ["N"]
    error("unknown model $name")
end

mkpath(joinpath(@__DIR__, "data"))
file = joinpath(@__DIR__, "data", @sprintf("width_%s_%s_dbeta%.3f.dat", model_name, ev_name, dbeta))
newfile = !isfile(file)
io = open(file, "a")
if newfile
    println(io, "# purification width scaling: $model_name on Cylinder($LX, Ly), evolver $ev, dbeta=$dbeta, cutoff=1e-12")
    println(io, "# Ly chi beta e c S_mid chi_reached sum_truncerr t_step")
end
flush(io)

for Ly in Lys
    model, cons = make_model(model_name, Cylinder(LX, Ly))
    for chi in chis
        t0 = time()
        rows = run_purification(model, ev, betas; dbeta, maxdim = chi, conserve = cons, io = stdout,
            label = "$model_name Ly=$Ly χ=$chi")
        for r in rows
            @printf(io, "%d %d %.2f %.12f %.12f %.6f %d %.4e %.4f\n", Ly, chi, r.beta, r.energy, r.specific_heat,
                r.S_mid, r.chi, r.truncerr, r.t_step)
        end
        flush(io)
        trun = time() - t0
        @printf("# Ly=%d χ=%d done in %.1f s\n", Ly, chi, trun)
        flush(stdout)
        trun > MAXRUN && break
    end
end
close(io)

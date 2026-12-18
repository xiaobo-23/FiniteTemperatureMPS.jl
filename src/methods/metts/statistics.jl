# METTS-specific statistics on top of the core estimator `markov_estimate` (src/core/statistics.jl,
# which explains the error bars, τ_int and R̂): the specific heat from the chains of ⟨φ|H|φ⟩ and
# ⟨φ|H²|φ⟩.
#
# Like src/core/statistics.jl, this file uses only Statistics, so the two can be included on their
# own (e.g. in exact-chain studies, experiments/metts/):
#
#     using Statistics, LinearAlgebra
#     include("src/core/statistics.jl")
#     include("src/methods/metts/statistics.jl")

# Specific heat c = β²(⟨H²⟩ - ⟨H⟩²)/L from chains of h = ⟨φ|H|φ⟩ and h2 = ⟨φ|H²|φ⟩ (delta
# method). The squared mean h̄² overestimates ⟨H⟩² by Var(h̄); add its estimate, error(h)², back
# to the heat. The error is that of the linearized series u = β²(h2 - 2h̄ h)/L, which has the
# same fluctuations as c to first order.
function _specific_heat_estimate(hs, h2s, β::Real, L::Integer)
    energy = markov_estimate(hs)
    mean_h, mean_h2 = energy.value, mean(mean(c) for c in h2s)
    linearized = [β^2 / L .* (h2 .- 2 * mean_h .* h) for (h, h2) in zip(hs, h2s)]
    diagnostics = markov_estimate(linearized)
    value = β^2 / L * (mean_h2 - mean_h^2 + energy.error^2)
    return merge(diagnostics, (; value))
end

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
# method). The estimate of ⟨H⟩² by the squared mean h̄² is biased by +Var(h̄) = +error(h)², which
# is added back. The error is that of the linearized series u = β²(h2 - 2h̄ h)/L, which has the
# same fluctuations as c to first order.
function _specific_heat_estimate(hs, h2s, β::Real, L::Integer)
    eh = markov_estimate(hs)
    h̄, h2̄ = eh.value, mean(mean(c) for c in h2s)
    us = [β^2 / L .* (h2 .- 2h̄ .* h) for (h, h2) in zip(hs, h2s)]
    a = markov_estimate(us)
    value = β^2 / L * (h2̄ - h̄^2 + eh.error^2)
    return merge(a, (; value))
end

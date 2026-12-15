# XTRG and Typicality: two further finite-temperature tensor-network methods.
#
# Two methods that complement `Purification` and `METTS` (docs/other_methods.md surveys the
# finite-temperature tensor-network methods and explains this choice):
#
# * `XTRG` (xtrg.jl): exponential thermal tensor renormalization group. The thermal density
#   matrix is an MPO; ρ(τ) ≈ e^{-τH} at a tiny τ comes from a Taylor series and is squared,
#   ρ(2b) = ρ(b)†ρ(b), so β grows exponentially with the number of MPO products. It gives ln Z,
#   the entropy, the energy, the specific heat and all observables, without Trotter error, on a
#   logarithmic β grid.
# * `Typicality` (typicality.jl): thermal pure quantum states from random initial states
#   (product states or random MPS), evolved in imaginary time with the core evolvers. Independent
#   samples (no Markov chain), the whole β curve from one evolution per sample, and ln Z and the
#   entropy with statistical error bars.
#
# helpers.jl holds what both use: quantum-number checks, the sector projector as an MPO, the
# trace of a product of MPOs, and rigorous spectral bounds of H.
#
# Both methods are built on src/core/ alone (they share no code with Purification or METTS), so
# they work for every model, lattice and ensemble of the package. Private names start with `_oth_`
# (shared helpers), `_xtrg_` or `_typ_`.

export XTRG, Typicality

include("helpers.jl")
include("xtrg.jl")
include("typicality.jl")

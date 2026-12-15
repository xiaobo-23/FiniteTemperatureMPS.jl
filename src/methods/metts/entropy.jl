# Entropy from METTS energies by thermodynamic integration. Part of src/methods/metts.jl (see its
# header, section 9).

"""
    entropy_from_energy(betas, E, lnD; errors = nothing, rule = :trapezoid) -> S  or  (S, dS)

Entropy from the energy by thermodynamic integration from β = 0, where `ln Z = ln D`:

    ln Z(β) = ln D - ∫₀^β E(β') dβ',        S(β) = ln Z + βE = ln D + βE(β) - ∫₀^β E(β') dβ'.

METTS has no `ln Z` (it samples with ratios of probabilities only), so this is how to get `S` and
`ln Z` from a [`METTS`](@ref) run on a grid of β values.

- `betas`: increasing grid starting at `0`.
- `E`: energies on the grid. Use per-site `E` with `lnD = ln(D)/L` to get `S/L`. `D` is the
  dimension of the ensemble: `sector_dimension(sitetype(model), L, ensemble)` (`d^L` for
  `GrandCanonical()`).
- `rule = :trapezoid`: error ≈ `(h²/12)(E′(0) - E′(β))` for a uniform spacing `h`, with
  `E′ = dE/dβ = -C/β²` per site (`C`: specific heat per site). Example: about `-1.6e-4` at
  `h = 0.1` for the S = 1/2 Heisenberg chain, where `E′(0) = -3/16`.
- `rule = :quadratic`: piecewise quadratic interpolation through 3 neighbouring points; error
  O(h³), also on non-uniform grids.
- `errors`: standard errors of `E`, assumed independent between the β values (true for
  `simulate(METTS(…), …)`, which runs independent chains for every β). Returns `(S, dS)`, the
  errors propagated through the quadrature: `S` at large β accumulates the errors of the whole grid.

Error budget of `S(β)`, all three independent:
1. quadrature (above): decrease `h`, or compare the two rules;
2. statistical: `dS`;
3. systematic errors of `E` (time step, truncation; see [`METTS`](@ref)) are integrated as well:
   a bias `δE` that is constant in β gives `δS ≈ β δE - β δE = 0`, but a β-dependent bias does not
   cancel. Check by repeating with `dbeta/2` (same seed).

```julia
betas = 0:0.1:4
model = HeisenbergChain(L = 16)
met = simulate(METTS(), model, betas)
S, dS = entropy_from_energy(betas, met["energy"], log(2); errors = errorbars(met, "energy"))
```
"""
function entropy_from_energy(
        betas::AbstractVector{<:Real}, E::AbstractVector{<:Real}, lnD::Real;
        errors = nothing, rule::Symbol = :trapezoid
    )
    β = collect(Float64, betas)
    n = length(β)
    length(E) == n || throw(DimensionMismatch("$(length(E)) energies for $n β values"))
    n ≥ 2 && β[1] == 0 && all(>(0), diff(β)) ||
        throw(ArgumentError("betas must be increasing, start at 0 and have at least 2 points"))
    rule in (:trapezoid, :quadratic) ||
        throw(ArgumentError("rule must be :trapezoid or :quadratic, got :$rule"))
    W = _cumulative_weights(β, rule)
    S = lnD .+ β .* E .- W * E
    errors === nothing && return S
    length(errors) == n || throw(DimensionMismatch("$(length(errors)) errors for $n β values"))
    J = Diagonal(β) - W                     # S = lnD + J E
    return S, sqrt.((J .^ 2) * (collect(Float64, errors) .^ 2))
end

# W[k, m]: weight of E(β_m) in ∫₀^{β_k} E dβ.
function _cumulative_weights(β::Vector{Float64}, rule::Symbol)
    n = length(β)
    W = zeros(n, n)
    for i in 1:(n - 1)
        w = zeros(n)
        a, b = β[i], β[i + 1]
        if rule === :trapezoid || n < 3
            w[i] += (b - a) / 2
            w[i + 1] += (b - a) / 2
        else
            idx = i == 1 ? [1, 2, 3] : [i - 1, i, i + 1]
            w[idx] .+= _lagrange_weights(β[idx], a, b)
        end
        for k in (i + 1):n
            W[k, :] .+= w
        end
    end
    return W
end

# ∫ₐᵇ ℓₘ(t) dt for the Lagrange polynomials ℓₘ of the three nodes x.
function _lagrange_weights(x::AbstractVector{Float64}, a::Float64, b::Float64)
    w = zeros(3)
    for m in 1:3
        p, q = x[[k for k in 1:3 if k != m]]
        F(t) = t^3 / 3 - (p + q) * t^2 / 2 + p * q * t
        w[m] = (F(b) - F(a)) / ((x[m] - p) * (x[m] - q))
    end
    return w
end

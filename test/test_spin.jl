# Tests of the spin models in src/models/spin.jl: HeisenbergChain and TransverseFieldIsingChain.
#
# ExactDiag results of the models are compared with
# - closed-form results: two-site dimers (S = 1/2 and 1), moments of the spectrum, the XX chain
#   and the transverse-field Ising chain as free fermions, free spins, the classical Ising
#   chain, the Majumdar–Ghosh ground state, Sᶻ-sector dimensions and β = 0 within a sector;
# - internal consistency: sums over Sᶻ_tot sectors, SU(2) symmetry, thermodynamic identities.
# The MPOs of H and of the observables, on quantum-number (QN) conserving sites, are compared
# with the ED matrices.
# Conventions: spin operators S = σ/2, open chains, all columns per site (bond averages per bond).

include(joinpath(@__DIR__, "common.jl"))

const FTM = FiniteTemperatureMPS
const TOL = 1.0e-10                       # ED vs closed forms
const BETAS = [0.0, 0.3, 1.0, 2.0, 4.0, 8.0]
const MAXDEV = Dict{String, Float64}()    # largest |ED - exact| of each check, printed at the end

record!(key, dev) = (MAXDEV[key] = max(get(MAXDEV, key, 0.0), dev); dev)

"""
    deviation!(key, td, exact) -> Float64

Largest `|td[name][i] - value|` over the β values of `td` and the `name = value` entries of the
NamedTuple `exact(β)`. Logs every entry that misses `TOL` and records the result under `key`.
"""
function deviation!(key, td::ThermalData, exact)
    dev = 0.0
    for (i, β) in enumerate(td.betas), (name, v) in pairs(exact(β))
        d = abs(td[string(name)][i] - v)
        d > TOL && @error "$key: $name at β = $β" ED = td[string(name)][i] exact = v
        dev = max(dev, d)
    end
    return record!(key, dev)
end

softplus(x) = max(x, 0) + log1p(exp(-abs(x)))          # ln(1 + eˣ), no overflow
logsumexp(x) = (m = maximum(x); m + log(sum(exp.(x .- m))))
ed_levels(m, ens = GrandCanonical()) = reduce(vcat, diagonalize(m, ens).energies)

"""
    levels_thermo(E, β, L; obs...) -> NamedTuple

Per-site energy, ln Z, entropy and specific heat of the many-body levels `E` (degenerate levels
repeated), and the thermal averages of the per-level values `obs`.
"""
function levels_thermo(E, β, L; obs...)
    E0 = minimum(E)
    w = exp.(-β .* (E .- E0))
    p = w ./ sum(w)
    Eavg = dot(p, E)
    lnZ = log(sum(w)) - β * E0
    th = (energy = Eavg / L, lnZ = lnZ / L, entropy = (lnZ + β * Eavg) / L,
        specific_heat = β^2 * dot(p, (E .- Eavg) .^ 2) / L)
    return merge(th, map(v -> dot(p, v), values(obs)))
end

# Two spins 1/2, H = J (SˣSˣ + SʸSʸ + Δ SᶻSᶻ) - h (Sᶻ₁ + Sᶻ₂). With ½(S⁺S⁻ + S⁻S⁺)|↑↓⟩ = ½|↓↑⟩
# and SᶻSᶻ|↑↓⟩ = -¼|↑↓⟩ the eigenstates (independent of J, Δ, h) and energies are
#   |↑↑⟩: JΔ/4 - h,  |↓↓⟩: JΔ/4 + h,  (|↑↓⟩ + |↓↑⟩)/√2: J/2 - JΔ/4,  (|↑↓⟩ - |↓↑⟩)/√2: -J/2 - JΔ/4,
# with Sᶻ_tot = 1, -1, 0, 0;  S₁·S₂ = ¼, ¼, ¼, -¾ (triplet, singlet);  Sᶻ₁Sᶻ₂ = ¼, ¼, -¼, -¼.
# At Δ = 1: the triplet at J/4 (Zeeman split by ∓h) and the singlet at -3J/4.
# `Mz` keeps only the levels of one Sᶻ_tot sector (canonical ensemble).
function dimer_half(β; J, Delta, h, Mz = nothing)
    E = [J * Delta / 4 - h, J * Delta / 4 + h, J / 2 - J * Delta / 4, -J / 2 - J * Delta / 4]
    M = [1, -1, 0, 0]
    k = Mz === nothing ? (1:4) : findall(==(Mz), M)
    return levels_thermo(E[k], β, 2; sz = M[k] ./ 2, ss_nn = [0.25, 0.25, 0.25, -0.75][k],
        szsz_nn = [0.25, 0.25, -0.25, -0.25][k])
end

# Two spins 1 at Δ = 1: S₁·S₂ = [S(S+1) - 4]/2 = -2, -1, 1 for total spin S = 0, 1, 2, and
# H = J S₁·S₂ - h M with M = -S…S (degeneracies 1, 3, 5 at h = 0).
function dimer_one(β; J, h)
    E, ss, sz = Float64[], Float64[], Float64[]
    for S in 0:2, M in (-S):S
        e = (S * (S + 1) - 4) / 2
        push!(E, J * e - h * M)
        push!(ss, e)
        push!(sz, M / 2)
    end
    return levels_thermo(E, β, 2; sz = sz, ss_nn = ss)
end

# XX chain (Δ = 0) as free fermions. Jordan–Wigner with |↑⟩ = occupied:
#   S⁺_j = c†_j exp(iπ Σ_{k<j} n_k),   Sᶻ_j = n_j - ½,
#   S⁺_j S⁻_{j+1} = c†_j exp(-iπ n_j) c_{j+1} = c†_j (1 - 2n_j) c_{j+1} = c†_j c_{j+1}
#   (because c†_j n_j = 0),
# so, with open boundaries,
#   H = (J/2) Σ_j (c†_j c_{j+1} + c†_{j+1} c_j) - h Σ_j (n_j - ½) = Σ_k ε_k n_k + hL/2,
#   ε_k = J cos(πk/(L+1)) - h,   φ_k(x) = √(2/(L+1)) sin(πkx/(L+1)),   k = 1…L.
# The hopping amplitude is J/2 and the field is a chemical potential μ = h. The sign of the
# hopping does not change the spectrum (k → L+1-k flips the cosine), but it flips ⟨c†_j c_{j+1}⟩,
# i.e. the xy correlations. The sign of h matters: h > 0 lowers every ε_k and gives ⟨Sᶻ⟩ > 0.
# With G_ij = ⟨c†_i c_j⟩ = Σ_k φ_k(i) φ_k(j) f(ε_k), f(ε) = 1/(e^{βε} + 1), and Wick's theorem:
#   ⟨Sᶻ_j⟩ = G_jj - ½,   ⟨Sˣ_j Sˣ_{j+1} + Sʸ_j Sʸ_{j+1}⟩ = ½⟨c†_j c_{j+1} + h.c.⟩ = G_{j,j+1},
#   ⟨Sᶻ_j Sᶻ_{j+1}⟩ = (G_jj - ½)(G_{j+1,j+1} - ½) - G_{j,j+1}²,
#   ln Z = Σ_k ln(1 + e^{-βε_k}) - βhL/2,   E = Σ_k ε_k f_k + hL/2,   C = β² Σ_k ε_k² f_k (1 - f_k).
xx_energies(L; J, h) = J .* cos.(π .* (1:L) ./ (L + 1)) .- h

function xx_G(L, β; J, h)
    f = 1 ./ (exp.(β .* xx_energies(L; J, h)) .+ 1)
    φ = [sqrt(2 / (L + 1)) * sin(π * k * x / (L + 1)) for x in 1:L, k in 1:L]
    return φ * Diagonal(f) * φ'
end

function xx_exact(L, β; J, h)
    ε = xx_energies(L; J, h)
    f = 1 ./ (exp.(β .* ε) .+ 1)
    G = xx_G(L, β; J, h)
    xy = [G[j, j + 1] for j in 1:(L - 1)]
    zz = [(G[j, j] - 0.5) * (G[j + 1, j + 1] - 0.5) - G[j, j + 1]^2 for j in 1:(L - 1)]
    lnZ = sum(softplus.(-β .* ε)) - β * h * L / 2
    E = dot(ε, f) + h * L / 2
    return (energy = E / L, sz = (sum(f) - L / 2) / L, ss_nn = sum(xy .+ zz) / (L - 1),
        szsz_nn = sum(zz) / (L - 1), specific_heat = β^2 * sum(ε .^ 2 .* f .* (1 .- f)) / L,
        entropy = (lnZ + β * E) / L, lnZ = lnZ / L)
end

# All 2^L many-body levels Σ_{k occupied} ε_k + hL/2 of the XX chain, and their Sᶻ_tot = N - L/2.
function xx_levels(L; J, h)
    ε = xx_energies(L; J, h)
    occ = 0:(2^L - 1)
    E = [sum(ε[k] for k in 1:L if isodd(n >> (k - 1)); init = 0.0) + h * L / 2 for n in occ]
    return E, count_ones.(occ) .- L / 2
end

# Transverse-field Ising chain at hz = 0 as free fermions (Pfeuty 1970). With σ = 2S,
#   H = -J_P Σ_j σᶻ_j σᶻ_{j+1} - h_P Σ_j σˣ_j,   J_P = J/4,  h_P = hx/2.
# Jordan–Wigner Majoranas a_j = (∏_{k<j} σˣ_k) σᶻ_j and b_j = (∏_{k<j} σˣ_k) σʸ_j give
# σˣ_j = i a_j b_j and σᶻ_j σᶻ_{j+1} = i b_j a_{j+1}, so H = -i Σ_jk W_jk a_j b_k with the
# bidiagonal W_jj = h_P, W_{j+1,j} = -J_P. The sign of W_{j+1,j} can be gauged away
# (a_j, b_j → ±a_j, ±b_j), so we use +J_P. With the SVD W = U diag(σ) Vᵀ and the rotated
# Majoranas a' = Uᵀa, b' = Vᵀb, H = Σ_k σ_k (-i a'_k b'_k). The L commuting operators -i a'_k b'_k
# square to 1, so the 2^L levels are ±σ₁ ± σ₂ ± ⋯ ± σ_L. With open boundaries all of them are
# physical (no boundary term), and
#   ln Z = Σ_k ln(2 cosh βσ_k),   E = -Σ_k σ_k tanh βσ_k,   C = Σ_k (βσ_k)² sech²(βσ_k).
# Observables follow from Hellmann–Feynman, ∂σ_k = u_kᵀ (∂W) v_k:
#   Σ_j ⟨Sˣ_j⟩ = β⁻¹ ∂ln Z/∂hx = Σ_k tanh(βσ_k) u_kᵀ v_k / 2,
#   Σ_j ⟨Sᶻ_j Sᶻ_{j+1}⟩ = β⁻¹ ∂ln Z/∂J = Σ_k tanh(βσ_k) Σ_j u_k(j+1) v_k(j) / 4.
tfim_svd(L; J, hx) = svd(Matrix(Bidiagonal(fill(hx / 2, L), fill(J / 4, L - 1), :L)))

function tfim_exact(L, β; J, hx)
    F = tfim_svd(L; J, hx)
    σ, U, V = F.S, F.U, F.V
    x = β .* σ
    t = tanh.(x)
    lnZ = sum(abs.(x) .+ softplus.(-2 .* abs.(x)))                  # ln(2 cosh x)
    E = -dot(σ, t)
    dσ_dhx = [dot(U[:, k], V[:, k]) / 2 for k in 1:L]
    dσ_dJ = [sum(U[j + 1, k] * V[j, k] for j in 1:(L - 1)) / 4 for k in 1:L]
    return (energy = E / L, lnZ = lnZ / L, entropy = (lnZ + β * E) / L,
        specific_heat = sum(x .^ 2 .* sech.(x) .^ 2) / L, sx = dot(t, dσ_dhx) / L,
        szsz_nn = dot(t, dσ_dJ) / (L - 1), sz = 0.0)
end

# J = 0: independent spins, H₁ = -(hx Sˣ + hz Sᶻ) with levels ∓|h|/2, |h| = √(hx² + hz²).
# ⟨S⟩ = ½ tanh(β|h|/2) along h, neighbours are uncorrelated, and at hz = 0
# E/L = -(hx/2) tanh(β hx/2).
function free_spins(β; hx, hz)
    hn = hypot(hx, hz)
    x = β * hn / 2
    m = tanh(x) / 2
    lnZ = log(2cosh(x))
    return (energy = -hn * m, lnZ = lnZ, entropy = lnZ - β * hn * m, specific_heat = x^2 * sech(x)^2,
        sx = m * hx / hn, sz = m * hz / hn, szsz_nn = (m * hz / hn)^2)
end

# hx = hz = 0: the classical chain H = -(J/4) Σ_j s_j s_{j+1}, s = ±1. With open boundaries the
# bond variables b_j = s_j s_{j+1} are independent, so Z = 2 (2 cosh(βJ/4))^(L-1) =
# 2^L cosh(βJ/4)^(L-1), ⟨Sᶻ_j Sᶻ_{j+1}⟩ = ¼ tanh(βJ/4), and Var(H) = (L-1) (J/4)² sech²(βJ/4).
function classical_ising(L, β; J)
    x = β * J / 4
    lnZ = L * log(2) + (L - 1) * log(cosh(x))
    E = -(L - 1) * (J / 4) * tanh(x)
    return (energy = E / L, lnZ = lnZ / L, entropy = (lnZ + β * E) / L,
        specific_heat = (L - 1) * x^2 * sech(x)^2 / L, szsz_nn = tanh(x) / 4, sx = 0.0, sz = 0.0)
end

# Moments of the spectrum from traces of spin operators: Tr S^a = 0 and
# Tr(S^a S^b)/(2S+1) = δ_ab s², s² = S(S+1)/3 (¼ for S = 1/2, ⅔ for S = 1). Every term of H is
# traceless, so Tr H = 0 and E(β = 0) = Tr H / D = 0. In Tr H² only the squares of single bond or
# field terms survive: a product of two different terms leaves a lone spin operator on some site.
#   Tr H²/D = [(L-1) J² + (L-2) J2²] (2 + Δ²) s⁴ + L h² s²     (HeisenbergChain)
#   Tr H²/D = (L-1) J²/16 + L (hx² + hz²)/4                      (TransverseFieldIsingChain)
function moment2(m::HeisenbergChain)
    p, L = model_params(m), nsites(m)
    s2 = p.S * (p.S + 1) / 3
    return ((L - 1) * p.J^2 + (L - 2) * p.J2^2) * (2 + p.Delta^2) * s2^2 + L * p.h^2 * s2
end
function moment2(m::TransverseFieldIsingChain)
    p, L = model_params(m), nsites(m)
    return (L - 1) * p.J^2 / 16 + L * (p.hx^2 + p.hz^2) / 4
end

# β = 0 in the sector Sᶻ_tot = M (S = 1/2): the D_M = C(L, L/2 + M) states are equally likely.
# Every pair i ≠ j is equivalent, and (Σ_j Sᶻ_j)² = M² = L/4 + Σ_{i≠j} Sᶻ_i Sᶻ_j gives
# ⟨Sᶻ_i Sᶻ_j⟩ = (M² - L/4)/(L(L-1)) =: c. S⁺_i S⁻_j has no diagonal elements, so ⟨S_i·S_j⟩ = c and
#   E = Δ c [J (L-1) + J2 (L-2)] - h M,   ln Z = S = ln D_M
# (e.g. E/L = -JΔ/(4L) at M = 0, J2 = 0).
function sector_infinite_T(m::HeisenbergChain, M)
    p, L = model_params(m), nsites(m)
    c = (M^2 - L / 4) / (L * (L - 1))
    lnD = log(binomial(L, Int(L // 2 + M)))
    return (energy = (p.Delta * c * (p.J * (L - 1) + p.J2 * (L - 2)) - p.h * M) / L, sz = M / L,
        ss_nn = c, szsz_nn = c, specific_heat = 0.0, lnZ = lnD / L, entropy = lnD / L)
end

"""
Grand-canonical ED of `m` vs the sum over all Sᶻ_tot sectors M: Z = Σ_M Z_M and
⟨X⟩ = Σ_M Z_M ⟨X⟩_M / Z (e^{-βH} is block diagonal). Returns (max deviation, Σ_M dim_M)."""
function sector_sum_deviation(m, betas)
    L = nsites(m)
    Mmax = L * model_params(m).S
    gc = simulate(ExactDiag(), m, betas)
    secs = [simulate(ExactDiag(), m, betas; ensemble = Canonical(Sz = M)) for M in (-Mmax):Mmax]
    dev = 0.0
    for i in eachindex(betas)
        lnZs = [L * s["lnZ"][i] for s in secs]
        lnZ = logsumexp(lnZs)
        p = exp.(lnZs .- lnZ)
        dev = max(dev, abs(L * gc["lnZ"][i] - lnZ))
        for name in ("energy", "sz", "ss_nn", "szsz_nn")
            dev = max(dev, abs(gc[name][i] - dot(p, [s[name][i] for s in secs])))
        end
    end
    return dev, sum(s -> s.meta["nstates"], secs)
end

@testset "spin" begin
    @testset "construction and interface" begin
        m = HeisenbergChain()
        @test (nsites(m), sitetype(m), conserved_quantities(m)) == (10, "S=1/2", ["Sz"])
        @test model_params(m) == (J = 1.0, Delta = 1.0, h = 0.0, J2 = 0.0, S = 1 // 2)
        @test describe(m) == "HeisenbergChain(L=10, J=1.0, Delta=1.0, h=0.0, J2=0.0, S=1//2)"
        @test [o.name for o in default_observables(m)] == ["sz", "ss_nn", "szsz_nn"]
        @test length(hamiltonian_terms(m)) == 3 * 9                      # h = J2 = 0 add no terms
        @test length(hamiltonian_terms(HeisenbergChain(L = 6, Delta = 0, h = 0.1, J2 = 0.2))) == 2 * 5 + 2 * 4 + 6
        @test sitetype(HeisenbergChain(S = 0.5)) == "S=1/2"
        m1 = HeisenbergChain(L = 4, S = 1)
        @test sitetype(m1) == "S=1" && model_params(m1).S === 1
        @test_throws ArgumentError HeisenbergChain(S = 3 // 2)
        @test_throws ArgumentError HeisenbergChain(S = 2)
        @test_throws ArgumentError HeisenbergChain(L = 1)
        @test_throws ArgumentError HeisenbergChain(J = 0)                 # H = 0
        t = TransverseFieldIsingChain()
        @test (nsites(t), sitetype(t), conserved_quantities(t)) == (10, "S=1/2", String[])
        @test model_params(t) == (J = 1.0, hx = 1.0, hz = 0.0)
        @test [o.name for o in default_observables(t)] == ["sx", "szsz_nn", "sz"]
        @test length(hamiltonian_terms(t)) == 9 + 10
        @test length(hamiltonian_terms(TransverseFieldIsingChain(L = 4, hz = 0.2))) == 3 + 4 + 4
        @test_throws ArgumentError TransverseFieldIsingChain(J = 0, hx = 0)
        # the exchange helper is Jx SˣSˣ + Jy SʸSʸ + Jz SᶻSᶻ, also for Jx ≠ Jy (XYZ) and S = 1
        for st in ("S=1/2", "S=1")
            b = EDBasis(st, sector_states(st, 3, (;)))
            direct = [Term(0.7, "Sx" => 1, "Sx" => 3), Term(-0.4, "Sy" => 1, "Sy" => 3), Term(1.1, "Sz" => 1, "Sz" => 3)]
            @test norm(operator_matrix(FTM._exchange_terms(1, 3, 0.7, -0.4, 1.1), b) - operator_matrix(direct, b)) < 1.0e-12
        end
        @test length(FTM._exchange_terms(1, 2, 1.0, 1.0, 0.0)) == 2       # XX: only S⁺S⁻ + S⁻S⁺
        @test_throws ArgumentError FTM._exchange_terms(2, 2, 1.0, 1.0, 1.0)
    end

    @testset "MPOs of H and of the observables on QN-conserving sites agree with ED" begin
        for m in (HeisenbergChain(L = 5, Delta = 0.6, h = 0.3, J2 = 0.4),
                  HeisenbergChain(L = 4, S = 1, Delta = 1.3, h = -0.2, J2 = 0.5),
                  TransverseFieldIsingChain(L = 5, J = 0.8, hx = 0.6, hz = 0.3))
            st, L, cq = sitetype(m), nsites(m), conserved_quantities(m)
            obs = measurement_list(m, default_observables(m))          # H/L ("energy") first
            sites = make_sites(st, L; conserve = cq)
            @test hasqns(sites[1]) == !isempty(cq)
            basis = EDBasis(st, sector_states(st, L, (;)))
            for o in obs
                @test norm(dense_matrix(to_mpo(o.terms, sites)) - operator_matrix(o.terms, basis)) < 1.0e-12
            end
            # every term of H and of the observables stays inside the Sᶻ_tot blocks
            for b in ed_blocks(m, GrandCanonical()), o in obs
                @test operator_matrix(o.terms, b; strict = true) isa AbstractMatrix
            end
            # the purification layout (ancillas) with QNs where the model has them
            lay = AncillaLayout()
            sa = make_sites(st, L, lay; conserve = cq)
            @test length(ObservableMPOs(obs, sa; sitemap = sitemap(lay)).mpos) == length(obs)
        end
    end

    @testset "same results as the reference models of test/common.jl" begin
        a = simulate(ExactDiag(), HeisenbergChain(L = 6, Delta = 0.6, h = 0.3), BETAS)
        b = simulate(ExactDiag(), ref_xxz(6; Delta = 0.6, h = 0.3), BETAS)
        @test maximum(last, compare(a, b)) < 1.0e-12
        c = simulate(ExactDiag(), TransverseFieldIsingChain(L = 6, hx = 0.7), BETAS)
        d = simulate(ExactDiag(), ref_tfim(6; hx = 0.7), BETAS)
        @test maximum(last, compare(c, d)) < 1.0e-12
        @test maximum(abs, c["szsz_nn"] .- d["zz_nn"]) < 1.0e-12
    end

    @testset "lattice models: rings, ladders, cylinders" begin
        @test describe(HeisenbergChain(L = 6, periodic = true)) ==
            "HeisenbergChain(L=6, periodic=true, J=1.0, Delta=1.0, h=0.0, J2=0.0, S=1//2)"
        @test describe(Heisenberg(Cylinder(4, 2))) ==
            "Heisenberg(L=8, lattice=Ladder(Lx=4, Ly=2), J=1.0, Delta=1.0, h=0.0, J2=0.0, S=1//2)"
        @test describe(TransverseFieldIsing(Cylinder(2, 3))) ==
            "TransverseFieldIsing(L=6, lattice=Cylinder(Lx=2, Ly=3), J=1.0, hx=1.0, hz=0.0)"
        @test HeisenbergChain(L = 4) isa Heisenberg && lattice(HeisenbergChain(L = 4)) isa Chain
        # H is built from the lattice bonds: same as an explicit GenericModel on a 3 × 3 cylinder
        cyl = Cylinder(3, 3)
        terms = Term[]
        for (kind, J) in ((:nn, 1.0), (:nnn, 0.4)), b in lattice_bonds(cyl, kind)
            append!(terms, [Term(0.7 * J, "Sz" => b.s1, "Sz" => b.s2),
                            Term(J / 2, "S+" => b.s1, "S-" => b.s2), Term(J / 2, "S-" => b.s1, "S+" => b.s2)])
        end
        append!(terms, [Term(-0.2, "Sz" => j) for j in 1:9])
        g = GenericModel("S=1/2", 9, terms; conserved = ["Sz"], lattice = cyl)
        @test lattice(g) === cyl
        e1 = simulate(ExactDiag(), Heisenberg(cyl; J2 = 0.4, Delta = 0.7, h = 0.2), BETAS; ensemble = Canonical(Sz = 1 // 2))
        e2 = simulate(ExactDiag(), g, BETAS; ensemble = Canonical(Sz = 1 // 2))
        @test maximum(abs, e1["energy"] .- e2["energy"]) < 1.0e-12
        # the 2 × 2 ladder is the 4-site ring (E₀ = -2J), with the same 4 bonds per observable
        a = simulate(ExactDiag(), Heisenberg(Cylinder(2, 2)), BETAS)
        b = simulate(ExactDiag(), HeisenbergChain(L = 4, periodic = true), BETAS)
        @test maximum(last, compare(a, b)) < 1.0e-12
        @test a["energy"][end] ≈ -2 / 4 atol = 1.0e-3
        # MPOs (long-range terms, QN sites) of H and the bond observables vs ED
        for m in (Heisenberg(Cylinder(3, 2); J2 = 0.4, Delta = 0.7, h = 0.2),
                  HeisenbergChain(L = 5, periodic = true, J2 = 0.3),
                  TransverseFieldIsing(Cylinder(2, 3); hz = 0.3))
            st, L = sitetype(m), nsites(m)
            sites = make_sites(st, L; conserve = conserved_quantities(m))
            basis = EDBasis(st, sector_states(st, L, (;)))
            for o in measurement_list(m, default_observables(m))
                @test norm(dense_matrix(to_mpo(o.terms, sites)) - operator_matrix(o.terms, basis)) < 1.0e-12
            end
        end
    end

    @testset "ED self-consistency: sectors, SU(2), thermodynamic identities" begin
        m = HeisenbergChain(L = 8, Delta = 0.7, h = 0.25, J2 = 0.3)
        dev, n = sector_sum_deviation(m, BETAS)
        @test record!("GC = sum over Sz sectors (S=1/2, L=8)", dev) < TOL
        @test n == 2^8
        # SU(2) at Δ = 1, h = 0 (also with J2): ⟨Sᶻ_j Sᶻ_{j+1}⟩ = ⟨S_j·S_{j+1}⟩/3, ⟨Sᶻ⟩ = 0
        for su2 in (HeisenbergChain(L = 8, J2 = 0.35), HeisenbergChain(L = 5, S = 1, J = 0.9))
            td = simulate(ExactDiag(), su2, BETAS)
            dev = max(maximum(abs, td["szsz_nn"] .- td["ss_nn"] ./ 3), maximum(abs, td["sz"]))
            @test record!("SU(2): szsz_nn = ss_nn/3", dev) < TOL
            @test td["ss_nn"][end] < -0.3                               # antiferromagnetic
        end
        # S = ln Z + βE, E = -∂ln Z/∂β, C = -β² ∂E/∂β (central differences, error ~δ²)
        δ = 1.0e-4
        for β in (0.5, 2.0), ens in (GrandCanonical(), Canonical(Sz = 0))
            td = simulate(ExactDiag(), m, [β - δ, β, β + δ]; ensemble = ens)
            @test td["entropy"] ≈ td["lnZ"] .+ td.betas .* td["energy"] atol = TOL
            @test -(td["lnZ"][3] - td["lnZ"][1]) / (2δ) ≈ td["energy"][2] atol = 1.0e-7
            @test -β^2 * (td["energy"][3] - td["energy"][1]) / (2δ) ≈ td["specific_heat"][2] atol = 1.0e-7
        end
    end

    @testset "two-site dimers: singlet/triplet (S = 1/2) and S_tot = 0, 1, 2 (S = 1)" begin
        for (J, Δ, h) in ((1.0, 1.0, 0.0), (1.3, 0.4, 0.35), (-0.8, 1.0, -0.2))
            m = HeisenbergChain(L = 2, J = J, Delta = Δ, h = h)
            td = simulate(ExactDiag(), m, BETAS)
            @test deviation!("dimer S=1/2 (GC)", td, β -> dimer_half(β; J, Delta = Δ, h)) < TOL
            for M in (-1, 0, 1)
                td = simulate(ExactDiag(), m, BETAS; ensemble = Canonical(Sz = M))
                @test deviation!("dimer S=1/2 (Sz sectors)", td, β -> dimer_half(β; J, Delta = Δ, h, Mz = M)) < TOL
            end
        end
        for (J, h) in ((1.0, 0.0), (0.7, 0.4))
            td = simulate(ExactDiag(), HeisenbergChain(L = 2, J = J, h = h, S = 1), BETAS)
            @test deviation!("dimer S=1 (GC)", td, β -> dimer_one(β; J, h)) < TOL
        end
    end

    @testset "XX chain (Δ = 0) = free fermions (Jordan–Wigner)" begin
        for (L, J, h) in ((10, 1.0, 0.3), (9, -0.7, -0.45))
            m = HeisenbergChain(L = L, J = J, Delta = 0.0, h = h)
            td = simulate(ExactDiag(), m, BETAS)
            @test deviation!("XX chain vs free fermions (GC)", td, β -> xx_exact(L, β; J, h)) < TOL
            @test sign(td["sz"][end]) == sign(h)                    # h > 0 favours up spins
            # the mapping in the conventions of test/common.jl: -t = J/2, μ = h
            @test xx_G(L, 1.3; J, h) ≈ free_fermion_G(L, 1.3; t = -J / 2, mu = h) atol = 1.0e-12
            Eff, _ = xx_levels(L; J, h)
            @test record!("XX chain: all 2^L levels", maximum(abs, sort(ed_levels(m)) .- sort(Eff))) < TOL
        end
        # canonical: Sᶻ_tot = M ↔ N = L/2 + M fermions
        L, J, h = 10, 1.0, 0.3
        m = HeisenbergChain(L = L, J = J, Delta = 0.0, h = h)
        Eff, Mz = xx_levels(L; J, h)
        for M in (0, 1)
            td = simulate(ExactDiag(), m, BETAS; ensemble = Canonical(Sz = M))
            k = Mz .== M
            @test deviation!("XX chain vs free fermions (Sz sectors)", td,
                β -> levels_thermo(Eff[k], β, L; sz = fill(M / L, count(k)))) < TOL
        end
    end

    @testset "transverse-field Ising chain: free spins, classical chain, free fermions" begin
        for (hx, hz) in ((0.8, 0.0), (0.8, 0.35))
            td = simulate(ExactDiag(), TransverseFieldIsingChain(L = 6, J = 0.0, hx = hx, hz = hz), BETAS)
            @test deviation!("TFIM J=0: free spins", td, β -> free_spins(β; hx, hz)) < TOL
        end
        for J in (1.3, -0.9)                                        # ferro- and antiferromagnetic
            td = simulate(ExactDiag(), TransverseFieldIsingChain(L = 8, J = J, hx = 0.0), BETAS)
            @test deviation!("TFIM hx=hz=0: classical Ising", td, β -> classical_ising(8, β; J)) < TOL
        end
        for (L, J, hx) in ((10, 1.0, 0.5), (9, -0.8, 0.9))          # critical coupling hx = J/2; AFM
            m = TransverseFieldIsingChain(L = L, J = J, hx = hx)
            td = simulate(ExactDiag(), m, BETAS)
            @test deviation!("TFIM vs free fermions", td, β -> tfim_exact(L, β; J, hx)) < TOL
            σ = tfim_svd(L; J, hx).S
            Eff = [sum(isodd(n >> (k - 1)) ? σ[k] : -σ[k] for k in 1:L) for n in 0:(2^L - 1)]
            @test record!("TFIM: all 2^L levels", maximum(abs, sort(ed_levels(m)) .- sort(Eff))) < TOL
        end
    end

    @testset "Majumdar–Ghosh point: E₀ = -3JL/8" begin
        # At J2 = J/2, Δ = 1: H = Σ_{j=1}^{L-2} (J/4)[(S_j + S_{j+1} + S_{j+2})² - 9/4]
        # + (J/2)(S₁·S₂ + S_{L-1}·S_L). For J > 0 each triangle term is ≥ -3J/8 (total spin ≥ 1/2)
        # and each boundary term is ≥ -3J/8 (singlet). The dimer state (12)(34)⋯ saturates all of
        # them for even L, so E₀ = -3J(L-2)/8 - 3J/4 = -3JL/8.
        for L in (6, 8), J in (1.0, 1.3)
            E0 = minimum(ed_levels(HeisenbergChain(L = L, J = J, J2 = J / 2), Canonical(Sz = 0)))
            @test record!("Majumdar-Ghosh E0 = -3JL/8", abs(E0 + 3J * L / 8)) < TOL
        end
    end

    @testset "spectral moments Tr H = 0, Tr H²; β = 0 limits" begin
        for m in (HeisenbergChain(L = 7, J = 0.9, Delta = 0.6, h = 0.4, J2 = 0.3),
                  HeisenbergChain(L = 5, S = 1, J = 1.1, Delta = 1.4, h = -0.3, J2 = 0.45),
                  TransverseFieldIsingChain(L = 7, J = 1.2, hx = 0.8, hz = 0.35))
            d = local_dim(sitetype(m))
            E = ed_levels(m)
            @test length(E) == d^nsites(m)
            dev = max(abs(sum(E)) / length(E), abs(sum(abs2, E) / length(E) - moment2(m)))
            @test record!("spectral moments Tr H, Tr H^2", dev) < TOL
            td = simulate(ExactDiag(), m, [0.0])                     # E = Tr H / D = 0, ln Z/L = ln d
            @test deviation!("beta = 0 limits", td,
                β -> (energy = 0.0, lnZ = log(d), entropy = log(d), specific_heat = 0.0, sz = 0.0)) < TOL
        end
    end

    @testset "S = 1 Heisenberg chain: sectors, β → 0" begin
        m = HeisenbergChain(L = 5, S = 1, J = 1.0, Delta = 0.8, h = 0.3, J2 = 0.2)
        dev, n = sector_sum_deviation(m, BETAS)
        @test record!("GC = sum over Sz sectors (S=1, L=5)", dev) < TOL
        @test n == 3^5
        # E(β → 0) = Tr H / 3^L = 0: high-temperature expansion E/L = -β Tr H²/(3^L L) + O(β²)
        β = 1.0e-6
        @test simulate(ExactDiag(), m, [β])["energy"][1] ≈ -β * moment2(m) / 5 rtol = 1.0e-5
        # dimension of Sᶻ_tot = 0: central trinomial coefficient Σ_k C(L, 2k) C(2k, k)
        for L in (4, 6)
            dim0 = sum(binomial(L, 2k) * binomial(2k, k) for k in 0:(L ÷ 2))
            td = simulate(ExactDiag(), HeisenbergChain(L = L, S = 1), [0.0, 1.0]; ensemble = Canonical(Sz = 0))
            @test td.meta["nstates"] == dim0 == sector_dimension("S=1", L, (Sz = 0,))
            @test td["lnZ"][1] ≈ log(dim0) / L atol = TOL
        end
    end

    @testset "canonical sectors and ensemble errors" begin
        m10 = HeisenbergChain(L = 10)
        td = simulate(ExactDiag(), m10, [0.0, 1.0]; ensemble = Canonical(Sz = 0))
        @test td.meta["nstates"] == binomial(10, 5) == sector_dimension("S=1/2", 10, Canonical(Sz = 0))
        @test maximum(abs, td["sz"]) < TOL
        m9 = HeisenbergChain(L = 9, Delta = 0.8)
        up = simulate(ExactDiag(), m9, BETAS; ensemble = Canonical(Sz = 1 // 2))
        dn = simulate(ExactDiag(), m9, BETAS; ensemble = Canonical(Sz = -0.5))
        @test up.meta["nstates"] == binomial(9, 5)
        @test maximum(abs, up["sz"] .- 0.5 / 9) < TOL
        # at h = 0 the global spin flip maps Sᶻ_tot = 1/2 onto -1/2
        @test maximum(abs, up["energy"] .- dn["energy"]) < TOL && maximum(abs, up["lnZ"] .- dn["lnZ"]) < TOL
        @test_throws ArgumentError simulate(ExactDiag(), m9, [1.0]; ensemble = Canonical(Sz = 0))   # empty
        # β = 0 inside a sector: plain averages over its states
        m7 = HeisenbergChain(L = 7, J = 0.9, Delta = 0.6, h = 0.4, J2 = 0.3)
        for (m, M) in ((m10, 0), (m7, 1 // 2), (m7, 3 // 2), (m7, -5 // 2))
            td = simulate(ExactDiag(), m, [0.0]; ensemble = Canonical(Sz = M))
            @test deviation!("canonical beta = 0", td, β -> sector_infinite_T(m, M)) < TOL
        end
        @test_throws ArgumentError simulate(ExactDiag(), m10, [1.0]; ensemble = Canonical(N = 2))   # wrong key
        @test_throws ArgumentError check_ensemble(m10, Canonical(Nup = 5))
        tf = TransverseFieldIsingChain(L = 6)
        @test_throws ArgumentError simulate(ExactDiag(), tf, [1.0]; ensemble = Canonical(Sz = 0))
        @test simulate(ExactDiag(), tf, [1.0]).meta["nblocks"] == 1
    end

    println("spin: max |ED - exact| per check")
    for (k, v) in sort!(collect(MAXDEV))
        @printf("  %-42s %.1e\n", k, v)
    end
end

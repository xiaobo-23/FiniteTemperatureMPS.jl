# Exact METTS transitions in B2 (Heisenberg 4 × 3 cylinder, total Sz = 0).
# The dense calculation isolates sampling errors from MPS truncation and time stepping.
using LinearAlgebra, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "..", "src", "core", "statistics.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "methods", "metts", "statistics.jl"))

const L, Lx, Ly = 12, 4, 3
const D = 2^L
spin(x, k) = ((x - 1) >> (k - 1)) & 1
sz(x, k) = 0.5 - spin(x, k)
site(x, y) = (x - 1) * Ly + y

function cylinder_bonds()
    b = Tuple{Int, Int}[]
    for x in 1:Lx, y in 1:Ly
        push!(b, minmax(site(x, y), site(x, mod1(y + 1, Ly))))
        x < Lx && push!(b, (site(x, y), site(x + 1, y)))
    end
    return b
end

const BONDS = cylinder_bonds()
const SEC = [x for x in 1:D if count_ones(x - 1) == L ÷ 2]
const IDX = Dict(x => k for (k, x) in enumerate(SEC))

# S_i·S_j in the sector: the diagonal is Sz_i Sz_j and opposite spins can exchange.
function bond_matrix(i, j; zz_only = false)
    B = zeros(length(SEC), length(SEC))
    for (k, x) in enumerate(SEC)
        B[k, k] += sz(x, i) * sz(x, j)
        if !zz_only && spin(x, i) != spin(x, j)
            y = ((x - 1) ⊻ (1 << (i - 1)) ⊻ (1 << (j - 1))) + 1
            B[IDX[y], k] += 0.5
        end
    end
    return B
end

const H = sum(bond_matrix(i, j) for (i, j) in BONDS)
const SZSZ = sum(bond_matrix(i, j; zz_only = true) for (i, j) in BONDS) ./ length(BONDS)
const SPECTRUM = eigen(Symmetric(H))

function exact_avg(β)
    F = SPECTRUM
    w = exp.(-β .* (F.values .- F.values[1]))
    Z = sum(w)
    E = dot(w, F.values) / Z
    C = β^2 * (dot(w, F.values .^ 2) / Z - E^2) / L
    s = dot(w, diag(F.vectors' * SZSZ * F.vectors)) / Z
    return (E = E / L, C, szsz = s)
end

const R2 = 1 / sqrt(2)
const PAIR = [1.0 0 0 0; 0 R2 R2 0; 0 R2 -R2 0; 0 0 0 1]
eye(n) = Matrix{Float64}(I, n, n)
const UA = reduce(kron, fill(PAIR, L ÷ 2))[SEC, SEC]
const UB = kron(eye(2), reduce(kron, fill(PAIR, L ÷ 2 - 1)), eye(2))[SEC, SEC]

function chains_setup(β; cycle = (:A, :z, :B, :z))
    F = SPECTRUM
    M = F.vectors * Diagonal(exp.(-β / 2 .* (F.values .- F.values[1]))) * F.vectors'
    data = Dict{Symbol, Any}()
    for (b, U) in ((:z, eye(length(SEC))), (:A, UA), (:B, UB))
        MU = M * U
        HMU = H * MU
        r = vec(sum(abs2, MU; dims = 1))
        e = vec(sum(MU .* HMU; dims = 1)) ./ r
        h2 = vec(sum(abs2, HMU; dims = 1)) ./ r
        data[b] = (; U, MU, r, e, h2)
    end
    # Start in z, then include the transition from the last basis back to the first.
    T = Dict{Tuple{Symbol, Symbol}, Matrix{Float64}}()
    for (a, b) in zip((:z, cycle...), (cycle..., first(cycle)))
        haskey(T, (a, b)) && continue
        Q = (data[b].U' * data[a].MU) .^ 2
        C = cumsum(Q; dims = 1)
        T[(a, b)] = C ./ C[end:end, :]
    end
    return data, T
end

function run_chain(data, T, rng; nwarm = 10, n = 25, cycle = (:A, :z, :B, :z))
    i, b = rand(rng, 1:length(SEC)), :z
    e, h2 = zeros(n), zeros(n)
    for k in 1:(nwarm + n)
        if k > nwarm
            e[k - nwarm] = data[b].e[i]
            h2[k - nwarm] = data[b].h2[i]
        end
        k == nwarm + n && break
        nb = cycle[mod1(k, length(cycle))]
        i = min(searchsortedfirst(view(T[(b, nb)], :, i), rand(rng)), length(SEC))
        b = nb
    end
    return e, h2
end

function g1(x)
    s = std(x)
    return s > 0 ? mean(((x .- mean(x)) ./ s) .^ 3) : 0.0
end

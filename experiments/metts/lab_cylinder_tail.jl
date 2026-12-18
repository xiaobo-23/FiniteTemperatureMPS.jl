# Exact autocorrelation of METTS observables for the canonical collapse cycles on a chain (B1:
# Heisenberg L = 12) and a cylinder (B2: Heisenberg Cylinder(4, 3), MPS order j = 3(x-1) + y),
# Sz = 0 (924 states). Dense e^{-βH/2}, exact transition matrices between collapse bases
# (pairs along the MPS path, as PairBasis), cyclo-stationary average over the phase of the cycle.
# Question: why is τ_int at β = 0.25 about 4× longer on the cylinder (B2) than on the chain (B1)?
#
#   OPENBLAS_NUM_THREADS=2 timeout 300 julia --startup-file=no experiments/metts/lab_cylinder_tail.jl
using LinearAlgebra, Printf

const L = 12
const D = 2^L
spin(x, k) = ((x - 1) >> (k - 1)) & 1             # 0 = up, 1 = down; site 1 = lowest bit
sz(x, k) = 0.5 - spin(x, k)

chain_bonds(L) = [(j, j + 1) for j in 1:(L - 1)]
function cylinder_bonds(Lx, Ly)
    site(x, y) = (x - 1) * Ly + y
    b = Tuple{Int, Int}[]
    for x in 1:Lx, y in 1:Ly
        (y < Ly || Ly > 2) && push!(b, minmax(site(x, y), site(x, mod1(y + 1, Ly))))
        x < Lx && push!(b, (site(x, y), site(x + 1, y)))
    end
    return b
end

function bond_ops(bonds)
    Hzz, Hxy = zeros(D, D), zeros(D, D)
    for x in 1:D, (i, j) in bonds
        Hzz[x, x] += sz(x, i) * sz(x, j)
        if spin(x, i) != spin(x, j)
            y = ((x - 1) ⊻ (1 << (i - 1)) ⊻ (1 << (j - 1))) + 1
            Hxy[y, x] += 0.5
        end
    end
    return Hzz, Hxy
end

const R2 = 1 / sqrt(2)
const PAIR = [1.0 0 0 0; 0 R2 R2 0; 0 R2 -R2 0; 0 0 0 1]
eye(n) = Matrix{Float64}(I, n, n)
const UA = reduce(kron, fill(PAIR, L ÷ 2))                                   # (1,2), (3,4), …
const UB = kron(eye(2), reduce(kron, fill(PAIR, L ÷ 2 - 1)), eye(2))         # (2,3), (4,5), …
const SEC = [x for x in 1:D if count_ones(x - 1) == L ÷ 2]

function lab(bonds, β; cycles = (("auto", [:A, :z, :B, :z]), ("pairs", [:A, :B])), tmax = 1024)
    Hzz, Hxy = bond_ops(bonds)
    nb = length(bonds)
    H = (Hzz + Hxy)[SEC, SEC]
    obs = Dict("energy" => H ./ L, "szsz_nn" => Hzz[SEC, SEC] ./ nb, "ss_nn" => H ./ nb)
    F = eigen(Symmetric(H))
    M = F.vectors * Diagonal(exp.(-β / 2 .* (F.values .- minimum(F.values)))) * F.vectors'
    bases = Dict(:z => eye(length(SEC)), :A => UA[SEC, SEC], :B => UB[SEC, SEC])
    data = Dict{Symbol, Any}()
    for (name, U) in bases
        MU = M * U
        r = vec(sum(abs2, MU; dims = 1))
        vals = Dict(n => vec(sum(MU .* (O * MU); dims = 1)) ./ r for (n, O) in obs)
        data[name] = (; U, MU, r, vals)
    end
    Z = sum(data[:z].r)
    out = Dict{Tuple{String, String}, Any}()
    for (cname, cycle) in cycles
        n = length(cycle)
        T = Dict{Tuple{Symbol, Symbol}, Matrix{Float64}}()
        for p in 1:n
            a, b = cycle[p], cycle[mod1(p + 1, n)]
            Q = (data[b].U' * data[a].MU) .^ 2
            T[(a, b)] = Q ./ sum(Q; dims = 1)
        end
        names = collect(keys(obs))
        mean0 = [dot(data[:z].r, data[:z].vals[on]) / Z for on in names]
        dev(b) = reduce(hcat, (data[b].vals[on] .- m for (on, m) in zip(names, mean0)))
        acf = zeros(tmax + 1, length(names))
        for p in 1:n
            a = cycle[p]
            V = (data[a].r ./ Z) .* dev(a)             # one column per observable
            for t in 0:tmax
                b = cycle[mod1(p + t, n)]
                acf[t + 1, :] .+= vec(sum(V .* dev(b); dims = 1)) ./ n
                t == tmax && break
                V = T[(b, cycle[mod1(p + t + 1, n)])] * V
            end
        end
        for (k, on) in enumerate(names)
            ρ = acf[:, k] ./ acf[1, k]
            out[(cname, on)] = (ρ, 0.5 .+ cumsum(ρ[2:end]))
        end
    end
    return out
end

for (gname, bonds) in (("chain L=12 (B1)", chain_bonds(L)), ("cylinder 4x3 (B2)", cylinder_bonds(4, 3)))
    println("\n== ", gname, ": ", length(bonds), " bonds")
    for β in (0.25, 1.0, 4.0)
        t = @elapsed out = lab(bonds, β)
        for cname in ("auto", "pairs"), on in ("energy", "szsz_nn", "ss_nn")
            ρ, τ = out[(cname, on)]
            @printf("  β=%-4g %-5s %-8s τ_int(W=16,64,256,1024) = %6.2f %6.2f %6.2f %6.2f; ρ(1,4,16,64,256) = %s\n", β, cname,
                on, τ[16], τ[64], τ[256], τ[1024], join((@sprintf("%.3f", ρ[k + 1]) for k in (1, 4, 16, 64, 256)), " "))
        end
        @printf("  (%.0f s)\n", t)
        flush(stdout)
    end
end

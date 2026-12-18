# From six eigenvalues to one tensor-network step

[Hands-on index](README.md) · [Next: purification](purification.md)

Before approximating a thermal trace, compute one exactly. Then look inside
the operation shared by purification, METTS and typicality: evolving a pure
state by a short imaginary time. XTRG instead evolves an **operator**.

## Compute the trace by hand and in Julia

In a basis of eigenstates, $H|n\rangle=E_n|n\rangle$. For a conserved sector
sum only over its allowed eigenstates. Subtract the lowest energy $E_0$ so
that even at low temperature the largest exponential is one:

$$
w_n=e^{-\beta(E_n-E_0)},\quad z=\sum_n w_n,\quad
\ln Z=\ln z-\beta E_0,\quad
\langle O\rangle_\beta=\sum_n\frac{w_n}{z}\langle n|O|n\rangle .
$$

The shift cancels out of the probabilities but **not** out of $\ln Z$.
The code below computes a row at $\beta J=1$ in two ways.

```julia
using FiniteTemperatureMPS
model = Heisenberg(Chain(4))
ens = Canonical(Sz = 0)
spec = diagonalize(model, ens)
E = only(spec.energies)
beta = 1.0
w = exp.(-beta .* (E .- minimum(E)))
p = w ./ sum(w)
e = sum(p .* E) / nsites(model)
g = (log(sum(w)) - beta * minimum(E)) / nsites(model)
ed = simulate(ExactDiag(), model, [beta]; ensemble = ens)
@assert e ≈ ed["energy"][1]
@assert g ≈ ed["lnZ"][1]
@show E e g
```

1. Load the exported functions from the active Julia project.
2. Build an open spin-½ chain, with three nearest-neighbor exchanges of strength $J=1$.
3. Fix total $S^z=0$. A basis is `↑↑↓↓`, `↑↓↑↓`, `↑↓↓↑`, `↓↑↑↓`, `↓↑↓↑`, `↓↓↑↑`.
4. [`diagonalize`](../../src/core/ed.jl#L252-L287) constructs and solves each
   allowed symmetry block once. Its result does not depend on temperature.
5. `spec.energies` is a vector **of vectors**. `only` requires exactly one block.
   With several blocks, use `reduce(vcat, spec.energies)` and a **single** normalization:
   averaging the blocks equally would give them the wrong probabilities.
6. Set the inverse temperature, in units of $1/J$.
7. The dots in `.-`, `.*` and `exp.` apply scalar operations element by element.
8. Divide every weight by the same sum; `sum(p)` is one up to roundoff.
9. Average **total** eigenenergies, then divide by the number of physical sites.
10. Restore the shift and divide the natural logarithm of $Z$ by the same $L$.
11. Request one row with `[beta]`. The [production path](../../src/core/ed.jl#L387-L404)
    computes the necessary observable diagonals, then discards each block's eigenvectors.
12. Compare energy per site with its spectral average.
13. Check `lnZ` separately. An omitted shift could pass the energy check.
14. Print the spectrum and the two per-site quantities.

The total energies are approximately $(-1.6160254,-0.9571068,-0.25,0.1160254,0.4571068,0.75)$.
They give $e=-0.2335773$ at $\beta=1$. At zero, all $p_n=1/6$; at large
$\beta$, $e$ approaches $-1.6160254/4$, not $-1.6160254$.

In the [matrix builder](../../src/core/ed.jl#L102-L177), each column starts
from a basis string. For example the first bond of `↑↓↑↓` contributes
$-1/4$ to the diagonal and $+1/2$ to the row `↓↑↑↓`. The off-diagonal
contribution comes from $S^-_1S^+_2/2$. The [thermal summation](../../src/core/ed.jl#L364-L385)
also evaluates $s=g+\beta e$ and
$c=\beta^2\sum_n p_n(E_n-Le)^2/L$. These are entropy and heat capacity **per site**.

## Apply one imaginary-time step

An MPS factors a wavefunction into site tensors connected by shared link indices.
Cutting one link of dimension $\chi$ limits the Schmidt rank there to $\chi$.
An MPO similarly factors a matrix, with an input and output index at each site.
ITensors contracts matching index identities, not just axes of the same size.

```julia
using FiniteTemperatureMPS
using ITensorMPS: maxlinkdim
model = Heisenberg(Chain(4))
sites = make_sites(sitetype(model), nsites(model); conserve = ["Sz"])
psi = product_state(sites, [1, 2, 1, 2])
terms = hamiltonian_terms(model)
H = to_mpo(terms, sites)
step = propagator(TEBD(), terms, sites; tau = 0.05)
cool, ell, info = evolve_step(step, psi; cutoff = 1e-12, maxdim = 16)
@show length(terms) maxlinkdim(cool) ell info.truncerr
@show expectation(psi, H) / 4 expectation(cool, H) / 4
```

1. Load the same package as before.
2. Import the ITensorMPS function that reads the largest retained link dimension.
3. Construct the same Hamiltonian model; this time we won't diagonalize it.
4. [`make_sites`](../../src/core/hilbert.jl#L349-L368) creates four spin indices
   with blocks labeled by spin projection. Reuse these indices for states and operators.
5. Make `↑↓↑↓`. Local labels `1, 2` mean up, down. This product state has link
   dimension one and total $S^z=0$. **It is not the infinite-temperature state.**
6. [Expand each bond](../../src/models/spin.jl#L204-L217) into the diagonal
   $S^zS^z$ term and two spin flips. There are nine `Term`s.
7. [`to_mpo`](../../src/core/terms.jl#L108-L126) converts the terms to an
   `OpSum`, then constructs the MPO for **total** energy.
8. Prepare the gates of time-evolving block decimation (TEBD) once. Here
   $\tau=0.05$ corresponds to $\Delta\beta=0.10$ when evolving a thermal ket.
9. [`evolve_step`](../../src/core/evolution.jl#L244-L285) applies the gates,
   splits the resulting tensors by singular value decomposition (SVD),
   and normalizes. `cool` is the new state; `ell` is its log norm **before**
   normalization; `info` contains truncation diagnostics.
10. The largest possible link here is four, since each half has two spins.
    `info.truncerr` sums relative discarded weights. A tiny value does not
    imply zero Trotter error.
11. [`expectation`](../../src/core/observables.jl#L127-L144) divides the matrix
    element by the state's squared norm. Initially the three antiparallel bonds
    give $-3/16=-0.1875$ per spin. After the step the energy is about $-0.20561$.

For bond Hamiltonians $h_1,h_2,h_3$, [the gates](../../src/core/evolution.jl#L68-L80)
apply a symmetric approximation to $e^{-\tau H}$:

$$
e^{-\tau h_1/2}e^{-\tau h_2/2}e^{-\tau h_3}
e^{-\tau h_2/2}e^{-\tau h_1/2}.
$$

Noncommuting neighboring bonds give a local error of order $\tau^3$.
Halving the step at fixed final time therefore reduces the leading accumulated
error by about four, **if** truncation is negligible. Cooling this particular
ket alone never performs a thermal trace. The next chapters explain which
kets to use and how to combine them.

## Switch to electrons

```julia
using FiniteTemperatureMPS
model = Hubbard(Chain(4); t = 1.0, U = 4.0)
ens = Canonical(Nup = 2, Ndn = 2)
betas = [0.0, 0.5, 1.0]
ed = simulate(ExactDiag(), model, betas; ensemble = ens)
bits = simulate(BitED(), model, betas; ensemble = ens)
@show ed["energy"] ed["docc"] ed["lnZ"]
@assert maximum(last, compare(ed, bits)) < 1e-10
```

1. Both reference implementations are part of the package.
2. [Hubbard](../../src/models/fermion.jl#L178-L214) has four local states:
   empty, up, down, double. The on-site term is
   $U(n_\uparrow-1/2)(n_\downarrow-1/2)-\mu(n-1)$, with $\mu=0$ here.
   Compared with unshifted $Un_\uparrow n_\downarrow$ at half filling in
   this sector, the energy is **lower by $U/4$ per site**.
3. Choose two sites for each spin independently. Double occupancy is allowed,
   so the sector dimension is $\binom42^2=36$, not $\binom42$.
4. Use the same three targets, now in inverse hopping units.
5. `ExactDiag` constructs the Hamiltonian from `Term`s and local matrices.
6. [`BitED`](../../src/ed/bit_ed.jl#L109-L141) instead rebuilds the Hamiltonian
   from lattice bonds and model parameters. It counts occupied modes to obtain
   fermionic signs. The two paths share the final thermal summation.
7. At zero, `docc` is $(2/4)^2=1/4$ and `lnZ` is $\ln(36)/4$. At $\beta t=1$,
   expect $e/t\simeq-1.2731071$, `docc` ≈ 0.0694215 and `lnZ` ≈ 1.7325778.
8. `compare` returns `name => maximum absolute discrepancy` for each shared
   column. `last` extracts the discrepancy from each pair. Require all below
   $10^{-10}$, not just the energies.

Dense ED needs memory proportional to the **square** of the largest block
and time proportional to its **cube**. Increasing the chain from four to
eight sites at half filling changes the block size from 36 to 4,900.
Use [free-fermion references or stochastic Lanczos](../../src/ed/ed.jl) where
appropriate. Lanczos trace estimates, unlike full ED, have sampling error.

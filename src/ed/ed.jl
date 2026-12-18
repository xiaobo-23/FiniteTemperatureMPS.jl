# Exact references beyond `ExactDiag`: an independent exact-diagonalization toolbox on bit
# strings, Lanczos, FTLM and exact free-fermion results. This file only lists the exports and
# includes the parts (see "Files" below).
#
# Why a second ED?
# ----------------
# `ExactDiag` (src/core/ed.jl) builds its matrices from `hamiltonian_terms(model)` with the
# ITensors local operator matrices and the same Jordan–Wigner bookkeeping as the MPS code, so it
# cannot detect a mistake in either. The code here shares none of that:
#
# - states are bit strings (`BitBasis`): bit m = occupation of mode m (a site of a spin or
#   spinless-fermion model, or one spin species of an electron site);
# - operators are written from scratch as polynomials in three elementary operators per mode
#   (n, raise, lower; `BitOperator`), and fermion signs are computed from the bits:
#   c†_m|s⟩ = (-1)^{# occupied modes below m}|s + 2^m⟩ (see the worked examples in bit_basis.jl);
# - the built-in models are rebuilt from their *parameters* and lattice bonds (`bit_operator`),
#   not from their `Term`s.
# Agreement with `ExactDiag` to machine precision (test/test_ed.jl) therefore validates the
# models' terms and the Jordan–Wigner conventions used everywhere in the package.
#
# ED in symmetry sectors
# ----------------------
# H conserves particle numbers (Sz, N, Nup, Ndn), so in the basis of product states it is block
# diagonal: one block per value of the conserved charges (`bit_blocks`). Z = Σ_blocks Tr e^{-βH_b}
# and thermal averages of operators that conserve the charges need only the blocks. A Canonical
# ensemble keeps the blocks of one sector; GrandCanonical() keeps all of them (the chemical
# potential is part of H). Each block is sparse (≈ number of bonds nonzeros per column).
#
# Methods
# -------
# - `BitED`: full diagonalization of every block (dense, ≲ 13 000 states per block);
# - `lanczos_ground_state`: ground state of a sparse block (any size that fits in memory);
# - `FTLM`: finite-temperature Lanczos method, stochastic traces with error bars, for sectors of
#   10⁴–10⁶ states;
# - `free_fermion_reference`, `tfim_free_fermion_thermodynamics`: exact values at any size for
#   free fermions (all observables, both ensembles) and the open transverse-field Ising chain.
#
# Files: bit_basis.jl (states, sectors, signs), bit_operators.jl (operators and sparse
# matrices), bit_models.jl (bond descriptions, built-in models, BondModel), bit_ed.jl (BitED),
# lanczos.jl, ftlm.jl, free_fermions.jl.
#
# Examples: examples/ed_bondmodel.jl (fermion signs by hand, a new model from a bond list),
# examples/ed_ftlm.jl (FTLM vs full ED, systems beyond full ED), examples/ed_ftlm_validation.jl
# (coverage of the FTLM error bars, variants), examples/ed_reference_data.jl (the benchmark
# reference data in data/reference/). Tests: test/test_ed.jl.

export BitBasis, bit_index, bit_state, bit_config, bit_blocks, bit_basis
export BitTerm, BitOperator, bit_operator, bit_matrix, bit_terms
export BondModel, bit_hamiltonian
export BitED, lanczos_ground_state, FTLM
export free_fermion_reference, tfim_free_fermion_thermodynamics

include("bit_basis.jl")
include("bit_operators.jl")
include("bit_models.jl")
include("bit_ed.jl")
include("lanczos.jl")
include("ftlm.jl")
include("free_fermions.jl")

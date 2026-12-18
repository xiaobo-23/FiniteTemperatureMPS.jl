"""
    FiniteTemperatureMPS

Finite-temperature calculations with matrix product states (ITensors / ITensorMPS): thermal
averages, specific heat, free energy and entropy of spin and fermion models on chains and
cylinders, in the canonical or grand-canonical ensemble, with purification, METTS, XTRG and
typicality, checked against exact diagonalization.

```julia
using FiniteTemperatureMPS
model = Hubbard(Chain(8); U = 4.0)                  # t = 1, μ = 0, open chain
ens   = Canonical(Nup = 4, Ndn = 4)
betas = [0.5, 1.0, 2.0, 4.0]
ed    = simulate(ExactDiag(), model, betas; ensemble = ens)
pur   = simulate(Purification(dbeta = 0.05), model, betas; ensemble = ens)
met   = simulate(METTS(nsamples = 400), model, betas; ensemble = ens)
compare(pur, ed)                                    # max |pur - ed| per column
write_dat("hubbard_L8.dat", pur; reference = ed)
```

Structure (see `README.md` and `DESIGN.md`):
- `src/core/`: terms, lattices (chains, cylinders), model interface, ensembles, sectors and
  quantum numbers, observables, evolvers (TEBD, TDVP, SwapTEBD), `ThermalData`, Markov-chain
  statistics, method interface, exact diagonalization (`ExactDiag`).
- `src/models/`: concrete models on any lattice (spin models, fermion models).
- `src/ed/`: an independent ED for validation (bit-string ED, Lanczos, FTLM, free fermions).
- `src/twod/`: towards 2D (more cylinder geometries, MPS orderings and their cost).
- `src/methods/`: purification, METTS, XTRG and random-MPS typicality.
"""
module FiniteTemperatureMPS

using ITensors
using ITensors: SiteType, @SiteType_str, has_fermion_string
using ITensorMPS
# `coefficient(::Term)` extends the generic function ITensorMPS already exports, so
# `using ITensorMPS, FiniteTemperatureMPS` does not create an ambiguous name.
import ITensorMPS: coefficient
using LinearAlgebra
using Printf
using Random
using SparseArrays
using Statistics

# --- core: the interfaces every model and method builds on ----------------------------------
include("core/terms.jl")
include("core/observables.jl")
include("core/lattices.jl")
include("core/models.jl")
include("core/ensembles.jl")
include("core/hilbert.jl")
include("core/evolution.jl")
include("core/swaptebd.jl")
include("core/thermal_data.jl")
include("core/statistics.jl")
include("core/methods.jl")
include("core/ed.jl")

export Term, coefficient, operators, support, max_site, check_terms, to_opsum, to_mpo
export Observable, site_average, bond_average, correlator, energy_observable, measurement_list,
    expectation_squared, ObservableMPOs, expectation, measure
export AbstractLattice, Chain, Cylinder, lattice_bonds, bond_kinds, site_coordinates, bond_range,
    coordination, site_index, site_xy, LatticeBond
export AbstractModel, GenericModel, nsites, sitetype, hamiltonian_terms, conserved_quantities,
    default_observables, model_params, model_name, describe, hamiltonian, lattice
export AbstractEnsemble, GrandCanonical, Canonical, sector, check_ensemble
export local_matrix, local_diagonal, local_charges, configuration_charges, local_dim, is_fermionic,
    SectorCounter, sector_dimension, random_sector_state, sector_states, sector_prefix_charges,
    qn_conserve_kwargs
export AbstractLayout, PhysicalLayout, AncillaLayout, nmpssites, physical_site, ancilla_site,
    sitemap, make_sites
export term_windows, window_operator, trotter_gates, trotter_step, beta_schedule
export AbstractEvolver, AbstractPropagator, TEBD, TDVP, SwapTEBD, SwapTEBDPropagator, propagator,
    evolve_step
export ThermalData, setcolumn!, errorbars, temperatures, compare, write_dat, richardson,
    consistency_check
export markov_estimate
export ThermalMethod, simulate, method_label, check_betas, standard_meta
export ExactDiag, EDBasis, operator_matrix, ed_blocks, diagonalize, EDSpectrum, thermal_averages,
    eigen_expectations

# --- models, independent references and cylinder geometries --------------------------------
include("models/spin.jl")
include("models/fermion.jl")
include("ed/ed.jl")
include("twod/twod.jl")

# --- thermal methods -----------------------------------------------------------------------
include("methods/purification.jl")
include("methods/metts.jl")
include("methods/mpo_helpers.jl")
include("methods/xtrg.jl")
include("methods/typicality.jl")

end # module

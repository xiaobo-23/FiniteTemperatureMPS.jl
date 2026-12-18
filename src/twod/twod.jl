# Tools for going from chains and cylinders towards two dimensions.
#
# An MPS orders the sites of a 2D lattice along a line, so the cost of a finite-temperature MPS
# calculation is set by how many lattice bonds cross each cut of that line (thermal area law:
# the mutual information across a cut is at most 2β times the norm of the crossing bonds; see
# ordering.jl), and by how far apart along the line the two sites of a bond are (the gate
# range). The files here provide
#
#   lattices2d.jl  more cylinder geometries (TriangularCylinder, HoneycombCylinder) and a
#                  lattice defined by coordinates and bond lists (GenericLattice); all built-in
#                  models work on them unchanged;
#   ordering.jl    measuring an MPS ordering (cut_bonds, ordering_cost) and changing it
#                  (reorder, snake_order, folded_order, rcm_order).
#
# The evolvers suited to wide cylinders live in src/core/ next to TEBD, so that every method can
# use them: `SwapTEBD` (two-site gates only, long-range bonds through fermionic swap gates;
# swaptebd.jl) and `TDVP` (evolution.jl).
#
# The width-scaling study and the roadmap to 2D are in experiments/2d/ and docs/2D_ROADMAP.md.

export TriangularCylinder, HoneycombCylinder, GenericLattice
export cut_bonds, ordering_cost, reorder, snake_order, folded_order, rcm_order

include("lattices2d.jl")
include("ordering.jl")

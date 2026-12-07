"""
    FloppyBox

Floppy-box Monte Carlo (FBMC) for hard spheres and additive hard-sphere mixtures.

The method samples the isothermal–isobaric ensemble in a fully deformable
periodic cell (translations, isotropic volume moves and deformations of the
cell matrix), compressing a small number of particles to high pressure to
find candidate close-packed crystal structures. See

- L. Filion et al., Phys. Rev. Lett. 103, 188302 (2009)
- J. de Graaf et al., J. Chem. Phys. 137, 214101 (2012)

Start with [`cubic_lattice_system`](@ref) and [`compress!`](@ref).
"""
module FloppyBox

using LinearAlgebra: LinearAlgebra, cross, det, dot, inv, norm
using Printf: @printf
using Random: Random, AbstractRNG, default_rng
using StaticArrays: SMatrix, SVector

include("box.jl")
include("system.jl")
include("overlaps.jl")
include("lattice_reduction.jl")
include("parameters.jl")
include("moves.jl")
include("simulation.jl")
include("io.jl")

# Cell geometry
export Box, volume, box_heights, distortion_metric, box_orthogonality
# Particle configurations
export HardSphereSystem, cubic_lattice_system, nparticles, cartesian_positions
export packing_fraction
# Overlaps and geometry checks
export has_overlap, overlaps_particle, minimum_image_distance, check_configuration
# Lattice reduction
export lattice_reduce!
# Monte Carlo moves and parameters
export MoveParameters, CycleOptions, MoveCounter, MoveStatistics, acceptance_rate
export adapt!, translation_move!, volume_move!, deformation_move!, mc_cycle!
# Simulation driver
export CompressionProtocol, compress!
# Input / output
export write_xyz, read_xyz

end # module FloppyBox

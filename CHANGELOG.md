# Changelog

## v1.0.1

- Ignore the local `references/` directory in git. No code changes.

## v1.0.0

A rewrite of the package for speed, correctness and reuse. It is not
backwards compatible with v0.1.

Supports Julia 1.10 (LTS) and every later 1.x release; development follows
the latest stable release.

### Breaking changes

- The package and module are now `FloppyBox` (was `fbmc`), matching the
  repository name. The UUID is unchanged.
- Loading the package no longer starts a simulation. The command-line program
  moved to `scripts/fbmc.jl`, which has its own environment (ArgParse is no
  longer a package dependency). Its flags are unchanged, and it adds
  `--seed`, `--adaptation-factor`, `--volume-probability`,
  `--deform-probability`, `--reduction-threshold`, `--min-height-ratio` and
  `--log-interval`.
- New API: `Box` is immutable (holds `SMatrix`es) and `HardSphereSystem`
  replaces `Vector{Particle}`. `MoveParameters`, `CycleOptions`,
  `MoveStatistics` and `CompressionProtocol` replace
  `EnhancedAdaptiveParameters` and the hard-coded settings of `main()`.
  `compress!` runs the three-stage protocol. `ImageLists` and its helpers are
  gone.
- Cell moves no longer reject cells thinner than 0.75 × the largest diameter
  by default (`CycleOptions(min_height_ratio=0.75)` restores it). The old
  image lists needed this rule, but it trapped compressions in poorly packed
  lattices. With it off, one sphere per cell reaches fcc in most runs instead
  of rarely, and AB mixtures at q = 0.414 reach rock salt in every run.
- `write_xyz(file, sys)` writes full-precision numbers and `pbc="T T T"`. The
  argument order changed and the image-list argument is gone.

### Performance

- Exact overlap detection in arbitrary triclinic cells: per pair, only images
  within a bounding box set by the cell heights are visited. This replaces
  the self/pair image lists, which were rebuilt every cycle and grew large
  in skewed cells.
- A translation tests only the moved particle against the others (O(N), was
  O(N²) plus all self-images).
- Fractional coordinates: rejected volume and deformation moves no longer
  `deepcopy` particles, the cell or the image lists.
- The Metropolis criterion of cell moves is evaluated before the overlap
  test, and isotropic expansions skip the overlap test (they cannot create
  overlaps).
- `StaticArrays` throughout; the Monte Carlo loop does not allocate.
- Measured 1900× (N = 4) to 15000× (N = 16) faster per cycle.

### Fixes

- `sigma_A` was not passed to the moves, so the packing-fraction guard used
  `sigma_A = 1` whatever the input. Particle volumes now come from the actual
  diameters.
- `calculate_box_size` and the initializer rounded the number of B particles
  differently.
- The initial lattice spacing was bounded by `sigma_A`, not the largest
  diameter, so `size_ratio > 1` could start with overlaps.
- Wrapping into the cell could return a fractional coordinate of exactly 1.
- The CLI printed the cell angles from before the final lattice reduction
  as if they came after it.

### New

- Test suite: brute-force checks of the image search in random skewed cells,
  lattice-reduction invariants, the ideal-gas limit ⟨βPV⟩ = N + 1,
  compression to fcc (N = 1, 4) and rock salt (AB, q = 0.414),
  extended-XYZ round trips, allocation and type-stability checks, and Aqua.
- `read_xyz` to restart from a saved configuration.
- Explicit `rng` arguments for reproducible, thread-safe runs.
- Supports any number of species with arbitrary diameters (additive mixtures).
- `benchmark/benchmarks.jl` to measure the time per cycle.

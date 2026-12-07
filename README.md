# FloppyBox.jl

[![CI](https://github.com/edwinb-ai/FloppyBox.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/edwinb-ai/FloppyBox.jl/actions/workflows/CI.yml)

Floppy-box Monte Carlo (FBMC) for hard spheres and additive hard-sphere
mixtures, as described in

- L. Filion, M. Marechal, B. van Oorschot, D. Pelt, F. Smallenburg and
  M. Dijkstra, *Phys. Rev. Lett.* **103**, 188302 (2009)
- J. de Graaf, L. Filion, M. Marechal, R. van Roij and M. Dijkstra,
  *J. Chem. Phys.* **137**, 214101 (2012), doi:10.1063/1.4767529

FBMC finds **candidate** close-packed crystal structures. A few particles
(effectively one unit cell) are simulated in the isothermal–isobaric ensemble
in a fully deformable periodic cell, and the pressure is ramped to very high
values so the particles pack together.

## Installation

```julia
pkg> add https://github.com/edwinb-ai/FloppyBox.jl
```

### Supported Julia versions

FloppyBox supports Julia **1.10 (the LTS release) and every later 1.x
release** (`julia = "1.10"` in `Project.toml` means `1.10 ≤ version < 2.0`).
Development follows the latest stable release, and CI runs the tests on both
the LTS and the latest stable release.

## Quick start

```julia
using FloppyBox, Random

rng = Xoshiro(42)

# Binary AB mixture with size ratio q = 0.414: expect rock salt (NaCl)
sys = cubic_lattice_system(2; composition=0.5, size_ratio=0.414,
                           packing_fraction=0.05, rng)

protocol = CompressionProtocol(
    initial_pressure = 0.1,      # βPσ³
    final_pressure   = 1e4,
    equilibration_cycles = 10_000,
    ramp_cycles          = 300_000,
    final_cycles         = 30_000,
)

result = compress!(rng, sys, protocol)
result.packing_fraction        # ≈ 0.792 (NaCl: π/√18 · (1 + q³) = 0.7931)

lattice_reduce!(sys; threshold=1.05)   # most cubic basis of the final lattice
check_configuration(sys)                # verify there are no overlaps
write_xyz("final.xyz", sys)             # extended XYZ (OVITO, ASE, ...)
```

FBMC is a stochastic search: run several independent compressions and keep
the densest. Runs share no global state, so they can be spread over threads:

```julia
results = Vector{Any}(undef, 16)
Threads.@threads for i in 1:16
    rng = Xoshiro(i)
    s = cubic_lattice_system(4; rng)
    results[i] = (compress!(rng, s, protocol; io=nothing), s)
end
best = argmax(r -> r[1].packing_fraction, results)
```

## Command-line interface

`scripts/fbmc.jl` runs a full compression and writes `initial.xyz`,
`final.xyz` and `packing_results.txt`. It has its own environment:

```sh
julia --project=scripts -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=scripts scripts/fbmc.jl -n 4 --final-pressure 1e4 --seed 1 --pathname out/
julia --project=scripts scripts/fbmc.jl --help
```

The setup line works on every supported Julia version. Run it once from the
repository root.

## API overview

| Function / type | Purpose |
|---|---|
| `Box(h)`, `Box(L)` | Immutable triclinic cell (columns of `h` are the lattice vectors) |
| `HardSphereSystem(box, positions, diameters; species)` | Configuration; positions are stored as fractional coordinates |
| `cubic_lattice_system(n; composition, size_ratio, sigma_A, packing_fraction, rng)` | Dilute binary starting configuration |
| `compress!([rng,] sys, protocol; params, options, io, callback)` | Three-stage compression (equilibrate, geometric ramp, final) |
| `mc_cycle!([rng,] sys, pressure, params, stats, options)` | One cycle: `N` translations plus at most one cell move |
| `translation_move!`, `volume_move!`, `deformation_move!` | Individual moves |
| `MoveParameters`, `CycleOptions`, `CompressionProtocol` | Step sizes and adaptation; move mix and lattice reduction; run protocol |
| `MoveStatistics`, `acceptance_rate`, `adapt!` | Acceptance bookkeeping and step-size adaptation |
| `lattice_reduce!`, `distortion_metric`, `box_orthogonality`, `box_heights` | Cell shape |
| `has_overlap`, `overlaps_particle`, `minimum_image_distance`, `check_configuration` | Exact overlap tests in any cell |
| `packing_fraction`, `volume`, `cartesian_positions`, `nparticles` | Observables |
| `write_xyz`, `read_xyz` | Extended XYZ output and restart |

Every function has a docstring (`?compress!` in the REPL).

## Performance

Overlaps are detected exactly in any cell, however skewed: for each pair
only the periodic images inside a bounding box derived from the cell heights
are checked (usually one to a few), so no image lists are needed. Positions
are stored in fractional coordinates, so a rejected cell move just keeps the
old `Box`; nothing is copied. A translation tests only the moved particle
(O(N)), and the Metropolis test of a cell move runs before the O(N²) overlap
test. The Monte Carlo loop does not allocate.

Compression from βP = 0.1 to 10³ (one translation per particle plus one cell
move attempt with probability 0.5 per cycle), same machine:

| N | v0.1 (µs/cycle) | v1.0 (µs/cycle) | Speed-up |
|---|---:|---:|---:|
| 4 | 421 | 0.22 | ~1900× |
| 8 | 2049 | 0.56 | ~3600× |
| 16 | 30983 | 2.05 | ~15000× |

10⁷ cycles for N = 4 now take a few seconds (v0.1: about 30 minutes on an
Apple M4). Run `julia --project=. benchmark/benchmarks.jl` to measure.

## Scope and notes

- Spheres only (any number of species and diameters). Anisotropic particles
  need specialised overlap tests and rotations, which are not included.
- The cost per cycle grows as O(N²), since FBMC cells are too small for cell
  lists to help. That is fine for the few particles FBMC is meant for.
- The cell can deform freely, so it is lattice-reduced (de Graaf et al.,
  Sec. VI) whenever its distortion exceeds `reduction_threshold`. The final
  cell is often still visibly skewed; `lattice_reduce!(sys; threshold=1.05)`
  gives the most cubic basis it can find.
- Step sizes adapt during every stage. With the default
  `adaptation_interval = 500` and `adaptation_factor = 1.02` they need a few
  hundred thousand cycles to follow a ramp of several decades. For shorter
  protocols, adapt faster (e.g. `adaptation_interval = 50`,
  `adaptation_factor = 1.05`).
- Large language models (Claude Sonnet 4, ChatGPT 4o-mini-high and o3) helped
  write parts of the original implementation, in particular its image lists.
  Claude Opus 5.5 helped with the v1.0 rewrite.

See [CHANGELOG.md](CHANGELOG.md) for the changes in v1.0.

## License

MIT

"""
    HardSphereSystem{T<:AbstractFloat}

State of a floppy-box simulation: the current [`Box`](@ref), the particle
positions in fractional coordinates `s ∈ [0, 1)³`, the particle diameters and
integer species labels.

Storing fractional coordinates means volume and deformation moves only
replace `box`; particle positions follow the cell automatically.

Diameters and species are fixed once the system is built. Any number of
species and any diameters are allowed (additive hard spheres); the binary
`A`/`B` convention used by [`cubic_lattice_system`](@ref) labels them 1 and 2.

# Constructor

    HardSphereSystem(box, positions, diameters; species=ones(Int, n), fractional=false)

`positions` is a vector of 3-vectors (Cartesian unless `fractional=true`).
They are wrapped into the primary cell.
"""
mutable struct HardSphereSystem{T<:AbstractFloat}
    box::Box{T}
    positions::Vector{SVector{3,T}}
    const diameters::Vector{T}
    const species::Vector{Int}
    const max_diameter::T
    const particle_volume::T
end

function HardSphereSystem(
    box::Box{T},
    positions::AbstractVector,
    diameters::AbstractVector{<:Real};
    species::AbstractVector{<:Integer}=ones(Int, length(positions)),
    fractional::Bool=false,
) where {T}
    n = length(positions)
    n > 0 || throw(ArgumentError("a system needs at least one particle"))
    if length(diameters) != n || length(species) != n
        throw(
            DimensionMismatch(
                "got $n positions, $(length(diameters)) diameters and $(length(species)) species",
            ),
        )
    end
    all(d -> isfinite(d) && d > 0, diameters) ||
        throw(ArgumentError("diameters must be positive and finite"))
    σ = Vector{T}(diameters)
    s = Vector{SVector{3,T}}(undef, n)
    for (i, p) in enumerate(positions)
        length(p) == 3 || throw(DimensionMismatch("position $i is not a 3-vector"))
        v = SVector{3,T}(p[1], p[2], p[3])
        s[i] = _wrap(fractional ? v : box.h_inv * v)
    end
    vp = sum(d -> T(π) * d^3 / 6, σ)
    return HardSphereSystem{T}(box, s, σ, Vector{Int}(species), maximum(σ), vp)
end

"""
    nparticles(sys::HardSphereSystem)

Number of particles.
"""
nparticles(sys::HardSphereSystem) = length(sys.positions)

"""
    cartesian_positions(sys::HardSphereSystem) -> Vector{SVector{3}}

Cartesian particle positions inside the primary cell.
"""
cartesian_positions(sys::HardSphereSystem) = [sys.box.h * s for s in sys.positions]

volume(sys::HardSphereSystem) = volume(sys.box)

"""
    packing_fraction(sys::HardSphereSystem)

Fraction of the cell volume occupied by the spheres, `Σ πσᵢ³/6 / V`.
"""
packing_fraction(sys::HardSphereSystem) = sys.particle_volume / volume(sys.box)

function Base.show(io::IO, sys::HardSphereSystem)
    return print(
        io, "HardSphereSystem(N=", nparticles(sys), ", η=", packing_fraction(sys), ")"
    )
end

function Base.copy(sys::HardSphereSystem{T}) where {T}
    return HardSphereSystem{T}(
        sys.box,
        copy(sys.positions),
        copy(sys.diameters),
        copy(sys.species),
        sys.max_diameter,
        sys.particle_volume,
    )
end

"""
    cubic_lattice_system(n; composition=0.0, size_ratio=1.0, sigma_A=1.0,
                         packing_fraction=0.05, rng=Random.default_rng())

Place `n` spheres on a simple-cubic lattice in a cubic cell, the usual dilute
starting point for an FBMC compression.

The system is a binary mixture of species `A` (label 1, diameter `sigma_A`)
and `B` (label 2, diameter `size_ratio * sigma_A`), with
`round(Int, n * composition)` particles of `B`. Species are assigned to
lattice sites at random. The cell is sized to the requested packing fraction,
but is enlarged when needed so that the lattice spacing is at least the
largest diameter (the configuration is always overlap free).
"""
function cubic_lattice_system(
    n::Integer;
    composition::Real=0.0,
    size_ratio::Real=1.0,
    sigma_A::Real=1.0,
    packing_fraction::Real=0.05,
    rng::AbstractRNG=default_rng(),
)
    n > 0 || throw(ArgumentError("number of particles must be positive, got $n"))
    0 <= composition <= 1 || throw(ArgumentError("composition must be in [0, 1]"))
    size_ratio > 0 || throw(ArgumentError("size_ratio must be positive"))
    sigma_A > 0 || throw(ArgumentError("sigma_A must be positive"))
    0 < packing_fraction < 1 || throw(ArgumentError("packing_fraction must be in (0, 1)"))

    T = Float64
    σA = T(sigma_A)
    σB = T(size_ratio) * σA
    n_B = round(Int, n * composition)
    species = vcat(fill(1, n - n_B), fill(2, n_B))
    Random.shuffle!(rng, species)
    diameters = [s == 1 ? σA : σB for s in species]

    particle_volume = sum(d -> T(π) * d^3 / 6, diameters)
    m = round(Int, cbrt(n)) # smallest m with m³ ≥ n, robust to cbrt rounding
    m^3 < n && (m += 1)
    spacing = max(cbrt(particle_volume / packing_fraction) / m, maximum(diameters))
    box = Box(spacing * m)

    fractional = SVector{3,T}[]
    sizehint!(fractional, n)
    for i in 0:(m - 1), j in 0:(m - 1), k in 0:(m - 1)
        length(fractional) == n && break
        push!(fractional, SVector{3,T}((i + 0.5) / m, (j + 0.5) / m, (k + 0.5) / m))
    end
    return HardSphereSystem(box, fractional, diameters; species=species, fractional=true)
end

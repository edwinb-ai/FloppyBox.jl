# Overlap detection in arbitrary triclinic cells.
#
# For a fractional separation `ds` and contact distance `rc`, an image
# `ds + n` (n ∈ ℤ³) can only be closer than `rc` if, for every k,
#
#     |(ds + n)ₖ| ≤ rc ‖row k of h⁻¹‖ = rc / heightₖ,
#
# because (ds + n)ₖ = (row k of h⁻¹) ⋅ h (ds + n). Enumerating the integers in
# that bounding box is exact for any cell shape, however skewed, and in a
# lattice-reduced cell it amounts to one to a few images per pair. It replaces
# the precomputed self/pair image lists of de Graaf et al. (2012).

"""
    image_overlap(box, ds, rc) -> Bool

Whether any periodic image of the fractional separation `ds` lies at a
Cartesian distance strictly smaller than `rc`.
"""
@inline function image_overlap(box::Box{T}, ds::SVector{3,T}, rc::T) where {T}
    ds = ds - round.(ds)
    h = box.h
    d0 = h * ds
    rc2 = rc * rc
    dot(d0, d0) < rc2 && return true # nearest image in fractional space
    w = rc * box.inv_heights
    lo = ceil.(Int, -ds - w)
    hi = floor.(Int, w - ds)
    v1, v2, v3 = h[:, 1], h[:, 2], h[:, 3]
    for n1 in lo[1]:hi[1]
        d1 = d0 + n1 * v1
        for n2 in lo[2]:hi[2]
            d2 = d1 + n2 * v2
            for n3 in lo[3]:hi[3]
                d3 = d2 + n3 * v3
                dot(d3, d3) < rc2 && return true
            end
        end
    end
    return false
end

"""
    self_image_overlap(box, σ) -> Bool

Whether a sphere of diameter `σ` overlaps one of its own periodic images,
i.e. whether the cell has a non-zero lattice vector shorter than `σ`.
"""
function self_image_overlap(box::Box{T}, σ::T) where {T}
    m = floor.(Int, σ * box.inv_heights)
    all(iszero, m) && return false
    h = box.h
    σ2 = σ * σ
    for n1 in (-m[1]):m[1], n2 in (-m[2]):m[2], n3 in (-m[3]):m[3]
        (n1 == 0 && n2 == 0 && n3 == 0) && continue
        t = h * SVector{3,T}(n1, n2, n3)
        dot(t, t) < σ2 && return true
    end
    return false
end

"""
    overlaps_particle(sys, i, s=sys.positions[i]; box=sys.box) -> Bool

Whether particle `i`, placed at fractional position `s`, overlaps any other
particle (or periodic image) in `sys`. Self-image overlaps are not checked:
they depend only on the cell, see [`has_overlap`](@ref).
"""
function overlaps_particle(
    sys::HardSphereSystem{T},
    i::Integer,
    s::SVector{3,T}=sys.positions[i];
    box::Box{T}=sys.box,
) where {T}
    pos = sys.positions
    σ = sys.diameters
    σi = σ[i]
    @inbounds for j in eachindex(pos)
        j == i && continue
        image_overlap(box, pos[j] - s, (σi + σ[j]) / 2) && return true
    end
    return false
end

"""
    has_overlap(sys::HardSphereSystem, box::Box=sys.box) -> Bool

Whether the configuration has any overlap when the particles' fractional
coordinates are mapped into `box`: between two particles, between a particle
and an image of another, or between a particle and its own image. Passing a
trial `box` tests a cell move without modifying `sys`.
"""
function has_overlap(sys::HardSphereSystem{T}, box::Box{T}=sys.box) where {T}
    self_image_overlap(box, sys.max_diameter) && return true
    pos = sys.positions
    σ = sys.diameters
    n = length(pos)
    @inbounds for i in 1:(n - 1)
        si = pos[i]
        σi = σ[i]
        for j in (i + 1):n
            image_overlap(box, pos[j] - si, (σi + σ[j]) / 2) && return true
        end
    end
    return false
end

"""
    minimum_image(box, ds) -> (dr, d)

Shortest Cartesian vector `dr` (and its length `d`) among all periodic images
of the fractional separation `ds`. Exact in any triclinic cell.
"""
function minimum_image(box::Box{T}, ds::SVector{3,T}) where {T}
    ds = ds - round.(ds)
    best = box.h * ds
    best2 = dot(best, best)
    w = sqrt(best2) * box.inv_heights
    lo = ceil.(Int, -ds - w)
    hi = floor.(Int, w - ds)
    for n1 in lo[1]:hi[1], n2 in lo[2]:hi[2], n3 in lo[3]:hi[3]
        dr = box.h * (ds + SVector{3,T}(n1, n2, n3))
        d2 = dot(dr, dr)
        if d2 < best2
            best, best2 = dr, d2
        end
    end
    return best, sqrt(best2)
end

"""
    minimum_image_distance(sys, i, j)

Distance between particle `i` and the nearest periodic image of particle `j`.
"""
function minimum_image_distance(sys::HardSphereSystem, i::Integer, j::Integer)
    return minimum_image(sys.box, sys.positions[j] - sys.positions[i])[2]
end

"""
    shortest_lattice_vector(box) -> length

Length of the shortest non-zero lattice vector of the cell.
"""
function shortest_lattice_vector(box::Box{T}) where {T}
    # The shortest of the three basis vectors bounds the answer from above.
    best2 = minimum(k -> sum(abs2, box.h[:, k]), 1:3)
    m = floor.(Int, sqrt(best2) * box.inv_heights)
    for n1 in (-m[1]):m[1], n2 in (-m[2]):m[2], n3 in (-m[3]):m[3]
        (n1 == 0 && n2 == 0 && n3 == 0) && continue
        t = box.h * SVector{3,T}(n1, n2, n3)
        best2 = min(best2, dot(t, t))
    end
    return sqrt(best2)
end

"""
    check_configuration(sys; io=stdout, verbose=true, atol=0) -> Bool

Report every overlap in the configuration (pairs closer than their contact
distance minus `atol`, and self-image overlaps). Returns `true` when the
configuration is valid. With `verbose=false` only the overlaps are printed.
"""
function check_configuration(
    sys::HardSphereSystem{T}; io::IO=stdout, verbose::Bool=true, atol::Real=0
) where {T}
    box = sys.box
    if verbose
        println(io, "=== CONFIGURATION VALIDITY CHECK ===")
        println(io, "Box heights: ", round.(Tuple(box_heights(box)); digits=4))
        println(io, "Max particle diameter: ", round(sys.max_diameter; digits=4))
        println(
            io, "Shortest lattice vector: ", round(shortest_lattice_vector(box); digits=6)
        )
    end
    noverlaps = 0
    lmin = shortest_lattice_vector(box)
    if lmin < sys.max_diameter - atol
        noverlaps += 1
        println(
            io, "SELF-IMAGE OVERLAP: shortest lattice vector $lmin < $(sys.max_diameter)"
        )
    end
    n = nparticles(sys)
    for i in 1:(n - 1), j in (i + 1):n
        d = minimum_image_distance(sys, i, j)
        req = (sys.diameters[i] + sys.diameters[j]) / 2
        if d < req - atol
            noverlaps += 1
            println(io, "OVERLAP $noverlaps: particles $i-$j  distance $d  required $req")
        end
    end
    if noverlaps > 0
        println(io, "Configuration INVALID - $noverlaps overlap(s) found")
        return false
    end
    verbose && println(io, "Configuration valid - no overlaps found")
    return true
end

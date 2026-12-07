"""
    Box{T<:AbstractFloat}

Immutable triclinic simulation cell. The columns of the 3×3 matrix `h` are
the lattice vectors `v₁, v₂, v₃`; a Cartesian position is `r = h * s` for
fractional coordinates `s ∈ [0, 1)³`.

The inverse matrix, the volume `det(h)` and the reciprocal face-to-face
distances (heights) are cached, so a `Box` is cheap to pass around and
replacing one is how the cell changes during a simulation.

# Constructors

    Box(h::AbstractMatrix)        # general cell, columns are lattice vectors
    Box(Lx, Ly, Lz)               # orthorhombic cell
    Box(L)                        # cubic cell

`h` must have a positive determinant (right-handed, non-degenerate).
"""
struct Box{T<:AbstractFloat}
    h::SMatrix{3,3,T,9}
    h_inv::SMatrix{3,3,T,9}
    volume::T
    inv_heights::SVector{3,T}
end

# Build a Box without validation; callers must ensure `V == det(h) > 0`.
@inline function _unsafe_box(h::SMatrix{3,3,T,9}, V::T) where {T<:AbstractFloat}
    h_inv = inv(h)
    return Box{T}(h, h_inv, V, _row_norms(h_inv))
end

@inline function _row_norms(m::SMatrix{3,3,T,9}) where {T}
    return SVector{3,T}(
        sqrt(m[1, 1]^2 + m[1, 2]^2 + m[1, 3]^2),
        sqrt(m[2, 1]^2 + m[2, 2]^2 + m[2, 3]^2),
        sqrt(m[3, 1]^2 + m[3, 2]^2 + m[3, 3]^2),
    )
end

function Box(h::AbstractMatrix{<:Real})
    size(h) == (3, 3) || throw(DimensionMismatch("box matrix must be 3×3, got $(size(h))"))
    T = float(eltype(h))
    H = SMatrix{3,3,T,9}(h)
    V = det(H)
    if !(isfinite(V) && V > zero(T))
        throw(ArgumentError("box matrix must have a positive, finite determinant; got $V"))
    end
    return _unsafe_box(H, V)
end

function Box(Lx::Real, Ly::Real, Lz::Real)
    T = float(promote_type(typeof(Lx), typeof(Ly), typeof(Lz)))
    z = zero(T)
    return Box(SMatrix{3,3,T,9}(Lx, z, z, z, Ly, z, z, z, Lz))
end

Box(L::Real) = Box(L, L, L)

Base.:(==)(a::Box, b::Box) = a.h == b.h
Base.isapprox(a::Box, b::Box; kwargs...) = isapprox(a.h, b.h; kwargs...)
Base.show(io::IO, b::Box) = print(io, "Box(", Matrix(b.h), ")")

"""
    volume(box::Box)

Volume of the cell, `det(box.h)`.
"""
volume(box::Box) = box.volume

"""
    box_heights(box::Box) -> SVector{3}

Distances between opposite faces of the cell, i.e. `V / |vⱼ × vₖ|`.
"""
box_heights(box::Box) = inv.(box.inv_heights)

@inline _min_height_ok(box::Box{T}, min_height::T) where {T} =
    maximum(box.inv_heights) * min_height <= one(T)

"""
    distortion_metric(box::Box)
    distortion_metric(h::AbstractMatrix)

Cell distortion `C` of de Graaf et al. (2012), Eq. (4):

    C = (Σᵢ |vᵢ| / 3) (Σᵢ<ⱼ |vᵢ × vⱼ| / 3) / V

`C = 1` for a cube and grows as the cell becomes skewed or elongated.
Returns `Inf` for a degenerate or left-handed cell.
"""
distortion_metric(box::Box) = distortion_metric(box.h)
distortion_metric(h::AbstractMatrix{<:Real}) = distortion_metric(SMatrix{3,3}(float.(h)))

function distortion_metric(h::SMatrix{3,3,T,9}) where {T<:AbstractFloat}
    v1, v2, v3 = h[:, 1], h[:, 2], h[:, 3]
    V = dot(v1, cross(v2, v3))
    V > zero(T) || return T(Inf)
    lengths = norm(v1) + norm(v2) + norm(v3)
    areas = norm(cross(v1, v2)) + norm(cross(v1, v3)) + norm(cross(v2, v3))
    return lengths * areas / (9 * V)
end

"""
    box_orthogonality(box::Box) -> NamedTuple

Cell angles in degrees (`angle_12_deg`, `angle_13_deg`, `angle_23_deg`), the
summed deviation from 90° (`angle_deviation`), the ratio of the longest to the
shortest lattice vector (`aspect_ratio`) and the [`distortion_metric`](@ref).
"""
function box_orthogonality(box::Box)
    v1, v2, v3 = box.h[:, 1], box.h[:, 2], box.h[:, 3]
    angle(a, b) = rad2deg(acos(clamp(dot(a, b) / (norm(a) * norm(b)), -1, 1)))
    a12, a13, a23 = angle(v1, v2), angle(v1, v3), angle(v2, v3)
    lengths = (norm(v1), norm(v2), norm(v3))
    return (
        angle_12_deg=a12,
        angle_13_deg=a13,
        angle_23_deg=a23,
        angle_deviation=abs(a12 - 90) + abs(a13 - 90) + abs(a23 - 90),
        aspect_ratio=maximum(lengths) / minimum(lengths),
        distortion_metric=distortion_metric(box),
    )
end

# Wrap a fractional coordinate into [0, 1). `x - floor(x)` alone can return
# exactly 1 for tiny negative `x`, so that case is folded back to 0.
@inline function _wrap01(x::T) where {T<:AbstractFloat}
    y = x - floor(x)
    return ifelse(y < one(T), y, zero(T))
end
@inline _wrap(s::SVector{3,T}) where {T} = _wrap01.(s)

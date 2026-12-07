# Lattice reduction following de Graaf et al. (2012), Sec. VI: greedily apply
# the unimodular column operations vᵢ ← vᵢ ± vⱼ that most lower the distortion
# metric. The lattice itself (and so every Cartesian particle position, up to a
# lattice translation) is unchanged; only its basis becomes more cubic.

# Elementary unimodular matrix E with h * E = h with column i replaced by
# vᵢ + sgn vⱼ (identity with E[j, i] = sgn). Its inverse is E(i, j, -sgn).
@inline function _elementary(i::Int, j::Int, sgn::Int)
    return SMatrix{3,3,Int,9}(ntuple(k -> begin
        r, c = mod1(k, 3), cld(k, 3)
        r == c ? 1 : (r == j && c == i ? sgn : 0)
    end, 9))
end

@inline function _column_add(h::SMatrix{3,3,T,9}, i::Int, j::Int, sgn::Int) where {T}
    return h * SMatrix{3,3,T,9}(_elementary(i, j, sgn))
end

"""
    reduce_basis(h; threshold=1.5, max_iter=100, min_height=0) -> (h′, U⁻¹, changed)

Greedy lattice reduction of the cell matrix `h`. Returns the reduced matrix
`h′ = h * U` (with `U` unimodular), the integer matrix `U⁻¹` that maps old
fractional coordinates to new ones (`s′ = U⁻¹ s`), and whether any step was
taken. Stops when the distortion is at most `threshold`, after `max_iter`
steps, or when no step lowers the distortion. Candidate cells with a face-to-
face distance below `min_height` are skipped.
"""
function reduce_basis(
    h::SMatrix{3,3,T,9}; threshold::Real=1.5, max_iter::Integer=100, min_height::Real=0
) where {T<:AbstractFloat}
    U_inv = SMatrix{3,3,Int,9}(1, 0, 0, 0, 1, 0, 0, 0, 1)
    C = distortion_metric(h)
    changed = false
    V = det(h)
    for _ in 1:max_iter
        C <= threshold && break
        best_C, best = C, (0, 0, 0)
        for i in 1:3, j in 1:3, sgn in (-1, 1)
            i == j && continue
            hc = _column_add(h, i, j, sgn)
            if min_height > 0 && !_min_height_ok(_unsafe_box(hc, V), T(min_height))
                continue
            end
            Cc = distortion_metric(hc)
            if Cc + eps(T) < best_C
                best_C, best = Cc, (i, j, sgn)
            end
        end
        best[1] == 0 && break
        i, j, sgn = best
        h = _column_add(h, i, j, sgn)
        U_inv = _elementary(i, j, -sgn) * U_inv
        C = best_C
        changed = true
    end
    return h, U_inv, changed
end

"""
    lattice_reduce!(sys::HardSphereSystem; threshold=1.5, max_iter=100, min_height=0)
        -> (reduced::Bool, distortion)

Replace the cell of `sys` by a less distorted basis of the same lattice and
transform the fractional coordinates accordingly, so the physical
configuration is unchanged. See [`distortion_metric`](@ref) and
`FloppyBox.reduce_basis` for the keywords.
"""
function lattice_reduce!(
    sys::HardSphereSystem{T}; threshold::Real=1.5, max_iter::Integer=100, min_height::Real=0
) where {T}
    box = sys.box
    h, U_inv, changed = reduce_basis(box.h; threshold, max_iter, min_height)
    changed || return false, distortion_metric(box)
    sys.box = _unsafe_box(h, box.volume)
    M = SMatrix{3,3,T,9}(U_inv)
    pos = sys.positions
    @inbounds for k in eachindex(pos)
        pos[k] = _wrap(M * pos[k])
    end
    return true, distortion_metric(sys.box)
end

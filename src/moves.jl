# Monte Carlo moves in the isothermal–isobaric ensemble (βP in units of kT,
# lengths in the units of the diameters). Each returns whether it was accepted.
#
# The Metropolis factor of a cell move is drawn *before* the overlap test:
# a move is accepted iff it passes both, so the order does not change the
# sampled distribution, but the O(N²) overlap test is skipped for every move
# the pressure term already rejects.

"""
    translation_move!([rng,] sys, max_displacement) -> Bool

Displace a random particle uniformly within a cube of half-width
`max_displacement` (Cartesian) and accept if it creates no overlap.
"""
function translation_move!(
    rng::AbstractRNG, sys::HardSphereSystem{T}, max_displacement::Real
) where {T}
    pos = sys.positions
    i = rand(rng, eachindex(pos))
    box = sys.box
    δ = (2 * rand(rng, SVector{3,T}) .- 1) * T(max_displacement)
    s_new = _wrap(@inbounds(pos[i]) + box.h_inv * δ)
    overlaps_particle(sys, i, s_new) && return false
    @inbounds pos[i] = s_new
    return true
end

"""
    volume_move!([rng,] sys, pressure, max_ln_volume; min_height=0) -> Bool

Isotropic rescaling of the cell with `ln V` changed uniformly by at most
`max_ln_volume`, accepted with probability
`min(1, exp(-βP ΔV + (N + 1) ln(V′/V)))` if it creates no overlap and no
face-to-face distance drops below `min_height`.
"""
function volume_move!(
    rng::AbstractRNG,
    sys::HardSphereSystem{T},
    pressure::Real,
    max_ln_volume::Real;
    min_height::Real=0,
) where {T}
    box = sys.box
    n = nparticles(sys)
    δ = (2 * rand(rng, T) - 1) * T(max_ln_volume)
    V_old = box.volume
    V_new = V_old * exp(δ)
    ln_acc = -T(pressure) * (V_new - V_old) + (n + 1) * δ
    (ln_acc >= 0 || rand(rng, T) < exp(ln_acc)) || return false
    sys.particle_volume < V_new || return false
    new_box = _unsafe_box(box.h * exp(δ / 3), V_new)
    if δ < 0
        _min_height_ok(new_box, T(min_height)) || return false
        # Uniform expansion can only increase every distance, so only a
        # compression can create an overlap.
        has_overlap(sys, new_box) && return false
    end
    sys.box = new_box
    return true
end

"""
    deformation_move!([rng,] sys, pressure, max_deformation; min_height=0) -> Bool

Change one random element of the cell matrix by a uniform amount of at most
`max_deformation` (particles follow in fractional coordinates), accepted with
probability `min(1, exp(-βP ΔV + N ln(V′/V)))` (de Graaf et al. 2012, Eq. 2)
if the cell stays right-handed, creates no overlap and keeps every
face-to-face distance at least `min_height`.
"""
function deformation_move!(
    rng::AbstractRNG,
    sys::HardSphereSystem{T},
    pressure::Real,
    max_deformation::Real;
    min_height::Real=0,
) where {T}
    box = sys.box
    n = nparticles(sys)
    a = rand(rng, 1:3)
    b = rand(rng, 1:3)
    Δ = (2 * rand(rng, T) - 1) * T(max_deformation)
    h_new = Base.setindex(box.h, box.h[a, b] + Δ, a, b)
    V_old = box.volume
    V_new = det(h_new)
    V_new > 0 || return false
    ln_acc = -T(pressure) * (V_new - V_old) + n * log(V_new / V_old)
    (ln_acc >= 0 || rand(rng, T) < exp(ln_acc)) || return false
    sys.particle_volume < V_new || return false
    new_box = _unsafe_box(h_new, V_new)
    _min_height_ok(new_box, T(min_height)) || return false
    has_overlap(sys, new_box) && return false
    sys.box = new_box
    return true
end

"""
    mc_cycle!([rng,] sys, pressure, params, stats, options=CycleOptions()) -> stats

One Monte Carlo cycle: `N` translation attempts followed by at most one cell
move (a volume move with probability `options.volume_probability`, a
deformation with probability `options.deformation_probability`). After an
accepted deformation the cell is lattice-reduced if it became too distorted.
Acceptances are added to `stats`.
"""
function mc_cycle!(
    rng::AbstractRNG,
    sys::HardSphereSystem{T},
    pressure::Real,
    params::MoveParameters,
    stats::MoveStatistics,
    options::CycleOptions=CycleOptions(),
) where {T}
    n = nparticles(sys)
    accepted = 0
    for _ in 1:n
        accepted += translation_move!(rng, sys, params.max_displacement)
    end
    stats.translation += MoveCounter(accepted, n)

    min_height = options.min_height_ratio * sys.max_diameter
    u = rand(rng)
    if u < options.volume_probability
        ok = volume_move!(rng, sys, pressure, params.max_ln_volume; min_height)
        stats.volume += MoveCounter(ok, 1)
    elseif u < options.volume_probability + options.deformation_probability
        ok = deformation_move!(rng, sys, pressure, params.max_deformation; min_height)
        stats.deformation += MoveCounter(ok, 1)
        if ok &&
            options.auto_reduce &&
            distortion_metric(sys.box) > options.reduction_threshold
            reduced, _ = lattice_reduce!(
                sys;
                threshold=options.reduction_threshold,
                max_iter=options.reduction_max_iter,
                min_height,
            )
            stats.reductions += reduced
        end
    end
    return stats
end

# Methods using the default task-local RNG.
function translation_move!(sys::HardSphereSystem, args...; kw...)
    return translation_move!(default_rng(), sys, args...; kw...)
end
function volume_move!(sys::HardSphereSystem, args...; kw...)
    return volume_move!(default_rng(), sys, args...; kw...)
end
function deformation_move!(sys::HardSphereSystem, args...; kw...)
    return deformation_move!(default_rng(), sys, args...; kw...)
end
mc_cycle!(sys::HardSphereSystem, args...) = mc_cycle!(default_rng(), sys, args...)

"""
    MoveParameters(; kwargs...)

Maximum step sizes of the three FBMC moves, plus the acceptance targets and
lower bounds used by [`adapt!`](@ref) to tune them. Mutable: step sizes
change during a run.

# Keywords (defaults)

- `max_displacement = 1.0`: half-width of the uniform Cartesian displacement.
- `max_ln_volume = 1.0`: half-width of the uniform change in `ln V`.
- `max_deformation = 1.0`: half-width of the change to one cell-matrix element.
- `target_translation = 0.2`, `target_volume = 0.15`, `target_deformation = 0.15`:
  acceptance rates aimed for by [`adapt!`](@ref).
- `adaptation_factor = 1.02`: multiplicative step change per adaptation.
- `min_displacement = 1e-3`, `min_ln_volume = 1e-3`, `min_deformation = 1e-2`:
  lower bounds that keep the steps from collapsing at high pressure.
"""
Base.@kwdef mutable struct MoveParameters
    max_displacement::Float64 = 1.0
    max_ln_volume::Float64 = 1.0
    max_deformation::Float64 = 1.0
    target_translation::Float64 = 0.2
    target_volume::Float64 = 0.15
    target_deformation::Float64 = 0.15
    adaptation_factor::Float64 = 1.02
    min_displacement::Float64 = 1e-3
    min_ln_volume::Float64 = 1e-3
    min_deformation::Float64 = 1e-2

    function MoveParameters(args::Vararg{Real,10})
        names = fieldnames(MoveParameters)
        for (name, x) in zip(names, args)
            isfinite(x) || throw(ArgumentError("$name must be finite, got $x"))
            if startswith(String(name), "target_")
                0 < x < 1 || throw(ArgumentError("$name must be in (0, 1), got $x"))
            elseif name === :adaptation_factor
                x > 1 || throw(ArgumentError("adaptation_factor must be > 1, got $x"))
            else
                x > 0 || throw(ArgumentError("$name must be positive, got $x"))
            end
        end
        return new(args...)
    end
end

function Base.copy(p::MoveParameters)
    return MoveParameters((getfield(p, f) for f in fieldnames(MoveParameters))...)
end

"""
    CycleOptions(; kwargs...)

Settings for one Monte Carlo cycle ([`mc_cycle!`](@ref)).

# Keywords (defaults)

- `volume_probability = 0.25`: probability that the cycle's cell move is an
  isotropic volume move.
- `deformation_probability = 0.25`: probability that it is a deformation move.
  With the remaining probability the cell is left alone.
- `auto_reduce = true`: lattice-reduce after an accepted deformation when the
  distortion exceeds `reduction_threshold`.
- `reduction_threshold = 1.5`: distortion metric that triggers a reduction.
- `reduction_max_iter = 100`: maximum reduction steps per reduction.
- `min_height_ratio = 0.0`: if positive, cell moves producing a face-to-face
  distance below `min_height_ratio × max diameter` are rejected. Overlap
  detection is exact for any cell shape, so this is not needed for
  correctness, and enabling it can trap compressions in poorly packed
  lattices; it is kept for reproducing older runs (which used `0.75`).
"""
Base.@kwdef struct CycleOptions
    volume_probability::Float64 = 0.25
    deformation_probability::Float64 = 0.25
    auto_reduce::Bool = true
    reduction_threshold::Float64 = 1.5
    reduction_max_iter::Int = 100
    min_height_ratio::Float64 = 0.0

    function CycleOptions(
        pv::Real, pd::Real, auto::Bool, thr::Real, maxit::Integer, mhr::Real
    )
        (0 <= pv <= 1 && 0 <= pd <= 1 && pv + pd <= 1) || throw(
            ArgumentError(
                "move probabilities must lie in [0, 1] and sum to at most 1; got $pv and $pd",
            ),
        )
        thr >= 1 || throw(ArgumentError("reduction_threshold must be ≥ 1 (a cube has 1)"))
        maxit >= 0 || throw(ArgumentError("reduction_max_iter must be non-negative"))
        mhr >= 0 || throw(ArgumentError("min_height_ratio must be non-negative"))
        return new(pv, pd, auto, thr, maxit, mhr)
    end
end

"""
    MoveCounter(accepted, attempted)

Immutable tally of accepted and attempted moves of one kind.
"""
struct MoveCounter
    accepted::Int
    attempted::Int
end
MoveCounter() = MoveCounter(0, 0)
function Base.:+(a::MoveCounter, b::MoveCounter)
    return MoveCounter(a.accepted + b.accepted, a.attempted + b.attempted)
end
function Base.:-(a::MoveCounter, b::MoveCounter)
    return MoveCounter(a.accepted - b.accepted, a.attempted - b.attempted)
end

"""
    acceptance_rate(c::MoveCounter)

Fraction of accepted moves, or `0.0` if none were attempted.
"""
acceptance_rate(c::MoveCounter) = c.attempted == 0 ? 0.0 : c.accepted / c.attempted

"""
    MoveStatistics()

Mutable acceptance counters for translations, volume moves and deformations,
and the number of lattice reductions performed.
"""
Base.@kwdef mutable struct MoveStatistics
    translation::MoveCounter = MoveCounter()
    volume::MoveCounter = MoveCounter()
    deformation::MoveCounter = MoveCounter()
    reductions::Int = 0
end

function Base.copy(s::MoveStatistics)
    return MoveStatistics(s.translation, s.volume, s.deformation, s.reductions)
end
function Base.:-(a::MoveStatistics, b::MoveStatistics)
    return MoveStatistics(
        a.translation - b.translation,
        a.volume - b.volume,
        a.deformation - b.deformation,
        a.reductions - b.reductions,
    )
end
function Base.:+(a::MoveStatistics, b::MoveStatistics)
    return MoveStatistics(
        a.translation + b.translation,
        a.volume + b.volume,
        a.deformation + b.deformation,
        a.reductions + b.reductions,
    )
end

function Base.show(io::IO, s::MoveStatistics)
    r(c) = round(acceptance_rate(c); digits=4)
    return print(
        io,
        "MoveStatistics(translation=",
        r(s.translation),
        ", volume=",
        r(s.volume),
        ", deformation=",
        r(s.deformation),
        ", reductions=",
        s.reductions,
        ")",
    )
end

"""
    adapt!(params::MoveParameters, window::MoveStatistics, box::Box)

Tune the step sizes from the acceptance rates in `window` (the moves since
the last adaptation): each step grows by `adaptation_factor` when its move is
accepted more often than its target and shrinks when accepted less often,
never going below its lower bound. The displacement is also capped at half
the smallest cell height. Moves with no attempts in `window` are left alone.
"""
function adapt!(params::MoveParameters, window::MoveStatistics, box::Box)
    f = params.adaptation_factor
    if window.translation.attempted > 0
        acc = acceptance_rate(window.translation)
        cap = 0.5 * minimum(box_heights(box))
        if acc > params.target_translation
            params.max_displacement = max(
                min(params.max_displacement * f, cap), params.min_displacement
            )
        elseif acc < params.target_translation
            params.max_displacement = max(
                params.max_displacement / f, params.min_displacement
            )
        end
    end
    if window.volume.attempted > 0
        acc = acceptance_rate(window.volume)
        if acc > params.target_volume
            params.max_ln_volume *= f
        elseif acc < params.target_volume
            params.max_ln_volume = max(params.max_ln_volume / f, params.min_ln_volume)
        end
    end
    if window.deformation.attempted > 0
        acc = acceptance_rate(window.deformation)
        if acc > params.target_deformation
            params.max_deformation *= f
        elseif acc < params.target_deformation
            params.max_deformation = max(params.max_deformation / f, params.min_deformation)
        end
    end
    return params
end

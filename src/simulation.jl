"""
    CompressionProtocol(; kwargs...)

The three-stage FBMC compression run by [`compress!`](@ref):

1. `equilibration_cycles` cycles at `initial_pressure`,
2. `ramp_cycles` cycles with the pressure raised geometrically from
   `initial_pressure` to `final_pressure`,
3. `final_cycles` cycles at `final_pressure`.

Step sizes are adapted every `adaptation_interval` cycles in all stages
(`0` disables adaptation), and progress is reported every `log_interval`
cycles (`0` disables reporting).

# Keywords (defaults)

`initial_pressure = 0.1`, `final_pressure = 1e4`,
`equilibration_cycles = 100_000`, `ramp_cycles = 1_000_000`,
`final_cycles = 100_000`, `adaptation_interval = 500`, `log_interval = 10_000`.
"""
Base.@kwdef struct CompressionProtocol
    initial_pressure::Float64 = 0.1
    final_pressure::Float64 = 1e4
    equilibration_cycles::Int = 100_000
    ramp_cycles::Int = 1_000_000
    final_cycles::Int = 100_000
    adaptation_interval::Int = 500
    log_interval::Int = 10_000

    function CompressionProtocol(
        p0::Real,
        p1::Real,
        neq::Integer,
        nramp::Integer,
        nfin::Integer,
        nadapt::Integer,
        nlog::Integer,
    )
        (isfinite(p0) && p0 > 0 && isfinite(p1) && p1 > 0) ||
            throw(ArgumentError("pressures must be positive and finite; got $p0 and $p1"))
        min(neq, nramp, nfin, nadapt, nlog) >= 0 ||
            throw(ArgumentError("cycle counts and intervals must be non-negative"))
        return new(p0, p1, neq, nramp, nfin, nadapt, nlog)
    end
end

"""
    compress!([rng,] sys, protocol=CompressionProtocol();
              params=MoveParameters(), options=CycleOptions(),
              io=stdout, callback=nothing) -> NamedTuple

Run an FBMC compression of `sys` in place following `protocol`.
`params` is updated in place as the step sizes adapt.

Progress lines are written to `io` every `protocol.log_interval` cycles
(pass `io=nothing` to silence them). If given, `callback(sys, info)` is called
at the same points with `info = (; stage, cycle, pressure, statistics)`, where
`statistics` are the cumulative [`MoveStatistics`](@ref) of the stage.

Returns `(; pressure, volume, packing_fraction, statistics, elapsed)` where
`statistics` holds the [`MoveStatistics`](@ref) of each stage
(`equilibration`, `ramp`, `final`) and `elapsed` is the wall time in seconds.
"""
function compress!(
    rng::AbstractRNG,
    sys::HardSphereSystem,
    protocol::CompressionProtocol=CompressionProtocol();
    params::MoveParameters=MoveParameters(),
    options::CycleOptions=CycleOptions(),
    io::Union{IO,Nothing}=stdout,
    callback=nothing,
)
    p0, p1 = protocol.initial_pressure, protocol.final_pressure
    nramp = protocol.ramp_cycles
    ln_ratio = log(p1 / p0)
    t0 = time()

    eq = run_stage!(
        rng,
        sys,
        :equilibration,
        Returns(p0),
        protocol.equilibration_cycles,
        protocol,
        params,
        options,
        io,
        callback,
    )
    ramp = run_stage!(
        rng,
        sys,
        :ramp,
        c -> p0 * exp(ln_ratio * c / nramp),
        nramp,
        protocol,
        params,
        options,
        io,
        callback,
    )
    fin = run_stage!(
        rng,
        sys,
        :final,
        Returns(p1),
        protocol.final_cycles,
        protocol,
        params,
        options,
        io,
        callback,
    )

    return (
        pressure=p1,
        volume=volume(sys),
        packing_fraction=packing_fraction(sys),
        statistics=(equilibration=eq, ramp=ramp, final=fin),
        elapsed=time() - t0,
    )
end

function compress!(sys::HardSphereSystem, args...; kwargs...)
    return compress!(default_rng(), sys, args...; kwargs...)
end

const _STAGE_LABELS = Dict(:equilibration => "Equil.", :ramp => "Ramp", :final => "Final")

function run_stage!(
    rng::AbstractRNG,
    sys::HardSphereSystem,
    stage::Symbol,
    pressure_at::F,
    ncycles::Integer,
    protocol::CompressionProtocol,
    params::MoveParameters,
    options::CycleOptions,
    io::Union{IO,Nothing},
    callback,
) where {F}
    stats = MoveStatistics()
    snapshot = MoveStatistics()
    nadapt = protocol.adaptation_interval
    nlog = protocol.log_interval
    for cycle in 1:ncycles
        pressure = pressure_at(cycle)
        mc_cycle!(rng, sys, pressure, params, stats, options)
        if nadapt > 0 && cycle % nadapt == 0
            adapt!(params, stats - snapshot, sys.box)
            snapshot = copy(stats)
        end
        if nlog > 0 && cycle % nlog == 0
            io === nothing || _log_progress(io, stage, cycle, pressure, sys, params, stats)
            callback === nothing ||
                callback(sys, (; stage, cycle, pressure, statistics=stats))
        end
    end
    return stats
end

function _log_progress(io::IO, stage, cycle, pressure, sys, params, stats)
    @printf(
        io,
        "%s cycle %d: P = %.6g, V = %.6g, η = %.8f, T_acc = %.3f, V_acc = %.3f, D_acc = %.3f, max_def = %.4g, distort = %.3f\n",
        _STAGE_LABELS[stage],
        cycle,
        pressure,
        volume(sys),
        packing_fraction(sys),
        acceptance_rate(stats.translation),
        acceptance_rate(stats.volume),
        acceptance_rate(stats.deformation),
        params.max_deformation,
        distortion_metric(sys.box),
    )
    flush(io)
    return nothing
end

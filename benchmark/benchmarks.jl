# Time per Monte Carlo cycle for a few system sizes.
#
#     julia --project=. benchmark/benchmarks.jl
#
# Each system is first compressed to a dense state (βP = 1e3), then timed for
# a fixed number of cycles at that pressure, i.e. in the regime where FBMC
# spends most of its time.

using FloppyBox
using Printf
using Random

function dense_system(n, seed)
    rng = Xoshiro(seed)
    sys = cubic_lattice_system(n; packing_fraction=0.05, rng)
    protocol = CompressionProtocol(;
        initial_pressure=0.1,
        final_pressure=1e3,
        equilibration_cycles=1_000,
        ramp_cycles=50_000,
        final_cycles=1_000,
        log_interval=0,
    )
    params = MoveParameters()
    compress!(rng, sys, protocol; params, io=nothing)
    return rng, sys, params
end

function time_cycles(rng, sys, params, pressure, ncycles)
    stats = MoveStatistics()
    options = CycleOptions()
    mc_cycle!(rng, sys, pressure, params, stats, options) # compile
    t = @elapsed for _ in 1:ncycles
        mc_cycle!(rng, sys, pressure, params, stats, options)
    end
    return t, stats
end

function main()
    println("FloppyBox.jl v", pkgversion(FloppyBox), " on Julia ", VERSION)
    @printf("%6s %12s %14s %12s %10s\n", "N", "cycles", "µs/cycle", "cycles/s", "η")
    for (n, ncycles) in (
        (1, 2_000_000),
        (4, 1_000_000),
        (8, 500_000),
        (16, 200_000),
        (32, 50_000),
        (64, 10_000),
    )
        rng, sys, params = dense_system(n, 1)
        t, _ = time_cycles(rng, sys, params, 1e3, ncycles)
        @printf(
            "%6d %12d %14.3f %12.3g %10.4f\n",
            n,
            ncycles,
            1e6 * t / ncycles,
            ncycles / t,
            packing_fraction(sys)
        )
    end
end

main()

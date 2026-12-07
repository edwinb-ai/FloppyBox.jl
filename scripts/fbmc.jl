#!/usr/bin/env julia
# Command-line FBMC compression of hard spheres / binary hard-sphere mixtures.
#
# Setup (once):
#     julia --project=scripts -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
# Run:
#     julia --project=scripts scripts/fbmc.jl -n 4 --final-pressure 1e4 --pathname out/
#
# Writes initial.xyz, final.xyz and packing_results.txt to --pathname.

using ArgParse
using FloppyBox
using Printf
using Random

function parse_commandline(args)
    s = ArgParseSettings(;
        description="Floppy-box Monte Carlo compression of hard spheres."
    )
    @add_arg_table! s begin
        "--num-particles", "-n"
        help = "total number of particles"
        arg_type = Int
        default = 1
        "--size-ratio", "-q"
        help = "size ratio sigma_B / sigma_A"
        arg_type = Float64
        default = 1.0
        "--composition", "-x"
        help = "composition x = N_B / N; 0 gives a monodisperse system"
        arg_type = Float64
        default = 0.0
        "--sigma-A", "-s"
        help = "diameter of species A (the unit of length)"
        arg_type = Float64
        default = 1.0
        "--initial-packing-fraction", "-e"
        help = "packing fraction of the initial simple-cubic configuration"
        arg_type = Float64
        default = 0.05
        "--initial-pressure"
        help = "initial reduced pressure βPσ_A³"
        arg_type = Float64
        default = 0.1
        "--final-pressure"
        help = "final reduced pressure βPσ_A³"
        arg_type = Float64
        default = 10_000.0
        "--init-equilibration-cycles"
        help = "cycles at the initial pressure"
        arg_type = Int
        default = 100_000
        "--equilibration-cycles"
        help = "cycles of the geometric pressure ramp"
        arg_type = Int
        default = 1_000_000
        "--final-equilibration-cycles"
        help = "cycles at the final pressure"
        arg_type = Int
        default = 100_000
        "--move-acceptance", "-d"
        help = "target acceptance rate of translations"
        arg_type = Float64
        default = 0.2
        "--volume-acceptance", "-v"
        help = "target acceptance rate of volume moves"
        arg_type = Float64
        default = 0.15
        "--deform-acceptance", "-f"
        help = "target acceptance rate of deformation moves"
        arg_type = Float64
        default = 0.15
        "--min-displacement"
        help = "lower bound of the maximum displacement"
        arg_type = Float64
        default = 1e-3
        "--min-volume-change"
        help = "lower bound of the maximum ln(V) change"
        arg_type = Float64
        default = 1e-3
        "--min-deformation"
        help = "lower bound of the maximum deformation"
        arg_type = Float64
        default = 0.01
        "--adaptation-interval"
        help = "cycles between step-size adaptations"
        arg_type = Int
        default = 500
        "--adaptation-factor"
        help = "multiplicative step-size change per adaptation (> 1)"
        arg_type = Float64
        default = 1.02
        "--volume-probability"
        help = "probability per cycle of a volume move"
        arg_type = Float64
        default = 0.25
        "--deform-probability"
        help = "probability per cycle of a deformation move"
        arg_type = Float64
        default = 0.25
        "--reduction-threshold"
        help = "distortion metric that triggers a lattice reduction"
        arg_type = Float64
        default = 1.5
        "--min-height-ratio"
        help = "reject cells thinner than this times the largest diameter (0 disables; versions < 1.0 used 0.75)"
        arg_type = Float64
        default = 0.0
        "--log-interval"
        help = "cycles between progress lines"
        arg_type = Int
        default = 10_000
        "--seed"
        help = "random seed (omit for a random one)"
        arg_type = Int
        "--pathname"
        help = "output directory (created if missing; default: current directory)"
        arg_type = String
        default = ""
    end
    return parse_args(args, s)
end

function print_box(io, sys)
    o = box_orthogonality(sys.box)
    println(io, "Box matrix:")
    for i in 1:3
        @printf(
            io,
            "  %10.5f %10.5f %10.5f\n",
            sys.box.h[i, 1],
            sys.box.h[i, 2],
            sys.box.h[i, 3]
        )
    end
    @printf(io, "Angle deviations from 90°: %.2f°\n", o.angle_deviation)
    @printf(io, "Aspect ratio: %.3f\n", o.aspect_ratio)
    @printf(io, "Distortion metric: %.4f\n", o.distortion_metric)
end

function main(args=ARGS)
    a = parse_commandline(args)
    seed = something(a["seed"], rand(Random.RandomDevice(), UInt32))
    rng = Xoshiro(seed)

    outdir = isempty(a["pathname"]) ? pwd() : mkpath(a["pathname"])

    sys = cubic_lattice_system(
        a["num-particles"];
        composition=a["composition"],
        size_ratio=a["size-ratio"],
        sigma_A=a["sigma-A"],
        packing_fraction=a["initial-packing-fraction"],
        rng,
    )
    params = MoveParameters(;
        target_translation=a["move-acceptance"],
        target_volume=a["volume-acceptance"],
        target_deformation=a["deform-acceptance"],
        adaptation_factor=a["adaptation-factor"],
        min_displacement=a["min-displacement"],
        min_ln_volume=a["min-volume-change"],
        min_deformation=a["min-deformation"],
    )
    options = CycleOptions(;
        volume_probability=a["volume-probability"],
        deformation_probability=a["deform-probability"],
        reduction_threshold=a["reduction-threshold"],
        min_height_ratio=a["min-height-ratio"],
    )
    protocol = CompressionProtocol(;
        initial_pressure=a["initial-pressure"],
        final_pressure=a["final-pressure"],
        equilibration_cycles=a["init-equilibration-cycles"],
        ramp_cycles=a["equilibration-cycles"],
        final_cycles=a["final-equilibration-cycles"],
        adaptation_interval=a["adaptation-interval"],
        log_interval=a["log-interval"],
    )

    ncycles = protocol.equilibration_cycles + protocol.ramp_cycles + protocol.final_cycles
    println("FloppyBox.jl v", pkgversion(FloppyBox), "  (seed = ", seed, ")")
    println(
        "Initialized ",
        nparticles(sys),
        " particles, η = ",
        round(packing_fraction(sys); digits=6),
    )
    println("Pressure ramp: ", protocol.initial_pressure, " → ", protocol.final_pressure)
    println(
        "Cycles: ",
        protocol.equilibration_cycles,
        " + ",
        protocol.ramp_cycles,
        " + ",
        protocol.final_cycles,
        " = ",
        ncycles,
    )
    println("Lattice reduction threshold: ", options.reduction_threshold)
    println("Adaptation interval: ", protocol.adaptation_interval, " cycles")

    initial_path = write_xyz(joinpath(outdir, "initial.xyz"), sys)
    println("Initial configuration written to ", initial_path, "\n")

    result = compress!(rng, sys, protocol; params, options)

    println("\n=== FINAL STATISTICS ===")
    @printf("Wall time: %.2f s (%.3g cycles/s)\n", result.elapsed, ncycles / result.elapsed)
    for stage in (:equilibration, :ramp, :final)
        st = result.statistics[stage]
        @printf(
            "%-14s T_acc = %.4f  V_acc = %.4f  D_acc = %.4f  reductions = %d\n",
            stage,
            acceptance_rate(st.translation),
            acceptance_rate(st.volume),
            acceptance_rate(st.deformation),
            st.reductions,
        )
    end

    println("\nFinal box:")
    print_box(stdout, sys)
    reduced, C = lattice_reduce!(sys; threshold=1.05, max_iter=100)
    if reduced
        @printf("\nFinal lattice reduction lowered the distortion to %.4f\n", C)
        print_box(stdout, sys)
    else
        println("\nFinal lattice reduction: no further improvement")
    end

    println("\nFinal adaptive parameters:")
    @printf(
        "Max displacement: %.4g (min %.4g)\n",
        params.max_displacement,
        params.min_displacement
    )
    @printf(
        "Max ln(V) change: %.4g (min %.4g)\n", params.max_ln_volume, params.min_ln_volume
    )
    @printf(
        "Max deformation:  %.4g (min %.4g)\n",
        params.max_deformation,
        params.min_deformation
    )

    η = packing_fraction(sys)
    V = volume(sys)
    println("\nFinal State:")
    println("Final pressure: ", round(result.pressure; digits=6))
    println("Final volume: ", round(V; digits=6))
    println("Final packing fraction: ", round(η; digits=8))
    open(joinpath(outdir, "packing_results.txt"), "w") do io
        println(io, "Final pressure: ", round(result.pressure; digits=6))
        println(io, "Final volume: ", round(V; digits=6))
        println(io, "Final packing fraction: ", round(η; digits=8))
        return println(io, "Seed: ", seed)
    end

    println()
    valid = check_configuration(sys)
    final_path = write_xyz(joinpath(outdir, "final.xyz"), sys)
    println("Final configuration written to ", final_path)
    return valid ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end

using FloppyBox
using FloppyBox: image_overlap, self_image_overlap, minimum_image, shortest_lattice_vector
using FloppyBox: reduce_basis, _wrap01
using LinearAlgebra
using Random
using StaticArrays
using Test
using Aqua

# Random right-handed triclinic cell with distortion of order `skew`.
function random_box(rng; L=1.0 + 2rand(rng), skew=0.6)
    while true
        h = L * (I + skew * (2 * rand(rng, 3, 3) .- 1))
        det(h) > 0.05 * L^3 && return Box(h)
    end
end

# Brute-force minimum image distance over a large block of images.
function brute_min_image(box, ds; R=6)
    best = Inf
    for n1 in (-R):R, n2 in (-R):R, n3 in (-R):R
        best = min(best, norm(box.h * (ds + SVector(n1, n2, n3))))
    end
    return best
end

function brute_shortest(box; R=6)
    best = Inf
    for n1 in (-R):R, n2 in (-R):R, n3 in (-R):R
        (n1, n2, n3) == (0, 0, 0) && continue
        best = min(best, norm(box.h * SVector(n1, n2, n3)))
    end
    return best
end

# Sorted multiset of all pair minimum-image distances, a fingerprint of the
# physical configuration that is independent of the cell basis.
function pair_fingerprint(sys)
    return sort([
        minimum_image_distance(sys, i, j) for i in 1:nparticles(sys) for
        j in (i + 1):nparticles(sys)
    ])
end

@testset verbose = true "FloppyBox.jl" begin
    @testset "Code quality (Aqua)" begin
        Aqua.test_all(FloppyBox)
    end

    @testset "Box" begin
        b = Box(2.0)
        @test volume(b) ≈ 8
        @test box_heights(b) ≈ [2, 2, 2]
        @test distortion_metric(b) ≈ 1
        @test Box(1, 2, 3).h == Diagonal([1.0, 2.0, 3.0])
        @test Box(1, 2, 3) isa Box{Float64}
        @test Box(1.0f0) isa Box{Float32}

        h = [2.0 0.5 0.3; 0.0 1.5 0.2; 0.1 0.0 1.0]
        b = Box(h)
        @test b.h_inv * b.h ≈ I
        @test volume(b) ≈ det(h)
        v = [h[:, k] for k in 1:3]
        @test box_heights(b)[1] ≈ det(h) / norm(cross(v[2], v[3]))
        @test box_heights(b)[3] ≈ det(h) / norm(cross(v[1], v[2]))
        @test distortion_metric(b) > 1
        o = box_orthogonality(Box(3.0))
        @test o.angle_deviation ≈ 0 atol = 1e-10
        @test o.aspect_ratio ≈ 1

        @test_throws ArgumentError Box([1.0 0 0; 0 1 0; 0 0 -1])   # left-handed
        @test_throws ArgumentError Box(zeros(3, 3))
        @test_throws DimensionMismatch Box(ones(2, 2))
        @test distortion_metric([1.0 0 0; 0 1 0; 0 0 -1]) == Inf
    end

    @testset "Fractional wrapping" begin
        for x in (-1e-17, -0.0, 0.0, 0.25, 1.0, 3.75, -2.5, prevfloat(1.0), -prevfloat(1.0))
            y = _wrap01(x)
            @test 0 <= y < 1
        end
        @test _wrap01(-1e-17) == 0
        @test _wrap01(3.75) ≈ 0.75
    end

    @testset "Exact image search in skewed cells" begin
        rng = Xoshiro(20261207)
        for _ in 1:300
            box = random_box(rng)
            ds = SVector{3}(2 .* rand(rng, 3) .- 1)
            dmin = brute_min_image(box, ds)
            @test minimum_image(box, ds)[2] ≈ dmin
            # Contact distances straddling the true minimum distance
            @test image_overlap(box, ds, dmin * (1 + 1e-9))
            @test !image_overlap(box, ds, dmin * (1 - 1e-9))
            lmin = brute_shortest(box)
            @test shortest_lattice_vector(box) ≈ lmin
            @test self_image_overlap(box, lmin * (1 + 1e-9))
            @test !self_image_overlap(box, lmin * (1 - 1e-9))
        end
        # A strongly sheared cell where the 27 neighbouring cells do not suffice
        box = Box([1.0 3.7 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0])
        ds = SVector(0.0, 0.5, 0.0)
        @test minimum_image(box, ds)[2] ≈ brute_min_image(box, ds)
    end

    @testset "HardSphereSystem construction" begin
        box = Box(3.0)
        sys = HardSphereSystem(box, [[0.5, 0.5, 0.5], [3.5, -0.5, 1.0]], [1.0, 0.5])
        @test nparticles(sys) == 2
        @test all(s -> all(0 .<= s .< 1), sys.positions)
        @test cartesian_positions(sys)[2] ≈ [0.5, 2.5, 1.0]
        @test sys.max_diameter == 1.0
        @test packing_fraction(sys) ≈ (π / 6) * (1 + 0.125) / 27
        @test minimum_image_distance(sys, 1, 2) ≈ norm([0.0, 1.0, 0.5])
        @test !has_overlap(sys)
        sysf = HardSphereSystem(box, [[0.1, 0.2, 0.3]], [1.0]; fractional=true)
        @test cartesian_positions(sysf)[1] ≈ [0.3, 0.6, 0.9]
        @test_throws ArgumentError HardSphereSystem(box, SVector{3,Float64}[], Float64[])
        @test_throws DimensionMismatch HardSphereSystem(box, [[0, 0, 0]], [1.0, 1.0])
        @test_throws ArgumentError HardSphereSystem(box, [[0, 0, 0]], [-1.0])

        c = copy(sys)
        c.positions[1] = SVector(0.0, 0.0, 0.0)
        @test sys.positions[1] != c.positions[1]
    end

    @testset "cubic_lattice_system" begin
        for n in (1, 2, 4, 7, 8, 27, 30), x in (0.0, 0.5), q in (0.3, 1.0)
            sys = cubic_lattice_system(
                n; composition=x, size_ratio=q, packing_fraction=0.1, rng=Xoshiro(n)
            )
            @test nparticles(sys) == n
            @test count(==(2), sys.species) == round(Int, n * x)
            @test !has_overlap(sys)
            # Exact unless the lattice spacing had to be raised to the largest diameter
            @test packing_fraction(sys) <= 0.1 * (1 + 1e-12)
            q == 1.0 && @test packing_fraction(sys) ≈ 0.1
        end
        # Requested density too high for a simple-cubic start: cell is enlarged
        sys = cubic_lattice_system(8; packing_fraction=0.6)
        @test !has_overlap(sys)
        @test packing_fraction(sys) ≈ π / 6
        @test_throws ArgumentError cubic_lattice_system(0)
        @test_throws ArgumentError cubic_lattice_system(4; packing_fraction=1.2)
        @test_throws ArgumentError cubic_lattice_system(4; composition=-0.1)
    end

    @testset "Overlap detection" begin
        box = Box(4.0)
        sys = HardSphereSystem(box, [[1.0, 1.0, 1.0], [1.9, 1.0, 1.0]], [1.0, 1.0])
        @test has_overlap(sys)
        @test overlaps_particle(sys, 1)
        @test !check_configuration(sys; io=devnull)
        # Overlap across the periodic boundary
        sys = HardSphereSystem(box, [[0.2, 1.0, 1.0], [3.5, 1.0, 1.0]], [1.0, 1.0])
        @test has_overlap(sys)
        # Additive mixture: contact distance (σᵢ + σⱼ)/2
        sys = HardSphereSystem(box, [[1.0, 1.0, 1.0], [1.8, 1.0, 1.0]], [1.0, 0.5])
        @test !has_overlap(sys)
        @test check_configuration(sys; io=devnull)
        # Self-image overlap in a cell thinner than a diameter
        sys = HardSphereSystem(Box(0.9, 3.0, 3.0), [[0.1, 0.1, 0.1]], [1.0])
        @test has_overlap(sys)
        @test !check_configuration(sys; io=devnull)
        # Trial box argument does not modify the system
        sys = HardSphereSystem(Box(3.0), [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], [1.0, 1.0])
        @test !has_overlap(sys)
        @test has_overlap(sys, Box(1.5))
        @test volume(sys) ≈ 27
    end

    @testset "Lattice reduction" begin
        rng = Xoshiro(7)
        sys = cubic_lattice_system(8; packing_fraction=0.3, rng)
        # Express the same lattice in a badly skewed basis: h′ = h U, s′ = U⁻¹ s
        U = [1 3 0; 0 1 0; 0 0 1] * [1 0 0; 0 1 0; -2 1 1] * [1 0 0; 0 1 -1; 0 0 1]
        @test det(U) ≈ 1
        h = sys.box.h * U
        skewed = HardSphereSystem(
            Box(h), [inv(U) * s for s in sys.positions], sys.diameters; fractional=true
        )
        @test distortion_metric(skewed.box) > 3
        @test pair_fingerprint(skewed) ≈ pair_fingerprint(sys)

        reduced, C = lattice_reduce!(skewed; threshold=1.0 + 1e-9)
        @test reduced
        @test C ≈ 1 atol = 1e-8
        @test volume(skewed) ≈ volume(sys)
        @test pair_fingerprint(skewed) ≈ pair_fingerprint(sys)
        @test all(s -> all(0 .<= s .< 1), skewed.positions)
        @test !has_overlap(skewed)

        # Already reduced: nothing to do
        @test lattice_reduce!(sys) == (false, distortion_metric(sys.box))

        # Random skewed cells: reduction never increases distortion and keeps the lattice
        for _ in 1:50
            box = random_box(rng; skew=1.0)
            h2, Uinv, _ = reduce_basis(box.h; threshold=1.0)
            @test abs(det(Uinv)) == 1
            @test distortion_metric(h2) <= distortion_metric(box.h) + 1e-12
            @test h2 * Uinv ≈ box.h
        end
    end

    @testset "Parameters and statistics" begin
        p = MoveParameters()
        @test p.max_displacement == 1.0
        @test MoveParameters(max_displacement=2).max_displacement === 2.0
        @test_throws ArgumentError MoveParameters(target_volume=1.5)
        @test_throws ArgumentError MoveParameters(adaptation_factor=0.9)
        @test_throws ArgumentError MoveParameters(min_deformation=-1)
        @test_throws ArgumentError CycleOptions(
            volume_probability=0.7, deformation_probability=0.5
        )
        @test_throws ArgumentError CycleOptions(reduction_threshold=0.5)
        @test_throws ArgumentError CompressionProtocol(initial_pressure=-1)
        @test_throws ArgumentError CompressionProtocol(ramp_cycles=-1)

        c = MoveCounter(3, 10) + MoveCounter(1, 2)
        @test c == MoveCounter(4, 12)
        @test acceptance_rate(c) ≈ 1 / 3
        @test acceptance_rate(MoveCounter()) == 0.0

        box = Box(10.0)
        p = MoveParameters(max_displacement=1.0, max_ln_volume=0.1, max_deformation=0.1)
        hi = MoveStatistics(MoveCounter(9, 10), MoveCounter(9, 10), MoveCounter(9, 10), 0)
        adapt!(p, hi, box)
        @test p.max_displacement ≈ 1.02
        @test p.max_ln_volume ≈ 0.102
        @test p.max_deformation ≈ 0.102
        lo = MoveStatistics(MoveCounter(0, 10), MoveCounter(0, 10), MoveCounter(0, 10), 0)
        for _ in 1:1000
            adapt!(p, lo, box)
        end
        @test p.max_displacement == p.min_displacement
        @test p.max_ln_volume == p.min_ln_volume
        @test p.max_deformation == p.min_deformation
        # Displacement capped at half the smallest cell height
        p = MoveParameters(max_displacement=0.99)
        adapt!(p, hi, Box(2.0))
        @test p.max_displacement == 1.0
        # No attempts: nothing changes
        p = MoveParameters()
        adapt!(p, MoveStatistics(), box)
        @test p.max_displacement == 1.0

        s = MoveStatistics(MoveCounter(5, 10), MoveCounter(1, 2), MoveCounter(0, 3), 4)
        d = s - copy(s)
        @test d.translation == MoveCounter() && d.reductions == 0
        @test (s + s).volume == MoveCounter(2, 4)
    end

    @testset "Moves preserve validity" begin
        rng = Xoshiro(11)
        sys = cubic_lattice_system(
            6; composition=0.5, size_ratio=0.6, packing_fraction=0.3, rng
        )
        for _ in 1:2000
            translation_move!(rng, sys, 0.5)
        end
        @test !has_overlap(sys)
        P = 20.0
        nv = 0
        for _ in 1:2000
            V = volume(sys)
            if volume_move!(rng, sys, P, 0.2; min_height=0.75)
                nv += 1
                @test volume(sys) != V
            else
                @test volume(sys) == V
            end
            deformation_move!(rng, sys, P, 0.2; min_height=0.75)
        end
        @test nv > 0
        @test !has_overlap(sys)
        @test minimum(box_heights(sys.box)) >= 0.75 * sys.max_diameter

        # Rejected cell moves leave the system untouched
        sys2 = copy(sys)
        @test !volume_move!(rng, sys2, 1e12, 0.5) || volume(sys2) < volume(sys)
        @test all(sys2.positions .== sys.positions)

        # Default-RNG convenience methods
        @test translation_move!(sys, 0.1) isa Bool
        @test volume_move!(sys, 1.0, 0.01) isa Bool
        @test deformation_move!(sys, 1.0, 0.01) isa Bool
    end

    @testset "mc_cycle! bookkeeping" begin
        rng = Xoshiro(3)
        sys = cubic_lattice_system(5; packing_fraction=0.2, rng)
        params = MoveParameters()
        stats = MoveStatistics()
        opts = CycleOptions(volume_probability=0.5, deformation_probability=0.5)
        for _ in 1:400
            mc_cycle!(rng, sys, 5.0, params, stats, opts)
        end
        @test stats.translation.attempted == 400 * 5
        @test stats.volume.attempted + stats.deformation.attempted == 400
        @test 0 < stats.volume.accepted <= stats.volume.attempted
        @test 0 < stats.deformation.accepted <= stats.deformation.attempted
        @test !has_overlap(sys)
        # No cell moves at all
        stats = MoveStatistics()
        mc_cycle!(
            rng,
            sys,
            5.0,
            params,
            stats,
            CycleOptions(volume_probability=0, deformation_probability=0),
        )
        @test stats.volume.attempted == stats.deformation.attempted == 0
        @test mc_cycle!(sys, 5.0, params, MoveStatistics()) isa MoveStatistics
    end

    @testset "Hot loop is allocation free and type stable" begin
        function run_cycles!(rng, sys, p, st, o, n)
            for _ in 1:n
                mc_cycle!(rng, sys, 20.0, p, st, o)
            end
            return st
        end
        rng = Xoshiro(1)
        sys = cubic_lattice_system(8; packing_fraction=0.3, rng)
        p, st = MoveParameters(), MoveStatistics()
        o = CycleOptions(volume_probability=0.5, deformation_probability=0.5)
        run_cycles!(rng, sys, p, st, o, 2_000)
        @test (@allocated run_cycles!(rng, sys, p, st, o, 2_000)) == 0
        @test st.reductions > 0
        @inferred mc_cycle!(rng, sys, 20.0, p, st, o)
        @inferred has_overlap(sys)
        @inferred translation_move!(rng, sys, 0.1)
        @inferred volume_move!(rng, sys, 1.0, 0.1)
        @inferred deformation_move!(rng, sys, 1.0, 0.1)
        @inferred lattice_reduce!(sys)
    end

    @testset "Detailed balance: dilute limit" begin
        # For N particles that barely interact, ln V moves sample
        # p(V) ∝ V^N exp(-βPV), so ⟨βPV⟩ = N + 1.
        rng = Xoshiro(2024)
        N, P = 3, 1e-3
        sys = HardSphereSystem(Box(100.0), [rand(rng, 3) * 100 for _ in 1:N], fill(0.01, N))
        params = MoveParameters(
            max_displacement=50.0, max_ln_volume=0.5, max_deformation=5.0
        )
        opts = CycleOptions(volume_probability=1.0, deformation_probability=0.0)
        stats = MoveStatistics()
        acc = 0.0
        ncycles = 200_000
        for _ in 1:ncycles
            mc_cycle!(rng, sys, P, params, stats, opts)
            acc += P * volume(sys)
        end
        @test acc / ncycles ≈ N + 1 rtol = 0.05
    end

    @testset "Close packing: known crystal structures" begin
        # FBMC is a stochastic search: as in practice, run a few independent
        # compressions and keep the densest.
        function best_packing(n; nruns, ramp, kwargs...)
            best = 0.0
            for seed in 1:nruns
                rng = Xoshiro(seed)
                sys = cubic_lattice_system(n; packing_fraction=0.05, rng, kwargs...)
                proto = CompressionProtocol(;
                    initial_pressure=0.1,
                    final_pressure=1e4,
                    equilibration_cycles=2_000,
                    ramp_cycles=ramp,
                    final_cycles=10_000,
                    adaptation_interval=50,
                    log_interval=0,
                )
                res = compress!(
                    rng,
                    sys,
                    proto;
                    params=MoveParameters(adaptation_factor=1.05),
                    io=nothing,
                )
                @test !has_overlap(sys)
                best = max(best, res.packing_fraction)
            end
            return best
        end
        η_fcc = π / sqrt(18)
        # One and four monodisperse spheres per cell: fcc
        η1 = best_packing(1; nruns=8, ramp=60_000)
        @test η1 ≈ η_fcc rtol = 2e-3
        @test η1 < η_fcc
        η4 = best_packing(4; nruns=4, ramp=100_000)
        @test η4 ≈ η_fcc rtol = 2e-3
        @test η4 < η_fcc
        # Binary AB with q = 0.414 < √2 - 1: rock salt (NaCl), η = η_fcc (1 + q³)
        q = 0.414
        ηAB = best_packing(2; nruns=4, ramp=100_000, composition=0.5, size_ratio=q)
        @test ηAB ≈ η_fcc * (1 + q^3) rtol = 2e-3
        @test ηAB < η_fcc * (1 + q^3)
    end

    @testset "compress! driver" begin
        sys = cubic_lattice_system(4; packing_fraction=0.05, rng=Xoshiro(5))
        proto = CompressionProtocol(;
            initial_pressure=0.1,
            final_pressure=100.0,
            equilibration_cycles=500,
            ramp_cycles=2_000,
            final_cycles=500,
            adaptation_interval=50,
            log_interval=500,
        )
        buf = IOBuffer()
        calls = Ref(0)
        res = compress!(
            Xoshiro(5), sys, proto; io=buf, callback=(s, info) -> (calls[] += 1)
        )
        log = String(take!(buf))
        @test occursin("Equil. cycle", log) &&
            occursin("Ramp cycle 2000", log) &&
            occursin("Final cycle", log)
        @test calls[] == 1 + 4 + 1
        @test res.pressure == 100.0
        @test res.packing_fraction ≈ packing_fraction(sys)
        @test res.statistics.ramp.translation.attempted == 2_000 * 4
        @test res.statistics.equilibration.translation.attempted == 500 * 4
        @test res.packing_fraction > 0.3
        @test !has_overlap(sys)

        # Reproducible for a given seed
        run(seed) = compress!(
            Xoshiro(seed), cubic_lattice_system(3; rng=Xoshiro(seed)), proto; io=nothing
        ).packing_fraction
        @test run(9) == run(9)

        # Default-RNG method and silent logging
        @test compress!(
            cubic_lattice_system(2),
            CompressionProtocol(equilibration_cycles=10, ramp_cycles=10, final_cycles=10);
            io=nothing,
        ).pressure == 1e4
    end

    @testset "Extended XYZ round trip" begin
        rng = Xoshiro(42)
        sys = cubic_lattice_system(
            6; composition=1 / 3, size_ratio=0.5, packing_fraction=0.2, rng
        )
        for _ in 1:200
            mc_cycle!(rng, sys, 10.0, MoveParameters(), MoveStatistics())
        end
        path = joinpath(mktempdir(), "conf.xyz")
        @test write_xyz(path, sys; comment="test") == path
        back = read_xyz(path)
        @test back.box.h ≈ sys.box.h
        @test back.diameters == sys.diameters
        @test back.species == sys.species
        @test cartesian_positions(back) ≈ cartesian_positions(sys)
        @test pair_fingerprint(back) ≈ pair_fingerprint(sys)

        # Original FloppyBox format (no pbc key) and string species
        io = IOBuffer("""
        2
        Lattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3:radius:R:1
        Na 0.5 0.5 0.5 0.5
        Cl 1.5 1.5 1.5 0.25
        """)
        s = read_xyz(io)
        @test s.species == [1, 2]
        @test s.diameters == [1.0, 0.5]
        @test_throws ArgumentError read_xyz(IOBuffer("1\nno lattice here\n1 0 0 0 0.5\n"))
    end
end

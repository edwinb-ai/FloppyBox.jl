# Extended XYZ input/output (readable by OVITO, ASE and similar tools).

const _XYZ_PROPERTIES = "type:I:1:pos:R:3:radius:R:1"

"""
    write_xyz(filename_or_io, sys::HardSphereSystem; comment="")

Write the configuration in extended XYZ format: the cell as the `Lattice`
vectors, then one line `type x y z radius` per particle with Cartesian
coordinates inside the primary cell. Numbers are written with full precision,
so [`read_xyz`](@ref) restores the configuration exactly.
"""
function write_xyz(io::IO, sys::HardSphereSystem; comment::AbstractString="")
    h = sys.box.h
    println(io, nparticles(sys))
    print(io, "Lattice=\"")
    join(
        io,
        (h[1, 1], h[2, 1], h[3, 1], h[1, 2], h[2, 2], h[3, 2], h[1, 3], h[2, 3], h[3, 3]),
        ' ',
    )
    print(io, "\" Properties=", _XYZ_PROPERTIES, " pbc=\"T T T\"")
    isempty(comment) || print(io, ' ', replace(comment, '\n' => ' '))
    println(io)
    for (s, σ, t) in zip(sys.positions, sys.diameters, sys.species)
        r = h * s
        println(io, t, ' ', r[1], ' ', r[2], ' ', r[3], ' ', σ / 2)
    end
    return nothing
end

function write_xyz(filename::AbstractString, sys::HardSphereSystem; kwargs...)
    open(io -> write_xyz(io, sys; kwargs...), filename, "w")
    return filename
end

"""
    read_xyz(filename_or_io) -> HardSphereSystem

Read a configuration written by [`write_xyz`](@ref) (or any extended XYZ file
with a `Lattice`, a 3-column `pos` property, a `radius` or `diameter`
property and, optionally, an integer `type`/`species` property). Files without
a `Properties` key are read as `type x y z radius`. String species are numbered
in order of first appearance.
"""
function read_xyz(io::IO)
    n = parse(Int, strip(readline(io)))
    header = readline(io)
    mlat = match(r"Lattice=\"([^\"]*)\"", header)
    mlat === nothing &&
        throw(ArgumentError("extended XYZ header has no Lattice=\"...\" entry"))
    lat = parse.(Float64, split(mlat.captures[1]))
    length(lat) == 9 ||
        throw(ArgumentError("Lattice must have 9 numbers, got $(length(lat))"))
    box = Box(reshape(lat, 3, 3))

    mprop = match(r"Properties=(\S+)", header)
    cols = _parse_properties(mprop === nothing ? _XYZ_PROPERTIES : mprop.captures[1])
    haskey(cols, "pos") || throw(ArgumentError("Properties has no pos column"))
    size_key = if haskey(cols, "radius")
        "radius"
    elseif haskey(cols, "diameter")
        "diameter"
    else
        ""
    end
    isempty(size_key) && throw(ArgumentError("Properties has no radius or diameter column"))
    type_key = if haskey(cols, "type")
        "type"
    elseif haskey(cols, "species")
        "species"
    else
        ""
    end

    positions = Vector{SVector{3,Float64}}(undef, n)
    diameters = Vector{Float64}(undef, n)
    labels = Vector{String}(undef, n)
    for i in 1:n
        f = split(readline(io))
        p = cols["pos"]
        positions[i] = SVector(
            parse(Float64, f[p]), parse(Float64, f[p + 1]), parse(Float64, f[p + 2])
        )
        d = parse(Float64, f[cols[size_key]])
        diameters[i] = size_key == "radius" ? 2d : d
        labels[i] = isempty(type_key) ? "1" : f[cols[type_key]]
    end
    species = if all(l -> tryparse(Int, l) !== nothing, labels)
        parse.(Int, labels)
    else
        order = unique(labels)
        [findfirst(==(l), order) for l in labels]
    end
    return HardSphereSystem(box, positions, diameters; species=species)
end

read_xyz(filename::AbstractString) = open(read_xyz, filename)

# Map each property name to its first column (1-based) in the data lines.
function _parse_properties(spec::AbstractString)
    parts = split(spec, ':')
    length(parts) % 3 == 0 || throw(ArgumentError("malformed Properties entry: $spec"))
    cols = Dict{String,Int}()
    col = 1
    for k in 1:3:length(parts)
        cols[lowercase(parts[k])] = col
        col += parse(Int, parts[k + 2])
    end
    return cols
end

"""
    read_setup(path) -> NamedTuple

Read a TOML setup file. The file is the LaMEM-style input: source code stays
in `src/`, and a run is completely described by this file.

Required keys live in `[run]`:
- `problem`: `shear_band`, `rectangle`, `rotated`, `brick`, `prism`,
  `sinking_inclusion`, `simple_shear`
- `mode`: `monolithic`, `nested`, `justrelax`
- `dimension`: 2 or 3
"""
function read_setup(path::AbstractString)
    isfile(path) || throw(ArgumentError("setup file not found: $path"))
    raw = TOML.parsefile(path)
    run = get(raw, "run", Dict{String, Any}())
    problem = String(get(run, "problem", "shear_band"))
    mode = String(get(run, "mode", "monolithic"))
    dimension = Int(get(run, "dimension", problem in ("brick", "prism") ? 3 : 2))
    mode in ("monolithic", "nested", "justrelax") ||
        throw(ArgumentError("mode must be monolithic, nested, or justrelax, got $mode"))
    dimension in (2, 3) || throw(ArgumentError("dimension must be 2 or 3, got $dimension"))
    output = String(get(run, "output", joinpath("output", splitext(basename(path))[1])))
    return (;
        path = abspath(path),
        problem,
        mode,
        dimension,
        n = Int(get(run, "n", _default_n(problem, dimension))),
        steps = Int(get(run, "steps", problem == "shear_band" ? 10 : 1)),
        dt = Float64(get(run, "dt", problem == "shear_band" ? 0.25 : 1.0)),
        output,
        verbose = Bool(get(run, "verbose", true)),
        coupling = get(raw, "coupling", Dict{String, Any}()),
        mesh = get(raw, "mesh", Dict{String, Any}()),
        markers = get(raw, "markers", Dict{String, Any}()),
        raw,
    )
end

function setup_markers(setup)
    markers = setup.markers
    isempty(markers) && return nothing
    enabled = Bool(get(markers, "enabled", false))
    enabled || return nothing
    kwargs = Dict{Symbol, Any}(:enabled => true)
    haskey(markers, "nxcell") && (kwargs[:nxcell] = Int(markers["nxcell"]))
    haskey(markers, "history") && (kwargs[:history] = Bool(markers["history"]))
    haskey(markers, "rotate") && (kwargs[:rotate] = Bool(markers["rotate"]))
    return (; kwargs...)
end

function _default_n(problem, dimension)
    problem == "shear_band" && dimension == 2 && return 16
    problem == "shear_band" && dimension == 3 && return 8
    problem == "rectangle" && return 16
    problem == "brick" && return 4
    return 8
end

function _setup_int(setup, key, default)
    return Int(get(setup.coupling, key, get(setup.mesh, key, default)))
end

function _setup_float(setup, key, default)
    return Float64(get(setup.coupling, key, get(setup.mesh, key, default)))
end

function _setup_limits(setup, key, default)
    values = get(setup.coupling, key, get(setup.mesh, key, default))
    length(values) == 2 || throw(ArgumentError("$key must have two limits"))
    return (Float64(values[1]), Float64(values[2]))
end

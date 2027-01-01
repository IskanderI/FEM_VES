"""
    read_setup(path) -> NamedTuple

Read a TOML setup file. The file is the LaMEM-style input: source code stays
in `src/`, and a run is completely described by this file.

Required keys live in `[run]`:
- `problem`: `shear_band`, `rectangle`, `rotated`, `brick`, `prism`,
  `sinking_inclusion`, `simple_shear`, `thermal_convection`, `subduction`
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
        physics = get(raw, "physics", Dict{String, Any}()),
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

function setup_viscosity_cutoff(setup)
    values = get(setup.physics, "viscosity_cutoff", nothing)
    values === nothing && return (-Inf, Inf)
    length(values) == 2 || throw(ArgumentError("viscosity_cutoff must have two limits"))
    return (Float64(values[1]), Float64(values[2]))
end

function setup_T_ref(setup)
    return Float64(get(setup.physics, "T_ref", 1600.0))
end

function setup_velocity_pc(setup)
    value = Symbol(String(get(setup.physics, "velocity_pc", "direct")))
    value in (:direct, :gamg) ||
        throw(ArgumentError("velocity_pc must be direct or gamg, got $value"))
    return value
end

function setup_temperature(setup)
    physics = setup.physics
    enabled = Bool(get(physics, "temperature", false))
    enabled || return nothing
    T_ref = setup_T_ref(setup)
    bottom = Float64(get(physics, "T_bottom", T_ref))
    top = Float64(get(physics, "T_top", T_ref - 500.0))
    amplitude = Float64(get(physics, "T_amplitude", 20.0))
    height = Float64(get(setup.mesh, "height", get(physics, "height", 1.0e6)))
    width = Float64(get(setup.mesh, "width", get(physics, "width", 1.0e6)))
    initial = x -> bottom + (top - bottom) * (x[2] / height) +
        amplitude * cos(2π * x[1] / width)
    dirichlet = x -> bottom + (top - bottom) * (x[2] / height)
    return (; initial, dirichlet)
end

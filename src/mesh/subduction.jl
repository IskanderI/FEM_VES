"""
    stretched_vertices(lo, hi, fine_lo, fine_hi, h_fine, h_coarse; ratio = 1.25)

Vertices on `[lo, hi]`. The interval `[fine_lo, fine_hi]` is uniform with spacing
`h_fine`. Outside that band the cells grow by `ratio` until `h_coarse`, then stay
at `h_coarse`. The fine limits and both ends are vertices.
"""
function stretched_vertices(
        lo::Real, hi::Real, fine_lo::Real, fine_hi::Real, h_fine::Real, h_coarse::Real;
        ratio::Real = 1.25,
    )
    lo = float(lo)
    hi = float(hi)
    fine_lo = float(fine_lo)
    fine_hi = float(fine_hi)
    h_fine = float(h_fine)
    h_coarse = float(h_coarse)
    ratio = float(ratio)
    lo <= fine_lo < fine_hi <= hi || throw(
        ArgumentError("stretched limits must satisfy lo <= fine_lo < fine_hi <= hi"),
    )
    h_fine > 0 && h_coarse >= h_fine || throw(
        ArgumentError("need 0 < h_fine <= h_coarse"),
    )
    ratio > 1 || throw(ArgumentError("stretch ratio must be greater than 1"))
    n_fine = round(Int, (fine_hi - fine_lo) / h_fine)
    n_fine >= 1 || throw(ArgumentError("the fine band is shorter than one cell"))
    isapprox(fine_lo + n_fine * h_fine, fine_hi; atol = 1.0e-8 * max(1.0, abs(fine_hi))) ||
        throw(ArgumentError("fine band length must be an integer number of fine cells"))

    mid = collect(range(fine_lo, fine_hi; length = n_fine + 1))
    vertices = Float64[]
    if fine_lo > lo
        left = _stretch_side(fine_lo, lo, h_fine, h_coarse, ratio)
        append!(vertices, reverse(left))
        append!(vertices, mid[2:end])
    else
        append!(vertices, mid)
    end
    if fine_hi < hi
        right = _stretch_side(fine_hi, hi, h_fine, h_coarse, ratio)
        append!(vertices, right[2:end])
    end
    vertices[1] = lo
    vertices[end] = hi
    return vertices
end

"Walk from `start` toward `stop`, growing the cell size from `h_fine` to `h_coarse`."
function _stretch_side(start, stop, h_fine, h_coarse, ratio)
    direction = stop > start ? 1.0 : -1.0
    vertices = Float64[start]
    remaining = abs(stop - start)
    width = h_fine
    while remaining > 1.0e-10 * max(1.0, abs(stop))
        width = min(width * ratio, h_coarse, remaining)
        if remaining - width < 0.35 * min(width, h_coarse) && remaining <= h_coarse
            width = remaining
        end
        push!(vertices, vertices[end] + direction * width)
        remaining = abs(stop - vertices[end])
        remaining <= 1.0e-10 * max(1.0, abs(stop)) && break
        width >= h_coarse - 1.0e-12 && remaining > h_coarse && (width = h_coarse)
    end
    vertices[end] = stop
    return vertices
end

const _MESH_TOL = 1.0e-8

"""
    SubductionSetupMesh

Gmsh FEM body, 30 km free-surface rock lid, and an axis-aligned JustRelax block.
Coordinates are kilometres. `y = 0` is the free surface and `y = -lid` is the
lid base.
"""
struct SubductionSetupMesh
    model::DiscreteModel
    inner::DiscreteModel
    outer::DiscreteModel
    region::Vector{Int}
    surface_layer::Vector{Int}
    jr_box::NTuple{4, Float64}
    halo_box::NTuple{4, Float64}
    box::NTuple{4, Float64}
    lid::Float64
    layers::Int
    trench::Float64
end

"""
    subduction_target_size(x, y; halo, trench, h_lith = 5, h_asth = 50)

Target FEM cell size in kilometres. The halo stays at 1 km. Outside it the
size doubles after each band one cell wide, capped at `h_lith` in the
lithosphere and `h_asth` in the asthenosphere.
"""
function subduction_target_size(
        x::Real, y::Real;
        halo::NTuple{4, Float64},
        trench::Real = 850.0,
        h_lith::Real = 5.0,
        h_asth::Real = 50.0,
    )
    x = float(x)
    y = float(y)
    if halo[1] - _MESH_TOL <= x <= halo[2] + _MESH_TOL &&
            halo[3] - _MESH_TOL <= y <= halo[4] + _MESH_TOL
        return 1.0
    end
    dx = x < halo[1] ? halo[1] - x : x > halo[2] ? x - halo[2] : 0.0
    dy = y < halo[3] ? halo[3] - y : y > halo[4] ? y - halo[4] : 0.0
    dist = max(dx, dy)
    cap = subduction_phase(x, y; trench) == 6 ? float(h_asth) : float(h_lith)
    h = 1.0
    edge = 0.0
    while true
        edge += h
        dist <= edge + _MESH_TOL && return min(h, cap)
        next = min(2 * h, cap)
        next <= h + _MESH_TOL && return cap
        h = next
    end
end

"""
    subduction_setup_mesh(; kwargs...)

Paper-like 1500 × 400 km subduction section with a 30 km, 30-layer rock lid.
The top of that lid is the free surface. JustRelax is 200 × 200 cells on a
200 × 200 km block below the lid. Two FEM layers around that block match the
JustRelax spacing. Gmsh fills the rest of the FEM body with quads, finer in
the lithosphere and coarser in the asthenosphere.
"""
function subduction_setup_mesh(;
        xmin::Real = 0,
        xmax::Real = 1500,
        ymin::Real = -400,
        lid::Real = 30,
        layers::Integer = 30,
        trench::Real = 850,
        jr_x::NTuple{2, <:Real} = (800.0, 1000.0),
        jr_y = nothing,
        jr_cells::Integer = 200,
        halo_layers::Integer = 2,
        h_lith::Real = 5,
        h_asth::Real = 50,
    )
    layers >= 2 || throw(ArgumentError("the surface lid needs at least two layers"))
    lid > 0 || throw(ArgumentError("the surface lid thickness must be positive"))
    jr_cells >= 2 || throw(ArgumentError("JustRelax needs at least two cells per side"))
    halo_layers >= 1 || throw(ArgumentError("the FEM halo needs at least one layer"))
    lid_base = -float(lid)
    jr_y = jr_y === nothing ? (lid_base - 200.0, lid_base) : (float(jr_y[1]), float(jr_y[2]))
    jr_x[1] < jr_x[2] && jr_y[1] < jr_y[2] || throw(ArgumentError("JustRelax box must have positive size"))
    jr_y[2] <= lid_base + _MESH_TOL || throw(ArgumentError("JustRelax must start at or below the lid base"))
    xmin < jr_x[1] && jr_x[2] < xmax || throw(ArgumentError("JustRelax must sit inside the FEM box"))
    ymin < jr_y[1] || throw(ArgumentError("JustRelax must sit above the FEM bottom"))

    h_jr = (jr_x[2] - jr_x[1]) / jr_cells
    isapprox((jr_y[2] - jr_y[1]) / jr_cells, h_jr; atol = 1.0e-10) ||
        throw(ArgumentError("JustRelax box must be square so 200 × 200 cells stay square"))
    halo = (
        float(jr_x[1] - halo_layers * h_jr),
        float(jr_x[2] + halo_layers * h_jr),
        float(jr_y[1] - halo_layers * h_jr),
        lid_base,
    )
    halo[1] > xmin && halo[2] < xmax && halo[3] > ymin ||
        throw(ArgumentError("the FEM halo does not fit in the body box"))

    nodes = VectorValue{2, Float64}[]
    index = Dict{Tuple{Int, Int}, Int}()
    cells = Vector{Int32}[]
    region = Int[]
    surface_layer = Int[]
    top_segments = Tuple{Float64, Float64}[]
    jr_box = (float(jr_x[1]), float(jr_x[2]), float(jr_y[1]), float(jr_y[2]))

    _emit_fine_block!(
        nodes, index, cells, region, surface_layer, top_segments,
        halo[1], halo[2], halo[3], halo[4], h_jr, jr_box, lid_base,
    )
    _emit_gmsh_outer!(
        nodes, index, cells, region, surface_layer,
        (float(xmin), float(xmax), float(ymin), lid_base), halo, h_jr, h_lith, h_asth,
    )
    top_segments = _top_segments(nodes, cells, lid_base)
    _emit_lid!(
        nodes, index, cells, region, surface_layer, top_segments,
        float(lid), Int(layers), lid_base,
    )
    _check_conforming(nodes, cells)

    grid = UnstructuredGrid(nodes, Table(cells), [QUAD4], fill(Int8(1), length(cells)))
    model = _model_from_grid(grid)
    inner_mask = region .== 1
    any(inner_mask) || throw(ArgumentError("the JustRelax box contains no cells"))
    inner = _detach(tag_interface!(restrict(model, inner_mask)))
    outer = _detach(tag_interface!(restrict(model, .!inner_mask)))
    tag_open_top!(outer)
    return SubductionSetupMesh(
        model, inner, outer, region, surface_layer, jr_box, halo,
        (float(xmin), float(xmax), float(ymin), 0.0), float(lid), Int(layers), float(trench),
    )
end

function _node_id!(nodes, index, x, y)
    key = (round(Int, x * 1.0e8), round(Int, y * 1.0e8))
    id = get(index, key, 0)
    if id == 0
        push!(nodes, VectorValue(x, y))
        id = length(nodes)
        index[key] = id
    end
    return id
end

function _emit_quad!(nodes, index, cells, x0, x1, y0, y1)
    push!(
        cells,
        Int32[
            _node_id!(nodes, index, x0, y0),
            _node_id!(nodes, index, x1, y0),
            _node_id!(nodes, index, x0, y1),
            _node_id!(nodes, index, x1, y1),
        ],
    )
    return nothing
end

function _emit_fine_block!(
        nodes, index, cells, region, surface_layer, top_segments,
        x0, x1, y0, y1, h, jr_box, top_y,
    )
    xs = collect(range(x0, x1; step = h))
    ys = collect(range(y0, y1; step = h))
    for j in 1:(length(ys) - 1), i in 1:(length(xs) - 1)
        _emit_quad!(nodes, index, cells, xs[i], xs[i + 1], ys[j], ys[j + 1])
        xc = 0.5 * (xs[i] + xs[i + 1])
        yc = 0.5 * (ys[j] + ys[j + 1])
        inside = jr_box[1] < xc < jr_box[2] && jr_box[3] < yc < jr_box[4]
        push!(region, inside ? 1 : 2)
        push!(surface_layer, 0)
        isapprox(ys[j + 1], top_y; atol = _MESH_TOL) && push!(top_segments, (xs[i], xs[i + 1]))
    end
    return nothing
end

function _gmsh_python()
    python = Sys.which("python3")
    python === nothing && throw(ArgumentError("python3 is required to run the Gmsh subduction mesher"))
    return python
end

function _emit_gmsh_outer!(
        nodes, index, cells, region, surface_layer, box, halo, h_fine, h_lith, h_asth,
    )
    script = joinpath(@__DIR__, "subduction_gmsh.py")
    isfile(script) || throw(ArgumentError("missing Gmsh script $script"))
    mktempdir() do dir
        msh = joinpath(dir, "outer.msh")
        cmd = `$( _gmsh_python() ) $script --out $msh --xmin $(box[1]) --xmax $(box[2]) --ymin $(box[3]) --ymax $(box[4]) --halo $(halo[1]) $(halo[2]) $(halo[3]) $(halo[4]) --h-fine $h_fine --h-lith $h_lith --h-asth $h_asth`
        run(cmd)
        gmsh_nodes, gmsh_quads = _read_msh_quads(msh)
        used = Set{Int}(gid for quad in gmsh_quads for gid in quad)
        idmap = Dict{Int, Int}()
        for (gid, point) in gmsh_nodes
            gid in used || continue
            x, y = _snap_halo_point(point[1], point[2], halo, h_fine)
            x, y = _snap_box_point(x, y, box)
            idmap[gid] = _node_id!(nodes, index, x, y)
        end
        for quad in gmsh_quads
            ids = [_node_id_from_map(idmap, gid) for gid in quad]
            ordered = _gridap_quad(nodes, ids)
            push!(cells, Int32[ordered...])
            push!(region, 2)
            push!(surface_layer, 0)
        end
    end
    return nothing
end

function _node_id_from_map(idmap, gid)
    id = get(idmap, gid, 0)
    id == 0 && throw(ArgumentError("Gmsh quad refers to missing node $gid"))
    return id
end

function _snap_halo_point(x, y, halo, h_fine)
    on_left = isapprox(x, halo[1]; atol = 1.0e-6) && halo[3] - 1.0e-6 <= y <= halo[4] + 1.0e-6
    on_right = isapprox(x, halo[2]; atol = 1.0e-6) && halo[3] - 1.0e-6 <= y <= halo[4] + 1.0e-6
    on_bottom = isapprox(y, halo[3]; atol = 1.0e-6) && halo[1] - 1.0e-6 <= x <= halo[2] + 1.0e-6
    if on_left || on_right
        y = halo[3] + round((y - halo[3]) / h_fine) * h_fine
        x = on_left ? halo[1] : halo[2]
    elseif on_bottom
        x = halo[1] + round((x - halo[1]) / h_fine) * h_fine
        y = halo[3]
    end
    return x, y
end

function _snap_box_point(x, y, box)
    isapprox(x, box[1]; atol = 1.0e-6) && (x = box[1])
    isapprox(x, box[2]; atol = 1.0e-6) && (x = box[2])
    isapprox(y, box[3]; atol = 1.0e-6) && (y = box[3])
    isapprox(y, box[4]; atol = 1.0e-6) && (y = box[4])
    return x, y
end

function _gridap_quad(nodes, ids)
    pts = [nodes[id] for id in ids]
    cx = sum(p[1] for p in pts) / 4
    cy = sum(p[2] for p in pts) / 4
    order = sortperm(1:4; by = i -> atan(pts[i][2] - cy, pts[i][1] - cx))
    ring = ids[order]
    start = argmin([(nodes[id][2], nodes[id][1]) for id in ring])
    ordered = [ring[mod1(start + k - 1, 4)] for k in 0:3]
    return (ordered[1], ordered[2], ordered[4], ordered[3])
end

function _read_msh_quads(path)
    lines = readlines(path)
    nodes = Dict{Int, NTuple{2, Float64}}()
    quads = Vector{NTuple{4, Int}}()
    i = 1
    while i <= length(lines)
        if lines[i] == "\$Nodes"
            n = parse(Int, lines[i + 1])
            i += 2
            for _ in 1:n
                parts = split(lines[i])
                nodes[parse(Int, parts[1])] = (parse(Float64, parts[2]), parse(Float64, parts[3]))
                i += 1
            end
            continue
        elseif lines[i] == "\$Elements"
            n = parse(Int, lines[i + 1])
            i += 2
            for _ in 1:n
                parts = split(lines[i])
                etype = parse(Int, parts[2])
                ntags = parse(Int, parts[3])
                ids = parse.(Int, parts[(4 + ntags):end])
                etype == 2 && throw(ArgumentError("Gmsh outer mesh still contains triangles"))
                etype == 3 && push!(quads, (ids[1], ids[2], ids[3], ids[4]))
                i += 1
            end
            continue
        end
        i += 1
    end
    isempty(quads) && throw(ArgumentError("Gmsh outer mesh has no quads"))
    return nodes, quads
end

function _emit_lid!(
        nodes, index, cells, region, surface_layer, top_segments, lid, layers, base_y,
    )
    segments = sort(top_segments; by = first)
    isempty(segments) && throw(ArgumentError("the body has no top edge for the lid"))
    dy = lid / layers
    for level in 1:layers, (x0, x1) in segments
        y0 = base_y + (level - 1) * dy
        y1 = base_y + level * dy
        _emit_quad!(nodes, index, cells, x0, x1, y0, y1)
        push!(region, 3)
        push!(surface_layer, layers - level + 1)
    end
    return nothing
end

function _top_segments(nodes, cells, top_y)
    segments = Tuple{Float64, Float64}[]
    for cell in cells
        pts = nodes[Int.(cell)]
        maximum(p[2] for p in pts) <= top_y + _MESH_TOL || continue
        top = _sorted_unique([p[1] for p in pts if isapprox(p[2], top_y; atol = _MESH_TOL)])
        length(top) >= 2 || continue
        for i in 1:(length(top) - 1)
            push!(segments, (top[i], top[i + 1]))
        end
    end
    unique!(segments)
    return segments
end

function _sorted_unique(values)
    isempty(values) && return Float64[]
    ordered = sort(Float64.(values))
    unique_vals = Float64[ordered[1]]
    for value in ordered[2:end]
        abs(value - unique_vals[end]) > _MESH_TOL && push!(unique_vals, value)
    end
    return unique_vals
end

function _check_conforming(nodes, cells)
    edge_count = Dict{Tuple{Int, Int}, Int}()
    for cell in cells
        ids = (Int(cell[1]), Int(cell[2]), Int(cell[4]), Int(cell[3]))
        for k in 1:4
            a, b = ids[k], ids[mod1(k + 1, 4)]
            key = a < b ? (a, b) : (b, a)
            edge_count[key] = get(edge_count, key, 0) + 1
        end
    end
    bucket = 2.0
    buckets = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (id, point) in enumerate(nodes)
        key = (floor(Int, point[1] / bucket), floor(Int, point[2] / bucket))
        push!(get!(buckets, key, Int[]), id)
    end
    for ((a, b), count) in edge_count
        count <= 2 || throw(ArgumentError("non-manifold edge between nodes $a and $b"))
        pa, pb = nodes[a], nodes[b]
        xmin, xmax = minmax(pa[1], pb[1])
        ymin, ymax = minmax(pa[2], pb[2])
        for ix in floor(Int, xmin / bucket):floor(Int, xmax / bucket)
            for iy in floor(Int, ymin / bucket):floor(Int, ymax / bucket)
                for id in get(buckets, (ix, iy), Int[])
                    id == a || id == b || !_point_on_open_segment(nodes[id], pa, pb) ||
                        throw(ArgumentError("hanging node on edge $a-$b"))
                end
            end
        end
    end
    return nothing
end

function _point_on_open_segment(point, a, b)
    abx, aby = b[1] - a[1], b[2] - a[2]
    apx, apy = point[1] - a[1], point[2] - a[2]
    cross = abx * apy - aby * apx
    abs(cross) <= 1.0e-8 * max(1.0, hypot(abx, aby)) || return false
    dot = apx * abx + apy * aby
    length2 = abx * abx + aby * aby
    return 1.0e-8 < dot < length2 - 1.0e-8
end

"""
    subduction_phase(x, y; trench = 850)

Initial lithology of the simplified setup. `y` is kilometres, positive upward,
with the rock surface at 0.

1. upper oceanic crust
2. lower oceanic crust
3. upper continental crust
4. lower continental crust
5. lithospheric mantle
6. asthenospheric mantle
"""
function subduction_phase(x::Real, y::Real; trench::Real = 850.0)
    x = float(x)
    y = min(float(y), 0.0)
    trench = float(trench)
    # The dipping slab starts at the trench. Left of that hinge the incoming
    # plate stays horizontal, so the slab rectangle does not print over it.
    if x >= trench
        slab = _slab_phase(x, y, trench)
        slab !== nothing && return slab
    end
    if x < trench
        y >= -2 && return 1
        y >= -7 && return 2
        y >= -80 && return 5
        return 6
    end
    y >= -15 && return 3
    y >= -30 && return 4
    y >= -100 && return 5
    return 6
end

"Dipping oceanic slab below the trench. `nothing` means the point is outside the slab."
function _slab_phase(x, y, trench)
    dip = 30 * π / 180
    length = 180.0
    dx = x - trench
    depth = -y
    along = dx * cos(dip) + depth * sin(dip)
    normal = -dx * sin(dip) + depth * cos(dip)
    (along < 0 || along > length || normal < 0 || normal > 80) && return nothing
    normal < 2 && return 1
    normal < 7 && return 2
    return 5
end

"""
    subduction_temperature(x, y; trench = 850)

Simple initial temperature in °C: 40 Myr oceanic half-space cooling, linear
continent to 1300 °C at 100 km, and a 0.5 °C/km mantle adiabat.
"""
function subduction_temperature(x::Real, y::Real; trench::Real = 850.0)
    y = float(y)
    y >= 0 && return 0.0
    depth = -y
    if float(x) < float(trench) ||
            (float(x) >= float(trench) && _slab_phase(float(x), y, float(trench)) !== nothing)
        age = 40.0e6 * 365.25 * 24 * 3600
        κ = 1.0e-6
        Tm = 1300.0
        return Tm * _erf(depth * 1.0e3 / (2 * sqrt(κ * age)))
    end
    depth <= 100 && return 13.0 * depth
    return 1300.0 + 0.5 * (depth - 100)
end

"""
    subduction_rheology(phase)

Paper-like density, shear modulus, friction, and dislocation-creep parameters
for the simplified phases. Creep follows van Dinther et al. (2013b).
"""
function subduction_rheology(phase::Integer)
    phase == 1 && return (; ρ = 3000.0, G = 38.0e9, μ = 0.50, C = 6.0e6, η0 = 1.97e17, n = 2.3, Ea = 1.54e5, Va = 0.8e-5, name = "upper oceanic crust")
    phase == 2 && return (; ρ = 3000.0, G = 38.0e9, μ = 0.85, C = 6.0e6, η0 = 4.80e22, n = 3.2, Ea = 2.38e5, Va = 0.8e-5, name = "lower oceanic crust")
    phase == 3 && return (; ρ = 2700.0, G = 34.0e9, μ = 0.72, C = 6.0e6, η0 = 1.97e17, n = 2.3, Ea = 1.54e5, Va = 1.2e-5, name = "upper continental crust")
    phase == 4 && return (; ρ = 2700.0, G = 34.0e9, μ = 0.72, C = 6.0e6, η0 = 1.97e17, n = 2.3, Ea = 1.54e5, Va = 1.2e-5, name = "lower continental crust")
    phase == 5 && return (; ρ = 3300.0, G = 63.0e9, μ = 0.60, C = 6.0e6, η0 = 3.98e16, n = 3.5, Ea = 5.32e5, Va = 0.8e-5, name = "lithospheric mantle")
    phase == 6 && return (; ρ = 3300.0, G = 63.0e9, μ = 0.60, C = 6.0e6, η0 = 3.98e16, n = 3.5, Ea = 5.32e5, Va = 0.8e-5, name = "asthenospheric mantle")
    throw(ArgumentError("unknown subduction phase $phase"))
end

"""
    subduction_viscosity(phase, temperature, pressure; εdot = 1e-15)

Dislocation-creep viscosity at a reference strain rate, clipped to the paper
range `1e18`–`1e26` Pa s.
"""
function subduction_viscosity(phase::Integer, temperature::Real, pressure::Real; εdot::Real = 1.0e-15)
    rheology = subduction_rheology(phase)
    T = float(temperature) + 273.0
    n = rheology.n
    R = 8.314
    # η0 is the van Dinther / Ranalli prefactor in Pa^n s, so the strain-rate
    # form uses η0^(1/n) and εdot^((1-n)/n).
    η = 0.5 * rheology.η0^(1 / n) * float(εdot)^((1 - n) / n) *
        exp((rheology.Ea + float(pressure) * rheology.Va) / (n * R * T))
    return clamp(η, 1.0e18, 1.0e26)
end

"Abramowitz and Stegun 7.1.26. Enough for a half-space cooling check field."
function _erf(x)
    z = abs(float(x))
    t = 1 / (1 + 0.3275911 * z)
    poly = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    value = 1 - poly * t * exp(-z * z)
    return x < 0 ? -value : value
end

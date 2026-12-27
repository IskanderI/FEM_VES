# JustRelax MPI helpers. IGG `init_global_grid` takes the local cell count.
# Serial runs keep the current global-size path. Gather stitches by physical
# coordinates, because overlapping IGG arrays cannot be tiled with `gather!`.

function jr_nprocs()
    MPI.Initialized() || return 1
    return Int(MPI.Comm_size(MPI.COMM_WORLD))
end

function jr_rank()
    MPI.Initialized() || return 0
    return Int(MPI.Comm_rank(MPI.COMM_WORLD))
end

jr_root() = jr_rank() == 0

function jr_dims(ndim::Integer)
    nprocs = jr_nprocs()
    dims = zeros(Cint, ndim)
    MPI.Initialized() || MPI.Init()
    MPI.Dims_create!(Cint(nprocs), dims)
    return Int.(dims)
end

function local_cell_count(n_global::Integer, dim::Integer; overlap::Integer = 2)
    dim <= 1 && return Int(n_global)
    (n_global - overlap) % dim == 0 || throw(
        ArgumentError(
            "JustRelax global cells $n_global cannot split across $dim ranks with overlap $overlap",
        ),
    )
    return (Int(n_global) - overlap) ÷ dim + overlap
end

function init_inner_igg(n_global::NTuple{2, <:Integer})
    MPI.Initialized() || MPI.Init()
    if jr_nprocs() <= 1
        igg = IGG(
            init_global_grid(
                n_global[1], n_global[2], 1; init_MPI = !MPI.Initialized(), quiet = true,
            )...,
        )
        return igg, (Int(n_global[1]), Int(n_global[2]))
    end
    dims = jr_dims(2)
    ni = (local_cell_count(n_global[1], dims[1]), local_cell_count(n_global[2], dims[2]))
    igg = IGG(
        init_global_grid(
            ni[1], ni[2], 1;
            dimx = dims[1], dimy = dims[2], dimz = 1, init_MPI = false, quiet = true,
        )...,
    )
    return igg, ni
end

function init_inner_igg(n_global::NTuple{3, <:Integer})
    MPI.Initialized() || MPI.Init()
    if jr_nprocs() <= 1
        igg = IGG(
            init_global_grid(
                n_global[1], n_global[2], n_global[3]; init_MPI = !MPI.Initialized(), quiet = true,
            )...,
        )
        return igg, (Int(n_global[1]), Int(n_global[2]), Int(n_global[3]))
    end
    dims = jr_dims(3)
    ni = (
        local_cell_count(n_global[1], dims[1]),
        local_cell_count(n_global[2], dims[2]),
        local_cell_count(n_global[3], dims[3]),
    )
    igg = IGG(
        init_global_grid(
            ni...; dimx = dims[1], dimy = dims[2], dimz = dims[3], init_MPI = false, quiet = true,
        )...,
    )
    return igg, ni
end

function global_axes_2d(ninner, box)
    dx = (box[2] - box[1]) / ninner
    dy = (box[4] - box[3]) / ninner
    xci = collect(range(box[1] + dx / 2, box[2] - dx / 2; length = ninner))
    yci = collect(range(box[3] + dy / 2, box[4] - dy / 2; length = ninner))
    xvi = collect(range(box[1], box[2]; length = ninner + 1))
    yvi = collect(range(box[3], box[4]; length = ninner + 1))
    yVx = collect(range(yci[1] - dy, yci[end] + dy; length = ninner + 2))
    xVy = collect(range(xci[1] - dx, xci[end] + dx; length = ninner + 2))
    return (
        xci = (xci, yci),
        xvi = (xvi, yvi),
        xi_vx = (xvi, yVx),
        xi_vy = (xVy, yvi),
    )
end

function global_axes_3d(ninner, box)
    dx = (box[2] - box[1]) / ninner
    dy = (box[4] - box[3]) / ninner
    dz = (box[6] - box[5]) / ninner
    xci = collect(range(box[1] + dx / 2, box[2] - dx / 2; length = ninner))
    yci = collect(range(box[3] + dy / 2, box[4] - dy / 2; length = ninner))
    zci = collect(range(box[5] + dz / 2, box[6] - dz / 2; length = ninner))
    xvi = collect(range(box[1], box[2]; length = ninner + 1))
    yvi = collect(range(box[3], box[4]; length = ninner + 1))
    zvi = collect(range(box[5], box[6]; length = ninner + 1))
    xghost = collect(range(xci[1] - dx, xci[end] + dx; length = ninner + 2))
    yghost = collect(range(yci[1] - dy, yci[end] + dy; length = ninner + 2))
    zghost = collect(range(zci[1] - dz, zci[end] + dz; length = ninner + 2))
    return (
        xci = (xci, yci, zci),
        xvi = (xvi, yvi, zvi),
        xi_vx = (xvi, yghost, zghost),
        xi_vy = (xghost, yvi, zghost),
        xi_vz = (xghost, yghost, zvi),
        xi_xy = (xvi, yvi, zci),
        xi_xz = (xvi, yci, zvi),
        xi_yz = (xci, yvi, zvi),
    )
end

function nearest_axis_index(axis, value; tol = 1.0e-8)
    best = 0
    best_d = Inf
    for (i, x) in enumerate(axis)
        d = abs(Float64(x) - Float64(value))
        if d < best_d
            best_d = d
            best = i
        end
    end
    best_d <= tol || return 0
    return best
end

function stitch_array(local_values, local_axes, global_axes)
    jr_nprocs() <= 1 && return Array(local_values)
    A = Array(local_values)
    G = zeros(length.(global_axes))
    C = zeros(length.(global_axes))
    ranges = ntuple(d -> 1:min(size(A, d), length(local_axes[d])), length(global_axes))
    for I in Iterators.product(ranges...)
        idx = ntuple(d -> nearest_axis_index(global_axes[d], local_axes[d][I[d]]), length(I))
        any(==(0), idx) && continue
        G[idx...] += A[I...]
        C[idx...] += 1
    end
    MPI.Allreduce!(G, MPI.SUM, MPI.COMM_WORLD)
    MPI.Allreduce!(C, MPI.SUM, MPI.COMM_WORLD)
    for i in eachindex(G)
        C[i] > 0 && (G[i] /= C[i])
    end
    return G
end

function owns_wall(igg, side::Symbol)
    jr_nprocs() <= 1 && return true
    coords = igg.coords
    dims = igg.dims
    side === :left && return coords[1] == 0
    side === :right && return coords[1] == dims[1] - 1
    side === :bottom && return coords[2] == 0
    side === :top && return coords[2] == dims[2] - 1
    side === :front && return length(coords) < 3 || coords[3] == 0
    side === :back && return length(coords) < 3 || coords[3] == dims[3] - 1
    return false
end

# Same test as JustRelax test/test_shearband2D_DYREL.jl, writing the stress field.
# n = 32, dt = η/G/4 = 0.25, ten steps. That test's τII range is 1.544 … 1.639.

using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
@init_parallel_stencil(Threads, Float64, 2)
using JustPIC
import JustPIC.GridGeometryUtils as GGU
using Printf
using Statistics

const backend = JustRelax.CPUBackend
const backend_JP = JustPIC.CPU
const OUT = @__DIR__

function init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)
    @parallel_indices (i, j) function init_phases!(phases, xc, yc, circle)
        x, y = xc[i], yc[j]
        p = GGU.Point(x, y)
        if GGU.inside(p, circle)
            @index phases[1, i, j] = 0.0
            @index phases[2, i, j] = 1.0
        else
            @index phases[1, i, j] = 1.0
            @index phases[2, i, j] = 0.0
        end
        return nothing
    end
    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

function main()
    n = 32
    nx = ny = n
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    ly = 1.0
    lx = ly
    ni = nx, ny
    li = lx, ly
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid

    τ_y = 1.6
    ϕ = 30.0
    η0 = 1.0
    G0 = 1.0
    Gi = G0 / 2
    εbg = 1.0
    dt = η0 / G0 / 4.0
    el_bg = ConstantElasticity(; G = G0, Kb = 5)
    el_inc = ConstantElasticity(; G = Gi, Kb = 5)
    visc = LinearViscous(; η = η0)
    pl = DruckerPrager_regularised(; C = τ_y / cosd(ϕ), ϕ = ϕ, η_vp = 1.0e-2, Ψ = 0)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el_bg, pl)),
            Elasticity = el_bg,
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el_inc, pl)),
            Elasticity = el_inc,
        ),
    )

    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(phase_ratios, xci, xvi, GGU.Circle((0.5, 0.5), 0.1))

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    stokes.V.Vx .= PTArray(backend)([x * εbg for x in xvi[1], _ in 1:(ny + 2)])
    stokes.V.Vy .= PTArray(backend)([-y * εbg for _ in 1:(nx + 2), y in xvi[2]])
    @views stokes.V.Vx[2:(end - 1), 2:(end - 1)] .= 0.0
    @views stokes.V.Vy[2:(end - 1), 2:(end - 1)] .= 0.0
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
    solve_s = Float64[]
    wall = @elapsed for step in 1:10
        seconds = @elapsed solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 50.0e3,
                nout = 50,
                rel_drop = 0.5,
                λ_relaxation_PH = 1,
                λ_relaxation_DR = 1,
                viscosity_relaxation = 1,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            ),
        )
        push!(solve_s, seconds)
        tensor_invariant!(stokes.τ)
        τII = Array(stokes.τ.II)
        τxx = Array(stokes.τ.xx)
        @printf(
            "justrelax step %d  solve %.3f s  t=%.2f  τII %.4f … %.4f  mean %.4f  τxx %.4f … %.4f\n",
            step, seconds, dt * step,
            minimum(τII), maximum(τII), mean(τII), minimum(τxx), maximum(τxx),
        )
    end
    tensor_invariant!(stokes.τ)

    open(joinpath(OUT, "justrelax_steps.csv"), "w") do io
        println(io, "step,t,solve_s")
        for step in eachindex(solve_s)
            @printf(io, "%d,%.8f,%.6f\n", step, dt * step, solve_s[step])
        end
    end
    τII = Array(stokes.τ.II)
    open(joinpath(OUT, "justrelax_tau.csv"), "w") do io
        println(io, "x,y,tauII")
        xs, ys = xci
        for j in eachindex(ys), i in eachindex(xs)
            @printf(io, "%.8f,%.8f,%.8f\n", xs[i], ys[j], τII[i, j])
        end
    end
    @printf("justrelax wall %.3f s  solve sum %.3f s\n", wall, sum(solve_s))
    finalize_global_grid(; finalize_MPI = true)
    return nothing
end

main()

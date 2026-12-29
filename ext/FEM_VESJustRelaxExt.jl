"""
Optional JustRelax coupling for FEM_VES.

Load this by `using JustRelax` in the same session as `using FEM_VES`.
FEM_VES itself does not depend on JustRelax. 2D and 3D ParallelStencil
initialisations live in separate submodules so one process can run either
dimension.
"""
module FEM_VESJustRelaxExt

__precompile__(false)

using FEM_VES
using JustRelax

const APPLY_2D = Ref{Any}(nothing)
const APPLY_3D = Ref{Any}(nothing)

module Shear2D
    using JustRelax, JustRelax.JustRelax2D
    using ParallelStencil
    using ParallelStencil.FiniteDifferences2D
    @init_parallel_stencil(Threads, Float64, 2)
    using JustPIC
    const backend = CPUBackend
    const backend_JP = JustPIC.CPU
    using GeoParams
    using MPI
    using FEM_VES
    using Gridap
    import Gridap.CellData: Interpolable, KDTreeSearch
    using Gridap.TensorValues: SymTensorValue
    using LinearAlgebra: norm
    using Printf
    using Statistics
    include("jr/shear2d.jl")
end

module Viscous2D
    using JustRelax, JustRelax.JustRelax2D
    using ParallelStencil
    using ParallelStencil.FiniteDifferences2D
    @init_parallel_stencil(Threads, Float64, 2)
    using JustPIC
    const backend = CPUBackend
    const backend_JP = JustPIC.CPU
    using GeoParams
    using MPI
    using FEM_VES
    using Gridap
    using Gridap.TensorValues: SymTensorValue
    import Gridap.CellData: Interpolable, KDTreeSearch
    using LinearAlgebra: norm
    using Printf
    include("jr/viscous2d.jl")
    include("jr/viscous_surface2d.jl")
end

module Shear3D
    using JustRelax, JustRelax.JustRelax3D
    using ParallelStencil
    using ParallelStencil.FiniteDifferences3D
    @init_parallel_stencil(Threads, Float64, 3)
    using JustPIC
    const backend = CPUBackend
    const backend_JP = JustPIC.CPU
    using GeoParams
    using MPI
    using FEM_VES
    using Gridap
    using Gridap.TensorValues: SymTensorValue
    import Gridap.CellData: Interpolable, KDTreeSearch
    using LinearAlgebra: norm
    using Printf
    using Statistics
    include("jr/shear3d.jl")
end

module Brick3D
    using JustRelax, JustRelax.JustRelax3D
    using ParallelStencil
    using ParallelStencil.FiniteDifferences3D
    @init_parallel_stencil(Threads, Float64, 3)
    using JustPIC
    const backend = CPUBackend
    const backend_JP = JustPIC.CPU
    using GeoParams
    using MPI
    using FEM_VES
    using Gridap
    import Gridap.CellData: Interpolable, KDTreeSearch
    using Printf
    using Statistics
    include("jr/viscous_brick.jl")
end

module Prism3D
    using JustRelax, JustRelax.JustRelax3D
    using ParallelStencil
    using ParallelStencil.FiniteDifferences3D
    @init_parallel_stencil(Threads, Float64, 3)
    using JustPIC
    const backend = CPUBackend
    const backend_JP = JustPIC.CPU
    using GeoParams
    using MPI
    using FEM_VES
    using Gridap
    import Gridap.CellData: Interpolable, KDTreeSearch
    using Printf
    using Statistics
    include("jr/viscous_brick.jl")
    include("jr/viscous_prism.jl")
    include("jr/viscous_surface3d.jl")
end

function JustRelax.JustRelax2D.flow_bcs!(
        ::JustRelax.CPUBackendTrait, stokes, bcs::JustRelax.VelocityBoundaryConditions,
    )
    JustRelax.JustRelax2D._flow_bcs!(bcs, (stokes.V.Vx, stokes.V.Vy))
    apply = APPLY_2D[]
    apply === nothing || apply(stokes.V.Vx, stokes.V.Vy)
    return nothing
end

function JustRelax.JustRelax3D.flow_bcs!(
        ::JustRelax.CPUBackendTrait, stokes, bcs::JustRelax.VelocityBoundaryConditions,
    )
    JustRelax.JustRelax3D._flow_bcs!(bcs, (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz))
    apply = APPLY_3D[]
    apply === nothing || apply(stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)
    return nothing
end

function install_boundary_hooks!()
    return nothing
end

function __init__()
    install_boundary_hooks!()
    return nothing
end

FEM_VES.justrelax_loaded() = true

function FEM_VES.solve_justrelax_shear_band(; dimension = 2, kwargs...)
    dimension == 2 && return Shear2D.solve_justrelax_shear_band_2d(; kwargs...)
    dimension == 3 && return Shear3D.solve_justrelax_shear_band_3d(; kwargs...)
    throw(ArgumentError("JustRelax shear band dimension is 2 or 3"))
end

function FEM_VES.couple_justrelax_rotated(; kwargs...)
    return Viscous2D.couple_justrelax_rotated_2d(; kwargs...)
end

function FEM_VES.couple_justrelax_surface(; dimension = 2, kwargs...)
    dimension == 2 && return Viscous2D.couple_justrelax_surface_2d(; kwargs...)
    dimension == 3 && return Prism3D.couple_justrelax_surface_3d(; kwargs...)
    throw(ArgumentError("JustRelax surface coupling dimension is 2 or 3"))
end

function FEM_VES.run_justrelax_surface_ball(; kwargs...)
    return Viscous2D.run_justrelax_surface_ball_2d(; kwargs...)
end

function FEM_VES.couple_justrelax_brick(; kwargs...)
    return Brick3D.couple_justrelax_brick_3d(; kwargs...)
end

function FEM_VES.couple_justrelax_prism(; kwargs...)
    return Prism3D.couple_justrelax_prism_3d(; kwargs...)
end

end

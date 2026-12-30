# Linear-viscous subduction advection before the seismic phase.
# Each phase uses a constant viscosity close to its initial dislocation-creep
# value. Markers carry the lithology. The rock top is a free surface.
# No rate-and-state solve is started.
#
#   julia --project=. examples/subduction_advect.jl
#
# ParaView: open output/subduction_free_surface/fields.pvd and markers.pvd

using Printf

t_startup = @elapsed begin
    using FEM_VES
    using Gridap
end

function write_fields(problem, path)
    phase = CellField(
        [
            Float64(
                problem.phase_q === nothing ?
                    problem.phase_at(problem.coords[cell][1]) :
                    problem.phase_q[cell][1],
            ) for cell in 1:num_cells(problem.model)
        ],
        problem.Ω,
    )
    fields = Dict{String, Any}("phase" => phase)
    if problem.uh !== nothing
        merge!(fields, fem_vtk_fields(problem))
    end
    writevtk(problem.Ω, path; cellfields = fields)
    return path * ".vtu"
end

function main(; steps = 3, dt_years = 1000.0, vtk_every = 1)
    steps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : steps
    vtk_every = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : vtk_every
    vtk_every >= 1 || throw(ArgumentError("vtk_every must be at least 1"))
    out = joinpath(dirname(@__DIR__), "output", "subduction_free_surface")
    mkpath(joinpath(out, "vtk"))
    t_mesh = @elapsed mesh = subduction_setup_mesh()
    t_build = @elapsed packed = subduction_problem(; dt_years, mesh)
    problem = packed.problem
    lid_base = -1.0e3 * mesh.lid
    @printf("startup %.3f s\n", t_startup)
    @printf("mesh generation %.3f s\n", t_mesh)
    @printf("problem and markers %.3f s\n", t_build)
    @printf(
        "cells %d  markers %d  history %s  ale %s\n",
        num_cells(problem.model), marker_count(problem.markers), problem.markers.history, problem.ale,
    )
    for phase in 1:6
        @printf("phase %d  η = %.3e Pa s\n", phase, packed.viscosity[phase])
    end

    field_frames = Tuple{Float64, String}[]
    marker_frames = Tuple{Float64, String}[]
    for step in 0:steps
        if step > 0
            timer = StokesTimer()
            t_solve = @elapsed solve_stokes!(problem; timer, commit = false, rtol = 1.0e-14)
            t_advect = @elapsed commit_markers!(problem)
            @printf(
                "step %d  t = %.0f yr  solve %.3f s  assembly %.3f s  linear %.3f s  advect %.3f s\n",
                step, step * dt_years, t_solve, timer.assembly, timer.linear_solve, t_advect,
            )
        end
        write_now = step == 0 || step == steps || step % vtk_every == 0
        if write_now
            t_vtk = @elapsed begin
                field = write_fields(problem, joinpath(out, "vtk", @sprintf("fields_%04d", step)))
                markers = write_marker_vtk(problem.markers, joinpath(out, "vtk", @sprintf("markers_%04d", step)))
            end
            push!(field_frames, (step * dt_years, relpath(field, out)))
            push!(marker_frames, (step * dt_years, relpath(markers, out)))
            write_pvd(joinpath(out, "fields.pvd"), field_frames)
            write_pvd(joinpath(out, "markers.pvd"), marker_frames)
            @printf("step %d  VTK %.3f s\n", step, t_vtk)
        end
        if step > 0 && problem.ale
            t_ale = @elapsed move_ale!(problem)
            heights = [surface_height(problem, x) for x in (0.0, 4.0e5, 8.5e5, 1.2e6, 1.5e6)]
            @printf(
                "step %d  ale %.3f s  surface km %.3f %.3f %.3f %.3f %.3f\n",
                step, t_ale, (heights ./ 1.0e3)...,
            )
            minimum(heights) < lid_base + 2.0e3 && error("free-surface lid thinner than 2 km")
            maximum(heights) > 20.0e3 && error("free surface rose above 20 km")
        end
    end
    write_pvd(joinpath(out, "fields.pvd"), field_frames)
    write_pvd(joinpath(out, "markers.pvd"), marker_frames)
    println("wrote ", out)
    return out
end

main()

# Herrendörfer simple shear on a FEM graded mesh.
#
#   julia --project=. examples/herrendorfer_50m.jl
#
# Horizontal cells stay 1000 m (150 of them). One 50 m cell sits on the fault
# at y = -75 km. Each cell farther away is twice the previous one. Wf = 100 m,
# matching the JustRelax 100 m example. Boundary conditions are the JustRelax
# ones: periodic sides, bottom held, top driven at 4e-9 m/s.

include("herrendorfer_simple_shear.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer(;
        n = 150,
        Wf = 100.0,
        cell_ratio = 2.0,
        h_fault = 50.0,
        fault_cells = 1,
        directory = joinpath(dirname(@__DIR__), "output", "herrendorfer_50m"),

    )
end

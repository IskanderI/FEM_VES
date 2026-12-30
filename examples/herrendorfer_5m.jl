# Herrendörfer simple shear on a FEM graded mesh.
#
#   julia --project=. examples/herrendorfer_5m.jl
#
# Horizontal cells stay 1000 m (150 of them). One 5 m cell sits on the fault
# at y = -75 km. Each cell farther away is twice the previous one. Wf = 250 m.
# Boundary conditions are the JustRelax ones: periodic sides, bottom held,
# top driven at 4e-9 m/s.

include("herrendorfer_simple_shear.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer(;
        n = 150,
        Wf = 250.0,
        cell_ratio = 2.0,
        h_fault = 5.0,
        fault_cells = 1,
        directory = joinpath(dirname(@__DIR__), "output", "herrendorfer_5m"),
    )
end

# Herrendörfer simple shear with a 250 m fault band and at most 50 cells in y.
#
#   mpiexecjl --project=. -n 4 julia --project=. --startup-file=no examples/herrendorfer_band250_ny50.jl
#
# Horizontal cells stay uniform 250 m (600 of them). Eleven 250 m cells sit
# around the fault at y = -75 km. Only the cell on [y_fault, y_fault + 250 m]
# carries the fault law. Outside that band the cells grow smoothly up to 5 km,
# with at most 50 cells in y. Wf = 250 m. Each cell keeps one rate-and-state.
# Boundary conditions are the JustRelax ones: periodic sides, bottom held,
# top driven at 4e-9 m/s.

include("herrendorfer_simple_shear.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer(;
        n = 600,
        Wf = 250.0,
        h_fault = 250.0,
        fault_band = 11,
        h_max = 5000.0,
        ny_max = 50,
        directory = joinpath(dirname(@__DIR__), "output", "herrendorfer_band250_ny50"),
    )
end

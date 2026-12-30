# Herrendörfer simple shear on a uniform 250 m mesh.
#
#   mpiexecjl --project=. -n 4 julia --project=. --startup-file=no examples/herrendorfer_250m.jl
#
# The domain is 150 km × 150 km, so 250 m cells make a 600 × 600 grid.
# Wf = 250 m. Boundary conditions are the JustRelax ones: periodic sides,
# bottom held, top driven at 4e-9 m/s.

include("herrendorfer_simple_shear.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer(;
        n = 600,
        Wf = 250.0,
        h_fault = 250.0,
        directory = joinpath(dirname(@__DIR__), "output", "herrendorfer_250m"),
    )
end

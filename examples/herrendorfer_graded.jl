# Herrendörfer simple shear with a smooth vertical grading.
#
#   julia --project=. examples/herrendorfer_graded.jl
#
# Horizontal cells stay 1000 m (150 of them). Two 1000 m cells straddle the
# fault plane; only the upper one carries the fault phase. The next cell on
# either side is 2 km, then 4 km, 8 km, 16 km and 32 km. The top and bottom
# cells take the leftover 12 km. Wf = 1000 m, integrated to 3e9 s.

include("herrendorfer_simple_shear.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    run_herrendorfer(;
        n = 150,
        Wf = 1000.0,
        cell_ratio = 2.0,
        h_fault = 1000.0,
        directory = joinpath(dirname(@__DIR__), "..", "compare_herrendorfer_graded"),
    )
end

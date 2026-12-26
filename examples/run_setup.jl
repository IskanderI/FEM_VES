# Run one TOML setup through the library API.
#
#   julia --project=. examples/run_setup.jl setups/shear_band_2d_monolithic.toml
#   julia --project=environments/coupled examples/run_setup.jl setups/shear_band_2d_justrelax.toml

using FEM_VES

if Base.find_package("JustRelax") !== nothing
    @eval using JustRelax
end

path = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "setups", "shear_band_2d_monolithic.toml")
run_setup(path)

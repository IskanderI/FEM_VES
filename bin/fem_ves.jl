# FEM_VES driver. Source stays in src/. A run is one TOML setup file.
#
#   julia --project=. bin/fem_ves.jl setups/shear_band_2d_monolithic.toml
#   julia --project=environments/coupled bin/fem_ves.jl setups/shear_band_2d_justrelax.toml

using FEM_VES

if Base.find_package("JustRelax") !== nothing
    try
        @eval using JustRelax
    catch err
        @warn "JustRelax is on the load path but did not load" err
    end
end

length(ARGS) == 1 || error("usage: julia --project=. bin/fem_ves.jl setups/<file>.toml")
run_setup(ARGS[1])

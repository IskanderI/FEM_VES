@testset "setup reader" begin
    setup = read_setup(joinpath(@__DIR__, "..", "setups", "shear_band_2d_monolithic.toml"))
    @test setup.problem == "shear_band"
    @test setup.mode == "monolithic"
    @test setup.dimension == 2
    @test setup.n == 16
    @test !justrelax_loaded()
    @test_throws ErrorException solve_justrelax_shear_band(; n = 8, steps = 1)
    @test_throws ErrorException couple_justrelax_surface(; nξ = 4, nη = 2, n_out = 2, layers = 2)
    convection = read_setup(joinpath(@__DIR__, "..", "setups", "thermal_convection.toml"))
    @test convection.problem == "thermal_convection"
    @test setup_viscosity_cutoff(convection) == (1.0e18, 1.0e26)
    @test setup_temperature(convection) !== nothing
    @test setup_velocity_pc(convection) === :direct
    subduction = read_setup(joinpath(@__DIR__, "..", "setups", "subduction.toml"))
    @test subduction.problem == "subduction"
    @test subduction.physics["live"] == false
end

@testset "setup shear band monolithic" begin
    mktempdir() do dir
        path = joinpath(dir, "shear.toml")
        write(
            path,
            """
            [run]
            problem = "shear_band"
            mode = "monolithic"
            dimension = 2
            n = 8
            steps = 1
            output = "$(dir)/out"
            verbose = false
            """,
        )
        result = run_setup(path)
        @test result.problem.uh !== nothing
        @test isfile(joinpath(dir, "out", "run.log"))
    end
end

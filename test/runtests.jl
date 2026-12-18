# Run all tests:
#
#     OPENBLAS_NUM_THREADS=2 julia --project=. test/runtests.jl            # everything
#     OPENBLAS_NUM_THREADS=2 julia --project=. test/runtests.jl core spin  # selected files
#
# Every `test_<name>.jl` in this directory is a test file. Each file is included in its own
# module (so helper names cannot clash) and can also be run on its own:
#
#     OPENBLAS_NUM_THREADS=2 julia --project=. test/test_core.jl

using Test

const TEST_FILES = let
    files = sort!(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(@__DIR__)))
    want = ARGS
    isempty(want) ? files : filter(f -> f[6:(end - 3)] in want, files)
end

@testset "FiniteTemperatureMPS" begin
    for file in TEST_FILES
        name = Symbol("Test_", file[6:(end - 3)])
        path = joinpath(@__DIR__, file)
        println("── ", file)
        t = @elapsed @eval module $name
            include($path)
        end
        println("   ", file, " done in ", round(t; digits = 1), " s")
    end
end

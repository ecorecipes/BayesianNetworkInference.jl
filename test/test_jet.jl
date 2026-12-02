using JET
using BayesianNetworkInference
using Test

@testset "JET static analysis" begin
    JET.test_package(
        BayesianNetworkInference;
        target_modules = (BayesianNetworkInference,),
        toplevel_logger = nothing,
    )
end

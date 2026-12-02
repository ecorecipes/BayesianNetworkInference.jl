using Aqua
using BayesianNetworkInference
using Test

@testset "Aqua quality checks" begin
    # `empirical_marginal(::BayesModel, samples, vars)` intentionally extends
    # `BayesianNetworks.empirical_marginal` to return a `Factor` over the model's
    # axes, keeping `using BayesianNetworks, BayesianNetworkInference` unambiguous.
    Aqua.test_all(
        BayesianNetworkInference;
        piracies = (treat_as_own = [BayesianNetworkInference.empirical_marginal],),
    )
end

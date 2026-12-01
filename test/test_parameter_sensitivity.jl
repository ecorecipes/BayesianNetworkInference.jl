# Helper: construct a genuinely perturbed BayesModel under proportional co-variation for
# independent verification against full re-inference and finite differences.
function _perturb_model_cpt(m::BayesModel, var::Symbol, state::Symbol,
                            pa_cfg::Dict{Symbol,Symbol}, theta::Float64)
    bn = syntax(m)
    k = kernel(m, var)
    mech = mechanism_of(bn, var)
    pa_names = Symbol[variable_name(bn, p) for p in inputs(bn, mech)]
    v_states = states(bn, var)
    K = length(v_states)
    s_idx = findfirst(==(state), v_states)
    arr = copy(convert(Array{Float64}, isempty(pa_names) ? k.table : cpt(k)))
    pa_idx = ntuple(j -> findfirst(==(pa_cfg[pa_names[j]]), states(bn, pa_names[j])),
                    length(pa_names))
    theta0 = isempty(pa_names) ? arr[s_idx] : arr[pa_idx..., s_idx]
    rem = 1.0 - theta0
    for c in 1:K
        val = if c == s_idx
            theta
        elseif rem > 0.0
            old_c = isempty(pa_names) ? arr[c] : arr[pa_idx..., c]
            old_c * ((1.0 - theta) / rem)
        else
            (1.0 - theta) / (K - 1)
        end
        if isempty(pa_names)
            arr[c] = val
        else
            arr[pa_idx..., c] = val
        end
    end
    return bind_cpt(m, var => arr)
end

@testset "Chan-Darwiche parameter sensitivity analysis" begin
    @testset "exact rational-linear curve and finite-difference derivative verification" begin
        m = reference_habitat_model()

        # Test root, 1-parent, and 2-parent parameters, both prior and conditioned on evidence.
        cases = [(:Climate, :dry, Dict{Symbol,Symbol}(), :Occupancy => :present,
                  Dict{Symbol,Symbol}()),
                 (:SoilMoisture, :high, Dict(:Climate => :wet, :Irrigation => :high),
                  :Occupancy => :present, Dict{Symbol,Symbol}()),
                 (:Vegetation, :dense,
                  Dict(:SoilMoisture => :medium, :GrazingPressure => :low),
                  :Occupancy => :present, Dict(:Climate => :normal)),
                 (:HabitatQuality, :good, Dict(:Vegetation => :moderate),
                  :Climate => :wet, Dict(:Occupancy => :present)),
                 (:Occupancy, :present, Dict(:HabitatQuality => :good),
                  :Vegetation => :dense, Dict(:Occupancy => :present))]

        h = 1e-6
        for (pvar, pstate, pa_cfg, q, ev) in cases
            r = chan_darwiche_sensitivity(m, q, pvar, pstate, pa_cfg; evidence=ev)
            @test r == parameter_sensitivity(m, q, pvar, pstate, pa_cfg; evidence=ev)
            @test occursin("ParameterSensitivityResult", sprint(show, r))

            # Exact posterior match across multiple perturbed theta values in [0, 1].
            for theta_test in (0.0, 0.15, r.theta, 0.65, 0.95, 1.0)
                m_pert = _perturb_model_cpt(m, pvar, pstate, pa_cfg, theta_test)
                p_ref = posterior(m_pert, q.first; evidence=ev)[q.second]
                @test isapprox(r(theta_test), p_ref; atol=1e-11)
            end

            # Central finite-difference derivative check against exact derivative.
            t_lo = max(0.0, r.theta - h)
            t_hi = min(1.0, r.theta + h)
            m_lo = _perturb_model_cpt(m, pvar, pstate, pa_cfg, t_lo)
            m_hi = _perturb_model_cpt(m, pvar, pstate, pa_cfg, t_hi)
            fd = (posterior(m_hi, q.first; evidence=ev)[q.second] -
                  posterior(m_lo, q.first; evidence=ev)[q.second]) / (t_hi - t_lo)
            @test isapprox(r.derivative, fd; atol=1e-6)
        end
    end

    @testset "boundary parameters theta = 0 and theta = 1" begin
        bn = bayesnet(:A => [:a0, :a1], :B => [:b0, :b1]; mechanisms=[:B => :A])
        m0 = bind_cpt(BayesModel(bn), [:A => [0.4, 0.6], :B => [1.0 0.0; 0.3 0.7]])
        r0 = chan_darwiche_sensitivity(m0, :B => :b1, :B, :b1, Dict(:A => :a0))
        @test r0.theta == 0.0
        @test isfinite(r0.derivative)
        @test isapprox(r0.derivative, 0.4; atol=1e-12)
        @test isapprox(r0(0.5), 0.4 * 0.5 + 0.6 * 0.7; atol=1e-12)

        r1 = chan_darwiche_sensitivity(m0, :B => :b0, :B, :b0, Dict(:A => :a0))
        @test r1.theta == 1.0
        @test isfinite(r1.derivative)
        @test isapprox(r1.derivative, 0.4; atol=1e-12)
        @test isapprox(r1(0.25), 0.4 * 0.25 + 0.6 * 0.3; atol=1e-12)
    end

    @testset "Chan-Darwiche distance and exact vs log-odds sensitivity bounds" begin
        # Scalar and distribution-vector forms agree under proportional co-variation.
        p = [0.3, 0.5, 0.2]
        theta1 = 0.6
        q = [theta1, 0.5 * (1 - theta1) / 0.7, 0.2 * (1 - theta1) / 0.7]
        @test isapprox(chan_darwiche_distance(0.3, theta1),
                       chan_darwiche_distance(p, q); atol=1e-12)
        @test chan_darwiche_distance(0.4, 0.4) == 0.0
        @test isinf(chan_darwiche_distance(0.0, 0.2))
        @test isinf(chan_darwiche_distance(0.2, 1.0))

        # Fundamental Chan-Darwiche theorem: cd_low <= exact_low <= p0 <= exact_high <= cd_high
        # holds for EVERY parameter in the habitat model (both prior and conditioned).
        m = reference_habitat_model()
        for ev in (Dict{Symbol,Symbol}(), Dict(:Climate => :dry))
            all_sens = parameter_sensitivity(m, :Occupancy => :present; evidence=ev)
            @test !isempty(all_sens)
            # Sorted by descending |derivative|.
            @test issorted(abs.([r.derivative for r in all_sens]); rev=true)
            for r in all_sens
                b = sensitivity_bounds(r, 0.1)
                @test b.cd_low <= b.exact_low + 1e-12
                @test b.exact_low <= r.posterior + 1e-12
                @test r.posterior <= b.exact_high + 1e-12
                @test b.exact_high <= b.cd_high + 1e-12
            end
        end

        # Convenience model-level sensitivity_bounds method matches result method.
        r = chan_darwiche_sensitivity(m, :Occupancy => :present, :Occupancy, :present,
                                      Dict(:HabitatQuality => :good))
        @test sensitivity_bounds(m, :Occupancy => :present, :Occupancy, :present,
                                 Dict(:HabitatQuality => :good); delta=0.1) ==
              sensitivity_bounds(r, 0.1)
    end

    @testset "decision threshold sensitivity (exact flip verification)" begin
        m = reference_habitat_model()
        # Nominal P(Occupancy = present) ≈ 0.4762; find minimum single-parameter shift to cross 0.50.
        tau = 0.50
        rows = decision_threshold_sensitivity(m, :Occupancy => :present, tau)
        @test !isempty(rows)
        feasible_rows = filter(r -> r.feasible, rows)
        @test !isempty(feasible_rows)
        # Sorted by ascending min_perturbation among feasible parameters.
        @test issorted([r.min_perturbation for r in feasible_rows])

        # Verify every feasible threshold_theta genuinely achieves P(Q | E) == tau under full re-inference!
        for row in feasible_rows
            m_flip = _perturb_model_cpt(m, row.variable, row.state, row.parent_config,
                                        row.threshold_theta)
            p_flip = posterior(m_flip, :Occupancy)[:present]
            @test isapprox(p_flip, tau; atol=1e-11)
            @test isapprox(row.min_perturbation, abs(row.threshold_theta - row.theta);
                           atol=1e-14)
        end

        # Verify infeasible parameters cannot cross an extreme threshold tau = 0.99.
        rows_hi = decision_threshold_sensitivity(m, :Occupancy => :present, 0.99)
        infeasible_rows = filter(r -> !r.feasible, rows_hi)
        @test !isempty(infeasible_rows)
        for row in infeasible_rows[1:min(5, length(infeasible_rows))]
            r = chan_darwiche_sensitivity(m, :Occupancy => :present, row.variable,
                                          row.state, row.parent_config)
            @test max(r(0.0), r(1.0)) < 0.99
        end

        # With evidence: verify rational-linear decision threshold crossing.
        ev = Dict(:Climate => :wet)
        rows_ev = decision_threshold_sensitivity(m, :Occupancy => :present, 0.65;
                                                 evidence=ev)
        feas_ev = filter(r -> r.feasible, rows_ev)
        @test !isempty(feas_ev)
        top = first(feas_ev)
        m_top = _perturb_model_cpt(m, top.variable, top.state, top.parent_config,
                                   top.threshold_theta)
        @test isapprox(posterior(m_top, :Occupancy; evidence=ev)[:present], 0.65;
                       atol=1e-11)
    end

    @testset "error handling" begin
        m = reference_habitat_model()
        @test_throws BayesianNetworks.UnknownVariableError chan_darwiche_sensitivity(m,
                                                                                     :NoSuch => :x,
                                                                                     :Climate,
                                                                                     :dry)
        @test_throws BayesianNetworks.UnknownStateError chan_darwiche_sensitivity(m,
                                                                                  :Occupancy => :present,
                                                                                  :Climate,
                                                                                  :bogus)
        @test_throws ArgumentError chan_darwiche_sensitivity(m, :Occupancy => :present,
                                                             :SoilMoisture, :low,
                                                             Dict(:Climate => :dry))  # missing :Irrigation
        @test_throws ArgumentError chan_darwiche_distance(-0.1, 0.5)
        @test_throws ArgumentError decision_threshold_sensitivity(m, :Occupancy => :present,
                                                                  1.5)

        bn_det = bayesnet(:A => [:a0, :a1], :B => [:b0, :b1]; mechanisms=[:B => :A])
        m_det = bind_cpt(BayesModel(bn_det), [:A => [1.0, 0.0], :B => [1.0 0.0; 0.0 1.0]])
        @test_throws ImpossibleEvidenceError chan_darwiche_sensitivity(m_det, :A => :a0,
                                                                       :A, :a0;
                                                                       evidence=Dict(:B => :b1))
    end
end

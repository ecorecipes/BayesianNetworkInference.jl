# Independent brute-force exact enumeration oracles for MPE and Marginal MAP.
function _brute_force_mpe(fg::FactorGraph, ev::Dict{Symbol, Symbol})
    j = condition(joint_factor(fg), ev)
    best_p = -1.0
    best_ci = nothing
    for ci in CartesianIndices(j.table)
        p = Float64(j.table[ci])
        if p > best_p
            best_p = p
            best_ci = ci
        end
    end
    assign = copy(ev)
    if best_ci !== nothing
        for (d, v) in enumerate(j.vars)
            assign[v] = j.axes[d].labels[best_ci[d]]
        end
    end
    return assign, best_p
end

function _brute_force_map(fg::FactorGraph, q::Vector{Symbol}, ev::Dict{Symbol, Symbol})
    j = condition(joint_factor(fg), ev)
    drop = setdiff(j.vars, q)
    m = isempty(drop) ? j : marginalize(j, drop)
    m = reorder(m, q)
    best_p = -1.0
    best_ci = nothing
    for ci in CartesianIndices(m.table)
        p = Float64(m.table[ci])
        if p > best_p
            best_p = p
            best_ci = ci
        end
    end
    assign = Dict{Symbol, Symbol}()
    if best_ci !== nothing
        for (d, v) in enumerate(m.vars)
            assign[v] = m.axes[d].labels[best_ci[d]]
        end
    end
    return assign, best_p
end

@testset "MPE (max_product) and Marginal MAP" begin
    @testset "reference habitat model against brute force" begin
        m = reference_habitat_model()
        fg = compile(m)

        for ev in (
                Dict{Symbol, Symbol}(),
                Dict(:Occupancy => :present),
                Dict(:Climate => :dry, :Occupancy => :present),
                Dict(:Vegetation => :dense, :GrazingPressure => :high),
            )
            ref_a, ref_p = _brute_force_mpe(fg, ev)
            res = mpe(m, ev)
            res_mp = max_product(m, ev)
            @test res == res_mp
            a, p, lp = res  # destructuring check
            @test a == ref_a
            @test isapprox(p, ref_p; atol = 1.0e-12)
            @test isapprox(lp, log(ref_p); atol = 1.0e-12)

            # Normalized conditional MPE probability P(x* | e) = P(x*, e) / P(e).
            res_norm = mpe(m, ev; normalize = true)
            pe = first(infer(m, Symbol[]; evidence = ev)).table[]
            @test res_norm.assignment == ref_a
            @test isapprox(res_norm.probability, ref_p / pe; atol = 1.0e-12)
            @test isapprox(res_norm.log_probability, log(ref_p / pe); atol = 1.0e-12)

            # Model recorded evidence merges with explicit evidence (explicit wins).
            if !isempty(ev)
                m_obs = observe(m, collect(pairs(ev)))
                @test mpe(m_obs) == res
            end
        end

        # Marginal MAP over subsets of variables against brute force.
        for (q, ev) in (
                (Symbol[:Climate, :GrazingPressure], Dict(:Occupancy => :present)),
                (Symbol[:SoilMoisture, :HabitatQuality], Dict(:Climate => :wet)),
                (Symbol[:Vegetation], Dict(:Occupancy => :absent)),
            )
            ref_a, ref_p = _brute_force_map(fg, q, ev)
            res = marginal_map(m, q, ev)
            @test res == map_query(m, q, ev)
            @test res.assignment == ref_a
            @test isapprox(res.probability, ref_p; atol = 1.0e-12)
            @test isapprox(res.log_probability, log(ref_p); atol = 1.0e-12)

            res_norm = marginal_map(m, q, ev; normalize = true)
            pe = first(infer(m, Symbol[]; evidence = ev)).table[]
            @test res_norm.assignment == ref_a
            @test isapprox(res_norm.probability, ref_p / pe; atol = 1.0e-12)
        end
    end

    @testset "asia network across elimination strategies" begin
        kernels, _, pa = asia_network()
        fg = factor_graph_from(kernels, pa)
        ev = Dict(:dysp => :yes, :xray => :yes)
        ref_a, ref_p = _brute_force_mpe(fg, ev)
        for strat in (MinFill(), MinDegree(), AMDOrder(), ExactTreewidth())
            res = mpe(fg, ev; order = strat)
            @test res.assignment == ref_a
            @test isapprox(res.probability, ref_p; atol = 1.0e-12)
        end

        q = [:tub, :lung, :bronc]
        ref_qa, ref_qp = _brute_force_map(fg, q, ev)
        for strat in (MinFill(), MinDegree(), AMDOrder())
            res = marginal_map(fg, q, ev; order = strat)
            @test res.assignment == ref_qa
            @test isapprox(res.probability, ref_qp; atol = 1.0e-12)
        end
    end

    @testset "MPE != Marginal MAP counterexample (sum and max do not commute)" begin
        # Q has two states:
        # - Q = q0 (prob 0.45): concentrates almost all mass on Z = z0 (0.45 * 0.99 = 0.4455),
        #   so (q0, z0) is the unique global MPE mode!
        # - Q = q1 (prob 0.55): splits evenly over 3 states of Z (0.55 / 3 ≈ 0.1833 each),
        #   so NO single (q1, z) beats (q0, z0), yet sum_Z P(q1, Z) = 0.55 > 0.45!
        bn = bayesnet(:Q => [:q0, :q1], :Z => [:z0, :z1, :z2]; mechanisms = [:Z => :Q])
        m = bind_cpt(
            BayesModel(bn),
            [
                :Q => [0.45, 0.55],
                :Z => [0.99 0.005 0.005; 1 / 3 1 / 3 1 / 3],
            ]
        )

        mpe_res = mpe(m)
        map_res = marginal_map(m, [:Q])
        @test mpe_res.assignment[:Q] == :q0
        @test mpe_res.assignment[:Z] == :z0
        @test isapprox(mpe_res.probability, 0.45 * 0.99; atol = 1.0e-12)

        @test map_res.assignment[:Q] == :q1
        @test isapprox(map_res.probability, 0.55; atol = 1.0e-12)
        @test map_res.assignment[:Q] != mpe_res.assignment[:Q]
    end

    @testset "random DAGs against brute-force oracle" begin
        rng = MersenneTwister(2026)
        for trial in 1:8
            kernels, _, pa = random_dag_network(rng; n = 6, maxparents = 2)
            fg = factor_graph_from(kernels, pa)
            vars = variables(fg)
            ev = Dict(vars[end] => first(fg.axes[vars[end]].labels))
            ref_a, ref_p = _brute_force_mpe(fg, ev)
            res = mpe(fg, ev)
            @test isapprox(res.probability, ref_p; atol = 1.0e-12)
            # Check assignment attains optimal joint probability (even if ties exist).
            @test isapprox(
                BayesianNetworkInference._joint_prob_at(fg, res.assignment),
                ref_p; atol = 1.0e-12
            )

            q = vars[1:3]
            ref_qa, ref_qp = _brute_force_map(fg, q, ev)
            res_map = marginal_map(fg, q, ev)
            @test isapprox(res_map.probability, ref_qp; atol = 1.0e-12)
            # Single-variable MAP agrees with marginal posterior argmax.
            p_single, _ = infer(fg, vars[1]; evidence = ev)
            res_single = marginal_map(fg, vars[1], ev; normalize = true)
            @test isapprox(res_single.probability, maximum(p_single.table); atol = 1.0e-12)
        end
    end

    @testset "edge cases, underflow immunity, and errors" begin
        m = reference_habitat_model()
        # Full evidence (no unobserved variables).
        full_ev = Dict(
            :Climate => :normal, :Irrigation => :low, :SoilMoisture => :medium,
            :GrazingPressure => :low, :Vegetation => :moderate,
            :HabitatQuality => :good, :Occupancy => :present
        )
        res_full = mpe(m, full_ev)
        @test res_full.assignment == full_ev
        @test isapprox(
            res_full.probability, joint_table(m)[collect(pairs(full_ev))...];
            atol = 1.0e-12
        )

        # Empty query for marginal_map.
        ev = Dict(:Occupancy => :present)
        res_empty = marginal_map(m, Symbol[], ev)
        @test isempty(res_empty.assignment)
        @test isapprox(
            res_empty.probability,
            first(infer(m, Symbol[]; evidence = ev)).table[]; atol = 1.0e-12
        )

        # Long chain where joint probability underflows Float64: log_probability stays exact!
        n = 500
        axes_c = [FiniteAxis(Symbol(:X, i), [:a, :b]) for i in 1:n]
        fs = Factor[Factor(axes_c[1], [0.8, 0.2])]
        for i in 2:n
            push!(fs, Factor([axes_c[i - 1], axes_c[i]], [0.8 0.2; 0.2 0.8]))
        end
        fg_long = FactorGraph(fs)
        res_long = mpe(fg_long)
        @test all(v -> v == :a, values(res_long.assignment))
        @test isapprox(res_long.log_probability, n * log(0.8); atol = 1.0e-10)

        # Impossible evidence raises ImpossibleEvidenceError.
        bn_det = bayesnet(:A => [:a0, :a1], :B => [:b0, :b1]; mechanisms = [:B => :A])
        m_det = bind_cpt(BayesModel(bn_det), [:A => [1.0, 0.0], :B => [1.0 0.0; 0.0 1.0]])
        @test_throws ImpossibleEvidenceError mpe(m_det, Dict(:B => :b1))
        @test_throws ImpossibleEvidenceError marginal_map(m_det, [:A], Dict(:B => :b1))

        # ADR 0015 label errors on BayesModel vs ScopeError on FactorGraph.
        @test_throws BayesianNetworks.UnknownVariableError mpe(m, Dict(:NoSuch => :x))
        @test_throws BayesianNetworks.UnknownStateError mpe(m, Dict(:Occupancy => :bogus))
        @test_throws BayesianNetworks.UnknownVariableError marginal_map(m, [:NoSuch])
        @test_throws ScopeError marginal_map(
            compile(m), [:Occupancy],
            Dict(:Occupancy => :present)
        )
    end
end

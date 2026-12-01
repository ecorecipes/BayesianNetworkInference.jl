# Chan-Darwiche (2002, 2004, 2005) single-parameter CPT sensitivity analysis under
# proportional co-variation: exact rational-linear sensitivity functions, exact partial
# derivatives, Chan-Darwiche distance / log-odds bounds, and exact decision-threshold
# flip analysis.

"""
    ParameterSensitivityResult

Exact single-parameter sensitivity characterisation of a posterior query ``P(Q \\mid E)``
with respect to CPT parameter ``\\theta_{x \\mid u} = P(X = x \\mid \\mathrm{Pa}(X) = u)``
under proportional co-variation (Chan and Darwiche 2002, 2004):

```math
P(Q, E)(\\theta) = \\alpha_0 + \\alpha_1 \\theta, \\qquad
P(E)(\\theta) = \\beta_0 + \\beta_1 \\theta, \\qquad
P(Q \\mid E)(\\theta) = \\frac{\\alpha_0 + \\alpha_1 \\theta}{\\beta_0 + \\beta_1 \\theta}.
```

Fields:
- `variable::Symbol`, `state::Symbol`, `parent_config::Dict{Symbol,Symbol}`: target CPT entry;
- `query::Dict{Symbol,Symbol}`, `evidence::Dict{Symbol,Symbol}`: query event and evidence;
- `theta::Float64`: nominal parameter value ``\\theta_0``;
- `posterior::Float64`: nominal posterior ``P(Q \\mid E)`` at ``\\theta_0``;
- `derivative::Float64`: exact derivative ``\\partial P(Q \\mid E) / \\partial \\theta_{x \\mid u}`` at ``\\theta_0``;
- `alpha0::Float64`, `alpha1::Float64`, `beta0::Float64`, `beta1::Float64`: exact affine
  coefficients of ``P(Q, E)(\\theta)`` and ``P(E)(\\theta)``.

A `ParameterSensitivityResult` is callable: `r(θ)` evaluates the exact posterior
``P(Q \\mid E)(\\theta)`` for any ``\\theta \\in [0, 1]`` where ``\\beta_0 + \\beta_1 \\theta > 0``.
"""
struct ParameterSensitivityResult
    variable::Symbol
    state::Symbol
    parent_config::Dict{Symbol,Symbol}
    query::Dict{Symbol,Symbol}
    evidence::Dict{Symbol,Symbol}
    theta::Float64
    posterior::Float64
    derivative::Float64
    alpha0::Float64
    alpha1::Float64
    beta0::Float64
    beta1::Float64
end

function (r::ParameterSensitivityResult)(theta::Real)
    t = Float64(theta)
    (0.0 <= t <= 1.0) ||
        throw(ArgumentError("parameter theta must lie in [0, 1], got $theta"))
    denom = r.beta0 + r.beta1 * t
    denom > 0.0 ||
        throw(ImpossibleEvidenceError(r.evidence))
    return clamp((r.alpha0 + r.alpha1 * t) / denom, 0.0, 1.0)
end

function Base.:(==)(a::ParameterSensitivityResult, b::ParameterSensitivityResult)
    return a.variable == b.variable &&
           a.state == b.state &&
           a.parent_config == b.parent_config &&
           a.query == b.query &&
           a.evidence == b.evidence &&
           a.theta == b.theta &&
           a.posterior == b.posterior &&
           a.derivative == b.derivative &&
           a.alpha0 == b.alpha0 &&
           a.alpha1 == b.alpha1 &&
           a.beta0 == b.beta0 &&
           a.beta1 == b.beta1
end

function Base.show(io::IO, r::ParameterSensitivityResult)
    return print(io, "ParameterSensitivityResult(:", r.variable, " => :", r.state,
                 " | ", r.parent_config, ", theta=", round(r.theta; digits=4),
                 ", P(Q|E)=", round(r.posterior; digits=4),
                 ", dP/dtheta=", round(r.derivative; digits=4), ")")
end

"""
    chan_darwiche_distance(theta0::Real, theta1::Real) -> Float64
    chan_darwiche_distance(p::AbstractVector{<:Real}, q::AbstractVector{<:Real}) -> Float64

The Chan–Darwiche distance (Chan and Darwiche 2002, 2005) measuring the log-odds shift
between two CPT parameters under proportional co-variation:

```math
D_{\\mathrm{CD}}(\\theta_0, \\theta_1) = \\left|\\ln \\frac{\\theta_1 (1 - \\theta_0)}{\\theta_0 (1 - \\theta_1)}\\right|,
```

or, for two discrete probability vectors `p` and `q` of the same length,

```math
D_{\\mathrm{CD}}(p, q) = \\ln \\max_i \\frac{q_i}{p_i} - \\ln \\min_i \\frac{q_i}{p_i}
```

(ignoring entries where ``p_i = q_i = 0``, and returning `Inf` when supports differ).
"""
function chan_darwiche_distance(theta0::Real, theta1::Real)
    t0 = Float64(theta0)
    t1 = Float64(theta1)
    (0.0 <= t0 <= 1.0 && 0.0 <= t1 <= 1.0) ||
        throw(ArgumentError("parameters must lie in [0, 1], got ($theta0, $theta1)"))
    t0 == t1 && return 0.0
    (t0 == 0.0 || t0 == 1.0 || t1 == 0.0 || t1 == 1.0) && return Inf
    return abs(log(t1 / t0) - log((1.0 - t1) / (1.0 - t0)))
end

function chan_darwiche_distance(p::AbstractVector{<:Real}, q::AbstractVector{<:Real})
    length(p) == length(q) ||
        throw(ArgumentError("probability vectors must have equal length, got $(length(p)) and $(length(q))"))
    isempty(p) && throw(ArgumentError("probability vectors must be non-empty"))
    hi = -Inf
    lo = Inf
    for (pi_raw, qi_raw) in zip(p, q)
        pi = Float64(pi_raw)
        qi = Float64(qi_raw)
        (pi >= 0.0 && qi >= 0.0) ||
            throw(ArgumentError("probability entries must be nonnegative"))
        if pi == 0.0 && qi == 0.0
            continue
        elseif pi == 0.0 || qi == 0.0
            return Inf
        end
        lr = log(qi / pi)
        lr > hi && (hi = lr)
        lr < lo && (lo = lr)
    end
    hi == -Inf && return 0.0
    return max(0.0, hi - lo)
end

function _normalize_event_dict(x::AbstractDict{Symbol,Symbol})
    return Dict{Symbol,Symbol}(x)
end
function _normalize_event_dict(x::Pair{Symbol,Symbol})
    return Dict{Symbol,Symbol}(x)
end
function _normalize_event_dict(x::AbstractVector{<:Pair{Symbol,Symbol}})
    return Dict{Symbol,Symbol}(x)
end
function _normalize_event_dict(x::NamedTuple)
    return Dict{Symbol,Symbol}(k => Symbol(v) for (k, v) in pairs(x))
end

# Compute exact P(event) on a compiled FactorGraph; returns 0.0 on contradictory assignments
# and uses the log domain if linear variable elimination underflows.
function _event_mass(fg::FactorGraph, ev::Dict{Symbol,Symbol},
                     order::EliminationStrategy)
    isempty(ev) && return 1.0
    mass = first(variable_elimination(fg, Symbol[]; evidence=ev, order=order)).table[]
    if isfinite(mass) && mass >= floatmin(Float64)
        return Float64(mass)
    end
    lp = log_evidence_probability(fg; evidence=ev, order=order)
    return lp == -Inf ? 0.0 : exp(lp)
end

function _merge_query_evidence(q::Dict{Symbol,Symbol}, ev::Dict{Symbol,Symbol})
    merged = copy(ev)
    for (k, v) in q
        if haskey(merged, k)
            merged[k] == v || return nothing
        else
            merged[k] = v
        end
    end
    return merged
end

# Core single-parameter computation reusing a pre-compiled FactorGraph and model kernels.
function _single_param_sensitivity(m::BayesModel, fg::FactorGraph,
                                   factor_idx::Int,
                                   q_dict::Dict{Symbol,Symbol},
                                   ev::Dict{Symbol,Symbol},
                                   param_var::Symbol,
                                   param_state::Symbol,
                                   pa_names::Vector{Symbol},
                                   pa_config::Dict{Symbol,Symbol},
                                   order::EliminationStrategy)
    bn = syntax(m)
    k_orig = kernel(m, param_var)
    v_states = states(bn, param_var)
    K = length(v_states)
    s_idx = findfirst(==(param_state), v_states)

    cpt_orig = convert(Array{Float64}, isempty(pa_names) ? k_orig.table : cpt(k_orig))
    pa_idx = ntuple(j -> findfirst(==(pa_config[pa_names[j]]), states(bn, pa_names[j])),
                    length(pa_names))
    theta0 = isempty(pa_names) ? cpt_orig[s_idx] : cpt_orig[pa_idx..., s_idx]

    qe_merged = _merge_query_evidence(q_dict, ev)

    if K == 1
        p_e = _event_mass(fg, ev, order)
        p_e > 0.0 || _impossible(ev)
        p_qe = qe_merged === nothing ? 0.0 : _event_mass(fg, qe_merged, order)
        return ParameterSensitivityResult(param_var, param_state, pa_config, q_dict, ev,
                                          theta0, p_qe / p_e, 0.0, p_qe, 0.0, p_e, 0.0)
    end

    # Build endpoint CPTs at theta = 0 (proportional co-variation) and theta = 1.
    cpt_0 = copy(cpt_orig)
    cpt_1 = copy(cpt_orig)
    rem_mass = 1.0 - theta0
    for c in 1:K
        v0 = if c == s_idx
            0.0
        elseif rem_mass > 0.0
            old_c = isempty(pa_names) ? cpt_orig[c] : cpt_orig[pa_idx..., c]
            old_c / rem_mass
        else
            1.0 / (K - 1)
        end
        v1 = c == s_idx ? 1.0 : 0.0
        if isempty(pa_names)
            cpt_0[c] = v0
            cpt_1[c] = v1
        else
            cpt_0[pa_idx..., c] = v0
            cpt_1[pa_idx..., c] = v1
        end
    end

    # Build endpoint factors without modifying `fg`.
    f_orig = fg.factors[factor_idx]
    p_axes = FiniteAxis[BayesianNetworks.axis(bn, p) for p in pa_names]
    c_axis = BayesianNetworks.axis(bn, param_var)
    k0 = isempty(pa_names) ?
         FiniteKernel(FiniteSpace(), FiniteSpace(c_axis), cpt_0; check=false) :
         cpt(p_axes, c_axis, cpt_0; check=false)
    k1 = isempty(pa_names) ?
         FiniteKernel(FiniteSpace(), FiniteSpace(c_axis), cpt_1; check=false) :
         cpt(p_axes, c_axis, cpt_1; check=false)

    f0 = Factor(k0, pa_names, param_var)
    f1 = Factor(k1, pa_names, param_var)
    factors0 = copy(fg.factors)
    factors1 = copy(fg.factors)
    factors0[factor_idx] = f0
    factors1[factor_idx] = f1
    fg0 = FactorGraph{Float64}(factors0, fg.provenance)
    fg1 = FactorGraph{Float64}(factors1, fg.provenance)

    p_e_0 = _event_mass(fg0, ev, order)
    p_e_1 = _event_mass(fg1, ev, order)
    p_qe_0 = qe_merged === nothing ? 0.0 : _event_mass(fg0, qe_merged, order)
    p_qe_1 = qe_merged === nothing ? 0.0 : _event_mass(fg1, qe_merged, order)

    alpha0 = p_qe_0
    alpha1 = p_qe_1 - p_qe_0
    beta0 = p_e_0
    beta1 = p_e_1 - p_e_0

    pe = beta0 + beta1 * theta0
    pe > 0.0 || _impossible(ev)
    post = clamp((alpha0 + alpha1 * theta0) / pe, 0.0, 1.0)
    deriv = (alpha1 * beta0 - alpha0 * beta1) / (pe * pe)
    return ParameterSensitivityResult(param_var, param_state, pa_config, q_dict, ev,
                                      theta0, post, deriv, alpha0, alpha1, beta0, beta1)
end

"""
    chan_darwiche_sensitivity(m::BayesModel, query, param_var::Symbol, param_state::Symbol,
                              parent_config = Dict{Symbol,Symbol}();
                              evidence = Dict{Symbol,Symbol}(),
                              order = MinFill(),
                              atol = DEFAULT_ATOL) -> ParameterSensitivityResult

Compute the exact Chan–Darwiche (2002, 2004) single-parameter sensitivity function and
derivative of ``P(Q \\mid E)`` with respect to the CPT parameter
``\\theta_{x \\mid u} = P(\\text{param\\_var} = \\text{param\\_state} \\mid \\mathrm{Pa}(\\text{param\\_var}) = \\text{parent\\_config})``
under proportional co-variation.

`query` is a `:Var => :state` pair, vector of pairs, `NamedTuple`, or `Dict{Symbol,Symbol}`.
`parent_config` specifies the state of every parent of `param_var` (empty for root nodes).
Evidence merges explicit `evidence` with `BayesianNetworks.evidence(m)` (explicit wins).

Raises `BayesianNetworks.UnknownVariableError` / `UnknownStateError` for invalid names and
`BayesianNetworks.ImpossibleEvidenceError` when ``P(E) = 0``.
"""
function chan_darwiche_sensitivity(m::BayesModel, query,
                                   param_var::Symbol, param_state::Symbol,
                                   parent_config=Dict{Symbol,Symbol}();
                                   evidence=Dict{Symbol,Symbol}(),
                                   order::EliminationStrategy=MinFill(),
                                   atol::Real=BayesianNetworks.DEFAULT_ATOL)
    fg = compile(m; atol=atol)
    q_dict = _normalize_event_dict(query)
    isempty(q_dict) && throw(ArgumentError("query event must be non-empty"))
    ev = _model_evidence(m, evidence)
    pa_dict = _normalize_event_dict(parent_config)

    _check_labels(m, Symbol[], q_dict)
    _check_labels(m, Symbol[], ev)
    _check_state(m, param_var, param_state)
    _check_labels(m, Symbol[], pa_dict)

    bn = syntax(m)
    mech = mechanism_of(bn, param_var)
    pa_names = Symbol[variable_name(bn, p) for p in inputs(bn, mech)]
    expected_set = Set(pa_names)
    got_set = Set(keys(pa_dict))
    expected_set == got_set ||
        throw(ArgumentError("parent_config for :$param_var must assign exactly its parents $(pa_names), got $(collect(keys(pa_dict)))"))

    factor_idx = findfirst(p -> p.variable == param_var, fg.provenance)
    return _single_param_sensitivity(m, fg, factor_idx, q_dict, ev, param_var, param_state,
                                     pa_names, pa_dict, order)
end

"""
    parameter_sensitivity(m::BayesModel, query; evidence = Dict{Symbol,Symbol}(),
                          variables = nothing, order = MinFill(), atol = DEFAULT_ATOL)
        -> Vector{ParameterSensitivityResult}
    parameter_sensitivity(m::BayesModel, query, param_var::Symbol, param_state::Symbol,
                          parent_config = Dict{Symbol,Symbol}(); kwargs...)
        -> ParameterSensitivityResult

Evaluate exact Chan–Darwiche single-parameter sensitivity across all CPT parameters of `m`
(or those of `variables`), returning results sorted by descending `abs(derivative)`.
The five-argument form delegates directly to [`chan_darwiche_sensitivity`](@ref).
"""
function parameter_sensitivity(m::BayesModel, query,
                               param_var::Symbol, param_state::Symbol,
                               parent_config=Dict{Symbol,Symbol}();
                               kwargs...)
    return chan_darwiche_sensitivity(m, query, param_var, param_state, parent_config;
                                     kwargs...)
end

function parameter_sensitivity(m::BayesModel, query;
                               evidence=Dict{Symbol,Symbol}(),
                               variables::Union{Nothing,AbstractVector{Symbol}}=nothing,
                               order::EliminationStrategy=MinFill(),
                               atol::Real=BayesianNetworks.DEFAULT_ATOL)
    fg = compile(m; atol=atol)
    q_dict = _normalize_event_dict(query)
    isempty(q_dict) && throw(ArgumentError("query event must be non-empty"))
    ev = _model_evidence(m, evidence)
    _check_labels(m, variables === nothing ? Symbol[] : variables, q_dict)
    _check_labels(m, Symbol[], ev)

    # Check evidence feasibility once up front.
    _event_mass(fg, ev, order) > 0.0 || _impossible(ev)

    bn = syntax(m)
    target_vars = variables === nothing ?
                  Symbol[p.variable for p in fg.provenance] :
                  collect(Symbol, variables)
    results = ParameterSensitivityResult[]

    for v in target_vars
        factor_idx = findfirst(p -> p.variable == v, fg.provenance)
        mech = mechanism_of(bn, v)
        pa_names = Symbol[variable_name(bn, p) for p in inputs(bn, mech)]
        pa_states = Vector{Symbol}[states(bn, p) for p in pa_names]
        v_states = states(bn, v)

        if isempty(pa_names)
            for s in v_states
                push!(results,
                      _single_param_sensitivity(m, fg, factor_idx, q_dict, ev, v, s,
                                                pa_names, Dict{Symbol,Symbol}(), order))
            end
        else
            for pa_tuple in Iterators.product(pa_states...)
                pa_cfg = Dict{Symbol,Symbol}(pa_names[j] => pa_tuple[j]
                                             for j in eachindex(pa_names))
                for s in v_states
                    push!(results,
                          _single_param_sensitivity(m, fg, factor_idx, q_dict, ev, v, s,
                                                    pa_names, pa_cfg, order))
                end
            end
        end
    end

    sort!(results; by=r -> (-abs(r.derivative), r.variable, r.state))
    return results
end

function _cd_posterior_bounds(p0::Float64, d::Float64)
    if isinf(d)
        return 0.0, 1.0
    elseif d == 0.0
        return p0, p0
    elseif p0 == 0.0
        return 0.0, 0.0
    elseif p0 == 1.0
        return 1.0, 1.0
    end
    ed_lo = exp(-d)
    ed_hi = exp(d)
    lo = (p0 * ed_lo) / (p0 * ed_lo + (1.0 - p0))
    hi = (p0 * ed_hi) / (p0 * ed_hi + (1.0 - p0))
    return lo, hi
end

"""
    sensitivity_bounds(r::ParameterSensitivityResult, delta::Real)
        -> NamedTuple{(:theta_low, :theta_high, :exact_low, :exact_high, :cd_low, :cd_high, :cd_distance)}
    sensitivity_bounds(r::ParameterSensitivityResult, theta_low::Real, theta_high::Real)
    sensitivity_bounds(m::BayesModel, query, param_var::Symbol, param_state::Symbol,
                       parent_config = Dict{Symbol,Symbol}(); delta = 0.1,
                       theta_low = nothing, theta_high = nothing, kwargs...)

Compute both the **exact** posterior interval `[exact_low, exact_high]` over
``\\theta \\in [\\theta_{\\mathrm{low}}, \\theta_{\\mathrm{high}}]`` (using the monotonicity
of the rational-linear sensitivity function) and the **Chan–Darwiche log-odds bounds**
`[cd_low, cd_high]` determined by `cd_distance = max(D_CD(θ₀, θ_low), D_CD(θ₀, θ_high))`
(Chan and Darwiche 2002, 2005).

Guaranteed invariant: `cd_low <= exact_low <= r.posterior <= exact_high <= cd_high`.
"""
function sensitivity_bounds(r::ParameterSensitivityResult, theta_low::Real,
                            theta_high::Real)
    lo = Float64(theta_low)
    hi = Float64(theta_high)
    (0.0 <= lo <= hi <= 1.0) ||
        throw(ArgumentError("expected 0 <= theta_low <= theta_high <= 1, got ($theta_low, $theta_high)"))
    (lo <= r.theta <= hi) ||
        throw(ArgumentError("nominal parameter $(r.theta) must lie in [$lo, $hi]"))

    # Evaluate exact rational-linear function at endpoints (handling zero denominator at an endpoint).
    vals = Float64[r.posterior]
    for t in (lo, hi)
        denom = r.beta0 + r.beta1 * t
        if denom > 0.0
            push!(vals, clamp((r.alpha0 + r.alpha1 * t) / denom, 0.0, 1.0))
        end
    end
    exact_low = minimum(vals)
    exact_high = maximum(vals)

    d = max(chan_darwiche_distance(r.theta, lo), chan_darwiche_distance(r.theta, hi))
    cd_low, cd_high = _cd_posterior_bounds(r.posterior, d)
    return (theta_low=lo, theta_high=hi, exact_low=exact_low, exact_high=exact_high,
            cd_low=cd_low, cd_high=cd_high, cd_distance=d)
end

function sensitivity_bounds(r::ParameterSensitivityResult, delta::Real)
    d = Float64(delta)
    (isfinite(d) && d >= 0.0) ||
        throw(ArgumentError("delta must be finite and nonnegative, got $delta"))
    return sensitivity_bounds(r, max(0.0, r.theta - d), min(1.0, r.theta + d))
end

function sensitivity_bounds(m::BayesModel, query, param_var::Symbol, param_state::Symbol,
                            parent_config=Dict{Symbol,Symbol}();
                            delta::Real=0.1,
                            theta_low::Union{Nothing,Real}=nothing,
                            theta_high::Union{Nothing,Real}=nothing,
                            kwargs...)
    r = chan_darwiche_sensitivity(m, query, param_var, param_state, parent_config;
                                  kwargs...)
    if theta_low !== nothing || theta_high !== nothing
        lo = theta_low === nothing ? max(0.0, r.theta - Float64(delta)) : theta_low
        hi = theta_high === nothing ? min(1.0, r.theta + Float64(delta)) : theta_high
        return sensitivity_bounds(r, lo, hi)
    end
    return sensitivity_bounds(r, delta)
end

"""
    decision_threshold_sensitivity(r::ParameterSensitivityResult, threshold::Real)
        -> NamedTuple
    decision_threshold_sensitivity(m::BayesModel, query, threshold::Real,
                                   param_var::Symbol, param_state::Symbol,
                                   parent_config = Dict{Symbol,Symbol}(); kwargs...)
        -> NamedTuple
    decision_threshold_sensitivity(m::BayesModel, query, threshold::Real;
                                   evidence = Dict{Symbol,Symbol}(), variables = nothing,
                                   order = MinFill(), atol = DEFAULT_ATOL)
        -> Vector{NamedTuple}

Compute the exact minimum single-parameter CPT perturbation needed to drive the posterior
``P(Q \\mid E)(\\theta)`` across a decision `threshold` ``\\tau \\in [0, 1]`` by solving
``(\\alpha_0 + \\alpha_1 \\theta^*) / (\\beta_0 + \\beta_1 \\theta^*) = \\tau`` analytically
(Chan and Darwiche 2002).

Each entry contains:
- `variable`, `state`, `parent_config`, `theta`, `posterior`, `threshold`;
- `feasible::Bool`: whether some ``\\theta^* \\in [0, 1]`` with ``P(E)(\\theta^*) > 0`` achieves ``\\tau``;
- `threshold_theta::Union{Nothing,Float64}`: the exact crossing value ``\\theta^*`` (or `nothing`);
- `delta::Float64`: signed shift ``\\theta^* - \\theta_0`` (`NaN` if infeasible);
- `min_perturbation::Float64`: minimum ``|\\theta^* - \\theta_0|`` (`Inf` if infeasible);
- `chan_darwiche_distance::Float64`: minimum Chan–Darwiche log-odds distance to reach ``\\tau``.

The model-wide method scans all CPT parameters and sorts them by feasibility and smallest
`min_perturbation` (breaking ties by `chan_darwiche_distance`).
"""
function decision_threshold_sensitivity(r::ParameterSensitivityResult, threshold::Real)
    tau = Float64(threshold)
    (0.0 <= tau <= 1.0) ||
        throw(ArgumentError("threshold must lie in [0, 1], got $threshold"))

    if abs(r.posterior - tau) <= 1e-15
        return (variable=r.variable, state=r.state, parent_config=r.parent_config,
                theta=r.theta, posterior=r.posterior, threshold=tau,
                feasible=true, threshold_theta=r.theta, delta=0.0,
                min_perturbation=0.0, chan_darwiche_distance=0.0)
    end

    num = tau * r.beta0 - r.alpha0
    den = r.alpha1 - tau * r.beta1
    if abs(den) <= 1e-15
        return (variable=r.variable, state=r.state, parent_config=r.parent_config,
                theta=r.theta, posterior=r.posterior, threshold=tau,
                feasible=false, threshold_theta=nothing, delta=NaN,
                min_perturbation=Inf, chan_darwiche_distance=Inf)
    end

    t_star = num / den
    if t_star >= -1e-14 && t_star <= 1.0 + 1e-14
        t_clamped = clamp(t_star, 0.0, 1.0)
        if r.beta0 + r.beta1 * t_clamped > 0.0
            delta = t_clamped - r.theta
            cd = chan_darwiche_distance(r.theta, t_clamped)
            return (variable=r.variable, state=r.state, parent_config=r.parent_config,
                    theta=r.theta, posterior=r.posterior, threshold=tau,
                    feasible=true, threshold_theta=t_clamped, delta=delta,
                    min_perturbation=abs(delta), chan_darwiche_distance=cd)
        end
    end

    return (variable=r.variable, state=r.state, parent_config=r.parent_config,
            theta=r.theta, posterior=r.posterior, threshold=tau,
            feasible=false, threshold_theta=nothing, delta=NaN,
            min_perturbation=Inf, chan_darwiche_distance=Inf)
end

function decision_threshold_sensitivity(m::BayesModel, query, threshold::Real,
                                        param_var::Symbol, param_state::Symbol,
                                        parent_config=Dict{Symbol,Symbol}();
                                        kwargs...)
    r = chan_darwiche_sensitivity(m, query, param_var, param_state, parent_config;
                                  kwargs...)
    return decision_threshold_sensitivity(r, threshold)
end

function decision_threshold_sensitivity(m::BayesModel, query, threshold::Real;
                                        evidence=Dict{Symbol,Symbol}(),
                                        variables::Union{Nothing,AbstractVector{Symbol}}=nothing,
                                        order::EliminationStrategy=MinFill(),
                                        atol::Real=BayesianNetworks.DEFAULT_ATOL)
    (0.0 <= Float64(threshold) <= 1.0) ||
        throw(ArgumentError("threshold must lie in [0, 1], got $threshold"))
    sens = parameter_sensitivity(m, query; evidence=evidence, variables=variables,
                                 order=order, atol=atol)
    rows = [decision_threshold_sensitivity(r, threshold) for r in sens]
    sort!(rows;
          by=row -> (row.feasible ? 0 : 1, row.min_perturbation,
                     row.chan_darwiche_distance, row.variable, row.state))
    return rows
end

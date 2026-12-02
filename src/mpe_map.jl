# Exact Most Probable Explanation (MPE) via max-product variable elimination with
# back-pointers, and exact Marginal MAP via sum-product over non-MAP variables followed
# by max-product over MAP variables (Koller & Friedman 2009, Chapter 13; Park & Darwiche 2004).

# Max-out one variable from a `_LogFactor`, returning both the reduced `_LogFactor` and
# the back-pointer table mapping each remaining scope configuration to the optimal label
# of `variable`.
function _log_max_out(source::_LogFactor, variable::Symbol)
    f = source.factor
    bp = argmax_table(f, variable)
    reduced = maximize(f, variable)
    return _center_log(reduced, source.log_scale),
        (variable = variable, scope = copy(reduced.vars), axes = copy(reduced.axes), table = bp)
end

function _log_product!(factors::Vector{_LogFactor})
    isempty(factors) && return _LogFactor(unit_factor(Float64), 0.0)
    # Sort stably by ndims to keep intermediate tables small, mirroring `_product!`.
    ordered = sort(factors; by = f -> ndims(f.factor), alg = MergeSort)
    acc = ordered[1]
    for i in 2:length(ordered)
        acc = _log_multiply(acc, ordered[i])
    end
    return acc
end

# Evaluate the direct linear product of all factor tables at a complete assignment.
function _joint_prob_at(fg::FactorGraph, assignment::Dict{Symbol, Symbol})
    p = 1.0
    for f in fg.factors
        idx = ntuple(i -> label_index(f.axes[i], assignment[f.vars[i]]), ndims(f))
        p *= Float64(f.table[idx...])
        p == 0.0 && return 0.0
    end
    return p
end

# Run log-domain max-product variable elimination over `elim_vars` with exact
# back-pointers, given already-conditioned `_LogFactor`s.
function _max_product_eliminate(
        factors::Vector{_LogFactor},
        elim_vars::Vector{Symbol},
        fg_axes::Dict{Symbol, FiniteAxis}
    )
    cur = copy(factors)
    backpointers = NamedTuple[]
    sizehint!(backpointers, length(elim_vars))

    for v in elim_vars
        touching = _LogFactor[]
        rest = _LogFactor[]
        for f in cur
            if v in f.factor.vars
                push!(touching, f)
            else
                push!(rest, f)
            end
        end
        if isempty(touching)
            # Variable unconstrained by remaining factors: pick its first state.
            first_label = first(fg_axes[v].labels)
            push!(
                backpointers,
                (
                    variable = v, scope = Symbol[], axes = FiniteAxis[],
                    table = fill(first_label),
                )
            )
            continue
        end
        prod_f = _log_product!(touching)
        reduced, bp = _log_max_out(prod_f, v)
        push!(backpointers, bp)
        push!(rest, reduced)
        cur = rest
    end

    final_f = _log_product!(cur)
    log_prob = final_f.log_scale + final_f.factor.table[]
    return log_prob, backpointers
end

function _backtrack_assignment!(
        assignment::Dict{Symbol, Symbol},
        backpointers::Vector{NamedTuple}
    )
    for bp in Iterators.reverse(backpointers)
        if isempty(bp.scope)
            assignment[bp.variable] = bp.table[]
        else
            idx = ntuple(
                i -> label_index(bp.axes[i], assignment[bp.scope[i]]),
                length(bp.scope)
            )
            assignment[bp.variable] = bp.table[idx...]
        end
    end
    return assignment
end

"""
    mpe(fg::FactorGraph, evidence = Dict{Symbol,Symbol}(); order = MinFill(), normalize = false)
        -> NamedTuple{(:assignment, :probability, :log_probability)}
    mpe(m::BayesModel, evidence = Dict{Symbol,Symbol}(); order = MinFill(), normalize = false, atol = DEFAULT_ATOL)
        -> NamedTuple{(:assignment, :probability, :log_probability)}

Compute the exact **Most Probable Explanation (MPE)** via log-domain max-product variable
elimination with exact back-pointers [KollerFriedman2009](@cite):

```math
x^* = \\arg\\max_{x} P(X = x, E = e).
```

Returns a named tuple `(; assignment, probability, log_probability)` (which also supports
positional destructuring `assignment, prob, logprob = mpe(...)`):

- `assignment::Dict{Symbol,Symbol}`: a complete assignment to every variable (including
  the observed states in `evidence`), with deterministic ties broken in favour of the first
  state label;
- `probability::Float64`: the joint probability ``P(x^*, e)`` by default, or the
  conditional probability ``P(x^* \\mid e)`` when `normalize = true`;
- `log_probability::Float64`: the exact natural logarithm ``\\ln P(x^*, e)`` (or
  ``\\ln P(x^* \\mid e)`` when `normalize = true`), immune to floating-point underflow on
  large networks.

On a `BayesModel`, merges explicit `evidence` into `BayesianNetworks.evidence(m)` (explicit
entries win) and raises `UnknownVariableError` / `UnknownStateError` for invalid names.
Throws `BayesianNetworks.ImpossibleEvidenceError` when the evidence has probability zero.
"""
function mpe(
        fg::FactorGraph,
        evidence::AbstractDict{Symbol, Symbol} = Dict{Symbol, Symbol}();
        order::EliminationStrategy = MinFill(),
        normalize::Bool = false
    )
    ev = Dict{Symbol, Symbol}(evidence)
    _check_query(fg, Symbol[], ev)
    log_factors = _LogFactor[_as_log_factor(condition(f, ev)) for f in fg.factors]
    plain_cond = Factor[f.factor for f in log_factors]
    elim = _cached_elimination_order(plain_cond, fg.factors, Symbol[], ev, order)
    # Include any variable absent from conditioned factors (none in valid models, guarded).
    unobserved = setdiff(variables(fg), collect(keys(ev)))
    for v in unobserved
        v in elim || push!(elim, v)
    end

    log_prob, backpointers = _max_product_eliminate(log_factors, elim, fg.axes)
    log_prob == -Inf && _impossible(ev)

    assignment = copy(ev)
    _backtrack_assignment!(assignment, backpointers)

    if normalize && !isempty(ev)
        log_z = log_evidence_probability(fg; evidence = ev, order = order)
        log_z == -Inf && _impossible(ev)
        log_prob = log_prob - log_z
        prob = exp(log_prob)
    else
        direct = _joint_prob_at(fg, assignment)
        prob = (direct > 0.0 && isfinite(direct)) ? direct : exp(log_prob)
    end
    return (assignment = assignment, probability = prob, log_probability = log_prob)
end

function mpe(
        fg::FactorGraph,
        evidence::Union{AbstractVector{<:Pair{Symbol, Symbol}}, Pair{Symbol, Symbol}};
        kwargs...
    )
    return mpe(fg, _evidence_dict(evidence); kwargs...)
end

function mpe(
        m::BayesModel, evidence = Dict{Symbol, Symbol}();
        order::EliminationStrategy = MinFill(),
        normalize::Bool = false,
        atol::Real = BayesianNetworks.DEFAULT_ATOL
    )
    fg = compile(m; atol = atol)
    ev = _model_evidence(m, evidence)
    _check_labels(m, Symbol[], ev)
    return mpe(fg, ev; order = order, normalize = normalize)
end

"""
    max_product(fg_or_model, evidence = Dict{Symbol,Symbol}(); kwargs...)
        -> NamedTuple{(:assignment, :probability, :log_probability)}

Alias for [`mpe`](@ref): exact Most Probable Explanation by max-product variable
elimination with back-pointers.
"""
max_product(x, evidence = Dict{Symbol, Symbol}(); kwargs...) = mpe(x, evidence; kwargs...)

"""
    marginal_map(fg::FactorGraph, query_vars, evidence = Dict{Symbol,Symbol}();
                 order = MinFill(), normalize = false)
        -> NamedTuple{(:assignment, :probability, :log_probability)}
    marginal_map(m::BayesModel, query_vars, evidence = Dict{Symbol,Symbol}();
                 order = MinFill(), normalize = false, atol = DEFAULT_ATOL)
        -> NamedTuple{(:assignment, :probability, :log_probability)}

Compute the exact **Marginal MAP** assignment over `query_vars` (a variable `Symbol` or
vector of `Symbol`s) given `evidence` [KollerFriedman2009](@cite):

```math
q^* = \\arg\\max_{q} \\sum_{z} P(Q = q, Z = z, E = e),
```

where ``Z = V \\setminus (Q \\cup E)`` are the non-MAP latent variables. Because summation
and maximisation do not commute, all non-MAP variables ``Z`` are summed out first via
log-domain sum-product variable elimination, and the remaining MAP variables ``Q`` are then
maximised out via max-product variable elimination with exact back-pointers.

Returns `(; assignment, probability, log_probability)` where `assignment::Dict{Symbol,Symbol}`
maps each variable in `query_vars` to its optimal MAP state, `probability` is ``P(q^*, e)``
(or ``P(q^* \\mid e)`` when `normalize = true`), and `log_probability` is its exact natural
logarithm. Throws `BayesianNetworks.ImpossibleEvidenceError` when the evidence has
probability zero.
"""
function marginal_map(
        fg::FactorGraph, query_vars::AbstractVector{Symbol},
        evidence::AbstractDict{Symbol, Symbol} = Dict{Symbol, Symbol}();
        order::EliminationStrategy = MinFill(),
        normalize::Bool = false
    )
    ev = Dict{Symbol, Symbol}(evidence)
    q = collect(Symbol, query_vars)
    _check_query(fg, q, ev)

    if isempty(q)
        log_z = log_evidence_probability(fg; evidence = ev, order = order)
        log_z == -Inf && _impossible(ev)
        if normalize && !isempty(ev)
            return (
                assignment = Dict{Symbol, Symbol}(), probability = 1.0,
                log_probability = 0.0,
            )
        end
        return (
            assignment = Dict{Symbol, Symbol}(), probability = exp(log_z),
            log_probability = log_z,
        )
    end

    # Phase 1: sum-product elimination over all non-MAP unobserved variables Z = V \ (Q ∪ E).
    log_factors = _LogFactor[_as_log_factor(condition(f, ev)) for f in fg.factors]
    plain_cond = Factor[f.factor for f in log_factors]
    sum_elim = _cached_elimination_order(plain_cond, fg.factors, q, ev, order)

    cur = log_factors
    for v in sum_elim
        touching = _LogFactor[]
        rest = _LogFactor[]
        for f in cur
            push!(v in f.factor.vars ? touching : rest, f)
        end
        isempty(touching) && continue
        prod_f = _log_product!(touching)
        push!(rest, _log_sum_out(prod_f, v))
        cur = rest
    end

    # Phase 2: max-product elimination over the MAP variables Q with exact back-pointers.
    plain_q = Factor[f.factor for f in cur]
    q_vars_present = _variables(plain_q)
    max_order = if isempty(q_vars_present)
        copy(q)
    else
        q_fg = FactorGraph(plain_q; check = false)
        ord_q = elimination_order(q_fg, _restrict_for_subset(order, q_vars_present))
        for v in q
            v in ord_q || push!(ord_q, v)
        end
        ord_q
    end

    log_prob, backpointers = _max_product_eliminate(cur, max_order, fg.axes)
    log_prob == -Inf && _impossible(ev)

    assignment = Dict{Symbol, Symbol}()
    _backtrack_assignment!(assignment, backpointers)
    # Keep strictly query_vars in assignment.
    q_assign = Dict{Symbol, Symbol}(v => assignment[v] for v in q)

    if normalize && !isempty(ev)
        log_z = log_evidence_probability(fg; evidence = ev, order = order)
        log_z == -Inf && _impossible(ev)
        log_prob = log_prob - log_z
    end
    return (assignment = q_assign, probability = exp(log_prob), log_probability = log_prob)
end

_restrict_for_subset(strategy::EliminationStrategy, ::Vector{Symbol}) = strategy
function _restrict_for_subset(strategy::UserOrder, subset::Vector{Symbol})
    sub = Set(subset)
    return UserOrder([v for v in strategy.vars if v in sub])
end

function marginal_map(
        fg::FactorGraph, query_vars::AbstractVector{Symbol},
        evidence::Union{
            AbstractVector{<:Pair{Symbol, Symbol}},
            Pair{Symbol, Symbol},
        };
        kwargs...
    )
    return marginal_map(fg, query_vars, _evidence_dict(evidence); kwargs...)
end

function marginal_map(
        fg::FactorGraph, query_var::Symbol,
        evidence = Dict{Symbol, Symbol}(); kwargs...
    )
    return marginal_map(fg, [query_var], evidence; kwargs...)
end

function marginal_map(
        m::BayesModel, query_vars::AbstractVector{Symbol},
        evidence = Dict{Symbol, Symbol}();
        order::EliminationStrategy = MinFill(),
        normalize::Bool = false,
        atol::Real = BayesianNetworks.DEFAULT_ATOL
    )
    fg = compile(m; atol = atol)
    ev = _model_evidence(m, evidence)
    _check_labels(m, query_vars, ev)
    return marginal_map(fg, query_vars, ev; order = order, normalize = normalize)
end

function marginal_map(
        m::BayesModel, query_var::Symbol,
        evidence = Dict{Symbol, Symbol}(); kwargs...
    )
    return marginal_map(m, [query_var], evidence; kwargs...)
end

"""
    map_query(fg_or_model, query_vars, evidence = Dict{Symbol,Symbol}(); kwargs...)
        -> NamedTuple{(:assignment, :probability, :log_probability)}

Alias for [`marginal_map`](@ref): exact Marginal MAP inference over `query_vars`.
"""
function map_query(x, query_vars, evidence = Dict{Symbol, Symbol}(); kwargs...)
    return marginal_map(x, query_vars, evidence; kwargs...)
end

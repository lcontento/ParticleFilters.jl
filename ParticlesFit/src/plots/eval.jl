function plot_CI(ssm::StateSpaceModel{<:Any, TY}, params, obspattern::ObservationPattern=FullPattern(); warmup::Integer, steps::Integer, kwargs...) where {TY}
    data = generate_trajectory(ssm, params, obspattern; T=warmup+steps, f_warmup=0.0, T_mul=1.0)
    # NB ensure that the trajectory start at the initial time
    #    since we do not know if the initial distribution of ssm is general enough to handle starting at any time
    return plot_CI(ssm, params, data; steps, kwargs...)
end
function plot_CI(ssm::StateSpaceModel{<:Any, TY}, params, data::Observations{TY}; kwargs...) where {TY}
    ctx0, ctxs = Particles.empty_context(data)
    return plot_CI(ssm, params, data, ctx0, ctxs; kwargs...)
end
function plot_CI(ssm::StateSpaceModel{<:Any, TY}, params, data::Observations{TY}, ctx0, ctxs::AbstractVector; kwargs...) where {TY}
    traces_layout = _plot_CI(ssm, params, data, ctx0, ctxs; kwargs...)
    return isa(traces_layout, Tuple) ? plot(traces_layout...) : vcat((plot(args...) for args in traces_layout)...)
end
function plot_CI(ssm::StateSpaceModel{<:Any, TY}, params, ssm_true::StateSpaceModel{<:Any, TY}, params_true, obspattern::ObservationPattern=FullPattern(); kwargs...) where {TY}
    traces_layout = _plot_CI(ssm, params, ssm_true, params_true, obspattern; kwargs...)
    return isa(traces_layout, Tuple) ? plot(traces_layout...) : vcat((plot(args...) for args in traces_layout)...)
end

function _plot_CI(
    ssm::StateSpaceModel{<:Any, TY}, params,
    ssm_true::StateSpaceModel{<:Any, TY}, params_true,
    obspattern::ObservationPattern=FullPattern();
    nparticles::Integer,
    alpha_CI::Real=0.90,
    warmup::Integer,
    steps::Integer,
    nsamples::Integer,
    include_warmup::Bool=false,
    include_initial_step::Bool=include_warmup,
    true_model_starts_from_exact_state::Bool=false,
    include_warmup_true::Bool=!true_model_starts_from_exact_state,
    generate_trajectory_f_warmup::Real=include_warmup_true || !true_model_starts_from_exact_state ? 0.0 : 0.25,
    generate_trajectory_T_mul::Real=include_warmup_true || !true_model_starts_from_exact_state ? 1.0 : 2.0,
    skipnan::Bool=false,
    kwargs...
) where {TY}
    # Check arguments
    if include_warmup_true || !true_model_starts_from_exact_state
        if !(iszero(generate_trajectory_f_warmup) && isone(generate_trajectory_T_mul))
            throw(ArgumentError("if we are filtering using the true model (include_warmup_true || !true_model_starts_from_exact_state), the data must start at the initial time (generate_trajectory_f_warmup == 0 && generate_trajectory_T_mul == 1)"))
        end
    end
    # Sample a trajectory from the true model
    hiddenstates, data = generate_trajectory(ssm_true, params_true, obspattern; T=warmup+steps, f_warmup=generate_trajectory_f_warmup, T_mul=generate_trajectory_T_mul, return_hiddenstates=true)
    ctx0, ctxs = Particles.empty_context(data)
    # Standard plot
    traces_layout = _plot_CI(ssm, params, data, ctx0, ctxs; nparticles, alpha_CI, steps, nsamples, include_warmup, include_initial_step, skipnan, kwargs...)
    # Replace the true model's initial distribution with the situation at the end of warmup period
    if true_model_starts_from_exact_state
        # Get hidden state at the last observed step and use it as initial distribution for the true model
        ssm_true_prediction = replace_PX0(ssm_true, hiddenstates[warmup])
    else
        # Run particle filter with the true model
        data_warmup = view(data, firstindex(data):lastindex(data)-steps)
        if include_warmup_true
            (lb_warmup_true, md_warmup_true, ub_warmup_true), final_filter_true = warmup_CI(ssm_true, params_true, data_warmup; alpha_CI, nparticles, nsamples, skipnan, return_final_filter=true)
            let kwargs = (; alpha_CI, line_color="rgb(255, 136, 0)", fillcolor="rgba(255, 0, 0, 0.1)", name="Warmup True")
                if TY <: Real
                    append!(traces_layout[1], _traces_CI(lb_warmup_true, md_warmup_true, ub_warmup_true; kwargs...))
                else
                    for ((traces, _), cmp) in zip(traces_layout, axes(first(md_warmup_true), 1))
                        append!(traces, _traces_CI(getindex.(lb_warmup_true, cmp), getindex.(md_warmup_true, cmp), getindex.(ub_warmup_true, cmp); kwargs...))
                    end
                end
            end
        else
            bf_true = BootstrapFilter(ssm_true, data_warmup)
            pf_true = SMC(bf_true, params_true, 100_000) #nparticles)
            offlinefilter!(pf_true)
            final_filter_true = (pf_true.history_pf.particles[end], pf_true.history_pf.weights[end])
        end
        # Get filtering distribution at the last observed step and use it as initial distribution for the true model
        ssm_true_prediction = replace_PX0(ssm_true, final_filter_true...)
    end
    # Sample from true model
    _, observations = rand(ssm_true_prediction, params_true, steps, nsamples)
    # Unless explicitly asked to, remove the first element (since it corresponds to a time step already observed) and get the CI
    if !include_initial_step
        observations = observations[2:end, :]
    end
    lb, md, ub = compute_CI(observations, alpha_CI; skipnan)
    # Add true CI to the plot
    T = length(data)
    T2 = include_initial_step ? warmup : warmup + 1
    let kwargs = (; alpha_CI, line_color="rgb(255, 0, 0)", fillcolor="rgba(255, 0, 0, 0.3)", origin=T2, name="True")
        if TY <: Real
            traces, layout = traces_layout
            append!(traces, _traces_CI(lb, md, ub; kwargs...))
            return traces, layout
        else
            for ((traces, _), cmp) in zip(traces_layout, axes(first(md), 1))
                append!(traces, _traces_CI(getindex.(lb, cmp), getindex.(md, cmp), getindex.(ub, cmp); kwargs...))
            end
            return traces_layout
        end
    end
end

function _plot_CI(
    ssm::StateSpaceModel{<:Any, TY},
    params,
    data::Observations{TY},
    ctx0,
    ctxs::AbstractVector;
    nparticles::Integer,
    steps::Integer,
    alpha_CI::Real=0.90,
    include_warmup::Bool=false,
    include_initial_step::Bool=include_warmup,
    kwargs...
) where {TY}
    traces = if TY <: Real
        GenericTrace{Dict{Symbol, Any}}[]
    elseif TY <: AbstractVector{<:Real}
        ncmps, cmps = let element = first(data); (length(element), axes(element, 1)) end
        traces = [GenericTrace{Dict{Symbol, Any}}[] for _ in Base.OneTo(ncmps)]
    else
        error("observation type $TY not supported")
    end
    data_warmup = view(data, firstindex(data):lastindex(data)-steps)
    ctxs_warmup = view(ctxs, firstindex(ctxs):lastindex(ctxs)-steps)
    ctxs_predict = view(ctxs, lastindex(ctxs)-steps:lastindex(ctxs))
    if include_warmup
        (lb_warmup, md_warmup, ub_warmup), final_filter = warmup_CI(ssm, params, data_warmup, ctx0, ctxs_warmup; alpha_CI, nparticles, kwargs..., return_final_filter=true)
        let kwargs = (; alpha_CI, line_color="rgb(100, 255, 10)", fillcolor="rgba(125, 125, 125, 0.3)", name="Warmup")
            if TY <: Real
                append!(traces, _traces_CI(lb_warmup, md_warmup, ub_warmup; kwargs...))
            else
                for (_traces, cmp) in zip(traces, cmps)
                    append!(_traces, _traces_CI(getindex.(lb_warmup, cmp), getindex.(md_warmup, cmp), getindex.(ub_warmup, cmp); kwargs...))
                end
            end
        end
        lb, md, ub = predict_CI(ssm, params, final_filter..., ctxs_predict; alpha_CI, include_initial_step, kwargs...)
    else
        lb, md, ub = predict_CI(ssm, params, data_warmup, ctx0, ctxs; nparticles, alpha_CI, include_initial_step, kwargs...)
    end
    T = length(data)
    T2 = include_initial_step ? T - steps : T - steps + 1
    mask = @. !ismissing(data)
    let kwargs = (; alpha_CI, line_color="rgb(31, 119, 180)", fillcolor="rgba(68, 68, 68, 0.3)", origin=T2)
        if TY <: Real
            append!(traces, _traces_CI(lb, md, ub; kwargs...))
            push!(traces, scatter(
                name="Ground Truth",
                x=(1:T)[mask],
                y=data[mask],
                mode="markers",
                marker_color="black",
            ))
            layout = Layout(
                hovermode="x"
            )
            return traces, layout
        else
            for (_traces, cmp) in zip(traces, cmps)
                append!(_traces, _traces_CI(getindex.(lb, cmp), getindex.(md, cmp), getindex.(ub, cmp); kwargs...))
                push!(_traces, scatter(
                    name="Ground Truth",
                    x=(1:T)[mask],
                    y=getindex.(data[mask], cmp),
                    mode="markers",
                    marker_color="black",
                ))
            end
            return [
                (_traces, Layout(; hovermode="x"))
                for _traces in traces
            ]
        end
    end
end

function _traces_CI(
    lb::AbstractVector{<:Real},
    md::AbstractVector{<:Real},
    ub::AbstractVector{<:Real};
    alpha_CI::Real,
    line_color::AbstractString,
    fillcolor::AbstractString,
    origin::Integer=1,
    name::Union{AbstractString, Nothing}=nothing,
)
    @assert length(lb) == length(md) == length(ub)
    @assert all(@. (lb ≤ md) || isnan(lb) || isnan(md))
    @assert all(@. (md ≤ ub) || isnan(md) || isnan(ub))
    @assert all(@. (lb ≤ ub) || isnan(lb) || isnan(ub))
    mask = @. isfinite(lb) && isfinite(md) && isfinite(ub)
    lb, md, ub = lb[mask], md[mask], ub[mask]
    prefix = isnothing(name) ? "" : string(name, ' ')
    x = origin:(origin+length(lb)-1)
    return [
        scatter(;
            name=prefix*"Median",
            x, y=md,
            mode="lines", line_color,
        ),
        scatter(;
            name=prefix*"$(round(Int, 100*alpha_CI))% CI (upper bound)",
            x, y=ub,
            mode="lines",
            marker=attr(color="#444"),
            line=attr(width=0),
            showlegend=false
        ),
        scatter(;
            name=prefix*"$(round(Int, 100*alpha_CI))% CI (lower bound)",
            x, y=lb,
            marker=attr(color="#444"),
            line=attr(width=0),
            mode="lines",
            fill="tonexty", fillcolor,
            showlegend=false
        ),
    ]
end

function plot_likelihoods(items::Dict{<:AbstractString, <:Tuple{StateSpaceModel{<:Any, TY}, Any}}, data::Union{BatchedObservations{TY}, BatchOfObservations{TY}}; nparticles::Integer, kwargs...) where {TY}
    llhs = Dict(name => eval_likelihoods(ssm, params, data; nparticles) for (name, (ssm, params)) in items)
    return violinplot(llhs; meanline_visible=true, kwargs...)
end
function plot_likelihoods(ssm::StateSpaceModel{<:Any, TY}, params::Dict{<:AbstractString, <:Any}, data::Union{BatchedObservations{TY}, BatchOfObservations{TY}}; kwargs...) where {TY}
    items = Dict(name => (ssm, p) for (name, p) in params)
    return plot_likelihoods(items, data; kwargs...)
end

function plot_likelihoods_by_trajectory(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchOfObservations{TY}; nruns::Integer, nparticles::Integer, kwargs...) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    items = Dict{String, Any}()
    fun = LogLikelihood_NoGradient(ssm, @inbounds(data[1]); nparticles)
    for i in axes(data, 1)
        fun = LogLikelihood_NoGradient(fun, @inbounds(data[i]); recycle=true)::typeof(fun)
        items[string(i)] = [fun(params) for _ in 1:nruns]
    end
    return violinplot(items; meanline_visible=true, kwargs...)
end

function plot_unique_ancestors_at_previous_times(ssm::StateSpaceModel, params, data; nparticles::Integer, degeneration_threshold::Integer=1, kwargs...)
    ua = unique_ancestors_at_previous_times(ssm, params, data; nparticles, kwargs...)
    @assert last(ua) == nparticles
    area = sum(log, ua) / (length(ua) * log(nparticles))
    degenerates_at = findlast(≤(degeneration_threshold), ua)
    return plot(
        scatter(x=1:length(ua), y=ua),
        Layout(
            title="Number of unique ancestors of the final particles (nparticles = $nparticles, area = $area, degenerates at $degenerates_at [threshold = $degeneration_threshold particles])",
            xaxis_title="time",
            yaxis_type="log",
        )
    )
end

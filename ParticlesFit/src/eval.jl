function predict(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}; steps::Integer, kwargs...) where {TX, TY}
    @assert ndims(data) == 1
    ctx0 = nothing
    axis_data = axes(data, 1)
    axis_ctxs = isa(axis_data, Base.OneTo) ? Base.OneTo(last(axis_data) + steps) : firstindex(axis_data):(lastindex(axis_data) + steps)
    ctx0, ctxs = Particles.empty_context((axis_ctxs, ))
    return predict(ssm, params, data, ctx0, ctxs; kwargs...)
end
function predict(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}, ctx0, ctxs::AbstractVector; nparticles::Integer, kwargs...) where {TX, TY}
    # Split contexts
    ctxs_before = first(ctxs, length(data))
    ctxs_after = last(ctxs, length(ctxs) - length(data) + 1)
    # Filtering
    bf = BootstrapFilter(ssm, data, ctx0, ctxs_before)
    pf = SMC(bf, params, nparticles)
    offlinefilter!(pf)
    # Get predictions, using the final filtering distribution as the initial distribution
    return predict(ssm, params, pf.history_pf.particles[end], pf.history_pf.weights[end], ctxs_after; kwargs...)
end

function predict(ssm::StateSpaceModel{TX}, params, particles::AbstractVector{TX}, weights::AbstractVector{<:Real}; steps::Integer, kwargs...) where {TX}
    _, ctxs = Particles.empty_context(steps+1)
    return predict(ssm, params, particles, weights, ctxs; kwargs...)
end
function predict(ssm::StateSpaceModel{TX}, params, particles::AbstractVector{TX}, weights::AbstractVector{<:Real}, ctxs::AbstractVector; nsamples::Integer, include_initial_step::Bool=false) where {TX}
    # Replace initial state distribution with given one
    ssm_prediction = replace_PX0(ssm, particles, weights)
    # Sample from prediction model
    hiddenstates, observations = rand(ssm_prediction, params, nothing, ctxs, nsamples) # in rand the initial point is included in the trajectory length
    # Unless asked to, remove first elements corresponding to the initial step (which has already been observed)
    if include_initial_step
        return hiddenstates, observations
    else
        return hiddenstates[2:end, :], observations[2:end, :]
    end
end

function predict_CI(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}; kwargs...) where {TX, TY}
    _, ctxs = Particles.empty_context(data)
    return predict_CI(ssm, params, data, ctx0, ctxs; kwargs...)
end
function predict_CI(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}, ctx0, ctxs::AbstractVector; alpha_CI::Real=0.90, skipnan::Bool=false, kwargs...) where {TX, TY}
    hiddenstates, observations = predict(ssm, params, data, ctx0, ctxs; kwargs...)
    return compute_CI(observations, alpha_CI; skipnan)
end

function predict_CI(ssm::StateSpaceModel{TX}, params, particles::AbstractVector{TX}, weights::AbstractVector{<:Real}; kwargs...) where {TX}
    _, ctxs = Particles.empty_context(data)
    return predict_CI(ssm, params, particles, weights, ctxs; kwargs...)
end
function predict_CI(ssm::StateSpaceModel{TX}, params, particles::AbstractVector{TX}, weights::AbstractVector{<:Real}, ctxs::AbstractVector; alpha_CI::Real=0.90, skipnan::Bool=false, kwargs...) where {TX}
    hiddenstates, observations = predict(ssm, params, particles, weights, ctxs; kwargs...)
    return compute_CI(observations, alpha_CI; skipnan)
end

function warmup_CI(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}; kwargs...) where {TX, TY}
    ctx0, ctxs = Particles.empty_context(data)
    return warmup_CI(ssm, params, data, ctx0, ctxs; kwargs...)
end
function warmup_CI(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}, ctx0, ctxs::AbstractVector; alpha_CI::Real=0.90, nparticles::Integer, nsamples::Integer, return_final_filter::Bool=false, skipnan::Bool=false) where {TX, TY}
    # Filtering
    bf = BootstrapFilter(ssm, data, ctx0, ctxs)
    pf = SMC(bf, params, nparticles, ParticleHistoryLength(particles=FullHistory(), weights=FullHistory()))
    offlinefilter!(pf)
    # Create matrix of observations
    observations = Matrix{TY}(undef, (length(data), nsamples))
    for (step, ctx) in zip(axes(observations, 1), ctxs)
        filter_dist = Particles.CategoricalDistribution(pf.history_pf.particles[step], pf.history_pf.weights[step])
        for sample_idx in axes(observations, 2)
            # Sample a particle and an observation
            x = rand(filter_dist)
            obs_dist = Particles.ssm_PY(ssm, params, Particles.initial_time(ssm) + step - 1, x, ctx)
            obs = rand(obs_dist)
            @inbounds observations[step, sample_idx] = obs
        end
    end
    # Compute CIs
    CIs = compute_CI(observations, alpha_CI; skipnan)
    if return_final_filter
        return CIs, (pf.history_pf.particles[end], pf.history_pf.weights[end])
    else
        return CIs
    end
end

function outlier_probability(ssm::StateSpaceModel{TX, TY}, params, data::BatchOfObservations{TY}; steps::Union{Integer, AbstractVector{<:Integer}}, kwargs...) where {TX, TY}
    if isa(steps, Integer)
        probs = _outlier_probability(ssm, params, data, [steps]; kwargs...)
        return probs[1]
    else
        return _outlier_probability(ssm, params, data, steps; kwargs...)
    end
end
function _outlier_probability(ssm, params, data, steps; include_initial_step::Bool=false, kwargs...)
    all(>(0), steps) || throw(ArgumentError("steps must be > 0"))
    issorted(steps) || throw(ArgumentError("steps must be sorted"))
    counts = zeros(Float64, length(steps))
    max_steps = maximum(steps)
    for trajectory in data
        # Compute warmup length
        warmup = length(trajectory) - max_steps
        warmup > 0 || throw(ArgumentError("trajectories too short to predict the required number of steps"))
        # Compute CIs
        trajectory_warmup = view(trajectory, firstindex(trajectory):firstindex(trajectory)+warmup-1)
        lb, md, ub = predict_CI(ssm, params, trajectory_warmup; steps=max_steps, include_initial_step, kwargs...)
        @assert length(lb) == max_steps
        # Check whether trajectory is inside CI
        trajectory_after = view(trajectory, firstindex(trajectory)+warmup:lastindex(trajectory))
        @assert length(trajectory_after) == max_steps
        mask = @. !(lb ≤ trajectory_after ≤ ub)
        badstep = findfirst(mask)
        if !isnothing(badstep)
            badstep_idx = findfirst(≥(badstep), steps)
            if !isnothing(badstep_idx)
                counts[badstep_idx:end] .+= 1
            end
        end
    end
    return counts / length(data)
end

function outlier_probability(ssm::StateSpaceModel{<:Any, TY}, params, ssm_true::StateSpaceModel{<:Any, TY}, params_true, obspattern::ObservationPattern=FullPattern(); ndatatrajectories::Integer, warmup::Integer, steps::Union{Integer, AbstractVector{<:Integer}}, kwargs...) where {TY}
    T = warmup + maximum(steps)
    data = generate_batch(ssm_true, params_true, obspattern; batch_size=ndatatrajectories, T)
    return outlier_probability(ssm, params, data; steps, kwargs...)
end

function eval_likelihood(ssm::StateSpaceModel{<:Any, TY}, params, data::Observations{TY}; nparticles::Integer) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    fun = LogLikelihood_NoGradient(ssm, data; nparticles)
    return fun(params)
end
function eval_likelihood(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchOfObservations{TY}; nparticles::Integer) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    fun = ThreadedBatchLogLikelihood(ssm, data; nparticles)
    set_batch!(fun, data)
    return fun(params)
end
function eval_likelihood(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchedObservations{TY}; nparticles::Integer) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    fun = ThreadedBatchLogLikelihood(ssm, data; nparticles)
    llh = 0.0
    for batch in data
        set_batch!(fun, batch)
        llh += fun(params)::Float64
    end
    return llh
end

function eval_likelihoods(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchOfObservations{TY}; nparticles::Integer) where {TY}
    allequal(length(trajectory) for trajectory in data) || throw(ArgumentError("Comparing trajectory likelihoods makes sense only if all trajectories have the same length"))
    llhs = Vector{Float64}(undef, length(data))
    isempty(llhs) && return llhs
    fun = LogLikelihood_NoGradient(ssm, first(data); nparticles)
    for (i, traj) in enumerate(data)
        fun = LogLikelihood_NoGradient(fun, traj; recycle=true)
        @inbounds llhs[i] = fun(params)
    end
    return llhs
end
function eval_likelihoods(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchedObservations{TY}; nparticles::Integer) where {TY}
    llhs = Float64[]
    isempty(data) && return llhs
    ifirst = findfirst(!isempty, data)
    isnothing(ifirst) && return llhs
    first_traj = @inbounds first(data[ifirst])
    T0 = length(first_traj)
    fun = LogLikelihood_NoGradient(ssm, first_traj; nparticles)
    for i in ifirst:lastindex(data)
        for traj in @inbounds data[i]
            length(traj) == T0 || throw(ArgumentError("Comparing trajectory likelihoods makes sense only if all trajectories have the same length"))
            fun = LogLikelihood_NoGradient(fun, traj; recycle=true)
            push!(llhs, fun(params))
        end
    end
    return llhs
end

function eval_avg_likelihood(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchOfObservations{TY}; nparticles::Integer) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    allequal(length(trajectory) for trajectory in data) || throw(ArgumentError("Average likelihood makes sense only if all trajectories have the same length"))
    fun = ThreadedBatchLogLikelihood(ssm, data; nparticles)
    set_batch!(fun, data)
    return fun(params) / length(data)
end
function eval_avg_likelihood(ssm::StateSpaceModel{<:Any, TY}, params, data::BatchedObservations{TY}; nparticles::Integer) where {TY}
    isempty(data) && throw(ArgumentError("data is empty"))
    isempty(first(data)) && throw(ArgumentError("empty batch found!"))
    isempty(first(first(data))) && throw(ArgumentError("empty trajectory found!"))
    T0 = length(first(first(data)))
    fun = ThreadedBatchLogLikelihood(ssm, data; nparticles)
    llh = 0.0
    count = 0
    for batch in data
        all(traj -> length(traj) == T0, batch) || throw(ArgumentError("Average likelihood makes sense only if all trajectories have the same length"))
        set_batch!(fun, batch)
        llh += fun(params)::Float64
        count += length(batch)
    end
    return llh / count
end

function filter_paths(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}; nparticles::Integer) where {TX, TY}
    # Run particle filter
    bf = BootstrapFilter(ssm, data)
    pf = SMC(bf, params, nparticles, ParticleHistoryLength(; particles=FullHistory(), ancestors=FullHistory()))
    offlinefilter!(pf)
    # Gather paths
    nsteps = length(data)
    (; particles, ancestors) = pf.history_pf
    @assert length(particles) == nsteps
    @assert length(ancestors) == nsteps - 1
    paths = Vector{Vector{TX}}(undef, nparticles)
    Threads.@threads for i in Base.OneTo(nparticles)
        path = Vector{TX}(undef, nsteps)
        @inbounds path[nsteps] = particles[nsteps][i]
        k = i
        for step in nsteps-1:-1:1
            k = @inbounds ancestors[step][k]
            @inbounds path[step] = particles[step][k]
        end
        @inbounds paths[i] = path
    end
    return paths
end

function eval_path_likelihood(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}, path::AbstractVector{TX}) where {TX, TY}
    logp_x1 = logpdf(Particles.ssm_PX0(ssm, params, ctx), first(path))
    offset = Particles.initial_time(ssm) - firstindex(path)
    logp_xt = [
        @inbounds logpdf(Particles.ssm_PX(ssm, params, i + offset, path[i], ctxp), path[i+1])
        for i in firstindex(path):(lastindex(path) - 1)
    ]
    logp_x = logp_x1 + sum(logp_xt) 
    logp_yt = [
        @inbounds logpdf(Particles.ssm_PY(ssm, params, i + offset, path[i], ctx), data[i])
        for i in eachindex(path, data)
    ]
    logp_y = sum(logp_yt)
    logp = logp_x + logp_y
    return (; logp_x1, logp_xt, logp_x, logp_yt, logp_y, logp)
end

function unique_ancestors_at_previous_times(ssm::StateSpaceModel{TX, TY}, params, batch::AbstractVector{<:Observations{TY}}; kwargs...) where {TX, TY}
    uas = [unique_ancestors_at_previous_times(ssm, params, data; kwargs...) for data in batch]
    return vec(mean(reduce(hcat, uas), dims=2))
end
function unique_ancestors_at_previous_times(ssm::StateSpaceModel{TX, TY}, params, data::Observations{TY}; nparticles::Integer) where {TX, TY}
    bf = BootstrapFilter(ssm, data)
    pf = SMC(bf, params, nparticles, ParticleHistoryLength(; ancestors=FullHistory()))
    offlinefilter!(pf)
    return unique_ancestors_at_previous_times(pf.history_pf.ancestors)
end
function unique_ancestors_at_previous_times(ancestors::AbstractVector{<:AbstractVector{Int}}; check::Bool=true)
    # NB thanks to the fact that ancestor indices are always ordered,
    #    we only need the history for the first and last particle
    !check || all(issorted, ancestors) || error("ancestors do not satisfy ordering assumptions")
    unique = Vector{Int}(undef, length(ancestors) + 1)
    k = length(ancestors) + 1
    t = lastindex(ancestors)::Int
    B = collect(Int, axes(last(ancestors), 1))
    @inbounds while true
        unique[k] = length(Set(B))
        t ≥ firstindex(ancestors) || break
        B .= getindex.(Ref(ancestors[t]), B)
        t -= 1
        k -= 1
    end
    return unique
end

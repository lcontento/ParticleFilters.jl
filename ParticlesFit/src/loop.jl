abstract type ParticlesOptimizer end
abstract type ParticlesOptimizerState{OPT <: ParticlesOptimizer} end

is_em(opt) = false

function adapt(optimizer::ParticlesOptimizer, old_optimizer::ParticlesOptimizer, old_optstate::ParticlesOptimizerState)
    # Usually we cannot migrate the optimizer state,
    # so the default is to start from scratch
    if optimizer == old_optimizer
        return old_optstate
    else
        return ReinitOptstate(old_optstate.iter)
    end
end

struct AdaptiveNumParticles
    nparticles0::Int
    Δnparticles::Int
    Δnparticles_max::Int
    nparticles_min::Int
    nparticles_max::Int
    area_threshold::Float64
    degeneracy_threshold::Float64
    std_threshold::Float64
    std_condition_perc::Float64
    nruns::Int
    patience::Int
    function AdaptiveNumParticles(;
        nparticles0::Integer=50,
        Δnparticles::Integer=50,
        Δnparticles_max::Integer=0,
        nparticles_min::Integer=nparticles0,
        nparticles_max::Integer=5000,
        area_threshold::Real=0.1,
        degeneracy_threshold::Real=0.33,
        std_threshold::Real=1.0,
        std_condition_perc::Real=0.8,
        nruns::Integer=isinf(std_threshold) ? 1 : 10,
        patience::Integer=1,
    )
        nparticles0 ≥ 1 || throw(ArgumentError("nparticles0 must be ≥ 1"))
        Δnparticles ≥ 1 || throw(ArgumentError("Δnparticles must be ≥ 1"))
        1 ≤ nparticles_min ≤ nparticles0 ≤ nparticles_max || throw(ArgumentError("it must hold that 1 ≤ nparticles_min ≤ nparticles0 ≤ nparticles_max"))
        iszero(Δnparticles_max) || Δnparticles_max ≥ Δnparticles || throw(ArgumentError("Δnparticles_max must be zero or ≥ Δnparticles"))
        0 < area_threshold < 1 || throw(ArgumentError("area_threshold must be in (0, 1)"))
        0 < degeneracy_threshold < 1 || throw(ArgumentError("degeneracy_threshold must be in (0, 1)"))
        std_threshold > 0 || throw(ArgumentError("std_threshold must be > 0"))
        (isinf(std_threshold) && nruns == 1) || nruns > 1 || throw(ArgumentError("nruns must be > 1 (or 1 if isinf(std_threshold))"))
        0 < std_condition_perc ≤ 1 || throw(ArgumentError("std_condition_perc must be in (0, 1]"))
        patience ≥ 1 || throw(ArgumentError("patience must be ≥ 1"))
        return new(
            nparticles0,
            Δnparticles,
            Δnparticles_max,
            nparticles_min,
            nparticles_max,
            area_threshold,
            degeneracy_threshold,
            std_threshold,
            std_condition_perc,
            nruns,
            patience,
        )
    end
end

# TODO better type for data, taking into account contexts
# function check(scheme::AdaptiveNumParticles, llhb::BatchedLogLikelihood{TRAJ}, p, data::BatchedObservations{<:Any, TRAJ}) where {TRAJ}
function check(scheme::AdaptiveNumParticles, llhb, p, data)
    llh_fun = llhb.llh
    nsteps = let first_el = first(first(data))
        isa(first_el, Tuple) ? length(first_el[1]) : length(first_el)
    end
    trajectories_per_run = 0
    for batch in data
        for traj in batch
            length(isa(traj, Tuple) ? traj[1] : traj) == nsteps || error("all trajectories in all batches must have the same length")
            trajectories_per_run += 1
        end
    end
    ua_total = zeros(Int, nsteps)
    llhs = Matrix{Float64}(undef, trajectories_per_run, scheme.nruns)
    for run in Base.OneTo(scheme.nruns)
        k = 1
        for batch in data
            for traj in batch
                llh_fun = LogLikelihood(llh_fun, traj; recycle=true)::typeof(llh_fun)
                llhs[k, run] = llh_fun(p)
                ua_total .+= unique_ancestors_at_previous_times(llh_fun.pf.history_pf.ancestors; check=false)::AbstractVector{Int}
                k += 1
            end
        end
    end
    llh_by_traj = mean(llhs, dims=2)
    llh = mean(llh_by_traj)
    @assert length(llh_by_traj) == trajectories_per_run
    llh_std_by_traj = scheme.nruns .* std(llhs, dims=2, mean=llh_by_traj) # TODO robust scale estimator instead of std?
    # TODO substitute above with
    # llh_std_by_traj = std(llhs, dims=2, mean=llh_by_traj) # TODO robust scale estimator instead of std?
    llh_std_ok_fraction = count(≤(scheme.std_threshold), llh_std_by_traj) / trajectories_per_run
    ua_avg = ua_total ./ (trajectories_per_run * scheme.nruns)
    @assert all(≥(1), ua_avg)
    area = sum(log, ua_avg) / (length(ua_avg) * log(Particles.nparticles(llhb)))
    degenerates_at = something(findlast(≤(1), ua_avg), 0) / length(ua_avg)
    isok = (;
        degenerates_at = degenerates_at ≤ scheme.degeneracy_threshold,
        area = area ≥ scheme.area_threshold,
        llh_std = llh_std_ok_fraction ≥ scheme.std_condition_perc,
    )
    metrics = (;
        degenerates_at,
        area,
        llh_std_ok_fraction,
        llh_std_min = minimum(llh_std_by_traj),
        llh_std_max = maximum(llh_std_by_traj),
        llh_std_med = median(llh_std_by_traj),
    )
    return llh, isok, metrics
end

struct ReinitOptstate
    iter::Int
    function ReinitOptstate(iter::Integer)
        iter ≥ 0 || throw(ArgumentError("iter must be ≥ 0"))
        return new(iter)
    end
end

function train(
    ssm::StateSpaceModel{TX, TY},
    data, # TODO update type to deal with contexts ::Union{Observations{TY}, BatchedObservations{TY}, BatchGenerator{TY}},
    validation_data, # TODO update type to deal with contexts ::BatchedObservations{TY},
    nparticles_scheme::Union{Integer, AdaptiveNumParticles},
    _params,
    optimizer::OPT,
    callback::Union{Callback, Nothing}=nothing,
    metrics::Union{AbstractVector{<:Metric}, Nothing}=nothing,
    _optstate::Union{ParticlesOptimizerState{OPT}, ReinitOptstate}=ReinitOptstate(0),
    _adaptor_state::Union{Nothing, Tuple{Int, Any}}=nothing;
    maxiters::Integer,
    checkpoint_every::Integer=0,
    validation_every::Integer=5,
    adapt_every::Integer=validation_every,
    adapt_from::Integer=0,
    adapt_decrease_from::Integer=0,
    adapt_conditions_from::AbstractDict{Symbol, <:Integer}=Dict{Symbol, Int}(),
    progress::Bool=false,
    folder::AbstractString,
    _overwrite::Bool=true,
) where {TX, TY, OPT <: ParticlesOptimizer}
    # Check arguments
    isa(nparticles_scheme, Integer) && nparticles_scheme ≤ 0 && throw(ArgumentError("nparticles must be > 0"))
    maxiters ≥ 0 || throw(ArgumentError("maxiters is negative!"))
    checkpoint_every ≥ 0 || throw(ArgumentError("checkpoint_every is negative"))
    validation_every ≥ 0 || throw(ArgumentError("validation_every is negative"))
    adapt_every ≥ 0 || throw(ArgumentError("adapt_every is negative"))
    adapt_from ≥ 0 || throw(ArgumentError("adapt_from is negative"))
    adapt_decrease_from ≥ 0 || throw(ArgumentError("adapt_decrease_from is negative"))
    all(≥(0), values(adapt_conditions_from)) || throw(ArgumentError("some of the values of adapt_conditions_from are negative"))
    # Prepare storage for current parameters/gradient/temporary
    # TODO if we rewrite the core Particles, this should become cleaner
    if isa(_params, NamedTuple)
        p = Particles.parameter_template(ssm)
        isnothing(_params.ssm) || copy!(p, _params.ssm)
        p_proposal = Particles.proposal_parameters(ssm)
        isnothing(_params.proposal) || copy!(p_proposal, _params.proposal)
        p_proposal0 = Particles.proposal0_parameters(ssm)
        isnothing(_params.proposal0) || copy!(p_proposal0, _params.proposal0)
    else
        p = isnothing(_params) ? Particles.parameter_template(ssm) : deepcopy(_params)
        p_proposal = Particles.proposal_parameters(ssm)
        p_proposal0 = Particles.proposal0_parameters(ssm)
    end
    grad = needs_gradient(optimizer) ? similar(p) : nothing
    cache = make_cache(optimizer, p)
    # Check finiteness
    all(isfinite, p) || throw(ArgumentError("some of the starting parameters are not-finite"))
    isnothing(p_proposal) || all(isfinite, p_proposal) || throw(ArgumentError("some of the starting parameters (transition proposal) are not-finite"))
    isnothing(p_proposal0) || all(isfinite, p_proposal0) || throw(ArgumentError("some of the starting parameters (initial proposal) are not-finite"))
    # Prepare the training folder
    _overwrite && rm(folder; recursive=true, force=true)
    if !ispath(folder)
        mkpath(folder)
        jldsave(joinpath(folder, "data.jld2"); data)
        jldsave(joinpath(folder, "validation_data.jld2"); validation_data)
        jldsave(joinpath(folder, "nparticles_scheme.jld2"); nparticles_scheme)
        jldsave(joinpath(folder, "optimizer.jld2"); optimizer)
        jldsave(joinpath(folder, "callback.jld2"); callback)
        jldsave(joinpath(folder, "metrics.jld2"); metrics)
    else
        # Folder already exists: we are restarting
        # We need to clean up old checkpoints beyond the current iteration
        for file in readdir(folder; join=false)
            if endswith(file, ".jld2")
                if startswith(file, "optstate.")
                    if parse(Int, file[10:end-5]) > _optstate.iter
                        rm(joinpath(folder, file))
                    end
                elseif startswith(file, "params.")
                    if parse(Int, file[8:end-5]) > _optstate.iter
                        rm(joinpath(folder, file))
                    end
                elseif startswith(file, "ssm.")
                    if parse(Int, file[5:end-5]) > _optstate.iter
                        rm(joinpath(folder, file))
                    end
                end
            end
        end
        # Overwrite optimizer in case it has changed
        jldsave(joinpath(folder, "optimizer.jld2"); optimizer)
        # If we reinit the optstate, then we may have changed the optimizer
        # If we have changed the optimizer, old optstates become invalid
        # TODO we could try to save old optstates by keeping track of optimizer changes
        # if isa(_optstate, ReinitOptstate)
        #     if optimizer != load(joinpath(folder, "optimizer.jld2"))["optimizer"]
        #         jldsave(joinpath(folder, "optimizer.jld2"); optimizer)
        #         for file in readdir(folder; join=false)
        #             if startswith(file, "optstate.") && endswith(file, ".jld2")
        #                 rm(joinpath(folder, file))
        #             end
        #         end
        #     end
        # end
    end
    # The following may change after a restart, so we save them even if the folder already exists
    jldsave(joinpath(folder, "kwargs.jld2"); kwargs=(; maxiters, checkpoint_every, validation_every, adapt_every, adapt_from, adapt_decrease_from, adapt_conditions_from, progress))
    # Create optimizer status
    optstate = isa(_optstate, ReinitOptstate) ? ParticlesOptimizerState(optimizer, p, _optstate.iter) : _optstate
    # Prepare logger/progress
    logger = TBLogger(folder, tb_append; purge_step=optstate.iter)
    meter = Progress(maxiters, 1)
    iter_start = optstate.iter
    # First callback
    if !isnothing(callback) && iszero(optstate.iter)
        callback(ssm, p, 0, nothing, logger) && return p
    end
    # Adapt number of particles
    # TODO probably more reasonable before the callbacks, but the callbacks may initialize proposal at the moment, so that would have to change
    if isnothing(_adaptor_state) && !is_em(optimizer)
        active_conditions = Dict{Symbol, Bool}(key => (optstate.iter ≥ value) for (key, value) in adapt_conditions_from)
        functor, adaptor_state = adapt_nparticles(ssm, p, validation_data, nparticles_scheme, optimizer, optstate, logger, nothing, nothing, optstate.iter ≥ adapt_from, optstate.iter ≥ adapt_decrease_from, active_conditions)
        nparticles = Particles.nparticles(functor)
    else
        nparticles, adaptor_state = is_em(optimizer) ? (isa(nparticles_scheme, Integer) ? (nparticles_scheme, nothing) : (nparticles_scheme.nparticles0, 0)) : _adaptor_state
        functor = if isa(nparticles_scheme, Integer)
            nparticles == nparticles_scheme || throw(ArgumentError("nparticles inside _adaptor_state inconsistent with nparticles_scheme"))
            isnothing(adaptor_state) || throw(ArgumentError("adaptor_state inside _adaptor_state inconsistent with nparticles_scheme"))
            make_Functor(optimizer, ssm, data; nparticles)
        elseif is_em(optimizer)
            make_Functor(optimizer, ssm, data; nparticles)
        else
            make_Functor(optimizer, ssm, validation_data; nparticles, full_ancestors_history=true)
        end
        @assert nparticles == Particles.nparticles(functor)
    end
    # Compute value at first iteration
    if isa(functor, AnyQFunctor)
        if isa(nparticles_scheme, Integer)
            value = set_parameters!(functor, p)
        else
            value, functor = adapt_nparticles_em(ssm, p, data, nparticles_scheme, optimizer, optstate, logger, functor)
            nparticles = Particles.nparticles(functor)
        end
    else
        # TODO make AnyBatchedFunctor context aware
        # isa(functor, AnyBatchedFunctor) && set_batch!(functor, data, iter_start)
        set_batch!(functor, data, iter_start)
        value = needs_gradient(optimizer) ? functor(grad, p) : functor(p)
    end
    if iszero(iter_start)
        log_value(logger, "objective_training", value; step=0)
        isa(functor, AnyQFunctor) || !needs_gradient(optimizer) || log_value(logger, "gradient_norminf", maximum(abs, grad); step=0)
        log_to_tensorboard(optimizer, optstate, cache, logger)
        if !iszero(checkpoint_every)
            jldsave(joinpath(folder, "ssm.0.jld2"); ssm)
            jldsave(joinpath(folder, "params.0.jld2"); params=(ssm=p, proposal=p_proposal, proposal0=p_proposal0))
            jldsave(joinpath(folder, "optstate.0.jld2"); optstate)
            jldsave(joinpath(folder, "nparticles.0.jld2"); nparticles)
            jldsave(joinpath(folder, "adaptor_state.0.jld2"); adaptor_state)
        end
    elseif isa(_optstate, ReinitOptstate)
        # We have removed the file containing the old optstate at the current iteration;
        # recreate it using the new optstate
        @assert ispath(joinpath(folder, "ssm.$(optstate.iter).jld2"))
        @assert ispath(joinpath(folder, "params.$(optstate.iter).jld2"))
        jldsave(joinpath(folder, "optstate.$(optstate.iter).jld2"); optstate)
    end
    # Training loop
    while true
        progress && ProgressMeter.update!(meter, optstate.iter - iter_start)
        optstate.iter ≥ maxiters && break
        optstate = optimizer(functor, optstate, p, grad, cache) # updates p and increments optstate.iter
        all(isfinite, p) || error("parameters are not finite after optimizer update")
        if isa(functor, AnyQFunctor)
            if isa(nparticles_scheme, Integer)
                value = set_parameters!(functor, p)
            else
                value, functor = adapt_nparticles_em(ssm, p, data, nparticles_scheme, optimizer, optstate, logger, functor)::Tuple{typeof(value), typeof(functor)}
                nparticles = Particles.nparticles(functor)
            end
        else
            # TODO make AnyBatchedFunctor context aware
            # isa(functor, AnyBatchedFunctor) && set_batch!(functor, data, optstate.iter)
            set_batch!(functor, data, optstate.iter)
            value = needs_gradient(optimizer) ? functor(grad, p) : functor(p)
        end
        log_value(logger, "objective_training", value; step=optstate.iter)
        isa(functor, AnyQFunctor) || !needs_gradient(optimizer) || log_value(logger, "gradient_norminf", maximum(abs, grad); step=optstate.iter)
        log_to_tensorboard(optimizer, optstate, cache, logger)
        # Compute validation objective and adapt number of particles
        if isa(functor, AnyQFunctor)
            if !iszero(validation_every) && iszero(mod(optstate.iter - iter_start, validation_every))
                valobj = eval_validation_objective(functor, p, validation_data)
                log_value(logger, "objective_validation", valobj; step=optstate.iter)
            end
        else
            should_validate = !iszero(validation_every) && iszero(mod(optstate.iter - iter_start, validation_every))
            should_adapt = !iszero(adapt_every) && iszero(mod(optstate.iter - iter_start, adapt_every)) && optstate.iter ≥ adapt_from
            if should_validate || should_adapt
                active_conditions = Dict{Symbol, Bool}(key => (optstate.iter ≥ value) for (key, value) in adapt_conditions_from)
                functor, adaptor_state = adapt_nparticles(ssm, p, validation_data, nparticles_scheme, optimizer, optstate, logger, functor, adaptor_state, should_adapt, optstate.iter ≥ adapt_decrease_from, active_conditions)::Tuple{typeof(functor), typeof(adaptor_state)}
                nparticles = Particles.nparticles(functor)
            end
        end
        # Checkpointing
        if !iszero(checkpoint_every) && iszero(mod(optstate.iter - iter_start, checkpoint_every))
            jldsave(joinpath(folder, "ssm.$(optstate.iter).jld2"); ssm)
            jldsave(joinpath(folder, "params.$(optstate.iter).jld2"); params=(ssm=p, proposal=p_proposal, proposal0=p_proposal0))
            jldsave(joinpath(folder, "optstate.$(optstate.iter).jld2"); optstate)
            jldsave(joinpath(folder, "nparticles.$(optstate.iter).jld2"); nparticles)
            jldsave(joinpath(folder, "adaptor_state.$(optstate.iter).jld2"); adaptor_state)
        end
        # Compute metrics
        metric_values = if !isnothing(metrics)
            log_metric(functor, p, logger, metrics, optstate.iter, optstate.iter - iter_start)
        else
            Dict{Symbol, Any}()
        end
        # Callbacks
        !isnothing(callback) && callback(ssm, p, optstate.iter, metric_values, logger) && break
        # Check for presence of stop file
        if isfile(joinpath(folder, "stop.me"))
            rm(joinpath(folder, "stop.me"))
            break
        end
        # Garbage Collection
        GC.gc()
    end
    # Final checkpoint
    jldsave(joinpath(folder, "ssm.$(optstate.iter).jld2"); ssm)
    jldsave(joinpath(folder, "params.$(optstate.iter).jld2"); params=(ssm=p, proposal=p_proposal, proposal0=p_proposal0))
    jldsave(joinpath(folder, "optstate.$(optstate.iter).jld2"); optstate)
    jldsave(joinpath(folder, "nparticles.$(optstate.iter).jld2"); nparticles)
    jldsave(joinpath(folder, "adaptor_state.$(optstate.iter).jld2"); adaptor_state)
    return p
end

train(folder::AbstractString, resume_from::Integer; kwargs...) = train(folder, nothing, resume_from; kwargs...)
function train(_folder::AbstractString, _optimizer::Union{ParticlesOptimizer, Nothing}=nothing, resume_from::Union{Integer, Nothing}=nothing; folder::Union{AbstractString, Nothing}=nothing, overwrite::Bool=false, kwargs...)
    ispath(_folder) || throw(ArgumentError("folder $_folder does not exist"))
    isnothing(resume_from) || resume_from ≥ 0 || throw(ArgumentError("resume_from must be nothing or ≥ 0"))
    # Check if we are restarting out of place
    if !isnothing(folder)
        ispath(folder) && !overwrite && error("output folder $folder already exists; specify overwrite=true to replace it")
        rm(folder; recursive=true, force=true)
        cp(_folder, folder)
        return train(folder, resume_from; kwargs...)
    end
    # Read checkpoint-independent information
    data = load(joinpath(_folder, "data.jld2"))["data"]
    validation_data = load(joinpath(_folder, "validation_data.jld2"))["validation_data"]
    nparticles_scheme = load(joinpath(_folder, "nparticles_scheme.jld2"))["nparticles_scheme"]
    old_optimizer = load(joinpath(_folder, "optimizer.jld2"))["optimizer"]
    optimizer = isnothing(_optimizer) ? old_optimizer : _optimizer
    callback = load(joinpath(_folder, "callback.jld2"))["callback"]
    metrics = load(joinpath(_folder, "metrics.jld2"))["metrics"]
    default_kwargs = load(joinpath(_folder, "kwargs.jld2"))["kwargs"]
    # Read checkpoint
    allfiles = readdir(_folder; join=false)
    iter = -1
    for file in allfiles
        if startswith(file, "params.") && endswith(file, ".jld2")
            this_iter = parse(Int, file[8:end-5])
            if !isnothing(resume_from) && this_iter > resume_from
                continue
            end
            if "optstate.$this_iter.jld2" ∉ allfiles
                continue
            end
            if "ssm.$this_iter.jld2" ∉ allfiles
                continue
            end
            if "nparticles.$this_iter.jld2" ∉ allfiles
                continue
            end
            if "adaptor_state.$this_iter.jld2" ∉ allfiles
                continue
            end
            iter = max(iter, this_iter)
        end
    end
    iter < 0 && error("no valid checkpoints found")
    ssm = load(joinpath(_folder, "ssm.$iter.jld2"))["ssm"]
    params = load(joinpath(_folder, "params.$iter.jld2"))["params"]
    old_optstate = load(joinpath(_folder, "optstate.$iter.jld2"))["optstate"]
    optstate = adapt(optimizer, old_optimizer, old_optstate)
    nparticles = load(joinpath(_folder, "nparticles.$iter.jld2"))["nparticles"]
    adaptor_state = load(joinpath(_folder, "adaptor_state.$iter.jld2"))["adaptor_state"]
    # Run training loop
    return train(
        ssm, data, validation_data, nparticles_scheme, params, optimizer, callback, metrics, optstate, (nparticles, adaptor_state);
        default_kwargs..., kwargs..., folder=_folder, _overwrite=false,
    )
end

# TODO type for data taking into account contexts ::BatchedObservations{<:Any, TRAJ}
function Particles.set_batch!(fun::AnyBatchedFunctor{TRAJ}, data, iter::Integer) where {TRAJ}
    i = 1 + mod(iter, length(data))
    batch = @inbounds data[i]
    return set_batch!(fun, batch)
end

function Particles.set_batch!(fun::AnyBatchedFunctor{TRAJ}, data::BatchGenerator{<:Any, TRAJ}, iter::Integer) where {TRAJ}
    batch = @inbounds data[iter + 1]
    return set_batch!(fun, batch)
end

function log_metric(functor::AnyFunctor, params, logger::TBLogger, metrics::AbstractVector{<:Metric}, iter::Integer, iters_from_start::Integer)
    metric_values = Dict{Symbol, Any}()
    for metric in metrics
        if iszero(mod(iters_from_start, metric.every))
            value = log_metric(functor, params, logger, metric, iter)
            if !isnothing(value)
                metric_values[metric.name] = value
            end
        end
    end
    return nothing
end
function log_metric(functor::AnyFunctor, params, logger::TBLogger, metric::Metric, iter::Integer)
    name = string(metric.name)
    value = metric(functor, params)
    if metric.logme
        if isa(value, Number)
            log_value(logger, name, value; step=iter)
        elseif isa(value, AbstractVector{<:Real})
            if metric.dohistogram
                log_histogram(logger, name, value; step=iter)
            else
                log_vector(logger, name, value; step=iter)
            end
        else
            error("cannot log metric $metric with value $value")
        end
    end
    return value
end

function adapt_nparticles(ssm, p, validation_data, nparticles, optimizer, optstate, logger, functor, adaptor_state, adapt::Bool, adapt_decrease::Bool, active_conditions)
    new_functor, new_adaptor_state, valobj = _adapt_nparticles(ssm, p, validation_data, nparticles, optimizer, optstate, logger, functor, adaptor_state, adapt, adapt_decrease, active_conditions)
    log_value(logger, "objective_validation", valobj; step=optstate.iter)
    return new_functor, new_adaptor_state
end

function _adapt_nparticles(ssm, p, validation_data, nparticles::Integer, optimizer, optstate, logger, functor, adaptor_state::Nothing, adapt::Bool, adapt_decrease::Bool, active_conditions)
    new_functor = isnothing(functor) ? make_Functor(optimizer, ssm, validation_data; nparticles) : functor
    valobj = eval_validation_objective(new_functor, p, validation_data)
    return new_functor, nothing, valobj
end
function _adapt_nparticles(ssm, p, validation_data, scheme::AdaptiveNumParticles, optimizer, optstate, logger, _functor, adaptor_state::Union{Int, Nothing}, adapt::Bool, adapt_decrease::Bool, active_conditions)
    new_adaptor_state = isnothing(adaptor_state) ? 0 : adaptor_state + 1
    functor, cur_nparticles = if isnothing(_functor)
        make_Functor(optimizer, ssm, validation_data; nparticles=scheme.nparticles0, full_ancestors_history=true), scheme.nparticles0
    else
        _functor, Particles.nparticles(_functor)
    end
    @assert cur_nparticles ≤ scheme.nparticles_max
    initial_nparticles = cur_nparticles
    if !adapt
        isnothing(_functor) && log_value(logger, "nparticles", Particles.nparticles(functor); step=optstate.iter)
        valobj = eval_validation_objective(functor, p, validation_data)
        return functor, new_adaptor_state, valobj
    end
    valobj, isok_by_condition, metrics = check(scheme, functor, p, validation_data)
    isok = all(isok_by_condition[key] || !get(active_conditions, key, true) for key in keys(isok_by_condition))
    if isok
        if new_adaptor_state ≥ scheme.patience && adapt_decrease
            while true
                cur_nparticles = max(scheme.nparticles_min, cur_nparticles - scheme.Δnparticles)
                candidate_functor = make_Functor(optimizer, ssm, validation_data; nparticles=cur_nparticles, full_ancestors_history=true)
                candidate_valobj, isok_by_condition, candidate_metrics = check(scheme, candidate_functor, p, validation_data)::Tuple{Real, typeof(isok_by_condition), Any}
                isok = all(isok_by_condition[key] || !get(active_conditions, key, true) for key in keys(isok_by_condition))
                isok || break
                new_adaptor_state = 0::typeof(new_adaptor_state)
                functor = candidate_functor::typeof(functor)
                valobj = candidate_valobj::typeof(valobj)
                metrics = candidate_metrics::typeof(metrics)
                GC.gc()
                cur_nparticles == scheme.nparticles_min && break
                !iszero(scheme.Δnparticles_max) && abs(cur_nparticles - initial_nparticles) ≥ scheme.Δnparticles_max && break
            end
        end
    else
        new_adaptor_state = 0
        while cur_nparticles < scheme.nparticles_max
            cur_nparticles = min(scheme.nparticles_max, cur_nparticles + scheme.Δnparticles)
            functor = make_Functor(optimizer, ssm, validation_data; nparticles=cur_nparticles, full_ancestors_history=true)::typeof(functor)
            GC.gc()
            valobj, isok_by_condition, metrics = check(scheme, functor, p, validation_data)::Tuple{typeof(valobj), typeof(isok_by_condition), typeof(metrics)}
            isok = all(isok_by_condition[key] || !get(active_conditions, key, true) for key in keys(isok_by_condition))
            isok && break
            !iszero(scheme.Δnparticles_max) && abs(cur_nparticles - initial_nparticles) ≥ scheme.Δnparticles_max && break
        end
    end
    log_value(logger, "nparticles", Particles.nparticles(functor); step=optstate.iter)
    for name in keys(metrics)
        log_value(logger, string(name), metrics[name]; step=optstate.iter)
    end
    return functor, new_adaptor_state, valobj
end

# TODO uncomment the following two methods when contexts are taken into account in types
# function eval_validation_objective(functor::AnyNonBatchedFunctor, p, data::BatchedObservations{<:Any, TRAJ}) where {TRAJ}
#     error("eval_validation_objective currently supports only batched training and validation datasets")
# end
# function eval_validation_objective(functor::AnyBatchedFunctor{TRAJ2}, p, data::BatchedObservations{<:Any, TRAJ1}) where {TRAJ1, TRAJ2}
#     error("trajectory type mismatch between training and validation data (training: $TRAJ2. validation: $TRAJ1)")
# end
# TODO better type for data and functor, taking into account contexts
# function eval_validation_objective(functor::Union{AnyBatchedLogLikelihood{TRAJ}, AnyBatchedLogLikelihood_NoGradient{TRAJ}}, p, data::BatchedObservations{<:Any, TRAJ}) where {TRAJ}
function eval_validation_objective(functor, p, data)
    llh::Float64 = 0.0
    count = 0
    for batch in data
        set_batch!(functor, batch)
        llh += functor(p)
        count += length(batch)
    end
    return llh / count
end
function eval_validation_objective(functor::AnyBatchedQFunctor{TRAJ}, p, data::BatchedObservations{<:Any, TRAJ}) where {TRAJ}
    llh::Float64 = 0.0
    for batch in data
        set_batch!(functor, batch)
        llh += set_parameters!(functor, p)
    end
    return llh / length(data)
end

function adapt_nparticles_em(ssm::StateSpaceModel, p, data, scheme::AdaptiveNumParticles, optimizer, optstate, logger, functor)
    trials = 12
    nparticles_min = 300
    if optstate.iter < 50
        sd_threshold = 1.0
        nparticles_max = 600
    else
        sd_threshold = 1.0
        nparticles_max = 3000
    end
    set_batch!(functor, data, optstate.iter)
    llhs = [set_parameters!(functor, p) for _ in 1:trials]
    μ, σ = mean(llhs), std(llhs)
    println("nparticles = $(Particles.nparticles(functor)) σ = $σ")
    if σ ≤ sd_threshold
        nparticles2 = max(nparticles_min, Particles.nparticles(functor) - scheme.Δnparticles)
        functor2 = make_Functor(optimizer, ssm, data; nparticles=nparticles2)::typeof(functor)
        set_batch!(functor2, data, optstate.iter)
        llhs = [set_parameters!(functor2, p) for _ in 1:trials]::typeof(llhs)
        μ2, σ2 = (mean(llhs), std(llhs))::Tuple{typeof(μ), typeof(σ)}
        println("nparticles = $nparticles2 σ = $σ2")
        if σ2 ≤ sd_threshold
            functor, μ, σ = functor2, μ2, σ2
        end
    else
        nparticles = Particles.nparticles(functor)
        while nparticles < nparticles_max
            nparticles = min(nparticles_max, nparticles + scheme.Δnparticles)
            functor = make_Functor(optimizer, ssm, data; nparticles)::typeof(functor)
            set_batch!(functor, data, optstate.iter)
            llhs = [set_parameters!(functor, p) for _ in 1:trials]::typeof(llhs)
            μ, σ = (mean(llhs), std(llhs))::Tuple{typeof(μ), typeof(σ)}
            println("nparticles = $nparticles σ = $σ")
            σ ≤ sd_threshold && break
        end
    end
    local llh
    while true
        llh = set_parameters!(functor, p)
        llh ≥ μ - σ && break
    end
    log_value(logger, "nparticles", Particles.nparticles(functor); step=optstate.iter)
    log_value(logger, "llh_sd", σ; step=optstate.iter)
    return (llh, functor)
end

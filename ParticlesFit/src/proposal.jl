function train_conditional_distribution_objective(conditional_logpdf_approx, joint_distribution, p, grad, ::Val{MODE}; batchsize::Integer) where {MODE}
    T = promote_type(typeof(inv(one(eltype(grad)))), typeof(inv(one(eltype(p)))))
    if MODE === :both || MODE === :grad
        fill!(grad, zero(eltype(grad)))
    end
    if MODE === :both || MODE === :value
        value = zero(T)
    end
    lck = ReentrantLock()
    Threads.@threads for _ in Base.OneTo(batchsize)
        x, conditions = rand(joint_distribution)
        logp = let x = x, conditions = conditions
            p -> conditional_logpdf_approx(x, p, conditions...)
        end
        if MODE === :both
            res_zygote = Zygote.withgradient(logp, p)
            lock(lck) do
                value += res_zygote.val
                grad .+= res_zygote.grad[1]
            end
        elseif MODE === :grad
            grad_zygote, = Zygote.gradient(logp, p)
            lock(lck) do
                @. grad += grad_zygote
            end
        elseif MODE === :value
            value_cur = logp(p)
            lock(lck) do
                value += value_cur
            end
        else
            error("MODE = $MODE")
        end
    end
    if MODE === :both || MODE === :grad
        @. grad /= batchsize
    end
    if MODE === :both || MODE === :value
        value /= batchsize
        return value
    else
        return nothing
    end
end

function train_conditional_distribution!(
    conditional_logpdf_approx, joint_distribution, p,
    optimizer::AbstractRule=Adam();
    maxiters::Integer,
    batchsize::Integer,
    tbfolder::Union{Nothing, AbstractString}=nothing,
    append::Bool=false,
    return_objective::Bool=false,
)
    # Check arguments
    batchsize > 0 || throw(ArgumentError("batchsize must be > 0"))
    maxiters ≥ 0 || throw(ArgumentError("maxiters is negative!"))
    # Prepare storage for gradient
    grad = similar(p)
    # Prepare the Tensorboard folder
    if !isnothing(tbfolder)
        append || rm(tbfolder; recursive=true, force=true)
        mkpath(tbfolder)
        logger = TBLogger(tbfolder, tb_append)
    end
    # Optimizer loop
    optstate = Optimisers.init(optimizer, p)
    iter = 1
    while true
        if isnothing(tbfolder)
            train_conditional_distribution_objective(conditional_logpdf_approx, joint_distribution, p, grad, Val(:grad); batchsize)
        else
            value = train_conditional_distribution_objective(conditional_logpdf_approx, joint_distribution, p, grad, Val(:both); batchsize)
        end
        optstate, Δp = Optimisers.apply!(optimizer, optstate, p, grad)
        @. p += Δp
        if !isnothing(tbfolder)
            log_value(logger, "objective", value)
            increment_step!(logger, 1)
        end
        if iter == maxiters
            if return_objective
                if isnothing(tbfolder)
                    return train_conditional_distribution_objective(conditional_logpdf_approx, joint_distribution, p, grad, Val(:value); batchsize)
                else
                    return value
                end
            else
                return nothing
            end
        end
        iter += 1
    end
end

##################################################################################################

struct ProposalApprox{SSM <: StateSpaceModel, PARAMS}
    ssm::SSM
    ssm_params::PARAMS
    function ProposalApprox(ssm::StateSpaceModel, ssm_params)
        Particles.isparameter(ssm, ssm_params) || throw(ArgumentError("given parameters are incompatible with the given StateSpaceModel"))
        return new{typeof(ssm), typeof(ssm_params)}(ssm, ssm_params)
    end
end

function (fun::ProposalApprox)(state, proposal_params, t, state_prev, observation)
    proposal = Particles.ssm_proposal(fun.ssm, fun.ssm_params, proposal_params, t, state_prev, observation, ctxp, ctx)
    return Particles.logpdf(proposal, state)
end

struct ProposalJoint{SSM <: StateSpaceModel, PARAMS}
    ssm::SSM
    ssm_params::PARAMS
    max_trajectory_length::Int
    function ProposalJoint(ssm::StateSpaceModel, ssm_params; max_trajectory_length::Integer)
        Particles.isparameter(ssm, ssm_params) || throw(ArgumentError("given parameters are incompatible with the given StateSpaceModel"))
        max_trajectory_length > 0 || throw(ArgumentError("max_trajectory_length must be > 0"))
        return new{typeof(ssm), typeof(ssm_params)}(ssm, ssm_params, max_trajectory_length)
    end
end

function Base.rand(joint::ProposalJoint)
    tstart = Particles.initial_time(joint.ssm)
    T = rand(Base.OneTo(joint.max_trajectory_length))
    tend = tstart + T
    state = state_prev = rand(Particles.ssm_PX0(joint.ssm, joint.ssm_params, ctx0))
    for t in tstart+1:tend
        state_prev = state
        state = rand(Particles.ssm_PX(joint.ssm, joint.ssm_params, t, state_prev, ctxp))
    end
    observation = rand(Particles.ssm_PY(joint.ssm, joint.ssm_params, tend, state, ctx))
    return state, (tend, state_prev, observation)
end

##################################################################################################

struct Proposal0Approx{SSM <: StateSpaceModel, PARAMS}
    ssm::SSM
    ssm_params::PARAMS
    function Proposal0Approx(ssm::StateSpaceModel, ssm_params)
        Particles.isparameter(ssm, ssm_params) || throw(ArgumentError("given parameters are incompatible with the given StateSpaceModel"))
        return new{typeof(ssm), typeof(ssm_params)}(ssm, ssm_params)
    end
end

function (fun::Proposal0Approx)(state, proposal_params, observation)
    proposal = Particles.ssm_proposal0(fun.ssm, fun.ssm_params, proposal_params, observation, ctx0, ctx)
    return Particles.logpdf(proposal, state)
end

struct Proposal0Joint{SSM <: StateSpaceModel, PARAMS}
    ssm::SSM
    ssm_params::PARAMS
    function Proposal0Joint(ssm::StateSpaceModel, ssm_params)
        Particles.isparameter(ssm, ssm_params) || throw(ArgumentError("given parameters are incompatible with the given StateSpaceModel"))
        return new{typeof(ssm), typeof(ssm_params)}(ssm, ssm_params)
    end
end

function Base.rand(joint::Proposal0Joint)
    t = Particles.initial_time(joint.ssm)
    state = rand(Particles.ssm_PX0(joint.ssm, joint.ssm_params, ctx))
    observation = rand(Particles.ssm_PY(joint.ssm, joint.ssm_params, t, state, ctx))
    return state, (observation, )
end

##################################################################################################

struct ProposalTrainer <: Callback
    batchsize::Int
    max_trajectory_length::Int
    iters::Int
    iters_retrain::Int
    retrain_every::Int
    delay::Int
    function ProposalTrainer(; batchsize::Integer, max_trajectory_length::Integer, iters::Integer=1, iters_retrain::Integer=iters, retrain_every::Integer=0, delay::Integer=0)
        batchsize > 0 || throw(ArgumentError("batchsize must be > 0"))
        max_trajectory_length > 0 || throw(ArgumentError("max_trajectory_length must be > 0"))
        iters > 0 || throw(ArgumentError("iters must be > 0"))
        iters_retrain > 0 || throw(ArgumentError("iters_retrain must be > 0"))
        retrain_every ≥ 0 || throw(ArgumentError("retrain_every must be ≥ 0 [0 means never retrain]"))
        delay ≥ 0 || throw(ArgumentError("delay must be ≥ 0"))
        return new(batchsize, max_trajectory_length, iters, iters_retrain, retrain_every, delay)
    end
end

function (cb::ProposalTrainer)(ssm::StateSpaceModel, p, iter::Integer, metric_values, logger)
    # Have we started training the proposal?
    if iter < cb.delay
        if hasfield(typeof(ssm), :guided) && ismutable(ssm) && !isconst(typeof(ssm), :guided) && isa(ssm.guided, Bool)
            ssm.guided = false # HACK
        end
        return false
    end
    if hasfield(typeof(ssm), :guided) && ismutable(ssm) && !isconst(typeof(ssm), :guided) && isa(ssm.guided, Bool)
        ssm.guided = true # HACK
    end
    # Determine maximum number of iterations
    retrain = let iter = convert(Int, iter - cb.delay)
        iszero(iter) || (!iszero(cb.retrain_every) && iszero(mod(iter, cb.retrain_every)))
    end
    maxiters = retrain ? cb.iters_retrain : cb.iters
    # Reset parameters if retraining
    if retrain
        Particles.reset_proposal_parameters!(ssm)
        Particles.reset_proposal0_parameters!(ssm)
    end
    # Train proposal
    p_proposal = Particles.proposal_parameters(ssm)
    if !isnothing(p_proposal)
        approx = ProposalApprox(ssm, p)
        joint = ProposalJoint(ssm, p; max_trajectory_length=cb.max_trajectory_length)
        value = if retrain
            train_conditional_distribution!(approx, joint, p_proposal, Adam(); maxiters, batchsize=cb.batchsize, return_objective=true, tbfolder=joinpath(logger.logdir, "proposal_retrain_it$iter"))
        else
            train_conditional_distribution!(approx, joint, p_proposal, AdaDelta(); maxiters, batchsize=cb.batchsize, return_objective=true)
            # Since we are going to change the objective function at the next step after only a few iterations of the proposal training,
            # momentum may not be so important. This would be especially true if in the future we allow to carry the optimization status over to the next step
        end
        log_value(logger, "proposal_objective", value; step=iter)
        # log_value(logger, "proposal_pmix", sigmoid(Particles.proposal_parameters(ssm)[1]); step=iter) # TODO hacky
    end
    # Train proposal (initial step)
    p_proposal0 = Particles.proposal0_parameters(ssm)
    if !isnothing(p_proposal0)
        approx0 = Proposal0Approx(ssm, p)
        joint0 = Proposal0Joint(ssm, p)
        value0 = if retrain
            train_conditional_distribution!(approx0, joint0, p_proposal0, Adam(); maxiters, batchsize=cb.batchsize, return_objective=true, tbfolder=joinpath(logger.logdir, "proposal0_retrain_it$iter"))
        else
            train_conditional_distribution!(approx0, joint0, p_proposal0, AdaDelta(); maxiters, batchsize=cb.batchsize, return_objective=true)
            # Since we are going to change the objective function at the next step after only a few iterations of the proposal training,
            # momentum may not be so important. This would be especially true if in the future we allow to carry the optimization status over to the next step
        end
        log_value(logger, "proposal0_objective", value0; step=iter)
        # log_value(logger, "proposal0_pmix", sigmoid(Particles.proposal0_parameters(ssm)[1]); step=iter) # TODO hacky
    end
    return false
end

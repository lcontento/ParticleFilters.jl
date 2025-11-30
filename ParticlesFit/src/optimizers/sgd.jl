struct SGD{OPT <: AbstractRule, use_median, AFSMETHOD <: Particles.AfsMethod} <: ParticlesOptimizer
    opt::OPT
    smoother::AFSMETHOD
    function SGD(opt::AbstractRule, smoother::Particles.AfsMethod; use_median::Bool=false, clip_gradients::Bool=false, clip_threshold::Real=100.0)
        _opt = clip_gradients ? OptimiserChain(ClipGrad(convert(Float32, clip_threshold)), opt) : opt
        return new{typeof(_opt), use_median, typeof(smoother)}(_opt, smoother)
    end
end

function SGD(smoother::Particles.AfsMethod; eta::Union{Real, Nothing}=nothing, kwargs...)
    opt = isnothing(eta) ? Adam() : Adam(convert(Float32, eta))
    return SGD(opt, smoother; kwargs...)
end

needs_gradient(::SGD) = true

# TODO type for data taking into accounts contexts ::Union{BatchedObservations{TY}, BatchGenerator{TY}}
function make_Functor(sgd::SGD{OPT, use_median}, ssm::StateSpaceModel{TX, TY}, data; kwargs...) where {TX, TY, OPT, use_median}
    if isa(sgd.smoother, Particles.NaiveAfsMethod) || isa(sgd.smoother, Particles.AmortizedNaiveAfsMethod) || use_median
        return BatchedLogLikelihood(ssm, first(first(data)), Val(use_median), sgd.smoother; kwargs...)
    else
        return ThreadedBatchedLogLikelihood(ssm, first(first(data)), sgd.smoother; kwargs...)
    end
end

struct SGDState{OPT <: SGD, STATE} <: ParticlesOptimizerState{OPT}
    state::STATE
    iter::Int
    function SGDState{OPT}(state, iter::Integer=0) where {OPT <: SGD}
        return new{OPT, typeof(state)}(state, iter)
    end
end

function SGDState(sgd::SGD, p, iter::Integer=0)
    state = Optimisers.init(sgd.opt, p)
    return SGDState{typeof(sgd)}(state, iter)
end

ParticlesOptimizerState(sgd::SGD, p, iter::Integer=0) = SGDState(sgd, p, iter)

# TODO at the moment use_median implies a different scaling of the loglikelihood, so that migration is not possible
function adapt(sgd::SGD1, old_sgd::SGD2, old_optstate::SGDState{SGD2}) where {OPT, use_median, SGD1 <: SGD{OPT, use_median}, SGD2 <: SGD{OPT, use_median}}
    if sgd.opt == old_sgd.opt
        return SGDState{typeof(sgd)}(old_optstate.state, old_optstate.iter)
    else
        return ReinitOptstate(old_optstate.iter)
    end
end

make_cache(::SGD, p) = nothing

log_to_tensorboard(::SGD, ::SGDState, ::Nothing, ::TBLogger) = nothing

# TODO fun should be fun::AnyLogLikelihood but AnyLogLikelihood is not context-aware
function (sgd::SGD{OPT})(fun, optstate::SGDState{<:SGD{OPT}}, p, grad, cache::Nothing) where {OPT}
    new_state, Δp = Optimisers.apply!(sgd.opt, optstate.state, p, grad)
    new_optstate = SGDState{typeof(sgd)}(new_state, optstate.iter + 1)
    @assert typeof(new_optstate) == typeof(optstate)
    @. p += Δp
    return new_optstate
end

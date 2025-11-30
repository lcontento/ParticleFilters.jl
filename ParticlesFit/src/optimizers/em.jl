struct LBFGS end

struct EM{OPT1 <: Union{AbstractRule, LBFGS}, OPT2 <: Union{AbstractRule, Nothing}, PERSISTENT_INNER_STATE, AFSMETHOD <: Particles.AfsMethod} <: ParticlesOptimizer
    opt_inner::OPT1
    opt_outer::OPT2
    smoother::AFSMETHOD
    inner_iters::Int
    function EM(opt_inner::Union{AbstractRule, LBFGS}, opt_outer::Union{AbstractRule, Nothing}, smoother::Particles.AfsMethod; inner_iters::Integer, persistent_inner_state::Bool=false)
        inner_iters > 0 || throw(ArgumentError("inner_iters must be > 0"))
        if isa(opt_inner, LBFGS)
            persistent_inner_state && throw(ArgumentError("persistent_inner_state must be false if isa(opt_inner, LBFGS)"))
            isa(smoother, Particles.NaiveAfsMethod) || isa(smoother, Particles.AmortizedNaiveAfsMethod) || throw(ArgumentError("smoother must give deterministic results if isa(opt_inner, LBFGS)"))
        end
        return new{typeof(opt_inner), typeof(opt_outer), persistent_inner_state, typeof(smoother)}(opt_inner, opt_outer, smoother, inner_iters)
    end
end

is_em(::EM) = true

EM(opt_inner::Union{AbstractRule, LBFGS}, smoother::Particles.AfsMethod; kwargs...) = EM(opt_inner, nothing, smoother; kwargs...)
function EM(smoother::Particles.AfsMethod; eta::Union{Real, Nothing}=nothing, kwargs...)
    opt_inner = isnothing(eta) ? Adam() : Adam(eta)
    return EM(opt_inner, smoother; kwargs...)
end

function make_Functor(em::EM, ssm::StateSpaceModel{TX, TY}, data::Union{BatchedObservations{TY}, BatchGenerator{TY}}; kwargs...) where {TX, TY}
    if isa(em.smoother, Particles.NaiveAfsMethod) || isa(em.smoother, ON2AfsMethod) || isa(em.smoother, AmortizedAdaSmooth)
        return BatchedQFunctor(ssm, first(first(data)), em.smoother; kwargs...)
    else
        return ThreadedBatchedQFunctor(ssm, first(first(data)), em.smoother; kwargs...)
    end
end

struct EMState{OPT <: EM, STATE1, STATE2} <: ParticlesOptimizerState{OPT}
    state_inner::STATE1
    state_outer::STATE2
    iter::Int
    function EMState{OPT}(state_inner, state_outer, iter::Integer=0) where {OPT <: EM}
        return new{OPT, typeof(state_inner), typeof(state_outer)}(state_inner, state_outer, iter)
    end
end

function EMState(em::EM{OPT1, OPT2, PIS}, p, iter::Integer=0) where {OPT1, OPT2, PIS}
    state_inner = PIS ? Optimisers.init(em.opt_inner, p) : nothing
    state_outer = isnothing(em.opt_outer) ? nothing : Optimisers.init(em.opt_outer, p)
    return EMState{typeof(em)}(state_inner, state_outer, iter)
end

ParticlesOptimizerState(em::EM, p, iter::Integer=0) = EMState(em, p, iter)

make_cache(::EM{<:Any, <:AbstractRule}, p) = similar(p)
make_cache(::EM{<:Any, Nothing}, p) = nothing

log_to_tensorboard(::EM, ::EMState, ::Any, ::TBLogger) = nothing

needs_gradient(::EM) = true # used as cache

function (em::EM{OPT1, OPT2})(fun::AnyQFunctor, optstate::EMState{<:EM{OPT1, OPT2}}, p, grad, tmp) where {OPT1, OPT2}
    # Maximize Q-function
    copy!(grad, p)
    new_state_inner = em_opt_inner!(grad, fun, em.opt_inner, optstate.state_inner, em.inner_iters, tmp)
    # Create a dummy gradient
    grad .-= p
    # Use the outer optimizer
    new_state_outer, Δp = Optimisers.apply!(em.opt_outer, optstate.state_outer, p, grad)
    @. p += Δp
    # Create new state
    new_optstate = EMState{typeof(em)}(new_state_inner, new_state_outer, optstate.iter + 1)
    @assert typeof(new_optstate) == typeof(optstate)
    return new_optstate
end

function (em::EM{OPT, Nothing})(fun::AnyQFunctor, optstate::EMState{<:EM{OPT, Nothing}}, p, grad, tmp::Nothing) where {OPT}
    new_state_inner = em_opt_inner!(p, fun, em.opt_inner, optstate.state_inner, em.inner_iters, grad)
    new_optstate = EMState{typeof(em)}(new_state_inner, nothing, optstate.iter + 1)
    @assert typeof(new_optstate) == typeof(optstate)
    return new_optstate
end

function em_opt_inner!(p, fun::AnyQFunctor, opt::AbstractRule, _optstate, iters::Integer, grad)
    optstate = isnothing(_optstate) ? Optimisers.init(opt, p) : _optstate
    for _ in Base.OneTo(iters)
        fun(grad, p)
        optstate, Δp = Optimisers.apply!(opt, optstate, p, grad)
        @. p += Δp
    end
    return isnothing(_optstate) ? nothing : optstate
end

function em_opt_inner!(p, fun::AnyQFunctor, ::LBFGS, optstate::Nothing, iters::Integer, grad)
    fg! = (F, G, x) -> begin
        if !isnothing(G)
            value = fun(G, x)
            @. G *= -1
            return isnothing(F) ? nothing : -value
        else
            return isnothing(F) ? nothing : -fun(x)
        end
    end
    options = Optim.Options(
        iterations=iters,
    )
    result = Optim.optimize(Optim.only_fg!(fg!), p, Optim.LBFGS(), options)
    copy!(p, Optim.minimizer(result))
    return nothing
end

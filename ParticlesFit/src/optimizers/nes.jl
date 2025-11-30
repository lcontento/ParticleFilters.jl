struct NES{OPT <: AbstractRule, OPTS <: AbstractRule, use_median, use_gradient} <: ParticlesOptimizer
    opt::OPT
    opt_sigma::OPTS
    ndirections::Int
    sigma0::Float64
    function NES(opt::AbstractRule, opt_sigma::AbstractRule=opt; ndirections::Integer, sigma0::Real=0.01, use_median::Bool=false, use_gradient::Bool=false)
        ndirections > 0 || throw(ArgumentError("number of directions must be positive"))
        iseven(ndirections) || throw(ArgumentError("number of directions must be even"))
        sigma0 > 0 || throw(ArgumentError("sigma0 must be > 0"))
        return new{typeof(opt), typeof(opt_sigma), use_median, use_gradient}(opt, opt_sigma, ndirections, sigma0)
    end
end

# function NES(; eta::Union{Real, Nothing}=nothing, kwargs...)
#     opt = isnothing(eta) ? Adam() : Adam(convert(Float32, eta))
#     return NES(opt; kwargs...)
# end

needs_gradient(::NES{OPT, OPTS, use_median, use_gradient}) where {OPT, OPTS, use_median, use_gradient} = use_gradient

function make_Functor(nes::NES{OPT, OPTS, use_median, use_gradient}, ssm::StateSpaceModel{TX, TY}, data::Union{BatchedObservations{TY}, BatchGenerator{TY}}; kwargs...) where {TX, TY, OPT, OPTS, use_median, use_gradient}
    LLH = use_gradient ? BatchedLogLikelihood : BatchedLogLikelihood_NoGradient
    return LLH(ssm, first(first(data)), Val(use_median); kwargs...)
end

struct NESState{OPT <: NES, T <: Real, P <: AbstractVector{T}, STATE_P, STATE_S} <: ParticlesOptimizerState{OPT}
    ∇p::P
    state_p::STATE_P
    logσ::Vector{T}
    state_logσ::STATE_S
    iter::Int
    function NESState{OPT}(∇p::AbstractVector{T}, state_p, logσ::Vector{T}, state_logσ, iter::Integer=0) where {T <: Real, OPT <: NES}
        return new{OPT, T, typeof(∇p), typeof(state_p), typeof(state_logσ)}(∇p, state_p, logσ, state_logσ, iter)
    end
end

function NESState(nes::NES, p::AbstractVector{T}, iter::Integer=0) where {T <: Real}
    state_p = Optimisers.init(nes.opt, p)
    logσ = fill(convert(T, log(nes.sigma0)), length(p))
    state_logσ = Optimisers.init(nes.opt_sigma, logσ)
    ∇p = similar(p)
    randn!(∇p)
    return NESState{typeof(nes)}(∇p, state_p, logσ, state_logσ, iter)
end

ParticlesOptimizerState(nes::NES, p, iter::Integer=0) = NESState(nes, p, iter)

struct NESCache{T}
    directions::Matrix{T}
    points::Matrix{T}
    values::Vector{T}
    ∇logσ::Vector{T}
    isort::Vector{Int}
    utilities::Vector{T}
    function NESCache(nes::NES, p::AbstractVector{T}) where {T <: Real}
        ndim, ndir = length(p), nes.ndirections
        ndir = min(ndim, ndir)
        directions = Matrix{T}(undef, (ndim, ndir))
        points = Matrix{T}(undef, (ndim, ndir))
        values = Vector{T}(undef, ndir)
        ∇logσ = Vector{T}(undef, ndim)
        isort = Vector{Int}(undef, ndir)
        utilities = T[max(0, log(1 + ndir/2) - log(k)) for k in 1:ndir]
        utilities .= utilities ./ sum(utilities) .- inv(ndir)
        return new{T}(directions, points, values, ∇logσ, isort, utilities)
    end
end

make_cache(nes::NES, p) = NESCache(nes, p)

function log_to_tensorboard(nes::NES, optstate::NESState, cache::NESCache, logger::TBLogger)
    logsigma_min, logsigma_max = extrema(optstate.logσ)
    log_value(logger, "sigma_min", exp(logsigma_min); step=optstate.iter)
    log_value(logger, "sigma_max", exp(logsigma_max); step=optstate.iter)
    return nothing
end

# NB destroys optstate
function (nes::NES{OPT, OPTS, use_median, use_gradient})(fun::Union{AnyLogLikelihood, AnyLogLikelihood_NoGradient}, optstate::NESState, p, grad, cache::NESCache) where {OPT, OPTS, use_median, use_gradient}
    (; points, directions, values, ∇logσ, isort, utilities) = cache
    (; ∇p, logσ, state_p, state_logσ) = optstate
    guess_direction = use_gradient ? grad : ∇p
    rand_nes_directions(directions, guess_direction)
    @turbo @. points = muladd(exp(logσ), directions, p)
    for k in axes(points, 2)
        @inbounds values[k] = fun(view(points, :, k))
    end
    sortperm!(isort, values; rev=true)
    @inbounds values[isort] = utilities
    mul!(∇p, directions, values)
    @turbo @. ∇p *= exp(logσ)
    @turbo @. directions = (directions - 1) * (directions + 1) / 2
    mul!(∇logσ, directions, values)
    new_state_p, Δp = Optimisers.apply!(nes.opt, state_p, p, ∇p)
    new_state_logσ, Δlogσ = Optimisers.apply!(nes.opt_sigma, state_logσ, logσ, ∇logσ)
    @. p += Δp
    @. logσ += Δlogσ
    new_optstate = NESState{typeof(nes)}(∇p, new_state_p, logσ, new_state_logσ, optstate.iter + 1)
    @assert typeof(new_optstate) == typeof(optstate)
    return new_optstate
end

rand_nes_directions(directions::AbstractMatrix, last_direction::AbstractVector) = rand_nes_directions(Random.default_rng(), directions, last_direction)
function rand_nes_directions(rng::AbstractRNG, directions::AbstractMatrix{T}, last_direction::AbstractVector) where {T}
    jmid = (firstindex(directions, 2) - 1) + div(size(directions, 2), 2)
    A1 = @inbounds @view directions[:, begin:jmid]
    A2 = @inbounds @view directions[:, jmid+1:end]
    rand_orthogonal_gaussian!(rng, A1, last_direction)
    @turbo @. A2 = -A1
    return directions
end

function rand_orthonormal_uniform!(rng::AbstractRNG, A::AbstractMatrix{T}, Δ::AbstractVector) where {T}
    # Make explicit direction a reasonable draw from a normal distribution and store it in the first column
    @turbo A[:, begin] .= Δ .* (randn(rng, T) / norm(Δ))
    # Draw other columns from a normal distribution
    randn!(rng, @view A[:, begin+1:end])
    # Orthogonalization
    copyto!(A, Array(qr!(A).Q))
    # BEGIN DEBUG
    # Check that the given direction is still in A (up to a multiplication by -1)
    # col1st = @view A[:, begin]
    # corr = abs(dot(col1st, Δ)) / (norm(col1st) * norm(Δ))
    # isapprox(corr, 1.0) || error("correlation between given direction and first orthogonalized direction is $corr (err=$(abs(corr - 1.0)))")
    # END DEBUG
    return A
end

function rand_orthogonal_gaussian!(rng::AbstractRNG, A::AbstractMatrix{T}, Δ::AbstractVector) where {T}
    rand_orthonormal_uniform!(rng, A, Δ)
    # Scale using draws from χ distribution
    chi = sampler(Chi(size(A, 1)))
    @inbounds for dir in axes(A, 2)
        @turbo A[:, dir] .*= rand(rng, chi)
    end
    return A
end

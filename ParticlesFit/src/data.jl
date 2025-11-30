abstract type ObservationPattern end

struct FullPattern <: ObservationPattern end

(::FullPattern)(::AbstractRNG, data::AbstractVector) = data

struct RegularPattern <: ObservationPattern
    first::Int
    step::Int
    function RegularPattern(first::Integer, step::Integer)
        first ≥ 1 || throw(ArgumentError("first must be ≥ 1"))
        step ≥ 1 || throw(ArgumentError("step must be ≥ 1"))
        return new(first, step)
    end
end

RegularPattern(step::Integer) = RegularPattern(1, step)

function (ptn::RegularPattern)(::AbstractRNG, data::AbstractVector{T}) where {T}
    obsdata = similar(data, Union{Missing, T})
    @assert axes(obsdata, 1) == axes(data, 1)
    fill!(obsdata, missing)
    mask = (ptn.first + (firstindex(obsdata) - 1)):ptn.step:lastindex(obsdata)
    for i in mask
        @inbounds obsdata[i] = data[i]
    end
    return obsdata
end

struct RandomPattern <: ObservationPattern
    prob::Float64
    function RegularPattern(prob::Real)
        0 ≤ prob ≤ 1 || throw(ArgumentError("prob must be in [0, 1]"))
        return new(prob)
    end
end

function (ptn::RandomPattern)(rng::AbstractRNG, data::AbstractVector{T}) where {T}
    obsdata = similar(data, Union{Missing, T})
    for i in eachindex(obsdata, data)
        @inbounds obsdata[i] = ifelse(rand(rng) < ptn.prob, data[i], missing)::Union{T, Missing}
    end
    return obsdata
end

###########################################################################################

function generate_trajectory(rng::AbstractRNG, ssm::StateSpaceModel, params, obspattern::ObservationPattern=FullPattern(); T::Integer, f_warmup::Real=0.25, T_mul::Real=2.0, return_hiddenstates::Bool=false)
    T ≥ 1 || throw(ArgumentError("T must be ≥ 1"))
    f_warmup ≥ 0 || throw(ArgumentError("f_warmup must be ≥ 0"))
    T_mul ≥ 1 || throw(ArgumentError("T_mul must be ≥ 1"))
    # Generate full trajectory
    T_warmup = round(Int, f_warmup * T)
    xtrue, data_full = rand(rng, ssm, params, T_warmup + round(Int, T_mul * T));
    # Randomly offset the trajectory
    istart = rand(rng, T_warmup+1:length(data_full)-T+1)
    iend = istart + T - 1
    data = data_full[istart:iend]
    @assert length(data) == T
    # Apply observation pattern
    obsdata = obspattern(rng, data)
    # Return hidden states if needed
    if return_hiddenstates
        return xtrue[istart:iend], obsdata
    else
        return obsdata
    end
end

function generate_batch(rng::AbstractRNG, ssm::StateSpaceModel, params, obspattern::ObservationPattern=FullPattern(); batch_size::Integer, kwargs...)
    batch_size ≥ 1 || throw(ArgumentError("batch_size must be ≥ 1"))
    return [generate_trajectory(rng, ssm, params, obspattern; kwargs...) for _ in Base.OneTo(batch_size)]
end

function generate_dataset(rng::AbstractRNG, ssm::StateSpaceModel, params, obspattern::ObservationPattern=FullPattern(); num_batches::Integer, kwargs...)
    num_batches ≥ 1 || throw(ArgumentError("num_batches must be ≥ 1"))
    return [generate_batch(rng, ssm, params, obspattern; kwargs...) for _ in Base.OneTo(num_batches)]
end

generate_trajectory(ssm::StateSpaceModel, args...; kwargs...) = generate_trajectory(Random.default_rng(), ssm, args...; kwargs...)
generate_batch(ssm::StateSpaceModel, args...; kwargs...) = generate_batch(Random.default_rng(), ssm, args...; kwargs...)
generate_dataset(ssm::StateSpaceModel, args...; kwargs...) = generate_dataset(Random.default_rng(), ssm, args...; kwargs...)
    
###########################################################################################

abstract type BatchGenerator{T, TRAJ <: Observations{T}} end

struct SynthethicBatchGenerator{T, TRAJ, SSM <: StateSpaceModel{<:Any, T}, P, KWARGS, PTN <: ObservationPattern} <: BatchGenerator{T, TRAJ}
    ssm::SSM
    params::P
    kwargs_fun::KWARGS
    obspattern::PTN
    seed::Int
    function SynthethicBatchGenerator(ssm::StateSpaceModel{<:Any, T}, params, kwargs_fun, obspattern::ObservationPattern=FullPattern(); seed::Union{Nothing, Integer}=nothing) where {T}
        Particles.isparameter(ssm, params) || throw(ArgumentError("incorrect parameters for given StateSpaceModel"))
        _seed = if isnothing(seed)
            abs(rand(Int))
        elseif seed ≥ 0
            convert(Int, seed)
        else
            throw(ArgumentError("seed, if given, must be a non-negative integer"))
        end
        TRAJ = isa(obspattern, FullPattern) ? Vector{T} : Vector{Union{T, Missing}}
        return new{T, TRAJ, typeof(ssm), typeof(params), typeof(kwargs_fun), typeof(obspattern)}(ssm, params, kwargs_fun, obspattern, _seed)
    end
end

function SynthethicBatchGenerator(ssm::StateSpaceModel, params, obspattern::ObservationPattern=FullPattern(); seed::Union{Nothing, Integer}=nothing, kwargs...)
    kwargs_fun = let kwargs_nt = NamedTuple(kwargs)
        (i::Integer) -> kwargs_nt
    end
    return SynthethicBatchGenerator(ssm, params, kwargs_fun, obspattern; seed)
end

Base.iterate(g::SynthethicBatchGenerator, state::Int=1) = (@inbounds(g[state]), state + 1)
Base.IteratorSize(::Type{<:SynthethicBatchGenerator}) = Base.IsInfinite()
Base.IteratorEltype(::Type{<:SynthethicBatchGenerator}) = Base.HasEltype()
Base.eltype(::Type{<:SynthethicBatchGenerator{<:Any, TRAJ}}) where {TRAJ} = Vector{TRAJ}

@inline function Base.getindex(g::SynthethicBatchGenerator{<:Any, TRAJ}, i::Integer) where {TRAJ}
    @boundscheck i ≥ 1 || throw(BoundsError(g, i))
    rng = MersenneTwister(i)
    kwargs = g.kwargs_fun(i)
    return generate_batch(rng, g.ssm, g.params, g.obspattern; kwargs..., return_hiddenstates=false)::Vector{TRAJ}
end

struct TrajectoryLengthSchedule{LOG}
    start::Int
    slope::Float64 # (increase in trajectory length) / (number of iterations elapsed)
    limit::Int
    function TrajectoryLengthSchedule(start::Integer, slope::Real, limit::Integer; log::Bool=false)
        start ≥ 1 || throw(ArgumentError("initial trajectory length must be ≥ 1"))
        slope > 0 || throw(ArgumentError("slope must be > 0"))
        limit > start || throw(ArgumentError("final trajectory length must be greater than initial trajectory length"))
        return new{log}(start, slope, limit)
    end
end

function (sched::TrajectoryLengthSchedule{false})(i::Integer)
    i > 0 || throw(ArgumentError("i must be > 0"))
    return min(sched.start + round(Int, sched.slope * (i - 1)), sched.limit)
end
function (sched::TrajectoryLengthSchedule{true})(i::Integer)
    i > 0 || throw(ArgumentError("i must be > 0"))
    return min(sched.start + round(Int, sched.slope * log(i)), sched.limit)
end

function SynthethicBatchGenerator(ssm::StateSpaceModel, params, sched::TrajectoryLengthSchedule, obspattern::ObservationPattern=FullPattern(); seed::Union{Nothing, Integer}=nothing, constant_batch_size::Bool=true, kwargs...)
    kwargs_nt = NamedTuple(kwargs)
    kwargs_fun = if constant_batch_size
        (i::Integer) -> begin
            T = sched(i)
            return (; kwargs_nt..., T)
        end
    else
        :batch_size in keys(kwargs_nt) || throw(ArgumentError("batch_size must be specified"))
        kwargs_nt.batch_size ≥ 1 || throw(ArgumentError("batch_size must be ≥ 1"))
        (i::Integer) -> begin
            T = sched(i)
            batch_size = ceil(Int, sched.limit * kwargs_nt.batch_size / T)
            return (; kwargs_nt..., T, batch_size)
        end
    end
    return SynthethicBatchGenerator(ssm, params, kwargs_fun, obspattern; seed)
end

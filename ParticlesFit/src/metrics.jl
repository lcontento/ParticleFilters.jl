abstract type Metric end

##############################################################################

struct UniqueAncestorsFraction{DATA <: BatchedObservations} <: Metric
    data_val::DATA
    every::Int
    function UniqueAncestorsFraction(data_val::BatchedObservations; every::Integer)
        every > 0 || throw(ArgumentError("every must be > 0"))
        return new{typeof(data_val)}(data_val, every)
    end
end

function Base.getproperty(m::UniqueAncestorsFraction, name::Symbol)
    if name === :name
        return :unique_ancestors_fraction
    elseif name === :logme
        return true
    elseif name === :dohistogram
        return false
    else
        return getfield(m, name)
    end
end

function (m::UniqueAncestorsFraction)(functor::AnyFunctor, p)
    fun = BatchedSummaryFunctor(
        Particles.statespacemodel(functor), m.data_val,
        (; ua=RunningSummary(UniqueAncestors(), FullHistory()));
        nparticles=Particles.nparticles(functor),
    )
    (; ua) = fun(p, m.data_val)
    @assert eltype(ua) == Float64
    ua ./= Particles.nparticles(functor)
    return ua
end

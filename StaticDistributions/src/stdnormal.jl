struct SStdMvNormal{N, T <: Real} <: SMultivariateDistribution{N, T, Continuous}
    function SStdMvNormal{N, T}() where {N, T <: Real}
        promote_type_dense(T) == T || throw(ArgumentError("type of SStdMvNormal distribution must be closed with respect to inv"))
        return new{N, T}()
    end
end

SStdMvNormal{N}() where {N} = SStdMvNormal{N, Float64}()

Random.rand(rng::AbstractRNG, ::SStdMvNormal{N, T}) where {N, T} = randn(rng, SVector{N, T})

function Distributions.logpdf(::SStdMvNormal{N, T}, x::SVector{N})::T where {N, T}
    K = N * convert(T, LOG2PI)
    return - (K + sum(abs2, x)) / 2
end

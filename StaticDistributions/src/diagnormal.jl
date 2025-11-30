struct SDiagNormal{N, T <: Real} <: SMultivariateDistribution{N, T, Continuous}
    μ::SVector{N, T}
    σ::SVector{N, T}
    function SDiagNormal{N, T}(μ::SVector{N, T1}, σ::SVector{N, T2}) where {N, T <: Real, T1 <: Real, T2 <: Real}
        promote_type_dense(T) == T || throw(ArgumentError("type of SDiagNormal distribution must be closed with respect to inv"))
        N > 0 || throw(ArgumentError("N = 0"))
        all(>(zero(T2)), σ) || throw(ArgumentError("all standard deviations must be positive"))
        return new{N, T}(μ, σ)
    end
end

function SDiagNormal(μ::SVector{N, T1}, σ::SVector{N, T2}) where {N, T1 <: Real, T2 <: Real}
    T = promote_type(T1, T2)
    return SDiagNormal{N, T}(μ, σ)
end

Distributions.mean(d::SDiagNormal) = d.μ
Distributions.cov(d::SDiagNormal) = Diagonal(d.σ .^ 2)

function Random.rand(rng::AbstractRNG, d::SDiagNormal{N, T}) where {N, T}
    return muladd.(d.σ, randn(rng, SVector{N, T}), d.μ)
end

function Distributions.logpdf(d::SDiagNormal{N, T}, x::SVector{N})::T where {N, T}
    K = N * convert(T, LOG2PI)
    z = (x .- d.μ) ./ d.σ
    return -sum(log.(d.σ)) - (K + sum(abs2, z)) / 2
end

struct SMvNormal{N, T <: Real, N²} <: SMultivariateDistribution{N, T, Continuous}
    μ::SVector{N, T}
    L::LowerTriangular{T, SMatrix{N, N, T, N²}}
    function SMvNormal{N, T}(μ::SVector{N, T1}, L::LowerTriangular{T2, <:SMatrix{N, N, T2}}) where {N, T <: Real, T1 <: Real, T2 <: Real}
        promote_type_dense(T) == T || throw(ArgumentError("type of SMvNormal distribution must be closed with respect to inv"))
        N > 0 || throw(ArgumentError("N = 0"))
        all(>(zero(T)), diag(L)) || throw(ArgumentError("the diagonal elements of the Cholesky factor L must be positive"))
        return new{N, T, N*N}(μ, L)
    end
end

function SMvNormal(μ::SVector{N, T1}, L::LowerTriangular{T2, <:SMatrix{N, N, T2}}) where {N, T1 <: Real, T2 <: Real}
    T = promote_type_dense(T1, T2)
    return SMvNormal{N, T}(μ, L)
end

function SMvNormal{N, T}(μ::SVector{N, T1}, Σ::Symmetric{T2, <:SMatrix{N, N, T2}}) where {N, T, T1 <: Real, T2 <: Real}
    L = cholesky(Σ).L
    return SMvNormal{N, T}(μ, L)
end

function SMvNormal(μ::SVector{N, T1}, Σ::Symmetric{T2, <:SMatrix{N, N, T2}}) where {N, T1 <: Real, T2 <: Real}
    T = promote_type_dense(T1, T2)
    return SMvNormal{N, T}(μ, Σ)
end

Distributions.mean(d::SMvNormal) = d.μ
Distributions.cov(d::SMvNormal) = d.L * d.L'

function Random.rand(rng::AbstractRNG, d::SMvNormal{N, T}) where {N, T}
    return muladd(d.L, randn(rng, SVector{N, T}), d.μ)
end

function Distributions.logpdf(d::SMvNormal{N, T}, x::SVector{N})::T where {N, T}
    K = N * convert(T, LOG2PI)
    z = x .- d.μ
    invquad = sum(abs2, d.L \ z)
    return -logdet(d.L) - (K + invquad) / 2
end

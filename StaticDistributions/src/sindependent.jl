struct SIndependent{N, T, VS <: ValueSupport, CMPS <: NTuple{N, UnivariateDistribution{VS}}} <: SMultivariateDistribution{N, T, VS}
    cmps::CMPS
    function SIndependent(cmps::UnivariateDistribution{VS}...) where {VS <: ValueSupport}
        N = length(cmps)
        N > 0 || throw(ArgumentError("number of components is zero"))
        T = promote_type(map(eltype, cmps)...)
        return new{N, T, VS, typeof(cmps)}(cmps)
    end
end

Distributions.mean(d::SIndependent{N, T}) where {N, T} = SVector{N, T}(ntuple(i -> mean(d.cmps[i]), Val(N)))
Distributions.cov(d::SIndependent{N, T}) where {N, T} = Diagonal(SVector{N, T}(ntuple(i -> var(d.cmps[i]), Val(N))))

Random.rand(rng::AbstractRNG, d::SIndependent{N, T}) where {N, T} = SVector{N, T}(ntuple(i -> rand(rng, d.cmps[i]), Val(N)))

# TODO is @generated much faster?
function Distributions.logpdf(d::SIndependent{N, T1}, x::SVector{N, <:Union{T2, Missing}}) where {N, T1, T2 <: Real}
    eltype(x) == Missing && return zero(T1)
    T = promote_type(T1, T2)
    return mapreduce(+, d.cmps, x) do d_i, x_i
        ismissing(x_i) ? zero(T) : logpdf(d_i, x_i)
    end
end

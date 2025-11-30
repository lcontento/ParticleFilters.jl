"""
`SMultivariate{N, T}` specifies that the sample type is `SVector{N, T}`
"""
abstract type SMultivariate{S, T} <: VariateForm end

const SMultivariateSampleable{N, T, VS <: ValueSupport} = Sampleable{SMultivariate{N, T}, VS}
const DiscreteSMultivariateSampleable{N, T} = SMultivariateSampleable{N, T, Discrete}
const ContinuousSMultivariateSampleable{N, T} = SMultivariateSampleable{N, T, Continuous}

Base.eltype(::Type{<:SMultivariateSampleable{N, T}}) where {N, T} = SVector{N, T}
Base.size(s::SMultivariateSampleable{N}) where {N} = (N, )
Distributions.nsamples(::Type{<:SMultivariateSampleable{N}}, x::AbstractArray{<:SVector{N}}) where {N} = length(x)
Random.rand(d::SMultivariateSampleable) = rand(Random.default_rng(), d)

"""
`MixedSMultivariate{N1, N2, T1, T2}` specifies that the sample type is `MixedSVector{N1, N2, T1, T2}`
"""
abstract type MixedSMultivariate{N1, N2, T1, T2} <: VariateForm end

const MixedSMultivariateSampleable{N1, N2, T1, T2} = Sampleable{MixedSMultivariate{N1, N2, T1, T2}}

Base.size(s::MixedSMultivariateSampleable{N1, N2}) where {N1, N2} = (N1 + N2, )
Base.eltype(::Type{<:MixedSMultivariateSampleable{N1, N2, T1, T2}}) where {N1, N2, T1, T2} = MixedSVector{N1, N2, T1, T2}
Distributions.nsamples(::Type{<:MixedSMultivariateSampleable{N1, N2}}, x::AbstractArray{<:MixedSVector{N1, N2}}) where {N1, N2} = length(x)
Random.rand(d::MixedSMultivariateSampleable) = rand(Random.default_rng(), d)

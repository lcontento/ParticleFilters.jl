struct SimpleSMultivariateSampleable{N, T, VS <: ValueSupport, F} <: Sampleable{SMultivariate{N, T}, VS}
    sampler::F
    SimpleSMultivariateSampleable{N, T, VS}(sampler) where {N, T, VS <: ValueSupport} = new{N, T, VS, typeof(sampler)}(sampler)
end

Base.rand(rng::AbstractRNG, ss::SimpleSMultivariateSampleable{N, T}) where {N, T} = ss.sampler(rng)::SVector{N, T}

const SimpleContinousSMultivariateSampleable{N, T} = SimpleSMultivariateSampleable{N, T, Continuous}
const SimpleDiscreteSMultivariateSampleable{N, T} = SimpleSMultivariateSampleable{N, T, Discrete}

struct SimpleMixedSMultivariateSampleable{N1, N2, T1, T2, F} <: Sampleable{MixedSMultivariate{N1, N2, T1, T2}, UnspecifiedValueSupport}
    sampler::F
    SimpleMixedSMultivariateSampleable{N1, N2, T1, T2}(sampler) where {N1, N2, T1, T2} = new{N1, N2, T1, T2, typeof(sampler)}(sampler)
end

Base.rand(rng::AbstractRNG, ss::SimpleMixedSMultivariateSampleable{N1, N2, T1, T2}) where {N1, N2, T1, T2} = ss.sampler(rng)::MixedSVector{N1, N2, T1, T2}

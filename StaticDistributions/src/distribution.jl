const SMultivariateDistribution{N, T, VS <: ValueSupport} = Distribution{SMultivariate{N, T}, VS}
const MixedSMultivariateDistribution{N1, N2, T1, T2} = Distribution{MixedSMultivariate{N1, N2, T1, T2}, UnspecifiedValueSupport}
const ContinuousSMultivariateDistribution{N, T} = SMultivariateDistribution{N, T, Continuous}
const DiscreteSMultivariateDistribution{N, T} = SMultivariateDistribution{N, T, Discrete}

Distributions.pdf(d::SMultivariateDistribution, x) = exp(logpdf(d, x))
Distributions.pdf(d::MixedSMultivariateDistribution, x) = exp(logpdf(d, x))

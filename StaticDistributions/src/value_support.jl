abstract type UnspecifiedValueSupport <: ValueSupport end

# TODO: lots of boring stuff for Radon-Nikodym (support, absolute continuity with respect to which measure, ...)
# """
#     SDiscreteSupport{S, T} <: ValueSupport
# Abstract type for discrete (countable) supports for random variates of type `SArrayVariate{S, T}`.
# """
# abstract type SDiscreteSupport{S, T} <: ValueSupport end

# const SDiscreteUnivariateSupport
# """
#     SContinuousSupport{S, T} <: ValueSupport
# Abstract type for continuous (uncountable)  supports for random variates of type `SArrayVariate{S, T}`.
# """
# abstract type SContinuousSupport{S, T} <: ValueSupport end

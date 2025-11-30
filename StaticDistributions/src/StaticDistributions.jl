module StaticDistributions
    using Random
    using LinearAlgebra
    using StaticArrays
    using Distributions

    export ContinuousSMultivariateSampleable, DiscreteSMultivariateSampleable, MixedSMultivariateSampleable
    export ContinuousSMultivariateDistribution, DiscreteSMultivariateDistribution, MixedSMultivariateDistribution
    export SimpleContinousSMultivariateSampleable, SimpleDiscreteSMultivariateSampleable, SimpleMixedSMultivariateSampleable
    export SIndependent
    export SMvNormal, SStdMvNormal, SDiagNormal

    # reexport from Distributions
    export logpdf, pdf

    const LOG2PI = 1.8378770664093456

    include("utils.jl")
    include("mixed_svector.jl")
    include("variate_form.jl")
    include("value_support.jl")
    include("distribution.jl")

    include("simplesampleable.jl")
    include("sindependent.jl")
    include("stdnormal.jl")
    include("diagnormal.jl")
    include("normal.jl")
end

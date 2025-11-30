module ParticlesDE

using LinearAlgebra
using Random
using StaticArrays
using Distributions
using StochasticDiffEq
using Particles

export PosEM
export remake_with_sarrays
export SDEStateSpaceModel

include("posEM.jl")
include("sde.jl")

end

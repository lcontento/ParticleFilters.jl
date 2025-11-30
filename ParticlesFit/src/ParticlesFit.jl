module ParticlesFit

using Random
using LinearAlgebra
using Statistics
using Requires
using Distributions
using LoopVectorization
using ProgressMeter
using JLD2
using Optim
using Optimisers
using TensorBoardLogger
using Particles
using Particles: Observations
using Zygote

const DEFAULT_EM_INNER_ITERS = 15
const BatchOfObservations{T, TRAJ <: Observations{T}} = AbstractVector{TRAJ}
const BatchedObservations{T, TRAJ <: Observations{T}} = AbstractVector{<:BatchOfObservations{T, TRAJ}}

const AnyNonBatchedFunctor = Union{LogLikelihood, LogLikelihood_NoGradient, QFunctor}
const AnyBatchedLogLikelihood{TRAJ <: Observations} = Union{BatchedLogLikelihood{TRAJ}, ThreadedBatchedLogLikelihood{TRAJ}}
const AnyBatchedLogLikelihood_NoGradient{TRAJ <: Observations} = BatchedLogLikelihood_NoGradient{TRAJ}
const AnyBatchedQFunctor{TRAJ <: Observations} = Union{BatchedQFunctor{TRAJ}, ThreadedBatchedQFunctor{TRAJ}}
const AnyBatchedFunctor{TRAJ <: Observations} = Union{AnyBatchedLogLikelihood{TRAJ}, AnyBatchedLogLikelihood_NoGradient{TRAJ}, AnyBatchedQFunctor{TRAJ}}
const AnyLogLikelihood = Union{LogLikelihood, AnyBatchedLogLikelihood}
const AnyLogLikelihood_NoGradient = Union{LogLikelihood_NoGradient, AnyBatchedLogLikelihood_NoGradient}
const AnyQFunctor = Union{QFunctor, AnyBatchedQFunctor}
const AnyFunctor = Union{AnyNonBatchedFunctor, AnyBatchedFunctor}

export FullPattern, RegularPattern, RandomPattern
export generate_trajectory, generate_batch, generate_dataset
export SynthethicBatchGenerator
export TrajectoryLengthSchedule

export predict, predict_CI
export outlier_probability
export eval_likelihood, eval_likelihoods, eval_avg_likelihood
export unique_ancestors_at_previous_times

export train
export SGD
export EM
export NES

export ValidationObjective
export UniqueAncestorsFraction

export KwargsCallback

export train_proposal
export ProposalTrainer

function __init__()
    ProgressMeter.ijulia_behavior(:clear)
    @require PlotlyJS="f0f68f2c-4968-5e81-91da-67840de0976a" begin
        using .PlotlyJS
        export plot_CI
        export plot_likelihoods
        export plot_unique_ancestors_at_previous_times
        include(joinpath("plots", "violin.jl"))
        include(joinpath("plots", "eval.jl"))
    end
    @require StaticArrays="90137ffa-7385-5640-81b9-e52037218182" include("sarrays.jl")
end

include("utils.jl")
include("stats.jl")
include("data.jl")
include("eval.jl")
include("metrics.jl")
include("callbacks.jl")
include("loop.jl")
include("proposal.jl")
include("optimizers/sgd.jl")
include("optimizers/em.jl")
include("optimizers/nes.jl")

end
using Random
using LinearAlgebra
using Test
using StaticArrays
using Distributions
using StaticDistributions

function compare_distributions(::Type{D}, ::Type{D0}, args...; kwargs...) where {D <: Distribution, D0 <: Distribution}
    d = D(args...)
    d0 = D0(args...)
    return compare_distributions(d, d0; kwargs...)
end

function compare_distributions(d::Distribution, d0::Distribution; pdf_eval_points, ndraws=1000, seed=1234)
    N = length(d)
    @testset "pdf" begin
        @test all(logpdf(d, point) ≈ logpdf(d0, point) for point in pdf_eval_points)
        @test all(pdf(d, point) ≈ pdf(d0, point) for point in pdf_eval_points)
    end
    @testset "rand" begin
        rng = MersenneTwister(seed)
        draws = [rand(rng, d) for _ in 1:ndraws]
        rng = MersenneTwister(seed)
        draws0 = [SVector{N}(rand(rng, d0)) for _ in 1:ndraws]
        @test draws ≈ draws0
    end
end

using Test
using StaticDistributions
import Distributions

include("common.jl")

@testset "StaticDistributions.jl" begin
    @testset "SMvNormal" begin
        μ = SVector{3}([1.0, 2.0, 3.0])
        Σ = Symmetric(SMatrix{3, 3}([1.02 0.55 0.94; 0.55 0.72 0.61; 0.94 0.61 1.31]))
        compare_distributions(SMvNormal, MvNormal, μ, Σ; pdf_eval_points=[μ, μ .- SVector{3}([1.0, 1.0, 1.0])])
    end
    @testset "SStdMvNormal" begin
        μ = SVector{3}([0.0, 0.0, 0.0])
        Σ = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        compare_distributions(SStdMvNormal{3}(), MvNormal(μ, Σ); pdf_eval_points=[μ, μ .- SVector{3}([1.0, 2.0, 3.0])])
    end
    @testset "SDiagNormal" begin
        μ = SVector{3}([0.0, 1.0, 2.0])
        Σ = [1.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 3.0]
        σ = sqrt.(SVector{3}(diag(Σ)))
        compare_distributions(SDiagNormal(μ, σ), MvNormal(μ, Σ); pdf_eval_points=[μ, μ .- SVector{3}([1.0, 2.0, 3.0])])
    end
end

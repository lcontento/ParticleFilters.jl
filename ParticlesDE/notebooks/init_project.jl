using Pkg
Pkg.activate(@__DIR__)

develop_if_present(path) = ispath(path) && Pkg.develop(; path)
develop_if_present(joinpath(@__DIR__, "..", "..", "StaticDistributions"))
develop_if_present(joinpath(@__DIR__, "..", "..", "Particles"))
develop_if_present(joinpath(@__DIR__, ".."))

Pkg.add("Revise")
Pkg.add("Catalyst")
Pkg.add("StochasticDiffEq")
Pkg.add("Plots")
Pkg.add("PlotlyJS")
Pkg.add("Distributions")
Pkg.add("AdvancedMH")
Pkg.add("MCMCChains")
Pkg.add("StatsPlots")

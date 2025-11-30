using Pkg
Pkg.activate(@__DIR__)

develop_if_present(path) = ispath(path) && Pkg.develop(; path)
develop_if_present(joinpath(@__DIR__, "..", "..", "StaticDistributions"))
develop_if_present(joinpath(@__DIR__, "..", "..", "Particles"))
develop_if_present(joinpath(@__DIR__, ".."))

Pkg.add("Revise")
Pkg.add("Optimisers")
Pkg.add("PlotlyJS")
Pkg.add("StaticArrays")
Pkg.add("Distributions")
Pkg.add("Optim")

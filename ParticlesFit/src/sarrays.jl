using .StaticArrays

function myquantile(v::AbstractVector{SVector{N, T}}, p::Real; skipnan::Bool=false) where {N, T}
    quantiles = ntuple(i -> myquantile!(getindex.(v, i), p; skipnan), Val(N))
    return SVector{N, T}(quantiles)
end
function myquantile(v::AbstractVector{SVector{N, T}}, p::NTuple{M, Real}; skipnan::Bool=false) where {N, M, T}
    quantiles = ntuple(i -> myquantile!(getindex.(v, i), p; skipnan), Val(N))
    return ntuple(j -> SVector{N, T}(ntuple(i -> quantiles[i][j], Val(N))), Val(M))
end
myquantile!(v::AbstractVector{<:SVector}, p; skipnan::Bool=false) = myquantile(v, p; skipnan)

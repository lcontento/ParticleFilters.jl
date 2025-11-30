struct MixedSVector{N1, N2, T1, T2} <: AbstractVector{Union{T1, T2}}
    v1::SVector{N1, T1}
    v2::SVector{N2, T2}
end

Base.IndexStyle(::Type{MixedSVector}) = IndexLinear()
Base.size(::MixedSVector{N1, N2}) where {N1, N2} = (N1 + N2, )
Base.@inline function Base.getindex(v::MixedSVector{N1, N2}, i::Integer) where {N1, N2}
    @boundscheck checkbounds(v, i)
    if i > N1
        return @inbounds v.v2[i - N1]
    else
        return @inbounds v.v1[i]
    end
end

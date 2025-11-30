function compute_CI(data::AbstractMatrix{T}, p::Real=0.95; skipnan::Bool=false) where {T}
    lb = Vector{T}(undef, size(data, 1))
    md = Vector{T}(undef, size(data, 1))
    ub = Vector{T}(undef, size(data, 1))
    @inbounds for (k, i) in enumerate(axes(data, 1))
        row = view(data, i, :)
        lb[k], md[k], ub[k] = myquantile(row, ((1-p)/2, 0.5, (1+p)/2); skipnan)
    end
    return lb, md, ub
end

# function compute_CI_and_mean(data::AbstractMatrix{T}, p::Real=0.95) where {T}
#     lb = Vector{T}(undef, size(data, 1))
#     md = Vector{T}(undef, size(data, 1))
#     ub = Vector{T}(undef, size(data, 1))
#     @inbounds for (k, i) in enumerate(axes(data, 1))
#         row = view(data, i, :)
#         lb[k], ub[k] = myquantile(row, ((1-p)/2, (1+p)/2))
#         md[k] = mean(row)
#     end
#     return lb, md, ub
# end

function compute_CI(data::AbstractVector{<:AbstractVector{T}}, p::Real=0.95; skipnan::Bool=false) where {T}
    isempty(data) || throw(ArgumentError("data cannot be empty"))
    allequal(length(col) for col in data) || throw(ArgumentError("all elements of data must have the same length"))
    all(!Base.has_offset_axes, data) || throw(ArgumentError("all elements of data must not have offset axes"))
    N = length(first(data))
    lb = Vector{T}(undef, N)
    md = Vector{T}(undef, N)
    ub = Vector{T}(undef, N)
    @inbounds for i in Base.OneTo(N)
        row = [col[i] for col in data]
        lb[k], md[k], ub[k] = myquantile!(row, ((1-p)/2, 0.5, (1+p)/2); skipnan)
    end
    return lb, md, ub
end

# myquantile is like quantile, but works also for StaticArrays (see sarrays.jl)
function myquantile(v::AbstractVector{<:Real}, p; skipnan::Bool=false)
    if skipnan
        w = filter(!isnan, v)
        if isempty(w)
            if isa(p, Real)
                return convert(eltype(w), NaN)
            else
                p::Tuple
                return ntuple(_ -> convert(eltype(w), NaN), Val(length(p)))
            end
        else
            return quantile(w, p)
        end
    else
        return quantile(v, p)
    end
end
function myquantile!(v::AbstractVector{<:Real}, p; skipnan::Bool=false)
    if skipnan
        w = filter(!isnan, v)
        if isempty(w)
            if isa(p, Real)
                return convert(eltype(w), NaN)
            else
                p::Tuple
                return ntuple(_ -> convert(eltype(w), NaN), Val(length(p)))
            end
        else
            return quantile!(w, p)
        end
    else
        return quantile!(v, p)
    end
end

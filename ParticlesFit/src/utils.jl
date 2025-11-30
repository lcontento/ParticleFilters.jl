@inline _sigmoid_bounds(::Float16) = (Float16(-16.64), Float16(7.625))
@inline _sigmoid_bounds(::Float32) = (-103.27893f0, 16.635532f0)
@inline _sigmoid_bounds(::Float64) = (-744.4400719213812, 36.7368005696771)
sigmoid(x::Real) = inv(exp(-x) + one(x))
function sigmoid(x::Union{Float16, Float32, Float64})
    e = exp(x)
    lower, upper = _sigmoid_bounds(x)
    return x < lower ? zero(x) : x > upper ? one(x) : e / (one(x) + e)
end

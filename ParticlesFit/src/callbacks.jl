abstract type Callback end

struct KwargsCallback{F} <: Callback
    fun::F
end

function (cb::KwargsCallback)(ssm::StateSpaceModel, p, iter::Integer, metric_values, logger)
    kwargs = (; ssm, p, iter, metric_values, logger)
    retval = cb.fun(; kwargs...)
    return isa(retval, Bool) ? retval : false
end

# init(cb::Callback, problem::NamedTuple, globals::Dict{Symbol, Any}) = nothing
# (cbl::Callback)(problem::NamedTuple, iter::Integer, cbstate, params, value, logs::Dict{String, Any}) = false

# struct CallbackList <: Callback
#     callbacks::Vector{Callback}
# end
# function init(cbl::CallbackList, problem::NamedTuple, globals::Dict{Symbol, Any})
#     return [init(cb, problem, globals) for cb in cbl.callbacks]
# end
# function (cbl::CallbackList)(problem::NamedTuple, iter::Integer, cbstates::Vector, params, value, logs::Dict{String, Any})
#     return any(zip(cbl.callbacks, cbstates)) do cb, cbstate
#         cb(problem, iter, cbstate, params, value, logs)
#     end
# end

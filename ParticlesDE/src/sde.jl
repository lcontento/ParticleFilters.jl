remake_with_sarrays(prob::SDEProblem) = remake(prob; u0=convert(SArray, prob.u0))

mutable struct SDEStateSpaceModel{NVAR, NOBS, U0, FOBS, PROB <: SDEProblem, ALG <: DEAlgorithm, KWARGS <: NamedTuple, FOBS_KWARGS <: NamedTuple} <: StateSpaceModel{SVector{NVAR, Float64}, SVector{NOBS, Union{Float64, Missing}}}
    const sprob::PROB
    const t0::Float64
    const u0::U0
    const fobs::FOBS
    fobs_kwargs::FOBS_KWARGS
    const tobs::Vector{Float64}
    const algorithm::ALG
    solve_kwargs::KWARGS
    function SDEStateSpaceModel(sprob::SDEProblem, t0::Real, u0, (fobs, fobs_kwargs)::Tuple{Any, Any}, nobs, tobs::AbstractVector{<:Real}, alg::DEAlgorithm; solve_kwargs...)
        isempty(tobs) && throw(ArgumentError("at least one observation time must be provided"))
        all(≥(t0), tobs) || throw(ArgumentError("observation times must be larger than t0"))
        solve_kwargs_nt = NamedTuple(solve_kwargs)::NamedTuple
        fobs_kwargs_nt = NamedTuple(fobs_kwargs)::NamedTuple
        NVAR = length(sprob.u0)
        NOBS = convert(Int, nobs)
        return new{NVAR, NOBS, typeof(u0), typeof(fobs), typeof(sprob), typeof(alg), typeof(solve_kwargs_nt), typeof(fobs_kwargs_nt)}(
            sprob, t0, u0, fobs, fobs_kwargs_nt, tobs, alg, solve_kwargs_nt
        )
    end
end

function SDEStateSpaceModel(sprob::SDEProblem, t0::Real, u0, fobs, nobs, tobs::AbstractVector{<:Real}, alg::DEAlgorithm; solve_kwargs...)
    return SDEStateSpaceModel(sprob, t0, u0, (fobs, NamedTuple()), nobs, tobs, alg; solve_kwargs...)
end
function SDEStateSpaceModel(sprob::SDEProblem, t0::Real, u0, fobs, nobs, tobs::AbstractVector{<:Real}; nonnegative::Bool=false, kwargs...)
    alg = nonnegative ? PosEM() : LambaEM()
    return SDEStateSpaceModel(sprob, t0, u0, fobs, nobs, tobs, alg; kwargs...)
end
function SDEStateSpaceModel(sprob::SDEProblem, u0, fobs, nobs, tobs::AbstractVector{<:Real}, args...; kwargs...)
    t0 = sprob.tspan[1]
    return SDEStateSpaceModel(sprob, t0, u0, fobs, nobs, tobs, args...; kwargs...)
end

Particles.parameter_type(ssm::SDEStateSpaceModel) = typeof(ssm.sprob.p)
Particles.parameter_template(ssm::SDEStateSpaceModel) = similar(ssm.sprob.p)

function Particles.ssm_PX0(ssm::SDEStateSpaceModel{NVAR}, p, ctx) where {NVAR}
    T = SVector{NVAR, Float64}
    if isa(ssm.u0, AbstractVector)
        return Deterministic(convert(T, ssm.u0))
    else
        return ConvertDistribution{T}(ssm.u0(p))
    end
end

struct SDEPX{NVAR, PROB <: SDEProblem, ALG <: DEAlgorithm, KWARGS <: NamedTuple}
    sprob::PROB
    alg::ALG
    solve_kwargs::KWARGS
    function SDEPX{NVAR}(sprob::SDEProblem, alg::DEAlgorithm, solve_kwargs::NamedTuple) where {NVAR}
        return new{NVAR, typeof(sprob), typeof(alg), typeof(solve_kwargs)}(
            sprob, alg, solve_kwargs
        )
    end
end

# TODO not using rng!
function Random.rand(rng::AbstractRNG, d::SDEPX{NVAR}) where {NVAR}
    sol = solve(d.sprob, d.alg; save_on=false, save_start=false, save_end=true, verbose=false, d.solve_kwargs...)
    @assert length(sol.u) == 1
    @inbounds if sol.t[1] ≈ d.sprob.tspan[2]
        ulast = sol.u[1]
        return convert(SVector{NVAR, Float64}, ulast)
    else
        @error "Integration error" tspan=d.sprob.tspan terror=sol.t[1] initial_value=d.sprob.u0 final_value=sol.u[1]
        error("integration error")
    end
end

@inline function Particles.ssm_PX(ssm::SDEStateSpaceModel{NVAR}, p, step::Integer, xp, ctxp) where {NVAR}
    @inbounds if ssm.tobs[1] == ssm.t0
        @boundscheck begin
            2 ≤ step ≤ length(ssm.tobs) || error("step index out of bounds")
        end
        tstart = ssm.tobs[step - 1]
        tend = ssm.tobs[step]
    else
        @boundscheck begin
            2 ≤ step ≤ length(ssm.tobs) + 1 || error("step index out of bounds")
        end
        tstart = step == 2 ? ssm.t0 : ssm.tobs[step - 2]
        tend = ssm.tobs[step - 1]
    end
    @assert tstart < tend "$tstart = tstart ≥ tend = $tend"
    sprob = remake(ssm.sprob; u0=oftype(ssm.sprob.u0, xp), tspan=(tstart, tend), p)
    return SDEPX{NVAR}(sprob, ssm.algorithm, ssm.solve_kwargs)
end

@inline function Particles.ssm_PY(ssm::SDEStateSpaceModel{NVAR, NOBS}, p, step::Integer, x, ctx) where {NVAR, NOBS}
    t = @inbounds if isone(step)
        ssm.t0
    elseif ssm.tobs[1] == ssm.t0
        @boundscheck begin
            2 ≤ step ≤ length(ssm.tobs) || error("step index out of bounds")
        end
        ssm.tobs[step]
    else
        @boundscheck begin
            2 ≤ step ≤ length(ssm.tobs) + 1 || error("step index out of bounds")
        end
        ssm.tobs[step - 1]
    end
    d = ssm.fobs(x, p, t; ssm.fobs_kwargs...)
    T = SVector{NOBS, Union{Missing, Float64}}
    return ConvertDistribution{T}(d)
end

# Old code to ensure positivity when the solver could not
# We have to deal with the possibility that integration fails. Steps:
# * retry if the solution did not reach the final point
# * if that fails, split the integration interval in smaller ones until an interval the size of dtmax is reached
# * finally, set force_dtmin=true
# TODO the trajectory at intermediate points may become negative,
#      in which case the results from this simulation are no longer reliable
# function Random.rand(rng::AbstractRNG, d::SDEPX{NVAR}; trials::Int=3) where {NVAR}
#     T = d.sprob.tspan[2] - d.sprob.tspan[1]
#     force_dtmin = T ≤ d.solve_kwargs.dtmax
#     countdown = trials
#     while !iszero(countdown)
#         sol = solve(d.sprob, d.alg; save_on=false, save_start=false, save_end=true, verbose=false, force_dtmin, d.solve_kwargs...)
#         @assert length(sol.u) == 1
#         @inbounds if sol.t[1] ≈ d.sprob.tspan[2]
#             ulast = sol.u[1]
#             ulast_s = convert(SVector{NVAR, Float64}, ulast)
#             return max.(ulast_s, 0.0)
#         end
#         force_dtmin && error("force_dtmin = true should have forced integration until the final time")
#         countdown -= 1
#     end
#     # Split into two intervals (recursively!)
#     tstart, tend = d.sprob.tspan
#     thalf = (tstart + tend) / 2
#     @assert tstart < thalf < tend "$tstart < $thalf < $tend"
#     # Interval 1
#     sprob1 = remake(d.sprob; tspan=(tstart, thalf))
#     uhalf = rand(rng, SDEPX{NVAR}(sprob1, d.alg, d.solve_kwargs); trials)
#     # Interval 2
#     sprob2 = remake(d.sprob; u0=oftype(d.sprob.u0, uhalf), tspan=(thalf, tend))
#     return rand(rng, SDEPX{NVAR}(sprob2, d.alg, d.solve_kwargs); trials)
# end

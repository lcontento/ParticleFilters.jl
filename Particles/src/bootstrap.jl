"""
    BootstrapFilter{T_X, T_Y, SSM <: StateSpaceModel{T_X, T_Y}, OBS <: Observations{T_Y}} <: StateSpaceFeynmanKacModel{T_X, T_Y, SSM, OBS}
Fenyman-Kac model associated to the Boootstrap Filter for a state-space model.
"""
struct BootstrapFilter{T_X, T_Y, SSM <: StateSpaceModel{T_X, T_Y}, OBS <: Observations{T_Y}, CTX0, CTXS <: AbstractVector} <: StateSpaceFeynmanKacModel{T_X, T_Y, SSM, OBS}
    ssm::SSM
    observations::OBS
    ctx0::CTX0
    ctxs::CTXS
    function BootstrapFilter(ssm::StateSpaceModel{T_X, T_Y}, observations::Observations{T_Y}, ctx0, ctxs::AbstractVector) where {T_X, T_Y}
        Base.has_offset_axes(observations) && throw(ArgumentError("observations vector indexing must be 1-based"))
        axes(observations, 1) == axes(ctxs, 1) || throw(ArgumentError("observation and context vectors must have the same axis"))
        return new{T_X, T_Y, typeof(ssm), typeof(observations), typeof(ctx0), typeof(ctxs)}(ssm, observations, ctx0, ctxs)
    end
end

empty_context(observations::Observations) = empty_context(axes(observations))
empty_context(n::Integer) = empty_context((Base.OneTo(convert(Int, n)), ))
empty_context(axes::NTuple{N, AbstractUnitRange}) where {N} = (nothing, Fill(nothing, axes))

function BootstrapFilter(ssm::StateSpaceModel{T_X, T_Y}, observations::Observations{T_Y}) where {T_X, T_Y}
    ctx0, ctxs = empty_context(observations)
    return BootstrapFilter(ssm, observations, ctx0, ctxs)
end

statespacemodel(bf::BootstrapFilter) = bf.ssm
observations(bf::BootstrapFilter) = bf.observations
context(bf::BootstrapFilter) = (bf.ctx0, bf.ctxs)

function fkm_M0(bf::BootstrapFilter, θ)
    if convert(Bool, has_proposal(bf.ssm)) # maybe static
        t = initial_time(bf.ssm)
        i = observations_t2i(bf, t)
        y = bf.observations[i]
        if ismissing(y)
            return ssm_PX0(bf.ssm, θ, bf.ctx0)
        else
            # TODO not type stable! we really should give up on Feynman-Kac formulation
            return ssm_proposal0(bf.ssm, θ, proposal0_parameters(bf.ssm), y, bf.ctx0, bf.ctxs[i])
        end
    else
        return ssm_PX0(bf.ssm, θ, bf.ctx0)
    end
end

Base.@propagate_inbounds function fkm_Mt(bf::BootstrapFilter, θ, t::Integer, xp)
    i = observations_t2i(bf, t)
    if convert(Bool, has_proposal(bf.ssm)) # maybe static
        y = bf.observations[i]
        if ismissing(y)
            return ssm_PX(bf.ssm, θ, t, xp, bf.ctxs[i-1])
        else
            return ssm_proposal(bf.ssm, θ, proposal_parameters(bf.ssm), t, xp, y, bf.ctxs[i-1], bf.ctxs[i])
        end
    else
        return ssm_PX(bf.ssm, θ, t, xp, bf.ctxs[i-1])
    end
end

Base.@propagate_inbounds fkm_sup_logpdf_Mt(bf::BootstrapFilter, θ, t::Integer, x) = ssm_sup_logpdf_PX(bf.ssm, θ, t, x, ctxp)

Base.@propagate_inbounds function fkm_logG0(bf::BootstrapFilter{T_X, T_Y}, θ, x) where {T_X, T_Y}
    t = initial_time(bf.ssm)
    i = observations_t2i(bf, t)
    y = bf.observations[i]
    if ismissing(y)
        return 0.0
    elseif convert(Bool, has_proposal(bf.ssm)) # maybe static
        # TODO proposal computed twice! we really should give up on Feynman-Kac formulation
        PX = ssm_PX0(bf.ssm, θ, bf.ctx0)
        PX_proposal = ssm_proposal0(bf.ssm, θ, proposal0_parameters(bf.ssm), y, bf.ctx0, bf.ctxs[i])
        obs_dist = ssm_PY(bf.ssm, θ, t, x, bf.ctxs[i])
        return convert(Float64,
            logpdf(obs_dist, y::T_Y) + logpdf(PX, x) - logpdf(PX_proposal, x)
        )
    else
        obs_dist = ssm_PY(bf.ssm, θ, t, x, bf.ctxs[i])
        return convert(Float64, logpdf(obs_dist, y::T_Y))
    end
end

Base.@propagate_inbounds function fkm_logGt(bf::BootstrapFilter{T_X, T_Y}, θ, t::Integer, xp, x) where {T_X, T_Y}
    i = observations_t2i(bf, t)
    y = bf.observations[i]
    if ismissing(y)
        return 0.0
    elseif convert(Bool, has_proposal(bf.ssm)) # maybe static
        PX = ssm_PX(bf.ssm, θ, t, xp, bf.ctxs[i-1])
        PX_proposal = ssm_proposal(bf.ssm, θ, proposal_parameters(bf.ssm), t, xp, y, bf.ctxs[i-1], bf.ctxs[i])
        obs_dist = ssm_PY(bf.ssm, θ, t, x, bf.ctxs[i])
        return convert(Float64,
            logpdf(obs_dist, y::T_Y) + logpdf(PX, x) - logpdf(PX_proposal, x)
        )
    else
        obs_dist = ssm_PY(bf.ssm, θ, t, x, bf.ctxs[i])
        return convert(Float64, logpdf(obs_dist, y::T_Y))
    end
end

using LinearAlgebra
using StaticArrays
using Distributions
using StaticDistributions
using Particles

struct LotkaVolterra{T <: AbstractFloat} <: StateSpaceModel{SVector{2, T}, T}
    dt::T
    sim_inner_steps::Int
    function LotkaVolterra{T}(; dt::Real, dt_sim::Real=dt) where {T}
        sim_inner_steps = ceil(Int, dt / min(dt, dt_sim))
        return new{T}(dt, sim_inner_steps)
    end
end

Particles.parameter_type(::LotkaVolterra{T}) where {T} = Vector{T}
Particles.parameter_template(::LotkaVolterra{T}) where {T} = Vector{T}(undef, 6)
Particles.isparameter(::LotkaVolterra{T}, θ)  where {T} = isa(θ, Vector{T}) && length(θ) == 6

function Particles.ssm_PX0(ssm::LotkaVolterra{T}, θ::AbstractVector{<:Real}, ctx) where {T}
    α, γ, μ = θ[1], θ[2], θ[3]
    Kmul = θ[6]
    K = Kmul * μ / γ
    return SimpleContinousSMultivariateSampleable{2, T}() do rng
        prey = rand(rng, T) * K
        predator = rand(rng, T) * prey
        return SVector{2, T}(prey, predator)
    end
end

function Particles.ssm_PX(ssm::LotkaVolterra{T}, θ::AbstractVector{<:Real}, t::Integer, xp::SVector{2}, ctxp) where {T}
    return SimpleContinousSMultivariateSampleable{2, T}() do rng
        α, γ, μ = θ[1], θ[2], θ[3]
        Kmul = θ[6]
        K = Kmul * μ / γ
        x = convert(SVector{2, T}, xp)
        dt = ssm.dt / ssm.sim_inner_steps
        for _ in Base.OneTo(ssm.sim_inner_steps)
            drift = SVector{2}(
                ifelse(x[1] > K, zero(T), α) * x[1] - γ * x[1] * x[2],
                γ * x[1] * x[2] - μ * x[2],
            )
            diffusion = Symmetric(SMatrix{2, 2}(
                max(α * x[1] + γ * x[1] * x[2], eps(T)),
                -γ * x[1] * x[2],
                -γ * x[1] * x[2],
                max(γ * x[1] * x[2] + μ * x[2], eps(T)),
            ))
            x = rand(rng, SMvNormal{2, T}(max.(x .+ drift * dt, zero(T)), diffusion  * dt))
            x = max.(x, zero(T))
            x = SVector{2, T}(
                x[1] + ifelse(rand(rng) < ifelse(x[1] < 1, 0.5, 0.0), one(T), zero(T)),
                x[2] + ifelse(rand(rng) < ifelse(x[2] < 1, 0.5, 0.0), one(T), zero(T)),
            ) # immigration if numbers are low
        end
        return x::SVector{2, T}
    end
end

function Particles.ssm_PY(ssm::LotkaVolterra{T}, θ::AbstractVector{<:Real}, t::Integer, x::SVector{2}, ctx) where {T}
    sigmaY_abs, sigmaY_rel = θ[4], θ[5]
    # return ConvertDistribution{T}(truncated(Normal(x[1], sigmaY_abs + sigmaY_rel * x[1]; check_args=false), 0.0, nothing))
    return ConvertDistribution{T}(Normal(log(max(x[1], 0.001)), log1p(sigmaY_rel)))
end

# using StaticArrays
# using Distributions
# using StaticDistributions
# using Optim # for logpdf upper bound
# using Particles

# struct LotkaVolterra <: StateSpaceModel{SVector{2, Float64}, SVector{2, Float64}}
#     dt::Float64
#     sigma0::Float64
#     sigmaX_rel::Float64
#     sigmaY_rel::Float64
#     sigmaX_abs::Float64
#     sigmaY_abs::Float64
# end

# LotkaVolterra(; sigma0=1.0, sigmaX_rel=0.15, sigmaY_rel=0.15, sigmaX_abs=0.001, sigmaY_abs=0.05, dt=0.5) = LotkaVolterra(dt, sigma0, sigmaX_rel, sigmaY_rel, sigmaX_abs, sigmaY_abs)

# Particles.parameter_type(::LotkaVolterra) = Vector{Float64} # TODO allow different parameter type: add a function that only checks type isparametertypecorrect or something
# Particles.parameter_template(::LotkaVolterra) = Float64[log(2/3), log(4/3), log(1), log(1)]
# Particles.isparameter(::LotkaVolterra, θ) = isa(θ, Vector{Float64}) && length(θ) == 4

# function Particles.ssm_PX0(ssm::LotkaVolterra, θ::AbstractVector{<:Real}, ctx)
#     alpha, beta, gamma, delta = exp(θ[1]), exp(θ[2]), exp(θ[3]), exp(θ[4])
#     prey0 = alpha / beta
#     predator0 = gamma / delta
#     return SIndependent(
#         truncated(Normal(prey0, ssm.sigma0 * prey0; check_args=false), 0, nothing), # NB Inf64 break AD
#         truncated(Normal(predator0, ssm.sigma0 * predator0; check_args=false), 0, nothing),
#     )
# end

# function Particles.ssm_PX(ssm::LotkaVolterra, θ::AbstractVector{<:Real}, t::Integer, xp::SVector{2}, ctxp)
#     alpha, beta, gamma, delta = exp(θ[1]), exp(θ[2]), exp(θ[3]), exp(θ[4])
#     prey, predator = xp
#     new_prey = max(0.0, prey + ssm.dt * (alpha * prey - beta * prey * predator))
#     new_predator = max(0.0, predator + ssm.dt * (delta * prey * predator - gamma * predator))
#     return SIndependent(
#         truncated(Normal(new_prey, sqrt(ssm.dt) * sqrt(ssm.sigmaX_abs + ssm.sigmaX_rel * new_prey); check_args=false), 0.0, nothing),
#         truncated(Normal(new_predator, sqrt(ssm.dt) * sqrt(ssm.sigmaX_abs + ssm.sigmaX_rel * new_predator); check_args=false), 0.0, nothing),
#     )
# end

# # Too large an upperbound
# # Particles.ssm_sup_logpdf_PX(ssm::LotkaVolterra, θ::AbstractVector{<:Real}, t::Integer, x::SVector{2}, ctxp) = log(2/(pi*ssm.sigmaX_abs*ssm.dt))

# function Particles.ssm_sup_logpdf_PX(ssm::LotkaVolterra, θ::AbstractVector{<:Real}, t::Integer, x::SVector{2}, ctxp)
#     a = ssm.sigmaX_rel*ssm.dt
#     b = ssm.sigmaX_abs*ssm.dt
#     f = (x, mu) -> begin
#         sigma = sqrt(a*mu + b)
#         d = Normal(mu, sigma)
#         # return -log(pdf(d, x) / (1 - cdf(d, 0.0)))
#         return logccdf(d, 0.0) - logpdf(d, x)
#     end
#     # Solution is either near zero or around x
#     res1a = optimize(Base.Fix1(f, x[1]), 0.0, 5.0)
#     res2a = optimize(Base.Fix1(f, x[2]), 0.0, 5.0)
#     res1b = optimize(Base.Fix1(f, x[1]), max(0.0, x[1] - 5.0), x[1] + 5.0)
#     res2b = optimize(Base.Fix1(f, x[2]), max(0.0, x[2] - 5.0), x[2] + 5.0)
#     return -(min(res1a.minimum, res1b.minimum) + min(res2a.minimum, res2b.minimum)) + 0.0001
# end

# function Particles.ssm_PY(ssm::LotkaVolterra, θ::AbstractVector{<:Real}, t::Integer, x::SVector{2}, ctx)
#     prey, predator = x
#     return SIndependent(
#         truncated(Normal(prey, sqrt(ssm.sigmaY_abs + ssm.sigmaY_rel * prey); check_args=false), 0.0, nothing),
#         truncated(Normal(predator, sqrt(ssm.sigmaY_abs + ssm.sigmaY_rel * predator); check_args=false), 0.0, nothing),
#     )
# end
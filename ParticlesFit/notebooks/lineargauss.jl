using Particles
using Distributions

struct LinearGauss <: StateSpaceModel{Float64, Float64} end

Particles.parameter_type(::LinearGauss) = Vector{Float64}
Particles.parameter_template(::LinearGauss) = Float64[0.9, log(1.0), log(1.0)]
Particles.isparameter(::LinearGauss, θ) = isa(θ, Vector{Float64}) && length(θ) == 3

Particles.ssm_PX0(ssm::LinearGauss, p, ctx) = Normal(0.0, exp(p[2]))
Particles.ssm_PX(ssm::LinearGauss, p, t::Integer, xp::Real, ctxp) = Normal(p[1]*xp, exp(p[2]))
Particles.ssm_PY(ssm::LinearGauss, p, t::Integer, x::Real, ctx) = Normal(x, exp(p[3]))

Particles.ssm_sup_logpdf_PX(::LinearGauss, p, t::Integer, x::Real, ctxp) = -log(2*pi)/2 - p[2]

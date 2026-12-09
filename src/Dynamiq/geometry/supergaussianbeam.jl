#------------------------------------------------------------------------------
# Super-Gaussian ("flat-top") beam
#------------------------------------------------------------------------------

"""
    SuperGaussianBeam <: AbstractBeam

Flat-top beam with a super-Gaussian transverse profile and arbitrary propagation
direction, for shaped addressing spots (an SLM or an aperture imaged through the
objective).

!!! warning "Experimental"
    New in 0.2.2; its constructors, fields and model may change in 0.2.3.

In local coordinates \\((x', y', z')\\) (axes `u`, `v`, `k` as for
[`GeneralGaussianBeam`](@ref)), with \\(s^2 = x'^2/R_x^2 + y'^2/R_y^2\\),
\\(\\zeta_{x,y} = z'/z_{R x,y}\\), \\(z_{Rx} = \\pi R_x^2/\\lambda\\) (likewise y) and
\\(A^2 = [(1+\\zeta_x^2)(1+\\zeta_y^2)]^{-1/2}\\):

\\[
I(r) = I_0 A^2 \\exp\\bigl(-2 s^p\\bigr)\\,|c|^2, \\qquad
E(r) = \\sqrt{\\tfrac{2 I_0}{c\\,\\varepsilon_0}}\\,A\\,e^{-s^p}\\,e^{i\\varphi}\\, c\\,\\hat\\varepsilon,
\\quad \\varphi = k z' + \\frac{k}{2}\\Bigl(\\frac{x'^2}{R_x(z')} + \\frac{y'^2}{R_y(z')}\\Bigr)
 - \\frac{\\arctan\\zeta_x + \\arctan\\zeta_y}{2},
\\]

with \\(1/R_x(z') = z'/(z'^2 + z_{Rx}^2)\\). `p = 2` is exactly the
[`GeneralGaussianBeam`](@ref) with waists `Rx`, `Ry` in the focal plane and on axis;
larger `p` gives a flatter top and a sharper edge (10–90 % intensity width
≈ 2.8 R/p). The transverse shape is held fixed along the beam, while the on-axis
amplitude, Gouy phase and wavefront curvature are those of the Gaussian beam of the
same radii: a near-focus model, valid for \\(|z'| \\ll z_R\\), the regime of a
trapped atom addressed in the focal plane. A real flat-top changes shape away
from focus.

Fields:
- `λ::Float64`: Wavelength (m).
- `Rx::Float64`, `Ry::Float64`: Radii along local x and y (m), where the intensity is \\(e^{-2}\\) of the peak.
- `p::Float64`: Super-Gaussian order (≥ 2).
- `P::Float64`: Optical power (W).
- `I0::Float64`: Peak intensity (W/m²), from `P` and the profile.
- `r0::Vector{Float64}`: Centre of the focal spot in global coordinates.
- `k`, `u`, `v`: Propagation direction and local transverse axes (unit vectors).
- `pol::Vector{ComplexF64}`: Complex polarization (unit, ⟂ k).
- `_coeff::Base.RefValue{ComplexF64}`: Complex amplitude envelope.
"""
struct SuperGaussianBeam <: AbstractBeam
    λ::Float64
    Rx::Float64
    Ry::Float64
    p::Float64
    P::Float64
    I0::Float64
    r0::Vector{Float64}
    k::Vector{Float64}
    u::Vector{Float64}
    v::Vector{Float64}
    pol::Vector{ComplexF64}
    _coeff::Base.RefValue{ComplexF64}
end

"""
    supergaussian_area(p) -> Float64

\\(\\int_0^\\infty 2\\pi s\\, e^{-2 s^p}\\, ds = 2\\pi\\,\\Gamma(2/p) / (p\\, 2^{2/p})\\), the
effective area of a unit-radius super-Gaussian of order `p` (π/2 for `p = 2`), by
Simpson quadrature on [0, 4] (the integrand is below e⁻³² beyond).
"""
function supergaussian_area(p::Real)
    n = 40_000; h = 4.0 / n
    f(s) = 2π * s * exp(-2 * s^p)
    acc = f(0.0) + f(4.0)
    for i in 1:n-1
        acc += (isodd(i) ? 4 : 2) * f(i * h)
    end
    return acc * h / 3
end

"""
    SuperGaussianBeam(λ, Rx, Ry, P, k, pol; p = 12, r0 = [0, 0, 0])

Positional constructor. `k` (normalised) and `pol` (normalised, projected transverse
to `k`) and the local axes follow the conventions of [`GeneralGaussianBeam`](@ref):
for a beam along z, `Rx` is the radius along lab x and `Ry` along lab y. `I0` is set
so that the power through the focal plane is `P`.
"""
function SuperGaussianBeam(λ::Real, Rx::Real, Ry::Real, P::Real,
                           k::Vector{<:Real}, pol::Vector{<:Number};
                           p::Real = 12, r0::AbstractVector{<:Real} = [0.0, 0.0, 0.0])
    λ, Rx, Ry, P, p = Float64(λ), Float64(Rx), Float64(Ry), Float64(P), Float64(p)
    p >= 2 || error("SuperGaussianBeam: order p must be ≥ 2 (got $p); the field gradient is singular at the centre below 2")
    k_norm = sqrt(sum(x -> x^2, k))
    k_norm == 0 && error("k vector must be nonzero")
    k̂ = [x / k_norm for x in k]

    q = ComplexF64.(pol)
    q_norm = sqrt(sum(abs2, q))
    q_norm == 0 && error("polarization vector must be nonzero")
    q ./= q_norm
    qk = sum(q[i] * k̂[i] for i in 1:3)
    q .-= qk .* ComplexF64.(k̂)
    q_norm2 = sqrt(sum(abs2, q))
    q_norm2 == 0 && error("polarization must be orthogonal to k vector")
    q ./= q_norm2

    ref = abs(k̂[1]) < 0.99 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0]
    u = ref .- sum(ref .* k̂) .* k̂
    u = u ./ sqrt(sum(x -> x^2, u))
    v = cross(k̂, u)

    I0 = P / (Rx * Ry * supergaussian_area(p))
    return SuperGaussianBeam(λ, Rx, Ry, p, P, I0, Vector{Float64}(r0), k̂, u, v, q, Ref(ComplexF64(1.0)))
end

"""
    SuperGaussianBeam(; λ, Rx, Ry = Rx, P, p = 12, r0 = [0,0,0], k = [0,0,1], pol = [1,0,0])

Keyword-only constructor; parameters as for the positional one.
"""
SuperGaussianBeam(; λ::Real, Rx::Real, Ry::Real = Rx, P::Real, p::Real = 12,
                  r0::AbstractVector{<:Real} = [0.0, 0.0, 0.0],
                  k::AbstractVector{<:Real} = [0.0, 0.0, 1.0],
                  pol::AbstractVector{<:Number} = ComplexF64[1.0, 0.0, 0.0]) =
    SuperGaussianBeam(λ, Rx, Ry, P, collect(k), collect(pol); p = p, r0 = r0)

copy(b::SuperGaussianBeam) =
    SuperGaussianBeam(b.λ, b.Rx, b.Ry, b.p, b.P, b.I0, copy(b.r0), copy(b.k), copy(b.u), copy(b.v),
                      copy(b.pol), Ref(b._coeff[]))

"""
    restore_beam!(b::SuperGaussianBeam, snapshot)

Reset the mutable runtime state (`r0`, `_coeff`) of `b` in place to that of
`snapshot`. See [`restore_beam!`](@ref) for `GaussianBeam`.
"""
function restore_beam!(b::SuperGaussianBeam, snapshot::SuperGaussianBeam)
    @inbounds for i in eachindex(b.r0)
        b.r0[i] = snapshot.r0[i]
    end
    b._coeff[] = snapshot._coeff[]
    return b
end

"Local coordinates (x′, y′, z′) of global position `r` in the frame of `b`."
@inline function local_coords3(r::Vector{Float64}, b::SuperGaussianBeam)
    @inbounds begin
        d1 = r[1] - b.r0[1]; d2 = r[2] - b.r0[2]; d3 = r[3] - b.r0[3]
        x′ = d1 * b.u[1] + d2 * b.u[2] + d3 * b.u[3]
        y′ = d1 * b.v[1] + d2 * b.v[2] + d3 * b.v[3]
        z′ = d1 * b.k[1] + d2 * b.k[2] + d3 * b.k[3]
    end
    return x′, y′, z′
end
@inline function local_coords(r::Vector{Float64}, b::SuperGaussianBeam)
    x′, y′, _ = local_coords3(r, b)
    return x′, y′
end

# Axial factors at z′: A (on-axis amplitude), ∂ln A/∂z′, the phase φ without the transverse
# curvature term, its z′-derivative, and the curvatures 1/Rx, 1/Ry and their z′-derivatives.
@inline function _sg_axial(b::SuperGaussianBeam, z′)
    zRx = π * b.Rx^2 / b.λ; zRy = π * b.Ry^2 / b.λ
    ζx = z′ / zRx; ζy = z′ / zRy
    A = ((1 + ζx^2) * (1 + ζy^2))^(-1 / 4)
    dlnA = -(ζx / (zRx * (1 + ζx^2)) + ζy / (zRy * (1 + ζy^2))) / 2
    k = 2π / b.λ
    φ0 = k * z′ - (atan(ζx) + atan(ζy)) / 2
    dφ0 = k - (1 / (zRx * (1 + ζx^2)) + 1 / (zRy * (1 + ζy^2))) / 2
    Cx = z′ / (z′^2 + zRx^2); Cy = z′ / (z′^2 + zRy^2)
    dCx = (zRx^2 - z′^2) / (z′^2 + zRx^2)^2; dCy = (zRy^2 - z′^2) / (z′^2 + zRy^2)^2
    return A, dlnA, φ0, dφ0, Cx, Cy, dCx, dCy, k
end

# g = s^p and its transverse derivatives ∂g/∂x′, ∂g/∂y′ (p ≥ 2: finite at s = 0).
@inline function _sg_profile(b::SuperGaussianBeam, x′, y′)
    s2 = x′^2 / b.Rx^2 + y′^2 / b.Ry^2
    s2 == 0.0 && return 0.0, 0.0, 0.0
    g = s2^(b.p / 2)
    h = b.p * g / s2                        # p s^(p−2)
    return g, h * x′ / b.Rx^2, h * y′ / b.Ry^2
end

# Cutoff: g = s^p > 16, i.e. I/I0 < e^(−32), as the 8-waist cutoff of the Gaussian beams.
const _SG_CUT = 16.0

"""
    intensity(b::SuperGaussianBeam, r)

\\(I = I_0 A^2 e^{-2 s^p} |c|^2\\) (see [`SuperGaussianBeam`](@ref)); zero where \\(s^p > 16\\).
"""
@inline function intensity(b::SuperGaussianBeam, r::Vector{Float64})
    x′, y′, z′ = local_coords3(r, b)
    g, _, _ = _sg_profile(b, x′, y′)
    g > _SG_CUT && return 0.0
    A = _sg_axial(b, z′)[1]
    return b.I0 * A^2 * exp(-2g) * abs2(b._coeff[])
end

"""
    dIdx(b::SuperGaussianBeam, r) -> (dI_dx, dI_dy, dI_dz)

Gradient of [`intensity`](@ref) in global coordinates.
"""
@inline function dIdx(b::SuperGaussianBeam, r::Vector{Float64})
    x′, y′, z′ = local_coords3(r, b)
    g, gx, gy = _sg_profile(b, x′, y′)
    g > _SG_CUT && return (0.0, 0.0, 0.0)
    A, dlnA = _sg_axial(b, z′)
    I = b.I0 * A^2 * exp(-2g) * abs2(b._coeff[])
    dx′ = -2gx * I
    dy′ = -2gy * I
    dz′ = 2dlnA * I
    return (dx′ * b.u[1] + dy′ * b.v[1] + dz′ * b.k[1],
            dx′ * b.u[2] + dy′ * b.v[2] + dz′ * b.k[2],
            dx′ * b.u[3] + dy′ * b.v[3] + dz′ * b.k[3])
end

# The scalar field without the amplitude coefficient `_coeff[]`.
@inline function _efield_bare(b::SuperGaussianBeam, r::Vector{Float64})
    x′, y′, z′ = local_coords3(r, b)
    g, _, _ = _sg_profile(b, x′, y′)
    g > _SG_CUT && return 0.0 + 0.0im
    A, _, φ0, _, Cx, Cy, _, _, k = _sg_axial(b, z′)
    φ = φ0 + k / 2 * (x′^2 * Cx + y′^2 * Cy)
    return sqrt(2 / (c * ε0)) * sqrt(b.I0) * A * exp(-g) * cis(φ)
end

"""
    Efield(b::SuperGaussianBeam, r) -> Vector{ComplexF64}

Complex electric-field vector at `r` (scalar field of the docstring of
[`SuperGaussianBeam`](@ref) times the polarization), including `_coeff[]`.
"""
@inline function Efield(b::SuperGaussianBeam, r::Vector{Float64})
    s = _efield_bare(b, r) * b._coeff[]
    return ComplexF64[s * b.pol[1], s * b.pol[2], s * b.pol[3]]
end
efield_vector(b::SuperGaussianBeam, r::Vector{Float64}) = _efield_bare(b, r) .* b.pol
@inline efield_scalar(b::SuperGaussianBeam, r::Vector{Float64}) = _efield_bare(b, r) * b._coeff[]

"""
    dEdr(b::SuperGaussianBeam, r) -> (dE_dx, dE_dy, dE_dz)

Gradient of the scalar complex field (with `_coeff[]`) in global coordinates:
\\(\\partial_{x'} E = E\\,[-\\partial_{x'}(s^p) + i\\,\\partial_{x'}\\varphi]\\), likewise for y′,
and \\(\\partial_{z'} E = E\\,[\\partial_{z'}\\ln A + i\\,\\partial_{z'}\\varphi]\\).
"""
@inline function dEdr(b::SuperGaussianBeam, r::Vector{Float64})
    x′, y′, z′ = local_coords3(r, b)
    g, gx, gy = _sg_profile(b, x′, y′)
    g > _SG_CUT && return (0.0 + 0.0im, 0.0 + 0.0im, 0.0 + 0.0im)
    A, dlnA, φ0, dφ0, Cx, Cy, dCx, dCy, k = _sg_axial(b, z′)
    φ = φ0 + k / 2 * (x′^2 * Cx + y′^2 * Cy)
    E = sqrt(2 / (c * ε0)) * sqrt(b.I0) * A * exp(-g) * cis(φ) * b._coeff[]
    dx′ = E * (-gx + im * k * x′ * Cx)
    dy′ = E * (-gy + im * k * y′ * Cy)
    dz′ = E * (dlnA + im * (dφ0 + k / 2 * (x′^2 * dCx + y′^2 * dCy)))
    return (dx′ * b.u[1] + dy′ * b.v[1] + dz′ * b.k[1],
            dx′ * b.u[2] + dy′ * b.v[2] + dz′ * b.k[2],
            dx′ * b.u[3] + dy′ * b.v[3] + dz′ * b.k[3])
end

getwavelength(b::SuperGaussianBeam) = b.λ
peak_intensity(b::SuperGaussianBeam) = b.I0
getposition(b::SuperGaussianBeam) = b.r0
getbeams(b::SuperGaussianBeam) = AbstractBeam[b]

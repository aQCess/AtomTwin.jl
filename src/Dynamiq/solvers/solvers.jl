# The six solver front-ends and the classical motion they share.
#
# `evolve!` dispatches on state type to `tdse`, `wfmc` or `qme`, each with a
# semiclassical twin that also advances atomic motion. The six step loops are
# written out rather than unified: profiling puts the dispatch a generic loop
# would remove below 1.2% of any run, which does not justify a type-parameterised
# abstraction in the hottest loop in the engine.

#------------------------------------------------------------------------------
# High-level evolve! front-ends
#------------------------------------------------------------------------------

"""
    evolve!(atoms, tspan; beams, kwargs...)

Pure classical motion: every atom is put in its ground level and the Newtonian
equations of motion are integrated by `newton`.
"""
function evolve!(atoms::Vector{<:NLevelAtom},
                 tspan::AbstractVector{Float64};
                 beams::Vector{<:AbstractBeam}=AbstractBeam[],
                 frozen = false,
                 kwargs...)

    for atom in atoms
        fill!(atom._P, 0.0)
        atom._P[1] = 1.0
    end

    newton(atoms, tspan; beams = beams, kwargs...)
end

"""
    evolve!((rho, atoms), tspan; fields, jumps, beams, frozen, kwargs...)

Evolve a density matrix over `tspan` by [`qme`](@ref) with frozen atoms, or
[`qme_semiclassical`](@ref) with classical trajectories.
"""
function evolve!(state::Tuple{Matrix{ComplexF64},Vector{<:NLevelAtom}},
                 tspan::AbstractVector{Float64};
                 fields::Vector{<:AbstractField} = AbstractField[],
                 jumps::Vector{Jump}              = Jump[],
                 beams::Vector{<:AbstractBeam}    = AbstractBeam[],
                 frozen::Bool                     = false,
                 rng = nothing,                   # unused: the master equation
                 kwargs...)                       # is deterministic
    ρ, atoms = state
    for j in jumps
        if isnothing(j.LdagL_diag)
            precompute!(j, Matrix)
        end
    end

    refresh_fields!(fields)
    L = Tuple{Base.RefValue{ComplexF64},Op}[(d._coeff, d.H) for d in fields]
    J = Tuple{Base.RefValue{ComplexF64},Op,Vector{Float64}}[
        (j._coeff, j.J, j.LdagL_diag) for j in jumps
    ]

    # No step-size warning here: the density-matrix solvers never take one
    # Taylor step of `dt`, they sub-divide it under `steptol` (`strang_substeps!`).
    # `play` freezes a run in which nothing can move (`_is_static`); a free atom
    # driven by plane waves has no beams yet still feels radiation pressure.
    if frozen
        qme(ρ, L, J, tspan; fields = fields, kwargs...)
    else
        qme_semiclassical(ρ, atoms, L, J, tspan; beams = beams, fields = fields, kwargs...)
    end
end

"""
    evolve!((psi, atoms), tspan; fields, jumps, beams, frozen, kwargs...)

Evolve a state vector over `tspan` by `tdse` when there are no jumps, or
one [`wfmc`](@ref) trajectory when there are -- each with a semiclassical twin
that also advances atomic motion.
"""
function evolve!(state::Tuple{Vector{ComplexF64},Vector{<:NLevelAtom}},
                 tspan::AbstractVector{Float64};
                 fields::Vector{<:AbstractField}  = AbstractField[],
                 jumps::Vector{Jump}              = Jump[],
                 beams::Vector{<:AbstractBeam}    = AbstractBeam[],
                 frozen::Bool                     = false,
                 rng = Random.Xoshiro(),
                 kwargs...)
    # Both caches: `Hnh` for the propagation, `LdagL_diag` for the decay rate whose
    # slope the jump-time solve uses (`_jump_rate` falls back to secant without it).
    for j in jumps
        isnothing(j.Hnh)        && precompute!(j, Vector)
        isnothing(j.LdagL_diag) && precompute!(j, Matrix)
    end

    psi, atoms = state
    refresh_fields!(fields)     # the stability check below reads the coefficients
    _dt_kw = get(kwargs, :dt, nothing)
    _dt_probe = _dt_kw !== nothing ? Float64(_dt_kw) :
                length(tspan) > 1 ? tspan[2] - tspan[1] : 0.0
    H = Tuple{Base.RefValue{ComplexF64},Op}[(d._coeff, d.H) for d in fields]
    warn_if_step_too_large(H, _dt_probe, get(kwargs, :integrator, Chebyshev()))

    if isempty(jumps)
        if frozen
            tdse(psi, H, tspan; beams = beams, fields = fields, kwargs...)
        else
            tdse_semiclassical(psi, atoms, H, tspan; beams = beams, fields = fields,
                               kwargs...)
        end
    else
        Hnh = Tuple{Base.RefValue{ComplexF64},Op}[(j._coeff, j.Hnh) for j in jumps]
        if frozen
            wfmc(psi, H, Hnh, jumps, tspan; fields = fields, beams = beams,
                 rng = rng, kwargs...)
        else
            wfmc_semiclassical(psi, atoms, H, Hnh, jumps, tspan; fields = fields,
                               beams = beams, rng = rng, kwargs...)
        end
    end
    return
end

#------------------------------------------------------------------------------
# Schrödinger evolution
#------------------------------------------------------------------------------

"""
    refresh_fields!(fields)

Evaluate every field at the current atom and beam state.

Called before an instruction's propagator plan is built, so the spectrum it
bounds is this instruction's. A field otherwise holds whatever its last `update!`
left -- the end of the previous instruction, or of the previous shot -- and a
`VdWInteraction` holds its bare `C6` until its first update. A plan built from
that is either invalid (the spectrum leaves its interval) or history-dependent
(shots with identical initial conditions differ at the propagator tolerance).
"""
function refresh_fields!(fields)
    for f in fields
        update!(f, 0)
    end
    return
end

"""
    write_detectors!(detectors, i, steps, downsample)

Record every detector, if step `i` falls on a downsample boundary.

Writes on each boundary AND on the final step, so the endpoint is recorded even
when `downsample` does not divide the step count. `PopulationDetector`s are
prepped first: they read a cached population vector the step does not otherwise
refresh.
"""
@inline function write_detectors!(detectors, i::Int, steps::Int, downsample::Int)
    (i % downsample == 0 || i == steps) || return
    i_out = i == steps ? cld(steps, downsample) : i ÷ downsample
    @inbounds for d in detectors
        d isa PopulationDetector && prep!(d)
        write!(d, i_out)
    end
    return
end

"""
    _step_of(tspan, dt) -> Float64

The solver's output step. `tspan` holds ABSOLUTE times and may hold a single
entry -- an instruction recording only its final state -- so the spacing cannot
always be recovered from it. `compile` always passes `dt`; the
`tspan[2] - tspan[1]` fallback serves direct callers.
"""
@inline function _step_of(tspan::AbstractVector{Float64}, dt)
    dt === nothing || return Float64(dt)
    length(tspan) ≥ 2 && return tspan[2] - tspan[1]
    length(tspan) == 1 &&
        throw(ArgumentError("single-sample tspan needs an explicit `dt`: the " *
                            "entry is an absolute time, not a step"))
    return 0.0
end

"""
    tdse(psi, H, tspan; kwargs...)

Schrödinger solver: evolves the state vector `psi` over the equidistant grid
`tspan` under the Hamiltonian terms `H`, with frozen atoms.
"""
function tdse(psi::Vector{ComplexF64},
              H::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
              tspan::AbstractVector{Float64};
              beams::Vector{<:AbstractBeam}     = AbstractBeam[],
              fields::Vector{<:AbstractField}   = AbstractField[],
              modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
              detectors::Vector{<:AbstractDetector} = AbstractDetector[],
              integrator::AbstractIntegrator     = Chebyshev(),
              tol::Float64                       = 1e-12,
              steptol::Float64                   = 1e-4,
              downsample::Int                    = 1,
              dt                                 = nothing)

    steps = length(tspan)
    dt    = _step_of(tspan, dt)
    # Once per instruction, from the fields as they stand now; `track_spectrum!`
    # below keeps it valid.
    refresh_fields!(fields)
    spec = spectral_spec(H)
    plan = plan_step(integrator, psi, dt, spec; tol = tol)

    has_modifiers = !isempty(modifiers)
    has_detectors = !isempty(detectors)
    refresh = !isempty(fields) && any(_moves_beam, modifiers)   # see `_moves_beam`

    @inbounds for i in 1:steps
        _resample!(modifiers, (i - 0.5) * dt, dt)
        if refresh
            for f in fields
                update!(f, i)
            end
        end
        # A modifier can move the spectrum within the instruction: a ramped or
        # moving beam shifts a frozen atom's levels.
        has_modifiers && track_spectrum!(plan, H; recenter = false)
        propagate!(integrator, psi, H, plan)
        has_detectors && write_detectors!(detectors, i, steps, downsample)
    end
end

"""
    tdse_semiclassical(psi, atoms, H, tspan; kwargs...)

Time-dependent Schrödinger solver with semiclassical atomic motion.

Quantum dynamics is driven by `H` while classical trajectories evolve under the
optical forces from `beams` and the radiation pressure of plane-wave drives
([`RadiationPressure`](@ref)); with planar drives each step is sub-divided so the
drives' couplings turn the state by at most `RAD_THETA` per sub-step. `tspan` is assumed
equidistant.
"""
function tdse_semiclassical(psi::Vector{ComplexF64},
                            atoms::Vector{A},
                            H::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
                            tspan::AbstractVector{Float64};
                            beams::Vector{<:AbstractBeam}      = AbstractBeam[],
                            fields::Vector{<:AbstractField}    = AbstractField[],
                            modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
                            detectors::Vector{<:AbstractDetector} = AbstractDetector[],
                            integrator::AbstractIntegrator      = Chebyshev(),
                            tol::Float64                        = 1e-12,
                            steptol::Float64                    = 1e-4,
                            downsample::Int                     = 1,
                            dt                                  = nothing) where {A}

    steps = length(tspan)
    dt    = _step_of(tspan, dt)
    refresh_fields!(fields)
    spec  = spectral_spec(H)
    has_fields    = !isempty(fields)
    has_detectors = !isempty(detectors)
    has_modifiers = !isempty(modifiers)

    # Plane-wave drives push the atom. The exact propagator takes one step per `dt`,
    # which would sample the Rabi-frequency population flow once; sub-divide so the
    # drives' couplings turn the state by at most `RAD_THETA` per sub-step (trapezoid error
    # ≲ 0.3 % on a π pulse). Without planar drives nothing changes.
    rp   = radiation_pressure(fields, atoms)
    nsub = rp === nothing ? 1 : _radiation_substeps(rp, H, dt, modifiers)
    h    = dt / nsub
    plan = plan_step(integrator, psi, h, spec; tol = tol)
    xbuf = [similar(a.x) for a in atoms]
    radiation_eval!(rp, psi, 1.0)   # F at t₀ for the first step's drift

    # Each step is velocity Verlet split around the quantum step, so that every
    # quantity is evaluated at a consistent time:
    #   1. drift:   update the position x₀ → x₁ using F_old, the force at t₀
    #   2. quantum: propagate with H(t_mid) -- beams at t_mid, atoms at (x₀ + x₁)/2
    #   3. kick:    compute F_new, the force at t₁ (position x₁, beams at t₁,
    #               populations after step 2), and update the velocity with
    #               (F_old + F_new)/2
    # This keeps the coupled atom-light evolution second order in dt.
    # Velocity Verlet consists of a drift (update x) and a kick (update v) with one force evaluation per step. 
    # Here the quantum step is inserted between the drift and kick, hence split velocity Verlet.
    @inbounds for i in 1:steps
        _drift_atoms!(atoms, psi, xbuf, beams, modifiers, i, dt, false)
        radiation_drift!(rp, dt)           # the radiation force at t₀ drifts the atoms too
        # The quantum step is the exponential midpoint rule: beams AND atoms at t_mid.
        _resample!(modifiers, (i - 0.5) * dt, dt)
        has_fields && _update_fields_at_midpoint!(fields, atoms, xbuf, i)
        # The atoms just moved, so the trap light shift moved with them.
        track_spectrum!(plan, H)
        if rp === nothing
            propagate!(integrator, psi, H, plan)
        else
            radiation_eval!(rp, psi, 1.0)
            t0 = (i - 1) * dt
            for q in 1:nsub
                if has_modifiers && nsub > 1
                    _resample!(modifiers, t0 + (q - 0.5) * h, h)
                    track_spectrum!(plan, H; recenter = false)
                    radiation_eval!(rp, psi, 1.0)  # the drives changed: restart the trapezoid
                end
                propagate!(integrator, psi, H, plan)
                radiation_step!(rp, psi, 1.0, h)
            end
        end
        _kick_atoms!(atoms, psi, beams, modifiers, i, dt, false)
        has_detectors && write_detectors!(detectors, i, steps, downsample)
    end
end

"""
    RAD_THETA

Rotation tolerated per sub-step when integrating the radiation force of a coherent
evolution. See [`tdse_semiclassical`](@ref).
"""
const RAD_THETA = 0.1

# Sub-steps per `dt` for the radiation impulse. The drives move population at the
# rate their couplings set: the off-diagonal Gershgorin radius of the driven rows.
# A detuning Δ makes that flow oscillate faster, at √(Ω² + Δ²), but with amplitude
# Ω²/(Ω² + Δ²), so the trapezoid error, amplitude × (rate·h)², is Ω²h² whatever Δ:
# the levels' energies do not enter. (The disc span did: the Zeeman spread of a
# driven manifold set h, 332 sub-steps per 25 ns for a 556 nm beam at 100 G, where
# the couplings need 2.) `peak` takes the drives at their nominal amplitude; a shaped
# envelope may exceed it, so every term an `AmplitudeModifier` drives is taken at
# its own peak.
function _radiation_substeps(rp, H, dt, modifiers)
    rows = unique!(sort!([k for d in rp.drives for (i, j, _) in d.H.forward for k in (i, j)]))
    peaks = _modifier_peaks(modifiers)
    saved = [(r, r[]) for r in keys(peaks)]
    for (r, v) in peaks
        r[] = v
    end
    _, rad = _gershgorin_discs(H, true)
    hw = maximum((rad[k] for k in rows); init = 0.0)
    for (r, v) in saved
        r[] = v
    end
    return max(1, ceil(Int, hw * dt / RAD_THETA))
end

# The largest-magnitude coefficient each `AmplitudeModifier` gives the Hamiltonian
# term it drives over the instruction, keyed by that term's coefficient `Ref`.
function _modifier_peaks(modifiers)
    peaks = IdDict{Base.RefValue{ComplexF64},ComplexF64}()
    for m in modifiers
        (m isa AmplitudeModifier && !isempty(m.vals)) || continue
        ref, geom = _modifier_term(m.field)
        ref === nothing && continue
        v = m.vals[argmax(abs.(m.vals))] * geom
        abs(v) > abs(get(peaks, ref, 0.0im)) && (peaks[ref] = v)
    end
    return peaks
end

_modifier_term(r::Base.RefValue{ComplexF64}) = (r, ComplexF64(1))
_modifier_term(e::Envelope) = (e.coeff, e.geom[])
_modifier_term(f) = hasproperty(f, :_coeff) ? (f._coeff, ComplexF64(1)) : (nothing, ComplexF64(1))

#------------------------------------------------------------------------------
# Classical updates (forces and Newton solver)
#------------------------------------------------------------------------------

"""
    force(atom, beams)

Total optical dipole force on `atom` at `atom.x`, as `(Fx, Fy, Fz)`.

Beams of the SAME wavelength are summed coherently in the complex vector field,
so interference is included and governed by the polarizations (two orthogonally
polarized beams do not interfere); different wavelengths add incoherently. Per
wavelength

    F = ½ (Σᵢ α[λ][i]·P[i]) Re(Σ_k E_k* ∇E_k)

with `α[λ][i]` the level-`i` polarizability at `λ` (standard convention,
U = −α|E|²/4 = −α I/(2c ε₀)), `P` the level populations and `E` the total complex
field (`|E|² = 2I/(c ε₀)`): F = −∇U. Where the tensor light shift mixes sublevels
the level sum is the full `Tr(α ρ)`, `+ Σ 2 Re(α_ij ρ_ji)` over the mixed pairs.
"""
function force(atom::A, beams::Vector{<:AbstractBeam}) where {A}
    Fx, Fy, Fz = 0.0, 0.0, 0.0
    isempty(beams) && return (Fx, Fy, Fz)
    x_pos = atom.x
    ws = _force_ws(length(beams))
    seen = ws.seen
    nseen = 0

    # One pass over wavelengths, not one per level: the field sum depends only on
    # the wavelength and position, and the level sum `Σᵢ α[λ][i]·P[i]` is a
    # scalar.
    @inbounds for b_ref in beams
        λ = getwavelength(b_ref)

        # Exact equality throughout, matching `atom.alpha`, which is a
        # `Dict{Float64,...}` keyed by wavelength. Deduplicating exactly while
        # summing with `isapprox` double-counts beams differing at round-off.
        dup = false
        for k in 1:nseen
            if seen[k] == λ
                dup = true
                break
            end
        end
        dup && continue
        nseen += 1
        seen[nseen] = λ

        # The vector field E_k and its gradient G[j,k] = ∂_j E_k, summed over the
        # beams at λ with their polarizations: what interferes is decided here.
        E1 = E2 = E3 = 0.0 + 0.0im
        G11 = G12 = G13 = 0.0 + 0.0im
        G21 = G22 = G23 = 0.0 + 0.0im
        G31 = G32 = G33 = 0.0 + 0.0im
        for b in beams
            if getwavelength(b) == λ
                # Fused for a GaussianBeam; separately otherwise (a tuple returned by
                # dynamic dispatch is boxed on Julia 1.11).
                e, dE = b isa GaussianBeam ? _efield_dEdr(b, x_pos) :
                                             (efield_scalar(b, x_pos), dEdr(b, x_pos))
                p1, p2, p3 = _pol3(b)::NTuple{3,ComplexF64}
                E1 += e * p1; E2 += e * p2; E3 += e * p3
                G11 += dE[1] * p1; G12 += dE[1] * p2; G13 += dE[1] * p3
                G21 += dE[2] * p1; G22 += dE[2] * p2; G23 += dE[2] * p3
                G31 += dE[3] * p1; G32 += dE[3] * p2; G33 += dE[3] * p3
            end
        end

        # Σᵢ α[λ][i]·P[i] -- the only level-dependent part. An atom with no
        # polarizability at λ (no model for its species) feels no force from it.
        αλ = get(atom.alpha, λ, nothing)
        αλ === nothing && continue
        c = 0.0
        for i in 1:atom.n
            c += αλ[i] * atom._P[i]
        end
        if !isempty(atom._cidx)
            αo = get(atom.alpha_off, λ, nothing)
            if αo !== nothing
                for p in eachindex(αo)
                    c += 2 * real(αo[p] * conj(atom._C[p]))
                end
            end
        end
        c *= 0.5                                   # F = −∇(−α|E|²/4) = ½α Re(Σ_k E_k*∇E_k)
        c == 0.0 && continue

        c1, c2, c3 = conj(E1), conj(E2), conj(E3)
        Fx += c * real(c1 * G11 + c2 * G12 + c3 * G13)
        Fy += c * real(c1 * G21 + c2 * G22 + c3 * G23)
        Fz += c * real(c1 * G31 + c2 * G32 + c3 * G33)
    end
    return Fx, Fy, Fz
end

# A beam's unit polarization as three scalars; x̂ for a beam type without one. One
# method per concrete type with a fixed return type: `beams` is a
# `Vector{AbstractBeam}`, and a generic `getproperty(b, :pol)` on an abstract `b`
# inferred as `Any` turned every accumulation in `force` into a boxed allocation
# (3.7 GiB per run of the sorting example).
@inline _pol3(b::Union{GaussianBeam, GeneralGaussianBeam, SuperGaussianBeam}) =
    @inbounds (b.pol[1], b.pol[2], b.pol[3])::NTuple{3,ComplexF64}
@inline _pol3(b::PlanarBeam) = b.pol
@inline _pol3(::AbstractBeam) = (1.0 + 0.0im, 0.0 + 0.0im, 0.0 + 0.0im)

"""
    fdrift!(dt, atom, beams)

The drift half of a velocity-Verlet step, `x ← x + v dt + (F_old/2m) dt²`,
priming `F_old` on the first step of an instruction. With [`fkick!`](@ref)
(`F_new ← F(x)`, `v ← v + ((F_old + F_new)/2m) dt`, `F_new` cached as the next
step's `F_old`) that is second order at exactly ONE force evaluation per step --
the cost of first-order symplectic Euler. Measured against symplectic Euler in a
Gaussian trap: order 1 → 2.000, position error ~1000x smaller, energy drift
~12000x smaller.

Split from [`fkick!`](@ref) so a semiclassical solver can run the quantum step
between the two halves. The force weights each level's α by its population, so
the kick's force at the step's end is computed from the populations after the
quantum step. `atom._Fvalid` guards the first step of an instruction, where no
previous force exists; `reset_force!` clears it.
"""
function fdrift!(dt::Float64, atom::A, beams::Vector{<:AbstractBeam}) where {A}
    @inbounds begin
        if !atom._Fvalid
            f0x, f0y, f0z = force(atom, beams)
            atom._F[1] = f0x; atom._F[2] = f0y; atom._F[3] = f0z
            atom._Fvalid = true
        end
        hdt2 = 0.5 * dt * dt / atom.m
        atom.x[1] = muladd(atom.v[1], dt, muladd(atom._F[1], hdt2, atom.x[1]))
        atom.x[2] = muladd(atom.v[2], dt, muladd(atom._F[2], hdt2, atom.x[2]))
        atom.x[3] = muladd(atom.v[3], dt, muladd(atom._F[3], hdt2, atom.x[3]))
    end
    return
end

"""
    fkick!(dt, atom, beams)

The kick half of a velocity-Verlet step (see [`fdrift!`](@ref)): one force evaluation `F_new` at the
current `x`, beams and populations, then `v ← v + ((F_old + F_new)/2m) dt`, and
`F_new` is carried forward as the next step's `F_old`. See [`fdrift!`](@ref).
"""
function fkick!(dt::Float64, atom::A, beams::Vector{<:AbstractBeam}) where {A}
    half = 0.5 * dt / atom.m
    Fx, Fy, Fz = force(atom, beams)
    @inbounds begin
        atom.v[1] = muladd(atom._F[1] + Fx, half, atom.v[1])
        atom.v[2] = muladd(atom._F[2] + Fy, half, atom.v[2])
        atom.v[3] = muladd(atom._F[3] + Fz, half, atom.v[3])
        atom._F[1] = Fx; atom._F[2] = Fy; atom._F[3] = Fz
    end
    return
end

# Velocity Verlet for all atoms, split into a drift (`_drift_atoms!`) and a kick
# (`_kick_atoms!`).
#
# All solvers that move atoms use these two functions. `newton` calls them one
# after the other. The semiclassical solvers (`tdse_semiclassical`,
# `wfmc_semiclassical`, `qme_semiclassical`) run the quantum step in between.
#
# `state` is the quantum state used to refresh the populations before a force is
# computed: ψ, ρ, or `nothing` for `newton`, which has no quantum state and keeps
# the populations fixed.
#
# Drift each atom with F_old, the force at the step's start; `xbuf` receives the
# start positions. F_old is normally the F_new cached by the previous step's
# kick. On the first step of an instruction there is none, so it is computed
# here: the beams are set to t₀ and the populations refreshed, then `fdrift!`
# computes F_old. The beams are set once, before the per-atom loop, because all
# atoms share them and the loop may run on several threads.
function _drift_atoms!(atoms, state, xbuf, beams, modifiers, i::Int, dt::Float64,
                       parallel::Bool)
    if any(a -> !a._Fvalid, atoms)
        _sample_at!(modifiers, (i - 1) * dt)
        for atom in atoms
            updatepop!(atom, state)
        end
    end
    if parallel
        @batch for k in eachindex(atoms)
            copyto!(xbuf[k], atoms[k].x)
            fdrift!(dt, atoms[k], beams)
        end
    else
        for k in eachindex(atoms)
            copyto!(xbuf[k], atoms[k].x)
            fdrift!(dt, atoms[k], beams)
        end
    end
    return
end

# Kick each atom with F_new, the force at the step's end.
#
# F_new is computed with everything at t₁: the atoms at x₁, the beams at t₁,
# and the populations at t₁. The populations matter because the dipole force
# weights each level's polarizability by its population; in the semiclassical
# solvers they are read after the quantum step.
#
# F_new is then cached as the next step's F_old.
function _kick_atoms!(atoms, state, beams, modifiers, i::Int, dt::Float64,
                      parallel::Bool)
    _sample_at!(modifiers, i * dt)
    if parallel
        @batch for atom in atoms
            updatepop!(atom, state)
            fkick!(dt, atom, beams)
        end
    else
        for atom in atoms
            updatepop!(atom, state)
            fkick!(dt, atom, beams)
        end
    end
    return
end

"""
    reset_force!(atom)

Invalidate the cached velocity-Verlet force. Call whenever `atom.x` moves outside
the integrator -- a new instruction, a repositioned tweezer -- so the next
[`fdrift!`](@ref) re-primes `F_old` at the current position.
"""
reset_force!(atom) = (atom._Fvalid = false; nothing)

"""
    newton(atoms, tspan; beams, modifiers, detectors, downsample, dt)

Purely classical motion of `atoms` over the equidistant grid `tspan`. The force
sweep is parallelised with `@batch` when `length(atoms) > 2`. `dt` is the step,
as for the quantum solvers (`_step_of`): a one-sample `tspan` needs it.
"""
function newton(atoms::Vector{A},
                tspan::AbstractVector{Float64};
                beams::Vector{<:AbstractBeam}     = AbstractBeam[],
                modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
                detectors::Vector{<:AbstractDetector} = AbstractDetector[],
                downsample::Int                   = 1,
                dt                                = nothing,
                kwargs...) where {A}

    steps = length(tspan)
    dt    = _step_of(tspan, dt)

    # Measured on the force sweep at 10 threads: @batch is 1.28x at N=4,
    # 2.8x at 16, 4.7x at 42, 5.9x at 256, and loses only at N=2 (0.80x). So the
    # crossover is just above 2. `qme_semiclassical` uses the same threshold.
    parallel = length(atoms) > 2
    has_detectors = !isempty(detectors)

    xbuf = [similar(a.x) for a in atoms]

    # Velocity Verlet with time-dependent beams, using the same drift/kick helpers
    # as the semiclassical solvers: the drift uses F_old (beams at t₀), the kick
    # computes F_new with the beams at t₁. There is no quantum state (`nothing`),
    # so the populations stay fixed and nothing runs between the two halves.
    @inbounds for i in 1:steps
        _drift_atoms!(atoms, nothing, xbuf, beams, modifiers, i, dt, parallel)
        _kick_atoms!(atoms, nothing, beams, modifiers, i, dt, parallel)
        has_detectors && write_detectors!(detectors, i, steps, downsample)
    end
end

"""
    wfmc(psi, H, Hnh, jumps, tspan; kwargs...)

Wavefunction Monte Carlo solver: one trajectory of `psi` over the equidistant
grid `tspan`.

`H` holds the Hermitian terms and `Hnh` the anti-Hermitian ones that make up the
effective Hamiltonian; `jumps` are applied stochastically, each at the time its
norm threshold is crossed ([`mcwf_advance!`](@ref)). Like [`tdse`](@ref), one
Chebyshev step per sample for a constant Hamiltonian; a time-dependent drive is
read at each step's midpoint.
"""
function wfmc(psi::Vector{ComplexF64},
              H::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
              Hnh::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
              jumps::Vector{Jump},
              tspan::AbstractVector{Float64};
              beams::Vector{<:AbstractBeam}          = AbstractBeam[],
              fields::Vector{<:AbstractField}        = AbstractField[],
              modifiers::Vector{<:AbstractModifier}   = AbstractModifier[],
              detectors::Vector{<:AbstractDetector}   = AbstractDetector[],
              integrator::AbstractIntegrator               = Chebyshev(),
              tol::Float64                             = 1e-12,
              steptol::Float64                   = 1e-4,
              downsample::Int                          = 1,
              dt                                       = nothing,
              _q1::Vector{ComplexF64}                  = copy(psi),
              _q2::Vector{ComplexF64}                  = copy(psi),
              rng = Random.Xoshiro())

    _require_chebyshev(integrator)
    steps = length(tspan)
    dt    = _step_of(tspan, dt)

    _prob = Weights(zeros(length(jumps)))

    has_modifiers  = !isempty(modifiers)
    has_fields     = !isempty(fields)
    # PhotoDetectors are written when their bound jump fires, not every step.
    photo_detectors = PhotoDetector[d for d in detectors if d isa PhotoDetector]
    state_detectors = [d for d in detectors if !(d isa PhotoDetector)]
    has_detectors  = !isempty(state_detectors)

    # The step propagates the NON-HERMITIAN `H_eff = H - (i/2)Σγ L†L`, which is
    # `H` and `Hnh` summed. Chebyshev handles it -- the expansion is valid over the
    # complex plane. Built once, not per step: `vcat` in the loop would allocate.
    Heff_terms = vcat(H, Hnh)
    refresh_fields!(fields)
    spec = spectral_spec(Heff_terms)
    # Exact for a Hermitian H at any step, the expansion is not for H_eff: off the
    # real axis its terms grow with the degree and past the bound of
    # `propagator_theta` the truncated series diverges -- silently, as the jump
    # test renormalises the state. So the output step is sub-divided to the step
    # the bound allows (`suggested_dt`), as the density-matrix solver sub-divides
    # to its tolerance; jump times stay exact, on each sub-step's dense output.
    nsub, h, plan = _nonhermitian_split(plan_step(integrator, psi, dt, spec; tol = tol),
                                        1, 1, spec.Iradius, dt, integrator)
    D    = ChebyshevDense(length(psi))
    refresh = has_fields && any(_moves_beam, modifiers)   # frozen atoms: only a moved beam changes a field

    @inbounds for i in 1:steps
        _resample!(modifiers, (i - 0.5) * dt, dt)
        if refresh
            for f in fields
                update!(f, i)
            end
        end
        if has_modifiers
            track_spectrum!(plan, Heff_terms; recenter = false)
            nsub, h, plan = _nonhermitian_split(plan, nsub, 1, spec.Iradius, dt, integrator)
        end
        for q in 1:nsub
            mcwf_advance!(psi, Heff_terms, plan, D, h, jumps, photo_detectors, i, steps,
                          downsample, _prob, _q1, _q2, rng)
        end
        has_detectors && write_detectors!(state_detectors, i, steps, downsample)
    end
end

# Sub-steps per output step for the non-Hermitian MCWF propagation, and the plan
# for one: the largest step `propagator_theta` allows for the operator's
# anti-Hermitian radius, measured against the half-width the Chebyshev plan
# expands over. That width is centred: an energy common to every level (a trap's
# light shift) is a global phase and costs no sub-step, where the norm `‖H‖`
# counted it. The plan widens with the spectrum (a moving atom, a shaped
# detuning), so the solvers call this again after `track_spectrum!`; the count
# only grows, and at least `nmin` (the radiation trapezoid's resolution).
function _nonhermitian_split(plan::ChebyshevPlan, nsub::Int, nmin::Int, Iradius::Float64,
                             dt::Float64, integrator)
    ΔE = plan.ΔE
    θ  = ΔE <= 0 ? Inf : propagator_theta(integrator, plan.tol, taylor_order(integrator),
                                          SpectralSpec(-ΔE, ΔE, Iradius))
    n  = max(nmin, ceil(Int, dt * ΔE / θ))
    n <= nsub && plan.dt == dt / nsub && return nsub, plan.dt, plan
    h  = dt / n
    return n, h, ChebyshevPlan(h, plan.Ē - ΔE, plan.Ē + ΔE, plan.tol, plan.ws)
end

# Does the modifier move or re-amplify a beam? In a frozen run that is the only
# way a position-dependent field changes within an instruction.
_moves_beam(m) = m isa PositionModifier || m isa MoveModifier || m isa SetPositionModifier ||
                 (hasproperty(m, :field) && getproperty(m, :field) isa AbstractBeam)

# Exact jump times need the step's dense output, which only the Chebyshev
# propagator provides.
_require_chebyshev(::Chebyshev) = nothing
_require_chebyshev(i) = throw(ArgumentError(
    "the wavefunction Monte Carlo solver needs the Chebyshev integrator (it places " *
    "each quantum jump on the step's dense output); got $(typeof(i))"))


"""
    updatepop!(atom, psi)

Refresh the level populations `atom._P` from the many-body state vector `psi`,
using the precomputed index lists `atom._pidx`, and the reduced coherences `atom._C`
of the level pairs the tensor light shift mixes.
"""
function updatepop!(atom::AbstractAtom, psi::Vector{ComplexF64})
    for lvl in 1:atom.n
        a = 0.0
        for j in atom._pidx[lvl]
            a += abs2(psi[j])
        end
        atom._P[lvl] = a
    end
    @inbounds for p in eachindex(atom._cidx)
        c = zero(ComplexF64)
        for (x, y) in atom._cidx[p]
            c = muladd(psi[x], conj(psi[y]), c)
        end
        atom._C[p] = c
    end
end

"""
    updatepop!(atom, rho)

Density-matrix form: the level populations are the diagonal of `rho` summed over
the same index lists.
"""
function updatepop!(atom::AbstractAtom, rho::Matrix{ComplexF64})
    for lvl in 1:atom.n
        a = 0.0
        for j in atom._pidx[lvl]
            a += real(rho[j, j])
        end
        atom._P[lvl] = a
    end
    @inbounds for p in eachindex(atom._cidx)
        c = zero(ComplexF64)
        for (x, y) in atom._cidx[p]
            c += rho[x, y]
        end
        atom._C[p] = c
    end
end

"""
    updatepop!(atom, nothing)

Method for runs without a quantum state (`newton`). It does nothing: the
populations stay at their initial values (every atom in its ground level, set by
`evolve!`), and the dipole force uses them as they are. It exists so that
`newton` can share `_drift_atoms!` and `_kick_atoms!` with the semiclassical
solvers, which refresh the populations from ψ or ρ before computing a force.
"""
updatepop!(::AbstractAtom, ::Nothing) = nothing

"""
    wfmc_semiclassical(psi, atoms, H, Hnh, jumps, tspan; kwargs...)

[`wfmc`](@ref) with semiclassical atomic motion: each step also advances the atoms
by velocity Verlet ([`fdrift!`](@ref), [`fkick!`](@ref)), and each sub-step applies the radiation pressure of the
plane-wave drives ([`RadiationPressure`](@ref)).
"""
function wfmc_semiclassical(psi::Vector{ComplexF64},
                            atoms::Vector{A},
                            H::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
                            Hnh::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
                            jumps::Vector{Jump},
                            tspan::AbstractVector{Float64};
                            beams::Vector{<:AbstractBeam}        = AbstractBeam[],
                            modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
                            fields::Vector{<:AbstractField}       = AbstractField[],
                            detectors::Vector{<:AbstractDetector} = AbstractDetector[],
                            integrator::AbstractIntegrator             = Chebyshev(),
                            tol::Float64                           = 1e-12,
                            steptol::Float64                    = 1e-4,
                            downsample::Int                        = 1,
                            dt                                     = nothing,
                            _q1::Vector{ComplexF64}                = copy(psi),
                            _q2::Vector{ComplexF64}                = copy(psi),
                            rng = Random.Xoshiro()) where {A}

    _require_chebyshev(integrator)
    steps = length(tspan)
    dt    = _step_of(tspan, dt)

    _prob = Weights(zeros(length(jumps)))

    # PhotoDetectors are written on jump firing, not in the per-step sweep.
    photo_detectors = PhotoDetector[d for d in detectors if d isa PhotoDetector]
    state_detectors = [d for d in detectors if !(d isa PhotoDetector)]
    has_modifiers   = !isempty(modifiers)
    has_fields      = !isempty(fields)
    has_detectors   = !isempty(state_detectors)

    Heff_terms = vcat(H, Hnh)          # see `wfmc`
    refresh_fields!(fields)
    spec = spectral_spec(Heff_terms)
    rp   = radiation_pressure(fields, atoms; conditional = true)   # `nothing` without planar drives
    # The radiation impulse is a trapezoid over each stretch of evolution, so a
    # coherent drive needs the same resolution as in `tdse_semiclassical`: 0.1 rad
    # of the driven states' rotation. Jumps need none (see `mcwf_advance!`). The
    # non-Hermitian expansion needs its own bound, as in `wfmc`.
    nrad = rp === nothing ? 1 : _radiation_substeps(rp, H, dt, modifiers)
    nsub, h, plan = _nonhermitian_split(plan_step(integrator, psi, dt, spec; tol = tol),
                                        1, nrad, spec.Iradius, dt, integrator)
    D    = ChebyshevDense(length(psi))
    radiation_resume!(rp, psi)
    xbuf = [similar(a.x) for a in atoms]

    # Velocity Verlet split around the quantum step, as in `tdse_semiclassical`.
    @inbounds for i in 1:steps
        _drift_atoms!(atoms, psi, xbuf, beams, modifiers, i, dt, false)
        radiation_drift!(rp, dt)           # the radiation force at t₀ drifts the atoms too
        _resample!(modifiers, (i - 0.5) * dt, dt)
        has_fields && _update_fields_at_midpoint!(fields, atoms, xbuf, i)
        # The atoms just moved, so the trap light shift moved with them. Hoisted
        # out of the sub-step loop: only the drives vary inside it, and those are
        # tracked there when there are modifiers.
        track_spectrum!(plan, Heff_terms)
        nsub, h, plan = _nonhermitian_split(plan, nsub, nrad, spec.Iradius, dt, integrator)
        # The plane-wave phases moved with the atoms too.
        radiation_eval!(rp, psi, 1.0)
        t0 = (i - 1) * dt
        for q in 1:nsub
            # Drives are read at each sub-step's own midpoint, not frozen across
            # the sampling step -- see `strang_substeps!` for why.
            if has_modifiers && nsub > 1
                _resample!(modifiers, t0 + (q - 0.5) * h, h)
                track_spectrum!(plan, Heff_terms; recenter = false)
                radiation_eval!(rp, psi, 1.0)      # the drives changed: restart the trapezoid
            end
            mcwf_advance!(psi, Heff_terms, plan, D, h, jumps, photo_detectors, i, steps,
                          downsample, _prob, _q1, _q2, rng; rp = rp)
        end
        # `mcwf_advance!` leaves ψ normalised.
        _kick_atoms!(atoms, psi, beams, modifiers, i, dt, false)
        has_detectors && write_detectors!(state_detectors, i, steps, downsample)
    end
end

"""
    qme(rho, L, J, tspan; kwargs...)

Quantum master equation solver: evolves the density matrix `rho` over the
equidistant grid `tspan` with frozen atoms.

`L` holds the Hamiltonian terms `(coeff, Op)` and `J` the jump data
`(coeff, L_op, LdagL_diag)`. Each user step is divided adaptively by
[`strang_substeps!`](@ref) to meet `steptol`.
"""
function qme(rho::Matrix{ComplexF64},
             L::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
             J::Vector{Tuple{Base.RefValue{ComplexF64},Op,Vector{Float64}}},
             tspan::AbstractVector{Float64};
             beams::Vector{<:AbstractBeam}        = AbstractBeam[],
             fields::Vector{<:AbstractField}      = AbstractField[],
             modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
             detectors::Vector{<:AbstractDetector} = AbstractDetector[],
             integrator::AbstractIntegrator             = Chebyshev(),
             tol::Float64                           = 1e-12,
             steptol::Float64                       = 1e-4,
             downsample::Int                        = 1,
             dt                                     = nothing,
             _q1::Matrix{ComplexF64}                = copy(rho),
             _q2::Matrix{ComplexF64}                = copy(rho))

    steps = length(tspan)
    dt    = _step_of(tspan, dt)
    has_detectors  = !isempty(detectors)
    refresh = !isempty(fields) && any(_moves_beam, modifiers)   # see `_moves_beam`

    # The integration step adapts within `dt`; `dt` itself stays the control and
    # output grid, so modifiers and detectors fire exactly where compiled.
    ctl = strang_control(size(rho, 1))
    strang_reset!(ctl)

    @inbounds for i in 1:steps
        _resample!(modifiers, (i - 0.5) * dt, dt)
        if refresh
            for f in fields
                update!(f, i)
            end
        end
        strang_substeps!(dt, rho, L, J, steptol, ctl, _q1, _q2,
                         taylor_order(integrator), modifiers, (i - 1) * dt)
        has_detectors && write_detectors!(detectors, i, steps, downsample)
    end
end

"""
    qme_semiclassical(rho, atoms, L, J, tspan; kwargs...)

[`qme`](@ref) with semiclassical atomic motion: each step also advances the atoms
by velocity Verlet split around the quantum step ([`fdrift!`](@ref) before,
[`fkick!`](@ref) after), in parallel when `length(atoms) > 2`, and applies the
mean radiation pressure of the plane-wave drives ([`RadiationPressure`](@ref)).
"""
function qme_semiclassical(rho::Matrix{ComplexF64},
                           atoms::Vector{A},
                           L::Vector{Tuple{Base.RefValue{ComplexF64},Op}},
                           J::Vector{Tuple{Base.RefValue{ComplexF64},Op,Vector{Float64}}},
                           tspan::AbstractVector{Float64};
                           beams::Vector{<:AbstractBeam}        = AbstractBeam[],
                           fields::Vector{<:AbstractField}      = AbstractField[],
                           modifiers::Vector{<:AbstractModifier} = AbstractModifier[],
                           detectors::Vector{<:AbstractDetector} = AbstractDetector[],
                           integrator::AbstractIntegrator             = Chebyshev(),
                           tol::Float64                           = 1e-12,
                           steptol::Float64                       = 1e-4,
                           downsample::Int                        = 1,
                           dt                                     = nothing,
                           _q1::Matrix{ComplexF64}                = copy(rho),
                           _q2::Matrix{ComplexF64}                = copy(rho)) where {A}

    steps = length(tspan)
    dt    = _step_of(tspan, dt)

    parallel      = length(atoms) > 2     # see `newton` for the measurement
    has_fields    = !isempty(fields)
    has_detectors = !isempty(detectors)
    # The ensemble-mean radiation force of the planar drives, integrated over the
    # controller's accepted sub-step pairs (see `RadiationPressure`).
    rp            = radiation_pressure(fields, atoms)

    ctl = strang_control(size(rho, 1))    # see `qme`
    strang_reset!(ctl)

    xbuf = [similar(a.x) for a in atoms]
    radiation_eval!(rp, rho, 1 / real(tr(rho)))   # F at t₀ for the first step's drift

    # Velocity Verlet split around the quantum step, as in `tdse_semiclassical`.
    # The dipole force weights each level's polarizability by its population, so
    # the kick refreshes `_P` from ρ after the step, as `tdse`/`wfmc` do from ψ.
    @inbounds for i in 1:steps
        _drift_atoms!(atoms, rho, xbuf, beams, modifiers, i, dt, parallel)
        radiation_drift!(rp, dt)           # the radiation force at t₀ drifts the atoms too
        _resample!(modifiers, (i - 0.5) * dt, dt)
        has_fields && _update_fields_at_midpoint!(fields, atoms, xbuf, i)
        radiation_begin!(rp, rho)
        strang_substeps!(dt, rho, L, J, steptol, ctl, _q1, _q2,
                         taylor_order(integrator), modifiers, (i - 1) * dt, rp)
        radiation_commit!(rp)
        _kick_atoms!(atoms, rho, beams, modifiers, i, dt, parallel)
        has_detectors && write_detectors!(detectors, i, steps, downsample)
    end
end

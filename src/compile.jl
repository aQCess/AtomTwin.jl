"""
Compile high-level instructions into low-level Dynamiq modifiers for simulation.
"""

"""
    BUILTIN_SWEEPS

Dictionary of built-in sweep profiles for motion instructions.

Supported keys:

- `:linear`    – linear sweep `s ↦ s`
- `:min_jerk`  – minimum-jerk profile `10s^3 - 15s^4 + 6s^5`
- `:cosine`    – smooth cosine-based profile
"""
const BUILTIN_SWEEPS = Dict{Symbol, Function}(
    :linear    => s -> s,
    :min_jerk  => s -> 10*s^3 - 15*s^4 + 6*s^5,
    :cosine    => s -> 1 - cos(π/2*s)^2,
    # Add more here if desired
)

#-----------------------------------------------------------------------------
# Generic motion and ramp helpers
#-----------------------------------------------------------------------------

"""
    move(atoms, beams, displacement, duration, sweep, dt) -> (moves, nsteps)

Helper to create a scheduled displacement for `beams`.

Arguments:

- `atoms`: atom collection (used by modifiers if needed)
- `beams`: collection of beam objects to move
- `displacement`: 3-vector total displacement
- `duration`: total time for the move (seconds)
- `sweep`: motion profile, either a built-in symbol (`:linear`, `:min_jerk`, `:cosine`)
  or a custom function `s -> f(s)` mapping `[0,1] → [0,1]`
- `dt`: time step (seconds)

Returns a tuple `(moves, nsteps)` where `moves` is a vector of `MoveModifier`
objects and `nsteps` is the number of steps for the move segment.
"""
function move(atoms, beams, displacement, duration, sweep, dt)
    duration == 0.0 && return (MoveModifier[], 0)

    # Resolve user input:
    if sweep isa Symbol && haskey(BUILTIN_SWEEPS, sweep)
        schedule = BUILTIN_SWEEPS[sweep]
    elseif sweep isa Function
        if abs(sweep(0.0)) > 1e-10 || abs(sweep(1.0) - 1.0) > 1e-10
            @warn "Custom sweep function should map 0 → 0 and 1 → 1. Got f(0)=$(sweep(0.0)), f(1)=$(sweep(1.0))"
        end
        schedule = sweep
    else
        error("sweep must be a built-in Symbol ($(collect(keys(BUILTIN_SWEEPS))) ) or a function s->f(s)")
    end

    # The modifier needs only the span, and it must be the exact duration: a
    # grid `0:dt:duration` loses its endpoint to rounding for some `dt`, which
    # finished the move a step early -- a first-order timing error. The step
    # count follows `stepgrid`, as for every other timed instruction.
    nsteps, _ = stepgrid(duration, dt)
    moves = MoveModifier[MoveModifier(beam, displacement, [0.0, duration]; schedule = schedule)
                         for beam in beams]
    return moves, nsteps
end


"""
    ramp(beams, amplitudes_final, ramp_time, dt) -> (ramps, nsteps)

Linearly ramp each beam in `beams` from the amplitude it has when the ramp
starts to the corresponding value in `amplitudes_final` over `ramp_time`.

Returns `(ramps, nsteps)`, where `ramps` is a vector of `RampModifier` and
`nsteps` is the number of time steps.
"""
function ramp(beams, amplitudes_final, ramp_time, dt)
    nsteps, _ = stepgrid(ramp_time, dt)   # as `move`: not a rounding-prone range
    ramps = Dynamiq.RampModifier[Dynamiq.RampModifier(beam, amp_final, ramp_time)
                                 for (beam, amp_final) in zip(beams, amplitudes_final)]
    return ramps, nsteps
end

#-----------------------------------------------------------------------------
# Lowering: common contract
#-----------------------------------------------------------------------------

"""
    lower(atoms, inst, dt; resolve_target = identity) -> (modifiers, boundary_modifiers, n_steps)

Lower an inert instruction spec `inst` into concrete modifiers and a step count.

- `modifiers`: `Vector{AbstractModifier}` — passed to `evolve!`, called every solver timestep
- `boundary_modifiers`: `Vector{AbstractBoundaryModifier}` — called once before/after `evolve!`
- `n_steps`: number of solver timesteps for this instruction

`begin_instruction!(m)` fires on each boundary modifier before `evolve!`;
`end_instruction!(m)` fires after. This keeps coupling set/reset out of the inner loop.
"""
function lower(atoms, inst, dt; resolve_target = identity)
    throw(ArgumentError(
        "No lowering for instruction type $(typeof(inst)). " *
        "Supported types: Wait, Pulse, On, Off, Parallel, MoveRow, MoveCol, " *
        "RampRow, RampCol, AmplRow, AmplCol, FreqRow, FreqCol."
    ))
end

# The name this had before 0.2.3; `compile` is the System-level entry point.
compile(atoms::AbstractVector, inst::AbstractInstruction, dt; kwargs...) = lower(atoms, inst, dt; kwargs...)

const _NO_BMODS = AbstractBoundaryModifier[]

#-----------------------------------------------------------------------------
# Compile: motion and waits
#-----------------------------------------------------------------------------

"""
    stepgrid(duration, dt, downsample = 1) -> (tsteps, dt_exact)

Resolve an instruction's duration and requested step into a step COUNT and the
exact step that realises it: `tsteps = round(duration/dt)`, `dt_exact = duration
/ tsteps`.

**The duration is physical; `dt` is not.** A pulse length is a property of the
protocol the user is modelling, while `dt` is a discretisation knob they chose
approximately. So when the two are incompatible, `dt` gives way — never the
duration.

Computing `tsteps` from `dt` and letting the realised duration be `tsteps*dt`
runs the instruction for the wrong length of time whenever `dt` does not divide
it. The discrepancy is under one step
(~0.05% of a typical duration) but on a driven transition that is a ~1e-3
population error — and, because it depends on how nearly `dt` divides `duration`,
it made accuracy **non-monotonic in `dt`**, so a smaller step could be far worse
than a larger one.

Adjusting `dt` instead perturbs it by less than one part in `tsteps`, which is
immaterial — it was an approximate choice to begin with.

**`downsample` applies the same rule.** Detectors record every `downsample`-th
step, so unless `downsample` divides `tsteps` the last group is partial: its
sample sits closer to its predecessor than the rest, leaving `out.times`
non-uniform in exactly one interval — a grid that *looks* uniform and quietly
breaks `diff(t)`, FFTs and trapezoid integration at the boundary.

So `tsteps` is rounded **up** to the next multiple of `downsample`. That makes
`dt` smaller, never larger, so accuracy is equal or better, and it costs at most
`downsample - 1` extra steps (nothing at all for `downsample = 1`). The output
grid is then uniform by construction rather than uniform-if-it-happens-to-divide.

At least one output sample is always produced: a `downsample` larger than the
instruction's step count would otherwise round `tsteps` up to a full
`downsample`, inflating the run — so in that case the instruction is given
exactly one downsampled sample, at its final step.

**`samples`: a staircase's bin edges fall on steps.** A `:constant` envelope of
`samples` values jumps at `k·duration/samples`. A step straddling a jump is
first order in its sub-step, so the density-matrix controller refines it until
the jump is resolved — measured at 3.5–14 sub-step pairs per step, against 1 on
an aligned grid. `tsteps` is rounded up to a multiple of `samples` (with
`downsample`, of both), so each step reads one held value.
"""
function stepgrid(duration::Real, dt::Real, downsample::Integer = 1; samples::Integer = 1)
    duration < 0 && throw(ArgumentError("duration must be non-negative, got $duration"))
    duration == 0 && return (0, float(dt))
    tsteps = max(1, round(Int, duration / dt))
    samples > 1 && (tsteps = cld(tsteps, samples) * samples)
    if downsample > 1
        # Round up to a whole number of downsample groups, but never inflate a
        # short instruction to a full group it did not ask for.
        m = lcm(downsample, samples)
        tsteps = tsteps <= downsample ? tsteps : cld(tsteps, m) * m
    end
    return (tsteps, duration / tsteps)
end

# Sample count of an instruction's `:constant` envelope (1 if it has none): the
# step grid is aligned to its bin edges (see `stepgrid`). A `Parallel` aligns to
# its parts that span it; a shorter part keeps its own edges.
_staircase_samples(inst) = 1
_staircase_samples(p::Pulse) =
    !isempty(p.amplitudes) && _interp_kind(p.interp) === :constant ? length(p.amplitudes) : 1
function _staircase_samples(p::Parallel)
    T = instruction_duration(p)
    mapreduce(q -> instruction_duration(q) == T ? _staircase_samples(q) : 1, lcm, p.parts; init = 1)
end

"""
    lower(atoms, inst::MoveRow, dt; resolve_target = identity)

Lower a `MoveRow` instruction into position modifiers that move tweezers
in the specified rows along `y` according to the chosen sweep profile.
"""
function lower(atoms, inst::MoveRow, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    Δy = ta.dy * inst.delta
    displacement = [0.0, Δy, 0.0]
    mods, n = move(atoms, tweezers_in_row(ta, inst.rows), displacement, inst.duration, inst.sweep, dt)
    return mods, _NO_BMODS, n
end

"""
    lower(atoms, inst::MoveCol, dt; resolve_target = identity)

Lower a `MoveCol` instruction into position modifiers that move tweezers
in the specified columns along `x` according to the chosen sweep profile.
"""
function lower(atoms, inst::MoveCol, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    Δx = ta.dx * inst.delta
    displacement = [Δx, 0.0, 0.0]
    mods, n = move(atoms, tweezers_in_col(ta, inst.cols), displacement, inst.duration, inst.sweep, dt)
    return mods, _NO_BMODS, n
end

"""
    lower(atoms, inst::Wait, dt; resolve_target = identity)

Lower a `Wait` instruction into an idle time segment. No modifiers are
produced.
"""
function lower(atoms, inst::Wait, dt; resolve_target=identity)
    tsteps, _ = stepgrid(inst.duration, dt)
    return AbstractModifier[], _NO_BMODS, tsteps
end

#-----------------------------------------------------------------------------
# Compile: ramps and single-step amplitude/frequency changes
#-----------------------------------------------------------------------------

"""
    lower(atoms, inst::RampRow, dt; resolve_target = identity)

Lower a `RampRow` instruction into amplitude modifiers that linearly ramp
the amplitudes of tweezers in the selected columns over `inst.ramp_time`.
"""
function lower(atoms, inst::RampRow, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    targets = _line_targets(inst.final_amplitude, inst.rows)
    beams, finals = AbstractBeam[], Float64[]
    for (row, a) in zip(inst.rows, targets)
        ta.row_amplitudes[row] = a          # keep AmplRow/AmplCol's bookkeeping current
        for col in eachindex(ta.col_amplitudes)
            push!(beams, ta[row, col])
            push!(finals, a * ta.col_amplitudes[col])
        end
    end
    mods, n = ramp(beams, finals, inst.ramp_time, dt)
    return mods, _NO_BMODS, n
end

# One ramp target per row (or column), as `RampRow`/`RampCol` document it. The
# beam at (row, col) then ramps to `row target × column amplitude`: the same
# factorisation `AmplRow`/`AmplCol` apply.
function _line_targets(final, lines)
    final isa Number && return fill(Float64(final), length(lines))
    length(final) == length(lines) || throw(ArgumentError(
        "final_amplitude has $(length(final)) entries for $(length(lines)) " *
        "rows/columns: give one per row/column, or a scalar"))
    return collect(Float64, final)
end

"""
    lower(atoms, inst::RampCol, dt; resolve_target = identity)

Lower a `RampCol` instruction into amplitude modifiers that linearly ramp
the amplitudes of tweezers in the selected columns over `inst.ramp_time`.
"""
function lower(atoms, inst::RampCol, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    targets = _line_targets(inst.final_amplitude, inst.cols)
    beams, finals = AbstractBeam[], Float64[]
    for (col, a) in zip(inst.cols, targets)
        ta.col_amplitudes[col] = a          # keep AmplRow/AmplCol's bookkeeping current
        for row in eachindex(ta.row_amplitudes)
            push!(beams, ta[row, col])
            push!(finals, ta.row_amplitudes[row] * a)
        end
    end
    mods, n = ramp(beams, finals, inst.ramp_time, dt)
    return mods, _NO_BMODS, n
end

"""
    lower(atoms, inst::AmplCol, dt; resolve_target = identity)

Lower an `AmplCol` instruction into boundary modifiers that set the amplitude of
every tweezer in the column at the instruction's start, enforcing row–column
factorization. Takes no time.
"""
function lower(atoms, inst::AmplCol, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    ta.col_amplitudes[inst.col] = inst.ampl
    col = inst.col
    bmods = AbstractBoundaryModifier[
        SetModifier(ta[row, col], ComplexF64(ta.row_amplitudes[row] * ta.col_amplitudes[col]))
        for row in eachindex(ta.row_amplitudes)]
    return AbstractModifier[], bmods, 0
end

"""
    lower(atoms, inst::AmplRow, dt; resolve_target = identity)

Lower an `AmplRow` instruction into boundary modifiers that set the amplitude of
every tweezer in the row at the instruction's start, enforcing row–column
factorization. Takes no time.
"""
function lower(atoms, inst::AmplRow, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    ta.row_amplitudes[inst.row] = inst.ampl
    row = inst.row
    bmods = AbstractBoundaryModifier[
        SetModifier(ta[row, col], ComplexF64(ta.row_amplitudes[row] * ta.col_amplitudes[col]))
        for col in eachindex(ta.col_amplitudes)]
    return AbstractModifier[], bmods, 0
end

"""
    lower(atoms, inst::FreqCol, dt; resolve_target = identity)

Lower a `FreqCol` instruction into boundary modifiers that set the position of
every beam in the column from its new frequency, `r0 + dx·freq` along `x`. Takes
no time.
"""
function lower(atoms, inst::FreqCol, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    ta.col_freqs[inst.col] = inst.freq            # keep the array's bookkeeping current
    x = ta.r0[1] + ta.dx * inst.freq
    bmods = AbstractBoundaryModifier[SetPositionModifier(beam, [x], [1])
                                     for beam in tweezers_in_col(ta, inst.col)]
    return AbstractModifier[], bmods, 0
end

"""
    lower(atoms, inst::FreqRow, dt; resolve_target = identity)

Lower a `FreqRow` instruction into boundary modifiers that set the position of
every beam in the row from its new frequency, `r0 + dy·freq` along `y`. Takes no
time.
"""
function lower(atoms, inst::FreqRow, dt; resolve_target = identity)
    ta = resolve_target(inst.tweezers)
    ta.row_freqs[inst.row] = inst.freq            # keep the array's bookkeeping current
    y = ta.r0[2] + ta.dy * inst.freq
    bmods = AbstractBoundaryModifier[SetPositionModifier(beam, [y], [2])
                                     for beam in tweezers_in_row(ta, inst.row)]
    return AbstractModifier[], bmods, 0
end

#-----------------------------------------------------------------------------
# Compile: pulse and simple on/off
#-----------------------------------------------------------------------------

# Envelope interpolation vocabulary. `:lagrange` and `:piecewise_constant` are
# the pre-existing spellings and stay valid.
function _interp_kind(k::Symbol)
    k === :lagrange           && return :cubic
    k === :piecewise_constant && return :constant
    k in (:cubic, :linear, :constant) && return k
    throw(ArgumentError("interp must be :cubic, :linear or :constant (got $k)"))
end

# Instructions write the commanded amplitude to the field's `envelope`: `_coeff`
# for most fields, `_amplitude` for those whose `update!` recomputes `_coeff`.
_reset_modifier(c) = ResetModifier(Dynamiq.envelope(c))
_set_modifier(c, val) = SetModifier(Dynamiq.envelope(c), ComplexF64(val))

"""
    lower(atoms, inst::Pulse, dt; resolve_target = identity)

Constant-amplitude pulse: no inner-loop modifiers; boundary SetModifier turns on
the coupling before `evolve!` and ResetModifier zeros it after.

Shaped-amplitude pulse: AmplitudeModifiers run in the solver loop; a ResetModifier
at the boundary zeros the field after the instruction completes.
"""
function lower(atoms, inst::Pulse, dt; resolve_target = identity)
    resolved_couplings = [resolve_target(c) for c in inst.couplings]
    _check_real_detuning(resolved_couplings, inst)
    tsteps, dt = stepgrid(inst.duration, dt)
    bmods = AbstractBoundaryModifier[_reset_modifier(c) for c in resolved_couplings]

    # A NoisyField synthesises its noise inside `AmplitudeModifier`, which is only
    # built on the shaped-pulse path below. A constant Pulse would therefore set
    # the amplitude once at the instruction boundary and apply NO noise at all --
    # silently, with every shot identical. Give noisy couplings a flat per-step
    # envelope so they take that path.
    noisy = any(c -> c isa NoisyField, resolved_couplings)

    if isempty(inst.amplitudes) && !noisy
        # Constant pulse: set amplitude at boundary, no per-step modifiers
        prepend!(bmods, [_set_modifier(c, inst.ampl) for c in resolved_couplings])
        return AbstractModifier[], bmods, tsteps
    elseif isempty(inst.amplitudes)
        # Constant amplitude, but at least one coupling is noisy: a noisy coupling takes
        # a flat per-step envelope, which the job multiplies by its noise trace
        # (`_draw_noise!`); ordinary couplings stay constant.
        flat  = fill(ComplexF64(inst.ampl), tsteps + 1)   # on the steps' edges, 0 … duration
        modifiers = AbstractModifier[
            c isa NoisyField ?
                AmplitudeModifier(c, copy(flat), inst.duration; interp = :linear) :   # noise: `_draw_noise!`
                AmplitudeModifier(c, ComplexF64[inst.ampl, inst.ampl],
                                  inst.duration; interp = :constant)
            for c in resolved_couplings]
        return modifiers, bmods, tsteps
    else
        # Shaped pulse. The envelope is NOT resampled onto the solver grid: the
        # solvers read it at step midpoints and at their own sub-steps, wherever
        # those land (see `sample_at`). Handing the
        # modifier the user's own samples keeps the envelope's resolution a
        # property of the pulse rather than of whatever step the solver chose.
        scaled = ComplexF64.(inst.ampl .* inst.amplitudes)
        # A noisy coupling takes the envelope on the step grid, as the constant case,
        # for its noise trace to multiply (see `_draw_noise!`).
        kind = _interp_kind(inst.interp)
        stepped = noisy ? [Dynamiq.sample_at(scaled, inst.duration, t, kind)
                           for t in range(0, inst.duration, tsteps + 1)] : scaled
        modifiers = AbstractModifier[
            c isa NoisyField ?
                AmplitudeModifier(c, copy(stepped), inst.duration; interp = :linear) :
                AmplitudeModifier(c, scaled, inst.duration; interp = kind)
            for c in resolved_couplings]
        return modifiers, bmods, tsteps
    end
end

# A detuning is a real diagonal energy: a complex amplitude makes its term
# anti-Hermitian, which the density matrix turns into population loss and the
# statevector renormalises away -- two different wrong answers, silently.
# Rounding residue (an `exp(iπ)`) is not complex in this sense.
function _check_real_detuning(targets, inst::Pulse)
    any(c -> c isa Detuning, targets) || return nothing
    complex(z) = abs(imag(z)) > sqrt(eps()) * abs(z)
    if complex(inst.ampl) || any(complex, inst.amplitudes)
        throw(ArgumentError(
            "a Pulse on a detuning needs real amplitudes (δ(t) in rad/s); got a " *
            "complex `ampl` or `amplitudes`. A complex detuning is not Hermitian."))
    end
    return nothing
end

"""
    lower(atoms, inst::On, dt; resolve_target = identity)

Turn on couplings at the instruction boundary (SetModifier). No inner-loop
modifiers and no steps: the switch takes no time. The amplitude persists until
explicitly turned off.
"""
function lower(atoms, inst::On, dt; resolve_target = identity)
    resolved_couplings = [resolve_target(c) for c in inst.couplings]
    bmods = AbstractBoundaryModifier[_set_modifier(c, 1.0) for c in resolved_couplings]
    return AbstractModifier[], bmods, 0
end

"""
    lower(atoms, inst::Off, dt; resolve_target = identity)

Zero coupling amplitudes at the instruction boundary (ResetModifier). No
inner-loop modifiers and no steps: the switch takes no time.
"""
function lower(atoms, inst::Off, dt; resolve_target = identity)
    resolved_couplings = [resolve_target(c) for c in inst.couplings]
    bmods = AbstractBoundaryModifier[_reset_modifier(c) for c in resolved_couplings]
    return AbstractModifier[], bmods, 0
end

"""
    lower(atoms, inst::Parallel, dt; resolve_target = identity)

Compile several instructions to execute in parallel over a common time
interval equal to the longest part. A move or ramp shorter than the whole holds
its final value, as the beam physically would; a pulse (or an `Off`) shorter than
the whole ends at its own duration: each envelope its `ResetModifier` would zero
at the end of the instruction is gated off from that time ([`GateModifier`](@ref)).
"""
function lower(atoms, inst::Parallel, dt; resolve_target = identity)
    isempty(inst.parts) && return (AbstractModifier[], _NO_BMODS, 0)
    compiled = map(inst.parts) do subinst
        lower(atoms, subinst, dt; resolve_target = resolve_target)
    end
    all_mods  = AbstractModifier[m for (mods, _, _) in compiled for m in mods]
    all_bmods = AbstractBoundaryModifier[b for (_, bmods, _) in compiled for b in bmods]
    n_steps   = maximum(getindex.(compiled, 3))
    T = instruction_duration(inst)
    for (part, (_, bmods, _)) in zip(inst.parts, compiled)
        d = instruction_duration(part)
        d < T || continue
        for b in bmods
            b isa ResetModifier && push!(all_mods, GateModifier(b.field, d))
        end
    end
    return all_mods, all_bmods, n_steps
end
"""
Describe low-level hardware actions as instruction types pulses, waits, on/off switching, and movements.
"""

"""
    Switchable

Union of field-like or coupling objects that can be switched, pulsed,
or otherwise controlled by the instruction layer. A beam of the `System` (its light
shift and dipole force) is switched through its field amplitude, as `AmplRow` does
for a `TweezerArray` spot: `On(beam)`, `Off(beam)`, `Pulse(beam, T; amplitudes)`. As for a
coupling, a `Pulse` leaves the beam off: follow it with `On(beam)` to keep a trap on.
Any other beam is refused (switch the coupling it drives instead).

!!! warning "Experimental"
    Switching a `System` beam is new in 0.2.2 and may change in 0.2.3.
"""
const Switchable = Union{Dynamiq.AbstractField, Dynamiq.AbstractBeam}

"""
    Pulse(couplings::Vector{<:Switchable}, duration, ampl, amplitudes, dt, downsample, interp)

Apply laser coupling for a fixed duration or with a shaped amplitude profile.

# Fields
- `couplings::Vector{Switchable}` – list of `Switchable` objects (e.g. `GlobalCoupling{NLevelAtom}`) to be modulated; a beam of the `System` (experimental, may change in 0.2.3) is left off afterwards.
- `duration::Float64` – pulse duration in seconds. The compiled pulse will span exactly this duration.
- `ampl::ComplexF64` – overall coupling strength (relative to the default). Can be complex. It scales the entire amplitude shape.
- `amplitudes::Vector{ComplexF64}` – vector of complex amplitudes defining the pulse shape. If empty, the pulse has constant amplitude `ampl` over `duration`. If non‑empty, the shape spans `duration` and is read between its samples according to `interp`.
- `interp::Symbol` – how the envelope is read between its samples: `:cubic` (default, Catmull-Rom, 4th order), `:linear` (2nd order), or `:constant` (each sample held for its fraction of `duration` — a physical staircase, correct for AWG-defined waveforms). `:lagrange` and `:piecewise_constant` are accepted as aliases for `:cubic` and `:constant`.
"""
struct Pulse <: AbstractInstruction
    couplings::Vector{Switchable}
    duration::Float64
    ampl::ComplexF64
    amplitudes::Vector{ComplexF64}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
    interp::Symbol
end

"""
    Pulse(couplings::AbstractVector, duration; ampl=1.0, amplitudes=ComplexF64[], interp=:cubic,
          dt=nothing, downsample=nothing)

Construct a `Pulse` acting on multiple couplings simultaneously, all with the same duration and relative amplitude `ampl`.

# Arguments
- `couplings`: list of `Switchable` objects to be modulated.
- `duration`: pulse duration (seconds). The compiled pulse will span exactly this duration.
- `ampl`: overall coupling strength (relative to default). Scales the entire amplitude shape.
- `amplitudes`: optional vector of amplitudes defining the pulse shape. If empty, the pulse has constant amplitude `ampl` over `duration`. If non‑empty, the shape spans `duration` and is read between its samples according to `interp`.
- `interp`: how the envelope is read between samples — `:cubic` (default), `:linear` or `:constant`.
"""
function Pulse(couplings::AbstractVector, duration::Real; ampl=1.0, amplitudes=ComplexF64[], dt=nothing, downsample=nothing, interp=:cubic)
    Pulse(Switchable[couplings...], Float64(duration), ampl, amplitudes, dt, downsample, interp)
end

"""
    Pulse(coupling::Switchable, duration; ampl=1.0, amplitudes=ComplexF64[], interp=:cubic,
          dt=nothing, downsample=nothing)

Convenience constructor for a single‑coupling pulse. Equivalent to `Pulse([coupling], duration; ampl, amplitudes, interp)`.
"""
Pulse(coupling::Switchable, duration::Real; ampl=1.0, amplitudes=ComplexF64[], dt=nothing, downsample=nothing, interp=:cubic) = Pulse([coupling], Float64(duration), ampl, amplitudes, dt, downsample, interp)

"""
    On(couplings)

Turn on one or more couplings.

- `couplings` is a vector of `Switchable` objects to be switched on. A beam of the
  `System` may be one (experimental, may change in 0.2.3).
"""
struct On <: AbstractInstruction
    couplings::Vector{Switchable}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    On(coupling::Switchable; dt = nothing, downsample = nothing)
    On(couplings::AbstractVector{<:Switchable}; dt = nothing, downsample = nothing)

Switch on one coupling or several, with optional per-instruction `dt` and `downsample`.
"""
On(coupling::Switchable; dt=nothing, downsample=nothing) = On([coupling], dt, downsample)
On(couplings::AbstractVector; dt=nothing, downsample=nothing) =
    On(Switchable[couplings...], dt, downsample)

"""
    Off(couplings)

Turn off one or more couplings.

- `couplings` is a vector of `Switchable` objects to be switched off. A beam of the
  `System` may be one (experimental, may change in 0.2.3).
"""
struct Off <: AbstractInstruction
    couplings::Vector{Switchable}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    Off(coupling::Switchable; dt = nothing, downsample = nothing)
    Off(couplings::AbstractVector{<:Switchable}; dt = nothing, downsample = nothing)

Switch off one coupling or several, with optional per-instruction `dt` and `downsample`.
"""
Off(coupling::Switchable; dt=nothing, downsample=nothing) = Off([coupling], dt, downsample)
Off(couplings::AbstractVector; dt=nothing, downsample=nothing) =
    Off(Switchable[couplings...], dt, downsample)

"""
    Wait(duration)

Idle period with no explicit control actions.

- `duration` is the wait time (seconds).
"""
struct Wait <: AbstractInstruction
    duration::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    Wait(duration; dt=nothing, downsample=nothing)

Convenience constructor for Wait with optional per-instruction overrides.
"""
Wait(duration::Real; dt=nothing, downsample=nothing) = Wait(Float64(duration), dt, downsample)

"""
    MoveCol(tweezers, cols, delta, duration; sweep = :min_jerk)

Move one or more columns of tweezers simultaneously.

- `cols` can be a single integer or a vector of integers specifying the columns.
- `delta` is the frequency shift (Hz).
- `duration` is the total time for the move (seconds).
- `sweep` is the sweep profile: built-in symbol (`:linear`, `:cosine`, `:min_jerk`)
  or custom function `s -> f(s)` mapping [0,1] → [0,1].
"""
struct MoveCol <: AbstractInstruction
    tweezers::TweezerArray
    cols::AbstractVector{Int}
    delta::Union{Float64, Parameter, ParametricExpression}
    duration::Float64
    sweep::Union{Symbol, Function}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

# Integer deltas and amplitudes are numbers too; a `Parameter` passes through.
_f64(x::Real) = Float64(x)
_f64(x::AbstractVector{<:Real}) = Vector{Float64}(x)
_f64(x) = x

"""
    MoveCol(tweezers, col, delta, duration; sweep = :min_jerk, dt = nothing, downsample = nothing)

Convenience constructor: `col` is one column index or a vector of them; `delta` may be a
number, `Parameter` or `ParametricExpression`.
"""
MoveCol(ta::TweezerArray, col::Union{Integer, AbstractVector{<:Integer}}, delta, duration::Real;
        sweep=:min_jerk, dt=nothing, downsample=nothing) =
    MoveCol(ta, col isa Integer ? [Int(col)] : collect(Int, col), _f64(delta), Float64(duration), sweep, dt, downsample)

"""
    MoveRow(tweezers, rows, delta, duration; sweep = :min_jerk)

Move one or more rows of tweezers simultaneously.

- `rows` can be a single integer or a vector of integers specifying the rows.
- `delta` is the frequency shift (Hz).
- `duration` is the total time for the move (seconds).
- `sweep` is the sweep profile: built-in symbol (`:linear`, `:cosine`, `:min_jerk`)
  or custom function `s -> f(s)` mapping [0,1] → [0,1].
"""
struct MoveRow <: AbstractInstruction
    tweezers::TweezerArray
    rows::AbstractVector{Int}
    delta::Union{Float64, Parameter, ParametricExpression}
    duration::Float64
    sweep::Union{Symbol, Function}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    MoveRow(tweezers, row, delta, duration; sweep = :min_jerk, dt = nothing, downsample = nothing)

Convenience constructor: `row` is one row index or a vector of them; `delta` may be a
number, `Parameter` or `ParametricExpression`, as for [`MoveCol`](@ref).
"""
MoveRow(ta::TweezerArray, row::Union{Integer, AbstractVector{<:Integer}}, delta, duration::Real;
        sweep=:min_jerk, dt=nothing, downsample=nothing) =
    MoveRow(ta, row isa Integer ? [Int(row)] : collect(Int, row), _f64(delta), Float64(duration), sweep, dt, downsample)

"""
    RampRow(tweezers, rows, final_amplitude, ramp_time)

Ramp the amplitude of one or more rows of tweezers simultaneously.

- `rows` can be a single integer or a vector of integers specifying the rows.
- `final_amplitude` is the value to ramp each row to (scalar or vector).
- `ramp_time` is the total duration of the ramp (seconds).
"""
struct RampRow <: AbstractInstruction
    tweezers::TweezerArray
    rows::AbstractVector{Int}
    final_amplitude::Union{Float64,AbstractVector{Float64}}
    ramp_time::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    RampRow(tweezers, row, final_amplitude, ramp_time; dt = nothing, downsample = nothing)

Convenience constructor: `row` is one row index or a vector of them.
"""
RampRow(ta::TweezerArray, row::Union{Integer, AbstractVector{<:Integer}}, final_amplitude, ramp_time::Real;
        dt=nothing, downsample=nothing) =
    RampRow(ta, row isa Integer ? [Int(row)] : collect(Int, row), _f64(final_amplitude), Float64(ramp_time), dt, downsample)

"""
    RampCol(tweezers, cols, final_amplitude, ramp_time)

Ramp the amplitude of one or more columns of tweezers simultaneously.

- `cols` can be a single integer or a vector of integers specifying the columns.
- `final_amplitude` is the value to ramp each column to (scalar or vector).
- `ramp_time` is the total duration of the ramp (seconds).
"""
struct RampCol <: AbstractInstruction
    tweezers::TweezerArray
    cols::AbstractVector{Int}
    final_amplitude::Union{Float64,AbstractVector{Float64}}
    ramp_time::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    RampCol(tweezers, col, final_amplitude, ramp_time; dt = nothing, downsample = nothing)

Convenience constructor: `col` is one column index or a vector of them.
"""
RampCol(ta::TweezerArray, col::Union{Integer, AbstractVector{<:Integer}}, final_amplitude, ramp_time::Real;
        dt=nothing, downsample=nothing) =
    RampCol(ta, col isa Integer ? [Int(col)] : collect(Int, col), _f64(final_amplitude), Float64(ramp_time), dt, downsample)

"""
    AmplCol(tweezers, col, ampl)

Set the relative amplitude of a single tweezer column.

- `col` is the column index.
- `ampl` is the new relative amplitude.
"""
struct AmplCol <: AbstractInstruction
    tweezers::TweezerArray
    col::Int
    ampl::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    AmplCol(tweezers, col, ampl; dt=nothing, downsample=nothing)

Convenience constructor for AmplCol with optional per-instruction overrides.
"""
AmplCol(tweezers::TweezerArray, col::Integer, ampl::Real; dt=nothing, downsample=nothing) =
    AmplCol(tweezers, Int(col), Float64(ampl), dt, downsample)

"""
    AmplRow(tweezers, row, ampl)

Set the relative amplitude of a single tweezer row.

- `row` is the row index.
- `ampl` is the new relative amplitude.
"""
struct AmplRow <: AbstractInstruction
    tweezers::TweezerArray
    row::Int
    ampl::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    AmplRow(tweezers, row, ampl; dt=nothing, downsample=nothing)

Convenience constructor for AmplRow with optional per-instruction overrides.
"""
AmplRow(tweezers::TweezerArray, row::Integer, ampl::Real; dt=nothing, downsample=nothing) =
    AmplRow(tweezers, Int(row), Float64(ampl), dt, downsample)

"""
    FreqCol(tweezers, col, freq)

Set the frequency of a single tweezer column.

- `col` is the column index.
- `freq` is the absolute frequency (Hz).
"""
struct FreqCol <: AbstractInstruction
    tweezers::TweezerArray
    col::Int
    freq::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    FreqCol(tweezers, col, freq; dt=nothing, downsample=nothing)

Convenience constructor for FreqCol with optional per-instruction overrides.
"""
FreqCol(tweezers::TweezerArray, col::Integer, freq::Real; dt=nothing, downsample=nothing) =
    FreqCol(tweezers, Int(col), Float64(freq), dt, downsample)

"""
    FreqRow(tweezers, row, freq)

Set the frequency of a single tweezer row.

- `row` is the row index.
- `freq` is the absolute frequency (Hz).
"""
struct FreqRow <: AbstractInstruction
    tweezers::TweezerArray
    row::Int
    freq::Float64
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    FreqRow(tweezers, row, freq; dt=nothing, downsample=nothing)

Convenience constructor for FreqRow with optional per-instruction overrides.
"""
FreqRow(tweezers::TweezerArray, row::Integer, freq::Real; dt=nothing, downsample=nothing) =
    FreqRow(tweezers, Int(row), Float64(freq), dt, downsample)

"""
    Parallel(parts::Vector{<:AbstractInstruction})

Group several instructions into a single instruction that is executed
in parallel.

Each sub-instruction is compiled with the same time interval. The
resulting `Parallel` segment:

- Uses a common time span from the earliest start to the latest
  end time among all sub-instructions.
- Concatenates all emitted modifiers from the sub-instructions.
- A move or ramp shorter than the whole holds its final value while longer
  parts continue, as the beam physically would; a pulse shorter than the whole
  ends at its own duration (its coupling is gated off from then on), and an
  `Off` switches off at the start.
- Runs on the `Parallel`'s own `dt`/`downsample` (or the sequence's); those
  given to the parts are ignored.
"""
struct Parallel <: AbstractInstruction
    parts::Vector{AbstractInstruction}
    dt::Union{Float64, Nothing}
    downsample::Union{Int, Nothing}
end

"""
    Parallel(parts; dt=nothing, downsample=nothing)

Convenience constructor for Parallel with optional per-instruction overrides.
"""
Parallel(parts::AbstractVector{<:AbstractInstruction}; dt=nothing, downsample=nothing) =
    Parallel(AbstractInstruction[parts...], dt, downsample)

"""
    instruction_duration(inst) -> Float64

The time `inst` occupies: its `duration` (a ramp's `ramp_time`), `0` for an
instantaneous instruction, and for a [`Parallel`](@ref) the longest of its
parts, which it has no field for.

`compile` realises this span exactly by setting the instruction's step to
`duration / nsteps`. Without it a `Parallel` fell back to the requested step, so
one whose parts count their steps differently -- a move counts grid points, one
more than a pulse's steps -- ran a step long and stretched every pulse inside it.
"""
instruction_duration(inst) = hasproperty(inst, :duration) ? Float64(inst.duration) : 0.0
instruction_duration(inst::Union{RampRow, RampCol}) = Float64(inst.ramp_time)
instruction_duration(p::Parallel) = maximum(instruction_duration, p.parts; init = 0.0)

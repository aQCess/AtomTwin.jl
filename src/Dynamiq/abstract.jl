#------------------------------------------------------------------------------
# Abstract core types
#------------------------------------------------------------------------------

"""
AbstractAtom

Abstract supertype for all atomic models used in Dynamiq.
Concrete implementations represent specific internal-level structures and motion.
"""
abstract type AbstractAtom end

"""
AbstractBeam

Abstract supertype for all laser or optical beam models.
Concrete subtypes describe spatial profiles, polarizations, and time dependence.
"""
abstract type AbstractBeam end


"""
AbstractField

Abstract supertype for classical fields that can couple to atoms.

Fields may be static or time dependent, and can represent composite
configurations built from multiple beams or modes.
"""
abstract type AbstractField end  # can be static or time-dependent

# Default no-op: subtypes that don't need per-step updates inherit this.
# Explicit return Nothing ensures a uniform inferred return type across all
# AbstractField subtypes, preventing boxing when dispatching through the
# abstract type (e.g. in `for f in fields; update!(f, t); end`).
#
# The second argument is `::Real`, matching every concrete field method. It must
# not be narrower: with `::Int` here and `::Real` on a subtype's own method,
# neither signature dominates -- one is more specific in the field, the other in
# the time -- and every such call becomes an ambiguity error.
#
# Fields ignore this argument entirely; they recompute from the current atom and
# beam state. It exists so the solver can pass the time its step actually landed
# on, which the time-dependent MODIFIERS do use.
update!(::AbstractField, ::Real) = nothing

"""
AbstractModifier

Abstract supertype for modifiers that transform fields, beams, or atom
trajectories in time (e.g. motion, amplitude, or phase modifiers).

`update!(m, t)` is called at every solver (sub-)step, with `t` the time within the
instruction at which the step reads its drives.
"""
abstract type AbstractModifier end

"""
AbstractBoundaryModifier

Abstract supertype for modifiers that are called once at instruction
boundaries — never inside the solver loop.

`begin_instruction!(m)` is called once before `evolve!` starts.
`end_instruction!(m)` is called once after `evolve!` completes.

This allows coupling amplitudes to be set/reset at instruction boundaries
without incurring per-timestep dispatch overhead.
"""
abstract type AbstractBoundaryModifier end

begin_instruction!(::AbstractBoundaryModifier) = nothing
end_instruction!(::AbstractBoundaryModifier) = nothing

# Inner modifiers get the same boundary notification. Most ignore it; the ones
# that carry state across a step (`MoveModifier` captures the beam position it
# starts from) need to know when a new instruction begins, because the solver no
# longer visits a predictable set of steps.
begin_instruction!(::AbstractModifier) = nothing
end_instruction!(::AbstractModifier) = nothing

"""
AbstractDetector

Abstract supertype for detectors that record an observable over time.

Concrete implementations define how populations, coherences, motion,
or field observables are extracted from a simulation.
"""
abstract type AbstractDetector end

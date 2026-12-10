"""
    PositionModifier <: AbstractModifier

Modifier that overwrites the position of a beam at each time step using
precomputed trajectories.

`PositionModifier` is typically used to impose an externally defined
trajectory on a beam, rather than integrating motion from forces.

# Fields

- `beam::AbstractBeam`: Beam whose position `r0` will be updated.
- `vals::Vector{Vector{Float64}}`: Sampled target positions, uniform over the
  instruction (full 3D or more).
- `tspan::Vector{Float64}`: Time grid the samples were given on; its span sets
  the instruction duration.
- `dims::Vector{Int}`: Components of `r0` to overwrite.
- `interp::Symbol`: `:constant`, `:linear` or `:cubic` — see [`sample_at`](@ref).

The trajectory is read at whatever time the solver asks for, not at a step
index: the solvers read drives at step midpoints and at their own sub-steps.

# Constructor

- `PositionModifier(beam, vals, tspan; dims = [1:3...], interp = :cubic)`
"""
struct PositionModifier <: AbstractModifier
    beam::AbstractBeam
    vals::Vector{Vector{Float64}}
    _cols::Matrix{Float64}          # `vals` as a component × sample matrix, for `sample_at`
    tspan::Vector{Float64}
    dims::Vector{Int}
    duration::Float64
    interp::Symbol

    function PositionModifier(beam::AbstractBeam,
                              vals::Vector{Vector{Float64}},
                              tspan::Vector{Float64};
                              dims = [1:3...], interp::Symbol = :cubic)
        dur = length(tspan) ≥ 2 ? tspan[end] - tspan[1] : 0.0
        new{}(beam, vals, reduce(hcat, vals), tspan, dims, dur, interp)
    end
end

"""
    update!(m::PositionModifier, t)

Overwrite the beam position components `r0[d]` with the stored trajectory
evaluated at time `t` within the instruction.

Only the indices listed in `m.dims` are updated. Each component is interpolated
independently, so the trajectory is read component-wise rather than by snapping
to the nearest stored sample.
"""
function update!(m::PositionModifier, t::Float64)
    @inbounds for d in m.dims
        m.beam.r0[d] = sample_at(view(m._cols, d, :), m.duration, t, m.interp)
    end
end

"""
    SetPositionModifier <: AbstractBoundaryModifier

Sets components `dims` of a beam's position `r0` to `vals` at the start of an
instruction (`begin_instruction!`): how `FreqRow`/`FreqCol` retune a tweezer in no
time.
"""
struct SetPositionModifier <: AbstractBoundaryModifier
    beam::AbstractBeam
    vals::Vector{Float64}
    dims::Vector{Int}
end

function begin_instruction!(m::SetPositionModifier)
    @inbounds for (d, v) in zip(m.dims, m.vals)
        m.beam.r0[d] = v
    end
    return nothing
end

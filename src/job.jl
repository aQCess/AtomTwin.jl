"""
    SimulationJob{S}

Compiled simulation execution structure containing all runtime state and operators.

This object should not be constructed directly by users. Instead, use
`compile(system, sequence)` which handles optimization and memory preallocation.

A job is a snapshot: it owns a private copy of the `System` it was compiled from
(`system`), and its atoms, fields and jumps are that copy's. Nothing a run does
reaches the user's `System`, two jobs compiled from one `System` are independent,
and a change to the `System` after `compile` takes effect at the next `compile`.

# Structure
- **Runtime state** (reset between shots): `state`, `atoms`, `beams` (restored from
  `initial_state` / `initial_atoms` / `initial_beams`)
- **Execution structures** (shared across shots): `fields`, `jumps`, `modifiers`
- **Detectors**: `detectors` (per-instruction), `detector_outputs` (views to results)
- **Time grids**: `times` (global downsampled), `local_tspans` (per-instruction solver time grids)
- **Configuration**: `downsamples` (per-instruction downsample factors), `tol`
  (target local relative error per step, forwarded to the propagator)

# Per-Instruction Customization

When the `Sequence` has per-instruction overrides (e.g., `push!(seq, Pulse(...; dt=1e-9))`),
the `SimulationJob` builds heterogeneous time grids:
- Each instruction gets its own `local_tspans[i]` with the appropriate timestep
- Downsampling is applied per-instruction via `downsamples[i]`
- The returned `times` array is non-uniform (concatenation of per-instruction downsampled grids)

# Performance Notes
- Detector types are automatically concretized for optimal performance
- Per-instruction customization has negligible overhead (computed at compile time)
"""
struct SimulationJob{S}
    state::S
    initial_state::S            # copy of state at compile time; used by recompile! to reset
    atoms::Vector{NLevelAtom}
    beams::Vector{<:AbstractBeam}
    initial_beams::Vector{AbstractBeam}  # copies of trapping beams at compile time; restore moved/ramped beam state between shots
    initial_atoms::Vector{NLevelAtom}    # copies of the atoms at compile time; shot 1 of a replay starts from them
    fields::Vector{<:Dynamiq.AbstractField}
    n_auto_fields::Int       # leading entries of `fields` with no DAG node behind
                             # them (automatic light shifts). `recompile!` walks
                             # nodes, so it must skip these or it updates the
                             # wrong field -- see the offset in `recompile!`.
    jumps::Vector{Jump}
    modifiers::Vector{Any}          # Vector{Vector{AbstractModifier}} — inner-loop, passed to evolve!
    boundary_modifiers::Vector{Any} # Vector{Vector{AbstractBoundaryModifier}} — called at instruction boundaries only
    detectors::Vector{Any}          # Vector{Vector{<:AbstractDetector}} — element type varies per instruction
    local_tspans::Vector     # Vector of SubArray views into full time grid, one per instruction
    detector_outputs::Dict{String, Any}
    detector_grids::Dict{String, Any}  # detectors with their own `tspan`: see `_detector_grid`
    times::Vector{Float64}   # downsampled time grid (length = sum(t_steps[i] ÷ downsamples[i]))
    downsamples::Vector{Int} # per-instruction downsample factors
    inst_dts::Vector{Float64}# per-instruction OUTPUT step; the solver needs it
                             # explicitly because `local_tspans[i]` may hold a
                             # single absolute time, from which no spacing can
                             # be recovered
    tol::Float64             # target local relative error, forwarded to the propagator
    integrator::Dynamiq.AbstractIntegrator  # propagator backend, forwarded to the solver
    system::System           # the job's private copy of the System (nodes, atoms, specs)
    parameter_names::Set{Symbol}  # the `Parameter`s a replay may set (the system's, not the sequence's)
    param_values::Dict{Symbol, Any}  # the values the job was last given (compile, recompile!, play)
    noise_bases::Vector{Any}  # (modifier, noise-free envelope) of each noisy pulse, see `_draw_noise!`
end

# A noisy pulse's envelope is its noise-free envelope times a phase-noise trace drawn
# from `rng`, on the pulse's own step grid: at `compile` and for every shot after.
function _draw_noise!(noise_bases, rng)
    for (mod, base) in noise_bases
        Random.seed!(mod.field.rng, rand(rng, UInt))
        n = length(base)
        mod.vals .= base .* generate_noise(collect(range(0, mod.duration, n)), 0.0, mod.field)
    end
end

# `play` keywords that reach `compile`/`recompile!` through `kwargs` and are not
# parameter overrides.
const _PLAY_KEYWORDS = (:shots, :savefinalstate, :frozen, :density_matrix, :parallel_thresh,
                        :shot_callback, :initial_state, :rng, :integrator)

_parameter_values(kwargs) = Dict{Symbol,Any}(k => v for (k, v) in kwargs if !(k in _PLAY_KEYWORDS))

# Every `Parameter` reachable from an object (the system, the sequence), by name: the
# DAG nodes' knobs (a `BeamRabiFrequency` reaches its parametric beam), the atoms'
# `x_init`/`v_init`, the trapping beams, the quantization axis, the instructions.
_collect_parameters!(names, p::Parameter, seen) = (push!(names, p.name); nothing)
_collect_parameters!(names, e::ParametricExpression, seen) =
    (foreach(a -> _collect_parameters!(names, a, seen), e.args); nothing)
# Leaves: values, compiled objects (whose knobs live on their nodes), and types
const _ParameterLeaf = Union{Number, AbstractString, Symbol, Nothing, Function, Type,
                             Module, Random.AbstractRNG, AbstractArray{<:Number}, IO,
                             Basis, NLevelAtom, Dynamiq.AbstractField, Jump, Dynamiq.Op}
_collect_parameters!(names, ::_ParameterLeaf, seen) = nothing
_collect_parameters!(names, x::Union{AbstractArray, Tuple, Pair, NamedTuple}, seen) =
    (foreach(e -> _collect_parameters!(names, e, seen), x); nothing)
_collect_parameters!(names, x::AbstractDict, seen) =
    (foreach(v -> _collect_parameters!(names, v, seen), values(x)); nothing)
_collect_parameters!(names, x::Base.RefValue, seen) = _collect_parameters!(names, x[], seen)
# Any other struct: its fields, unrolled for the type (as `_snapshot`), skipping
# those whose declared type cannot hold a `Parameter`.
@generated function _collect_parameters!(names, x, seen)
    T = x
    walk = [:(isdefined(x, $i) && _collect_parameters!(names, getfield(x, $i), seen))
            for i in 1:fieldcount(T)
            if !(isbitstype(fieldtype(T, i)) || fieldtype(T, i) <: _ParameterLeaf)]
    once = ismutabletype(T) ? :(x in seen && return nothing; push!(seen, x)) : nothing
    return quote
        $once
        $(walk...)
        return nothing
    end
end

# A keyword that names no `Parameter` is a typo (`Omeg = …`, `delta` for `δ`).
# A replay sets the system's parameters; a sequence's only at the value it was compiled
# with (as `play(sys, seq; …)` passes it again for every shot after the first).
_check_replay_names(job, new_values) = _check_parameter_names(job.parameter_names,
    filter(kv -> !isequal(get(job.param_values, kv.first, missing), kv.second), new_values);
    replay = true)

function _check_parameter_names(known::Set{Symbol}, param_values; replay::Bool = false)
    unknown = setdiff(keys(param_values), known)
    isempty(unknown) && return nothing
    replay && throw(ArgumentError(
        "a compiled job cannot change $(join(sort!(collect(unknown)), ", ")): a replay " *
        "re-resolves the system's parameters (" *
        (isempty(known) ? "none" : join(sort!(collect(known)), ", ")) * ") but not the " *
        "sequence's, which are fixed at `compile`; compile again"))
    throw(ArgumentError("unknown parameter(s) $(join(sort!(collect(unknown)), ", ")); " *
                        "the system and sequence define " *
                        (isempty(known) ? "none" : join(sort!(collect(known)), ", "))))
end


# A detector given its own `tspan` reports on that grid instead of `out.times`. It
# records on the output grid like any other; each run's record is then mapped onto
# the detector's: a `PhotoDetector` sums its clicks over (tspan[k-1], tspan[k]] (from
# t = 0), any other detector is read at the output time nearest each tspan[k].
function _detector_grid(spec, times)
    name, t = spec.params.name, spec.tspan
    T = isempty(times) ? 0.0 : times[end]
    tol = 1e-9 * T
    issorted(t) || throw(ArgumentError("detector \"$name\": tspan must be sorted"))
    (isempty(t) || (t[1] > 0 && t[end] <= T + tol)) ||
        throw(ArgumentError("detector \"$name\": tspan must lie within the run, (0, $T] s"))
    return spec.kind === Dynamiq.PhotoDetector ?
        (bins = [searchsortedfirst(t, x - tol) for x in times], n = length(t)) :
        (rows = [argmin(abs.(times .- x)) for x in t],)
end

_on_detector_grid(vals, g::NamedTuple{(:rows,)}) = ndims(vals) == 1 ? vals[g.rows] : vals[g.rows, :]
function _on_detector_grid(vals, g::NamedTuple{(:bins, :n)})
    out = zeros(eltype(vals), g.n)
    for (k, b) in enumerate(g.bins)
        b <= g.n && (out[b] += vals[k])
    end
    return out
end

# The run's detector outputs, each on its own grid.
_detector_outputs(job) = Dict{String, Any}(
    name => haskey(job.detector_grids, name) ? _on_detector_grid(vals, job.detector_grids[name]) : vals
    for (name, vals) in job.detector_outputs)

_tovector(state::Tuple) = collect(state)
_tovector(state::AbstractVector) = state
_tovector(state::AbstractMatrix) = state     # a density matrix in the basis
_tovector(state) = [state]

# The field that actually carries `H`. Every `AbstractField` is a leaf except
# `NoisyField`, which wraps one; unwrapping here keeps the step estimator from
# silently losing a noisy system's Hamiltonian.
_hamiltonian_source(f) = hasproperty(f, :coupling) ? f.coupling : f

# `On`/`Off`/`Pulse` switch a beam through the job's copy of it, which exists only for
# the System's beams (in `cache` by now): any other beam would switch a copy nothing reads.
_switched(inst::Union{On, Off, Pulse}) = inst.couplings
_switched(inst::Parallel) = mapreduce(_switched, vcat, inst.parts; init = Any[])
_switched(::AbstractInstruction) = Any[]
function _check_switched_beams(seq, cache)
    for inst in seq, c in _switched(inst)
        c isa AbstractBeam && !haskey(cache, c) && throw(ArgumentError(
            "On/Off/Pulse switch a beam of the System (its light shift and force); this " *
            "$(nameof(typeof(c))) is not one. To switch a drive, switch its coupling."))
    end
end

"""
    _derive_dt(seq, fields; integrator = Chebyshev()) -> Float64

Pick a solver step for a `Sequence` built without an explicit `dt`.

Returns the **output** resolution, not the integration step. The solver
sub-divides this as its own error estimator requires (`strang_substeps!` for the
splitting error; MCWF places each jump exactly and needs no division), so `tol`
governs accuracy while this governs only how often results are recorded.

With no `dt` or `steps` on the `Sequence`, the default is one sample per
instruction: a user who wrote only `Sequence(; tol)` is asking for an accurate
final state, and one who wants a trace says so with `dt`, `steps` or
`downsample`. QuTiP and QuantumOptics.jl both make output times a required
argument for the same reason.

The accuracy-derived step from `Dynamiq.suggested_dt` still applies where it is
*smaller*, since recording more often than the solver steps would be misleading.

The step need not divide any instruction's duration: `stepgrid` adjusts it per
instruction so every duration is realised exactly.
"""
function _derive_dt(seq::Sequence, fields;
                    integrator::Dynamiq.AbstractIntegrator = Dynamiq.Chebyshev())
    # A `NoisyField` wraps the coupling that carries `H`.
    terms = Tuple{Base.RefValue{ComplexF64},Dynamiq.Op}[]
    for f in fields
        ff = _hamiltonian_source(f)
        (hasproperty(ff, :H) && hasproperty(ff, :_coeff)) || continue
        push!(terms, (ff._coeff, ff.H))
    end

    durations = filter(>(0), Float64[instruction_duration(inst) for inst in seq])
    longest   = isempty(durations) ? 0.0 : maximum(durations)

    # One sample per instruction unless ‖H‖ asks for more. No floor from the pulse
    # shapes: envelopes are read at whatever time the solver asks for, and a floor
    # here would cap `tol`. The Strang splitting error and MCWF jump times are the
    # solver's to control (`strang_substeps!`, `mcwf_advance!`), not this step's.
    dt = min(Dynamiq.suggested_dt(terms, seq.tol; integrator = integrator),
             longest > 0 ? longest : Inf)

    (isfinite(dt) && dt > 0) || throw(ArgumentError(
        "cannot derive a time step: the sequence has no Hamiltonian terms and no " *
        "instruction durations. Pass an explicit step, e.g. Sequence(1e-9)."))
    return dt
end

"""
    compile(system::System, sequence::Sequence; initial_state = system.initial_state,
            density_matrix = false, integrator = Chebyshev(), rng, kwargs...) -> SimulationJob

Compile a System and Sequence into an executable SimulationJob with preallocated single-shot storage.

The job works on a **private copy** of `system`: compiling and playing it never changes
the system's fields or atoms, and two jobs compiled from one system are independent.
A change to the system after `compile` takes effect at the next `compile`.

Builds heterogeneous time grids when the Sequence has per-instruction `dt` or `downsample`
overrides, enabling cost optimization across protocol phases.

# Arguments
- `system`: System specification (atoms, beams, nodes, detectors)
- `sequence`: Pulse sequence to execute (instruction list with base timestep `dt`).
  Individual instructions can override `dt` and `downsample` via `push!` keyword arguments.
- `initial_state`: Initial quantum state (default: the system's; empty for a classical run)
- `density_matrix`: Use density matrix formalism if `true` (default: `false`)
- Additional keyword arguments are treated as parameter overrides (e.g. `Ω = 2π*1e6`).
  A keyword that names no `Parameter` of the system or sequence is an error; the
  keywords of `play` (`shots`, `savefinalstate`, …) are passed through.

# Returns
- `SimulationJob` ready for execution, containing single-shot detector output buffers

# Per-Instruction Customization

```julia
seq = Sequence(1e-8; downsample=1)
push!(seq, Pulse(...; dt=1e-9))       # fine timestep for accuracy
push!(seq, Wait(1e-6; downsample=10))  # coarse output for efficiency
job = compile(sys, seq)  # builds per-instruction time grids automatically
```

# Notes
- Compiles all DAG nodes: samples parameter values and updates fields in-place
- Detectors are automatically type-specialized to avoid dynamic dispatch
- Detector outputs are preallocated views into storage, avoiding allocations during simulation
- Time grids are heterogeneous when per-instruction overrides are present
- Each call to `compile()` creates a single-shot job. Multi-shot execution in `play()`
  uses thread-local copies of this job, with results aggregated into output matrices.
"""
function compile(user_sys::System, seq::Sequence;
    initial_state = user_sys.initial_state,
    density_matrix = false,
    integrator::Dynamiq.AbstractIntegrator = Dynamiq.Chebyshev(),
    rng = Random.default_rng(),
    kwargs...)

    isempty(seq) && throw(ArgumentError("compile: the sequence has no instructions"))
    initial_state = _tovector(initial_state)
    param_values = _parameter_values(kwargs)
    parameter_names = _check_parameters(user_sys, seq, param_values)

    # The job's own copy of the system: every node's field, atom and detector spec
    # below is the copy's, so the per-shot values written into them never reach
    # `user_sys`. The user's handles (the coupling a `Pulse` names, the array a
    # `MoveCol` moves) are redirected to the copy's objects through `cache`, which
    # `resolve` consults first.
    sys = _snapshot(user_sys)
    _bind_quantization_axis!(sys)
    cache = _handle_map(user_sys, sys)
    _check_photodetectors(sys, density_matrix)

    # Beams before atoms (polarizabilities, initial positions), atoms before fields
    # (position-dependent couplings and light shifts).
    sorted_nodes = _topological_sort(sys.nodes)
    trapping, beams = _compile_beams!(sys, sorted_nodes, cache, rng, param_values)
    atoms = _compile_atoms!(sys, beams, rng, param_values)
    fields, jumps, n_auto_fields, clicks_jumps =
        _compile_fields!(sys, sorted_nodes, atoms, trapping, rng, param_values)
    # Again: a `LightShiftNode` builds a new field at every `compile`.
    _bind_node_outputs!(cache, user_sys, sys)
    resolve_target = obj -> resolve(obj, param_values; cache=cache, rng=rng)

    qstate = _initial_qstate!(sys, user_sys, initial_state, density_matrix)
    lowered = _lower_sequence(seq, atoms, fields, cache, resolve_target, integrator, qstate)
    grid = _time_grids(lowered.step_counts, lowered.dts, lowered.downsamples)
    detectors, detector_outputs, detector_grids =
        _build_detectors(sys, grid, clicks_jumps, resolve_target)

    # What a shot starts from (see `_reset_shot!`): modifiers move and ramp the
    # trapping beams in place, and a shot moves the atoms.
    initial_beams = AbstractBeam[copy(b) for b in trapping]
    initial_atoms = [copy(a) for a in atoms]
    noise_bases = Any[(m, copy(m.vals)) for ms in lowered.modifiers for m in ms
                      if m isa AmplitudeModifier && m.field isa NoisyField]
    _draw_noise!(noise_bases, rng)

    return SimulationJob(qstate, qstate === nothing ? nothing : copy(qstate),
                        atoms, beams, initial_beams, initial_atoms, fields,
                        n_auto_fields, jumps,
                        lowered.modifiers, lowered.boundary_modifiers, detectors, grid.local_tspans,
                        detector_outputs, detector_grids, grid.times, lowered.downsamples,
                        lowered.dts, seq.tol, integrator, sys, parameter_names, param_values,
                        noise_bases)
end

# A keyword may name any `Parameter` of the system or the sequence; a replay only the
# system's, since instructions are resolved at `compile` only. Returns the latter.
function _check_parameters(user_sys, seq, param_values)
    parameter_names, seq_names = Set{Symbol}(), Set{Symbol}()
    _collect_parameters!(parameter_names, user_sys, Base.IdSet{Any}())
    _collect_parameters!(seq_names, seq, Base.IdSet{Any}())
    _check_parameter_names(union(parameter_names, seq_names), param_values)
    return setdiff!(parameter_names, seq_names)
end

# Photo (click) detectors count quantum jumps, which the master equation does not have.
function _check_photodetectors(sys, density_matrix)
    density_matrix && any(s -> s.kind === Dynamiq.PhotoDetector, sys.detector_specs) &&
        error("PhotoDetector (photon clicks) requires the statevector solver: call " *
              "play(...; density_matrix = false). The density-matrix solver has no " *
              "discrete quantum jumps to count.")
    return nothing
end

# Resolve the beam nodes and the quantization axis (the tensor light shift needs it),
# then every beam the atoms see: the System's trapping beams, then the coupling beams.
# The vector's eltype is taken from its content: `force` visits every beam for every
# atom at every step.
function _compile_beams!(sys, sorted_nodes, cache, rng, param_values)
    for node in sorted_nodes
        (node isa BeamNode || node isa QuantizationAxisNode) &&
            compile_node!(node, sys.basis, rng, param_values)
    end
    trapping = AbstractBeam[resolve(b, param_values; cache=cache, rng=rng) for b in sys.beams]
    beams = [b for b in vcat(trapping, _coupling_beams(sorted_nodes))]
    return trapping, beams
end

# Place the atoms (positions and velocities may be sampled) and compute their
# polarizabilities in the resolved beams.
function _compile_atoms!(sys, beams, rng, param_values)
    q_axis = getquantizationaxis(sys)
    _set_photon_dipoles!(sys, q_axis)
    tensor_pairs = _tensor_may_vary(sys) ? :all : :fit
    return [initialize!(sys.atoms[i], sys.atoms[i].inner;
                        beams=beams, rng=rng, param_values=param_values,
                        q_axis=q_axis, tensor_pairs=tensor_pairs)
            for i in 1:length(sys.atoms)]
end

# Every field and jump of the remaining nodes, each in its declared switch state.
# The automatic light shifts lead `fields`: a trapping beam shifts every level with a
# polarizability at its wavelength, with no `add_*!` call (a coupling beam's effect is
# its coupling, so it gets none). They have no node; `n_auto_fields` counts them.
# `clicks_jumps` maps each PhotoDetector to every jump it counts (a manifold decay is
# one jump per sublevel channel).
function _compile_fields!(sys, sorted_nodes, atoms, trapping, rng, param_values)
    fields = AtomTwin.Dynamiq.AbstractField[]
    jumps = Jump[]
    append!(fields, _auto_light_shifts(sys, atoms, trapping))
    n_auto_fields = length(fields)
    clicks_jumps = Dict{String,Vector{Jump}}()
    for node in sorted_nodes
        (node isa BeamNode || node isa QuantizationAxisNode) && continue
        obj = compile_node!(node, sys.basis, rng, param_values)
        (obj isa AtomTwin.Dynamiq.AbstractField || obj isa Jump) && _reset_activity!(node, obj)
        if obj isa AtomTwin.Dynamiq.AbstractField
            push!(fields, obj)
        elseif obj isa Jump
            AtomTwin.Dynamiq.precompute!(obj, Vector)
            AtomTwin.Dynamiq.precompute!(obj, Matrix)
            push!(jumps, obj)
            if node isa DecayNode && node.clicks !== nothing
                push!(get!(clicks_jumps, node.clicks, Jump[]), obj)
            end
        end
    end
    return [f for f in fields], jumps, n_auto_fields, clicks_jumps   # eltype from content
end

# The initial quantum state, or `nothing` for a classical run. The detectors bind to
# this array (the job's live state); the user's system keeps a handle on it too, as
# `getqstate(sys)` documents.
function _initial_qstate!(sys, user_sys, initial_state, density_matrix)
    isempty(initial_state) && return nothing
    qstate = getqstate(sys, initial_state; density_matrix=density_matrix)
    sys.state[] = qstate
    user_sys.state[] = qstate
    return qstate
end

"""
    _lower_sequence(seq, atoms, fields, cache, resolve_target, integrator, qstate)

Resolve and [`lower`](@ref) every instruction. Returns per-instruction `modifiers`,
`boundary_modifiers`, `step_counts`, `dts` (the step actually used: `stepgrid` adjusts
the requested one so the duration is realised exactly and `downsample` divides the
step count) and `downsamples`.
"""
function _lower_sequence(seq, atoms, fields, cache, resolve_target, integrator, qstate)
    n = length(seq)
    modifiers = Vector{Any}(undef, n)
    boundary_modifiers = Vector{Any}(undef, n)
    step_counts = Vector{Int}(undef, n)
    dts = Vector{Float64}(undef, n)
    downsamples = Vector{Int}(undef, n)

    # Without a `dt`, bound ‖H‖ from the fields as they stand at the atoms' initial
    # positions (a `VdWInteraction` has no strength until its first update).
    Dynamiq.refresh_fields!(fields)
    derived_dt = seq.dt === nothing ? _derive_dt(seq, fields; integrator = integrator) : nothing

    _check_switched_beams(seq, cache)
    for (i, inst) in enumerate(seq)
        resolved = resolve_target(inst)
        dt_req = something(resolved.dt, seq.dt, derived_dt)
        ds = something(resolved.downsample, seq.downsample)
        dur = instruction_duration(resolved)
        ns = _staircase_samples(resolved)
        dt = dt_req
        if (ds > 1 || ns > 1) && dur > 0
            _, dt = stepgrid(dur, dt, ds; samples = ns)
        end
        mods, bmods, n_steps = lower(atoms, resolved, dt; resolve_target = resolve_target)
        # Narrowed: the solver calls `update!` on every modifier at every sub-step.
        modifiers[i] = isempty(mods) ? mods : identity.(mods)
        boundary_modifiers[i] = bmods
        step_counts[i] = n_steps
        dts[i] = (dur > 0 && n_steps > 0) ? dur / n_steps : dt_req
        downsamples[i] = ds
    end

    # The statevector solvers read a time-dependent drive once per step and do not
    # sub-divide; on a derived grid `tol` does not refine that.
    if qstate isa Vector && seq.dt === nothing &&
       any(i -> seq[i].dt === nothing && !isempty(modifiers[i]), 1:n)
        @warn """
        `Sequence(; tol)` with the statevector solver and a time-dependent drive.

        A shaped pulse, ramp or move is read once per step, and a sequence with
        no `dt` has as few steps as the Hamiltonian allows -- typically one per
        instruction. `tol` does not refine that, so the drive may be badly
        under-resolved. Give the sequence (or the instruction) a `dt` that
        resolves the drive, or use `density_matrix = true`, which sub-divides to
        meet `tol`.
        """ maxlog = 1
    end
    return (; modifiers, boundary_modifiers, step_counts, dts, downsamples)
end

"""
    _time_grids(step_counts, dts, downsamples) -> (; times, local_tspans, ds_offsets)

The solver grid (`local_tspans[i]`, a view per instruction of one absolute grid) and
the output grid `times` (every `downsamples[i]`-th step, and each instruction's final
step). An instruction with no steps (`On`, `Off`, `Wait(0)`) has no sample.
"""
function _time_grids(step_counts, dts, downsamples)
    n = length(step_counts)
    offsets = cumsum([0; step_counts])
    full_times = Vector{Float64}(undef, offsets[end])
    t0 = 0.0
    for i in 1:n
        full_times[offsets[i]+1:offsets[i+1]] .= range(t0 + dts[i], step=dts[i], length=step_counts[i])
        t0 += step_counts[i] * dts[i]
    end
    local_tspans = [view(full_times, offsets[i]+1:offsets[i+1]) for i in 1:n]

    ds_counts = [step_counts[i] == 0 ? 0 : max(1, cld(step_counts[i], downsamples[i])) for i in 1:n]
    ds_offsets = cumsum([0; ds_counts])
    times = Vector{Float64}(undef, ds_offsets[end])
    t0 = 0.0
    for i in 1:n
        step = downsamples[i] * dts[i]
        times[ds_offsets[i]+1:ds_offsets[i+1]] .= range(t0 + step, step=step, length=ds_counts[i])
        # The last sample is the instruction's final step.
        ds_counts[i] > 0 && (times[ds_offsets[i+1]] = t0 + step_counts[i] * dts[i])
        t0 += step_counts[i] * dts[i]
    end
    return (; times, local_tspans, ds_offsets)
end

# Output storage and the per-instruction detectors writing into views of it. Each
# per-instruction vector is narrowed to its content (`write_detectors!` runs once per
# output step); an empty one stays `AbstractDetector[]`, which the solvers accept.
function _build_detectors(sys, grid, clicks_jumps, resolve_target)
    (; times, ds_offsets) = grid
    specs = sys.detector_specs
    vals = Any[spec.ndims == 1 ? zeros(spec.eltype, length(times)) :
                                 zeros(spec.eltype, length(times), spec.ndims) for spec in specs]
    detectors = Vector{Any}(undef, length(ds_offsets) - 1)
    for i in eachindex(detectors)
        rows = ds_offsets[i]+1:ds_offsets[i+1]
        dets = map(eachindex(specs)) do j
            v = ndims(vals[j]) == 1 ? view(vals[j], rows) : view(vals[j], rows, :)
            build_detector(specs[j], view(times, rows), v, resolve_target, sys)
        end
        detectors[i] = isempty(dets) ? AbstractDetector[] : identity.(dets)
    end

    # Bind each PhotoDetector to the jumps it counts (`add_decay!(...; clicks)`).
    if !isempty(clicks_jumps)
        for ds in detectors, d in ds
            d isa Dynamiq.PhotoDetector || continue
            js = get(clicks_jumps, d.name, nothing)
            js === nothing && error("PhotoDetector \"$(d.name)\" is attached but not " *
                "bound to a decay; pass it to add_decay!(...; clicks = spec).")
            d.jumps = js
        end
    end

    outputs = Dict{String, Any}(specs[j].params.name => vals[j] for j in eachindex(specs))
    grids = Dict{String, Any}(spec.params.name => _detector_grid(spec, times)
                              for spec in specs if spec.tspan !== nothing)
    return detectors, outputs, grids
end

"""
    recompile!(job::SimulationJob; rng = Random.default_rng(), kwargs...)
    recompile!(job::SimulationJob, sys::System; kwargs...)

Reinitialize a `SimulationJob` for a new Monte Carlo trajectory.

Updates all DAG node outputs in-place (re-sampling parameter values and noise),
reinitializes atom velocities, resets the quantum state, and zeroes detector outputs.
Works on the job's own copy of the system (`job.system`); the `sys` argument of the
two-argument form is accepted for compatibility and not read.

Additional keyword arguments set the system's parameter values (as `compile`; the
sequence's are fixed at `compile`) and the job remembers them: a parameter not named keeps the value it was last given, by
`compile`, `recompile!` or `play`, else its default. So `recompile!(job; Δ = x);
play(job, sys)` and `play(job, sys; Δ = x)` are the same sweep step.

# Thread Safety
Safe to call on thread-local job copies (`_snapshot(job)`, which copies the job's
system with it). MUST NOT be called on a job another thread is running.
"""
recompile!(job::SimulationJob, ::System; kwargs...) = recompile!(job; kwargs...)

function recompile!(job::SimulationJob;
                    rng = Random.default_rng(),
                    kwargs...)

    new_values = _parameter_values(kwargs)
    _check_replay_names(job, new_values)
    param_values = merge!(job.param_values, new_values)
    sys = job.system
    sorted_nodes = _topological_sort(sys.nodes)
    _reset_shot!(job, sorted_nodes)

    # Phase 1: recompile BeamNodes and the quantization axis first (a sampled axis
    # reaches the beam-derived couplings through the axis node, see
    # `_bind_quantization_axis!`)
    for node in sorted_nodes
        (node isa BeamNode || node isa QuantizationAxisNode) &&
            recompile_node!(node, nothing, rng, param_values)
    end

    # Collect beams for atom reinitialization. `job.beams` is the trapping beams
    # followed by the compile-time coupling beams (see `compile`); take only the
    # former, since the coupling beams were just re-resolved.
    resolved_coupling = _coupling_beams(sorted_nodes)
    all_beams = vcat(job.beams[1:length(job.initial_beams)], resolved_coupling)

    # Phase 2: reinitialize atoms, with the same quantization axis `compile`
    # used. The tensor polarizability depends on it, so omitting it recomputes α
    # against ẑ from the second shot on.
    q_axis = getquantizationaxis(sys)
    _set_photon_dipoles!(sys, q_axis)
    for i in 1:length(sys.atoms)
        initialize!(sys.atoms[i], job.atoms[i]; beams=all_beams, rng=rng,
                    param_values=param_values, q_axis=q_axis)
    end

    # The automatic light shifts carry α in their operator (they have no node,
    # so the walk below does not reach them). Keep them in step with the α just
    # recomputed; a no-op unless α changed.
    for k in 1:job.n_auto_fields
        _refresh_auto_shift!(job.fields[k])
    end

    # Phase 3: recompile remaining nodes.
    _foreach_job_output(job, sorted_nodes) do node, f
        if node isa DecayNode
            recompile_node!(node, f, rng, param_values; basis = sys.basis)   # cheap unless resampled
        else
            recompile_node!(node, f, rng, param_values)
        end
    end

    _draw_noise!(job.noise_bases, rng)
    return job
end

# original => copy for everything a user may hold a handle to (what `add_*!` and
# `System` hand out): node outputs (fields, jumps), trapping beams, atom wrappers
# and their inner atoms. An explicit walk, because `_snapshot` records no map for
# immutable structs (`Detuning` is one).
function _handle_map(user_sys::System, sys::System)
    cache = IdDict{Any, Any}()
    _bind_node_outputs!(cache, user_sys, sys)
    for (u, c) in zip(user_sys.beams, sys.beams)
        _bind!(cache, u, c)
    end
    for (u, c) in zip(user_sys.atoms, sys.atoms)
        _bind!(cache, u, c)
        _bind!(cache, u.inner, c.inner)
    end
    return cache
end

_bind!(cache, u, c) = (cache[u] = c; cache[c] = c)

function _bind_node_outputs!(cache, user_sys::System, sys::System)
    for (u, c) in zip(user_sys.nodes, sys.nodes)
        fu, fc = node_output(u), node_output(c)
        (fu isa AtomTwin.Dynamiq.AbstractField || fu isa Jump) && _bind!(cache, fu, fc)
        fu isa NoisyField && _bind!(cache, fu.coupling, fc.coupling)
    end
    return cache
end

# The coupling beams the atoms see (polarizability, dipole force): every `BeamNode`'s
# resolved beam except a plane wave, which has no profile to trap with (its
# radiation pressure is the `PlanarCoupling`'s own).
_coupling_beams(sorted_nodes) = AbstractBeam[n._compiled[] for n in sorted_nodes
                                             if n isa BeamNode && !(n._compiled[] isa PlanarBeam)]

# Put the atoms back where `compile` left them: position, velocity, and the motion
# caches of the previous run. A replayed shot 1 runs from here; `recompile!` then
# re-initialises them for a fresh draw.
function _restore_atoms!(job::SimulationJob)
    for (a, a0) in zip(job.atoms, job.initial_atoms)
        copyto!(a.x, a0.x); copyto!(a.v, a0.v)
        Dynamiq.reset_force!(a)
        fill!(a._Eb, 0.0)
    end
    return job
end

# An automatic light shift's α, from its atom's as `initialize!` just left it.
function _refresh_auto_shift!(f::StarkShiftAC)
    α = f.atom.alpha[getwavelength(f.beam)][f.level]
    α == f.alpha || Dynamiq.set_alpha!(f, α)
end
function _refresh_auto_shift!(f::Dynamiq.StarkShiftACTensor)
    α = f.atom.alpha_off[getwavelength(f.beam)]
    α == f.alpha || Dynamiq.set_alpha!(f, α)
end

"""
    _reset_shot!(job, sorted_nodes = _topological_sort(job.system.nodes))

Put back everything a run mutates, as `compile` left it: the trapping beams (moved
and ramped in place by modifiers), the atoms, the quantum state, the detector
outputs (a `PhotoDetector` accumulates) and every field's switch state (a sequence
may end with a coupling on). The one list of it: the first shot of a `play` and
every `recompile!` start here, and something a run mutates belongs here.
"""
function _reset_shot!(job::SimulationJob, sorted_nodes = _topological_sort(job.system.nodes))
    for (b, b0) in zip(job.beams, job.initial_beams)    # trapping beams lead `job.beams`
        restore_beam!(b, b0)
    end
    _restore_atoms!(job)
    job.state === nothing || (job.state .= job.initial_state)
    foreach(vals -> fill!(vals, 0.0), values(job.detector_outputs))
    _foreach_job_output(_reset_activity!, job, sorted_nodes)
    return job
end

# Call `fn(node, output)` for every DAG node that produced a field or jump, with
# the JOB's own copy of that output. `job.fields` begins with `n_auto_fields`
# automatic light shifts that have no node, so the walk starts past them. Jumps are
# in node order too.
function _foreach_job_output(fn, job::SimulationJob, sorted_nodes)
    fi, ji = job.n_auto_fields, 0
    for node in sorted_nodes
        node isa BeamNode && continue
        obj = node_output(node)
        if obj isa AtomTwin.Dynamiq.AbstractField
            fn(node, job.fields[fi += 1])
        elseif obj isa Jump
            fn(node, job.jumps[ji += 1])
        end
    end
    return nothing
end

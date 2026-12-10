# `_snapshot` (the copy a job takes of its System, and play of its job) against
# `deepcopy`: the same graph -- types, values, aliasing -- and the same objects
# shared with the original. Systems below cover the node, field, beam, atom,
# detector and noise types; a new type in them is checked without listing it.

using AtomTwin.Units: MHz, kHz, µm, nm, mW, µK, amu

# `a` and `b` are the same graph: equal types and values, and a mutable object of
# `a` paired with exactly one of `b` (aliasing kept, none added).
function same_graph(a, b, fwd = IdDict{Any,Any}(), rev = IdDict{Any,Any}())
    typeof(a) === typeof(b) || return false
    a isa Random.AbstractRNG && return true      # NoisyField draws a fresh one per copy
    isbitstype(typeof(a)) && return isequal(a, b)
    a isa Union{String, Symbol, Module, Type} && return a == b
    if ismutable(a)
        haskey(fwd, a) && return fwd[a] === b
        haskey(rev, b) && return false
        fwd[a] = b; rev[b] = a
    end
    if a isa AbstractDict
        length(a) == length(b) || return false
        return all(((k, v),) -> haskey(b, k) && same_graph(v, b[k], fwd, rev), a)
    elseif a isa Array
        size(a) == size(b) || return false
        for i in eachindex(a)
            isassigned(a, i) == isassigned(b, i) || return false
            isassigned(a, i) && !same_graph(a[i], b[i], fwd, rev) && return false
        end
        return true
    end
    for i in 1:nfields(a)
        isdefined(a, i) == isdefined(b, i) || return false
        isdefined(a, i) && !same_graph(getfield(a, i), getfield(b, i), fwd, rev) && return false
    end
    return true
end

# Every mutable object reachable from `x`.
function mutables!(s, x)
    (isbitstype(typeof(x)) || x isa Union{Symbol, Module, Type, Method}) && return s
    if ismutable(x)
        x in s && return s
        push!(s, x)
    end
    if x isa AbstractDict
        foreach(((k, v),) -> (mutables!(s, k); mutables!(s, v)), x)
    elseif x isa Array
        foreach(i -> isassigned(x, i) && mutables!(s, x[i]), eachindex(x))
    else
        foreach(i -> isdefined(x, i) && mutables!(s, getfield(x, i)), 1:nfields(x))
    end
    return s
end
shared(x, y) = Set(objectid(o) for o in intersect(mutables!(Base.IdSet{Any}(), x),
                                                 mutables!(Base.IdSet{Any}(), y)))

function snapshot_systems()
    systems = Pair{String,Any}[]

    g, r = Level("g"), Level("r")
    a1, a2 = Atom(; levels = [g, r]), Atom(; levels = [g, r])
    s = System([a1, a2])
    c1 = add_coupling!(s, a1, g => r, 2π * 1e6; active = false)
    add_coupling!(s, a2, g => r, Parameter(:Ω, 2π * 1e6; std = 2π * 1e4); active = false)
    add_interaction!(s, (a1, a2), (r, r) => (r, r), Parameter(:V, 2π * 4e6))
    add_dephasing!(s, a1, r, 2π * 0.3e6)
    add_detuning!(s, a2, r, Parameter(:Δ, 0.0) + 2π * 1e5; active = false)
    add_detector!(s, PopulationDetectorSpec(a1, r; name = "P1"))
    add_detector!(s, CoherenceDetectorSpec(a2, g => r; name = "C2"))
    q = Sequence(1e-8); push!(q, Pulse(c1, 1e-7))
    push!(systems, "two atoms, interaction, parameters" => (s, q, [g, g]))

    g, e = Level("g"), Level("e")
    a = Atom(; levels = [g, e])
    s = System(a)
    c = add_coupling!(s, a, g => e, 2π * 1e6; noise = LaserPhaseNoiseModel(), active = false)
    add_decay!(s, a, e => g, 2π * 1e5)
    add_detector!(s, FieldDetectorSpec(c; name = "c"))
    q = Sequence(1e-8); push!(q, Pulse(c, 1e-7))
    push!(systems, "noisy coupling" => (s, q, [g]))

    gm = HyperfineManifold(0//1, 0; label = "¹S₀", term = l"1S0", g_F = 0.0)
    em = HyperfineManifold(1//1, 1; label = "³P₁", term = l"3P1", g_F = 1.5)
    yb = Ytterbium174Atom(; levels = [gm..., em...], v_init = maxwellboltzmann(T = 6µK))
    s = System(yb, GaussianBeam(λ = 532nm, w0 = 1µm, P = 10mW))
    add_quantization_axis!(s, [1.0, 0.0, 0.0])
    Ω = 2π * 30kHz
    σp = add_coupling!(s, yb, gm => em, 0.0, Ω, 0.0;
                       beam = PlanarBeam(556nm, 1.0, [1.0, 0, 0], [0.0, 1, 1im]), active = false)
    for lv in em.levels
        add_detuning!(s, yb, lv, -2π * 100kHz)
    end
    pd = PhotoDetectorSpec(name = "photons")
    add_detector!(s, pd)
    add_decay!(s, yb, em[1] => gm[0], 2π * 182kHz; λ = 556nm, dipole = [0.0, 1, 1im], clicks = pd)
    add_detector!(s, MotionDetectorSpec(yb; dims = [1, 2, 3], name = "r"))
    q = Sequence(1e-6); push!(q, Pulse(σp, 1e-5))
    push!(systems, "Yb-174 in a tweezer, plane-wave drive, photon clicks" => (s, q, [gm[0]]))

    ta = TweezerArray(λ = 759nm, w0 = 1µm, P_total = 50mW, row_freqs = [-1.0, 1.0] * MHz,
                      col_freqs = [-1.0, 0.0, 1.0] * MHz, dx = 3µm / MHz, dy = 3µm / MHz)
    atoms = [Ytterbium171Atom(; levels = [Level("1S0")], x_init = copy(ta[1, k].r0))
             for k in 1:2]
    s = System(atoms, [ta])
    add_detector!(s, MotionDetectorSpec(atoms[1]; dims = [1, 2], name = "a1"))
    add_detector!(s, MotionDetectorSpec(ta[1, 1]; dims = [1, 2], name = "b11"))
    q = Sequence(1e-6); push!(q, MoveCol(ta, [1], 1µm, 1e-5))
    push!(systems, "tweezer array" => (s, q, nothing))

    return systems
end

@testset "_snapshot is deepcopy: $name" for (name, (sys, seq, init)) in snapshot_systems()
    snap, deep = AtomTwin._snapshot(sys), deepcopy(sys)
    @test snap isa System
    @test same_graph(deep, snap)
    @test shared(sys, snap) == shared(sys, deep)
    @test same_graph(copy(sys), deep)
    # The per-thread job copies.
    job = init === nothing ? AtomTwin.compile(sys, seq) : AtomTwin.compile(sys, seq; initial_state = init)
    @test same_graph(deepcopy(job), AtomTwin._snapshot(job))
    @test shared(job, AtomTwin._snapshot(job)) == shared(job, deepcopy(job))
end

# The generated method copies AtomTwin's own types; this one has each case of a
# mutable struct it must handle: a `const` field, an undefined field, a cycle.
@eval AtomTwin mutable struct _SnapshotProbe
    const a::Vector{Float64}
    b::Any
    c::Vector{Int}
    _SnapshotProbe(a) = new(a)
end

@testset "_snapshot of a mutable struct: const field, undefined field, cycle" begin
    x = AtomTwin._SnapshotProbe([1.0, 2.0]); x.b = x
    y = AtomTwin._snapshot(x)
    @test y !== x && y.b === y
    @test y.a == x.a && y.a !== x.a
    @test !isdefined(y, :c)
end

@testset "_snapshot shares immutable values and copies the rest" begin
    S = AtomTwin._snapshot
    l = Level("g"); p = Parameter(:x, 1.0)
    @test S(l) === l && S(p) === p && S((l, 2 => p)) === (l, 2 => p)
    v = [1.0, 2.0]; r = Ref(v)
    x = S((v, r, view(v, 1:1)))              # aliasing within the copy is kept
    @test x[1] == v && x[1] !== v && x[2][] === x[1] && parent(x[3]) === x[1]
    d = Dict(l => [1.0])
    @test S(d)[l] == [1.0] && S(d)[l] !== d[l]
    @test AtomTwin._is_value(typeof(l)) && !AtomTwin._is_value(typeof(r))
    # The comparison above sees a value and an aliasing difference.
    w = [1.0]
    @test !same_graph([1.0], [2.0]) && !same_graph((w, w), ([1.0], [1.0]))
end

@testset "a type with its own deepcopy_internal has its own _snapshot" begin
    for m in methods(Base.deepcopy_internal)
        Base.moduleroot(m.module) === AtomTwin || continue
        T = Base.unwrap_unionall(m.sig).parameters[2]
        @test which(AtomTwin._snapshot, Tuple{T, IdDict{Any,Any}}).sig != which(
              AtomTwin._snapshot, Tuple{Any, IdDict{Any,Any}}).sig
    end
end

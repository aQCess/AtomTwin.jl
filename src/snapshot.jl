#==============================================================================
SNAPSHOT: the private copy a job takes of its System (and play of its job)

`deepcopy` semantics, at a fraction of the cost. Base's generic `deepcopy` walks
every struct by reflection, dispatching on each field at run time, and rebuilds
immutable data (a `Level`, a `Parameter`) that cannot change. Here:

- a type that is immutable all the way down -- isbits, strings, symbols, and
  immutable structs of those -- is shared; this is decided from the type alone,
  so a new type is classified without being registered;
- AtomTwin's own types are copied field by field by a method generated for the
  type, every mutable object once (the map `d` keeps aliasing, as `deepcopy`'s
  does), with the field types known at compile time;
- `Array`, `Dict` and the Base wrappers AtomTwin builds on (`Ref`, tuples,
  `Pair`, `SubArray`) have methods here;
- any other type (an RNG, a lock) gets Base's `deepcopy_internal`, through the
  same map.

A type that needs other semantics adds a method `_snapshot(x::T, d)` that
returns a `T` and records a mutable copy in `d` (see `NoisyField`). A type with
its own `Base.deepcopy_internal` needs one: the test suite checks this.
==============================================================================#

"""
    _snapshot(x) -> typeof(x)

A deep copy of `x` with `deepcopy` semantics (aliasing within `x` kept, nothing
mutable shared with `x`), sharing what is immutable all the way down. Used for the
`System` a job owns, `copy(::System)` and the per-thread job copies.
"""
_snapshot(x) = _snapshot(x, IdDict{Any,Any}())

# Immutable all the way down, from the type alone. Run by the generators below,
# so it must not gain methods later.
function _is_value(@nospecialize T)
    isbitstype(T) && return true
    (T === String || T === Symbol || T === Module) && return true
    (isconcretetype(T) && !ismutabletype(T) && fieldcount(T) > 0) || return false
    return all(i -> _is_value(fieldtype(T, i)), 1:fieldcount(T))
end

# Types copied by the generated method: AtomTwin's (Dynamiq's included) and the
# immutable Base wrappers they are built from. Everything else follows Base.
_owns_copy(@nospecialize T) =
    Base.moduleroot(parentmodule(T)) === AtomTwin ||
    T <: Union{Tuple, NamedTuple, Pair, Base.RefValue, SubArray}

# `_is_value` as a compile-time constant.
@generated _valuetype(::Type{T}) where {T} = _is_value(T)

# The two runtime calls a copy of a mutable struct needs: allocate it before its
# fields (so a cycle can come back to it), and set a `const` field, which `setfield!`
# refuses. Base's `deepcopy_internal` makes the same calls (base/deepcopy.jl); were
# they to go, `_snapshot(x) = deepcopy(x)` gives the same copy, only slower.
@inline _new_uninit(::Type{T}) where {T} = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T
@inline _set_field!(y, i::Int, v) = ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, i - 1, v)

@generated function _snapshot(x, d::IdDict{Any,Any})
    T = x
    _is_value(T) && return :x
    _owns_copy(T) || return :(Base.deepcopy_internal(x, d)::$T)
    n = fieldcount(T)
    field(i) = :(_snapshot(getfield(x, $i), d)::$(fieldtype(T, i)))
    if ismutabletype(T)
        sets = map(1:n) do i
            set = Base.isconst(T, i) ?
                :(_set_field!(y, $i, $(field(i)))) :
                :(setfield!(y, $i, $(field(i))))
            isbitstype(fieldtype(T, i)) ? set : :(isdefined(x, $i) && $set)
        end
        return quote
            c = get(d, x, nothing)
            c === nothing || return c::$T
            y = _new_uninit($T)
            d[x] = y              # before the fields: a cycle comes back to `y`
            $(sets...)
            return y
        end
    elseif T <: Tuple
        return :(tuple($(map(field, 1:n)...)))
    elseif T <: NamedTuple
        return :($T(tuple($(map(field, 1:n)...))))
    else
        # Only trailing fields can be undefined in an immutable struct.
        guard = isbitstype(fieldtype(T, n)) ? nothing :
                :(isdefined(x, $n) || return Base.deepcopy_internal(x, d)::$T)
        return quote
            $guard
            $(Expr(:new, T, map(field, 1:n)...))
        end
    end
end

function _snapshot(x::Array{T}, d::IdDict{Any,Any}) where {T}
    c = get(d, x, nothing)
    c === nothing || return c::typeof(x)
    _valuetype(T) && return d[x] = copy(x)
    y = similar(x)
    d[x] = y
    @inbounds for i in eachindex(x)
        isassigned(x, i) && (y[i] = _snapshot(x[i], d))
    end
    return y
end

function _snapshot(x::Dict{K,V}, d::IdDict{Any,Any}) where {K,V}
    c = get(d, x, nothing)
    c === nothing || return c::typeof(x)
    if _valuetype(K) || all(k -> _valuetype(typeof(k)), keys(x))
        # The keys are shared, so the hash table is too: copy it, then the values.
        y = copy(x)
        d[x] = y
        _valuetype(V) || map!(v -> _snapshot(v, d), values(y))
        return y
    end
    y = empty(x)
    d[x] = y
    sizehint!(y, length(x))
    for (k, v) in x
        y[_snapshot(k, d)] = _snapshot(v, d)
    end
    return y
end

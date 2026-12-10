"""
Recover effective quantum channels from simulated experiments using process tomography.
"""


"""
    pauli_input_states(levels::Vector{<:AbstractLevel})

Generate the minimal set of input states for single-qubit process tomography:
`|0⟩`, `|1⟩`, `|+⟩ = (|0⟩+|1⟩)/√2`, and `|+i⟩ = (|0⟩+i|1⟩)/√2`.
Returns a Vector of `AbstractLevel` and `Superposition` instances, suitable for use in `getqstate`.
"""
function pauli_input_states(levels::Vector{<:AbstractLevel})
    zero, one = levels
    s2 = 1/sqrt(2)
    [
        zero,                              # |0⟩
        one,                               # |1⟩
        s2*zero + s2*one,                  # |+⟩
        s2*zero + im*s2*one                # |+i⟩
    ]
end

"""
    input_statevectors(system, kets; density_matrix=true)

Generate initial density matrices or statevectors (per `density_matrix`)
for each input state in `kets` by calling `getqstate(system, [ket])` for each.
Returns a Vector of statevectors or density matrices.
"""
function input_statevectors(system, kets; density_matrix=true, kwargs...)
    [getqstate(system, [ket]; density_matrix=density_matrix) for ket in kets]
end

"""
    simulate_process(sys, seq, input_states; density_matrix=nothing, shots=1, kwargs...)

Simulate the quantum process for each input state in `input_states` by calling
`play` for each, properly initializing the system for process tomography analysis.

- If `density_matrix` is not specified:
    - Uses deterministic evolution (`density_matrix = true`) when `shots == 1`.
    - Uses quantum trajectories (`density_matrix = false`) when `shots > 1`.

- If `density_matrix = true`, returns the final density matrix for each input,
  averaging over all shots if `shots > 1`.

- If `density_matrix = false`, runs quantum trajectory simulations. For `shots > 1`,
  returns the average output density matrix constructed from the projectors of each trajectory.
  For `shots == 1`, emits a warning and returns the projector of the single statevector.

Returns a vector of estimated output density matrices (one per input state).

All additional keyword arguments are forwarded to `play`.
"""
function simulate_process(sys, seq, input_states; density_matrix=nothing, shots=1, rng=nothing, kwargs...)
    # Set default for density_matrix if not provided
    _density_matrix = isnothing(density_matrix) ? (shots == 1) : density_matrix

    n_states = length(input_states)
    output_states = Vector{Any}(undef, n_states)

    # Save sys.state[] so process_tomography does not leave sys mutated.
    saved_state = sys.state[]

    # Use an explicit generator (not the task-local default_rng) so that
    # Threads.@threads task-spawning inside play cannot perturb the RNG state
    # between the four sequential play calls. Without this, the variable number
    # of RNG draws consumed by @threads would make recompile! see a different
    # Ω draw before each play call, breaking determinism across test runs.
    sim_rng = something(rng, Random.Xoshiro(rand(Random.default_rng(), UInt)))

    # Compile once with first state
    job = compile(sys, seq; initial_state=[input_states[1]],
                  density_matrix=_density_matrix, rng=sim_rng, kwargs...)
    # Warn once if needed
    if !_density_matrix && shots == 1
        @warn "Too few shots to construct density matrix" maxlog=1
    end

    for (idx, stvec) in enumerate(input_states)
        # The input goes to `play`, which re-resolves the job and starts every
        # shot from it. Setting only `sys.state[]` here -- which the solvers never
        # read -- ran every input from the first.
        result = play(job, sys; initial_state=[stvec], savefinalstate=true,
                      shots=shots, rng=sim_rng, kwargs...)
        states = result.final_states

        if _density_matrix
            # Average density matrices
            avg_rho = length(states) == 1 ? states[1] : sum(states) ./ shots
        else
            # Construct density matrix from state vectors
            avg_rho = sum(psi * psi' for psi in states) ./ shots
        end

        output_states[idx] = avg_rho
    end

    # Restore sys.state[] to what it was before simulate_process was called.
    sys.state[] = saved_state

    output_states
end



"""
    build_choi_matrix(input_vecs, outputs, comp_indices)

Construct the unnormalized Choi matrix for the process, restricted to the computational subspace
(indices supplied via `comp_indices`). Reconstructs the action on the operator basis
using outputs for |0⟩, |1⟩, |+⟩, |+i⟩.

Returns a complex `d^2 × d^2` matrix in the standard Choi (swap) convention:
Choi_{ik, jl} = [𝔈(|i⟩⟨j|)]_{k,l}
"""
function build_choi_matrix(input_vecs, outputs, comp_indices)
    function block(mat)
        mat[comp_indices, comp_indices]
    end
    d = 2
    ρ0, ρ1, ρp, ρpi = (block(x) for x in outputs)

    E1_out = ρ0
    E4_out = ρ1
    E2_out = (ρp - 0.5*ρ0 - 0.5*ρ1 + im*(ρpi - 0.5*ρ0 - 0.5*ρ1)) / 2
    E3_out = (ρp - 0.5*ρ0 - 0.5*ρ1 - im*(ρpi - 0.5*ρ0 - 0.5*ρ1)) / 2

    outs = [E1_out, 2*E2_out, 2*E3_out, E4_out]  # <<< Multiply off-diagonals by 2!
    choi = zeros(ComplexF64, d^2, d^2)
    for i in 1:d, j in 1:d
        Eij_out = outs[(i-1)*d + j]
        for k in 1:d, l in 1:d
            choi[(i-1)*d + k, (j-1)*d + l] = Eij_out[k, l]
        end
    end
    return choi
end

function pauli_matrices()
    I = [1.0 0.0; 0.0 1.0]
    X = [0.0 1.0; 1.0 0.0]
    Y = [0.0 -im; im 0.0]
    Z = [1.0 0.0; 0.0 -1.0]
    return [I, X, Y, Z]
end

"""
    choi_to_ptm(choi)

Convert a Choi matrix `choi` into the corresponding Pauli transfer matrix (PTM)
for a single-qubit channel, using the `{I, X, Y, Z}` basis.
"""
function choi_to_ptm(choi)
    paulis = pauli_matrices()   # expects length 4 for qubit case
    d = Int(round(sqrt(size(choi, 1))))
    if size(choi,1) != d^2 || size(choi,2) != d^2
        error("choi must be d^2 x d^2")
    end

    # --- reshuffle (Choi -> superoperator S) using permutedims ---
    # reshape choi into 4-index tensor J[i,j,k,l] with i,j,k,l in 1:d.
    J4 = reshape(choi, (d, d, d, d))          # J4[a,b,c,d] corresponds to choi linear indexing
    # Permute to get indices arranged as (i,k,j,l) so that S_{(i,k),(j,l)} = J_{i,j,k,l}
    Jperm = permutedims(J4, (1, 3, 2, 4))     # dims: (i, k, j, l)
    S = reshape(Jperm, (d^2, d^2))            # now S * vec(A) = vec(E(A))

    # --- compute PTM in the Pauli basis ---
    # normalization factor: for Pauli basis used as {I, X, Y, Z} we use 1/d
    PTM = zeros(eltype(choi), length(paulis), length(paulis))
    for j in 1:length(paulis)
        Pj_vec = paulis[j][:]  # vec uses column-major ordering (Julia default)
        Epj_vec = S * Pj_vec
        Epj = reshape(Epj_vec, (d, d))
        for i in 1:length(paulis)
            PTM[i, j] = (1 / d) * tr(paulis[i] * Epj)
        end
    end

    return PTM
end



"""
    extract_kraus_operators(choi)

Extract Kraus operators from a Choi matrix `choi` via its singular-value
decomposition, discarding numerically negligible singular values.
"""
function extract_kraus_operators(choi; tol=1e-12)
    d = trunc(Int, sqrt(size(choi,1)))
    U, S, V = svd(choi)
    [
        reshape(U[:,i], d, d) * sqrt(S[i])
        for i in 1:length(S)
        if S[i] > tol
    ]
end

"""
    process_tomography(sys, seq, atoms, levels; output_levels = levels, leakage = false,
                       frame = nothing, lost = nothing, initial_state = nothing,
                       shots = 1, density_matrix = shots == 1, rng = nothing, kwargs...)

Quantum process tomography of the channel `seq` applies to the qubits held by `atoms` — one
atom, or a vector of N atoms — in `levels`: `[|0⟩, |1⟩]` for every atom, or one such pair per
atom.

The 4ᴺ product inputs {|0⟩, |1⟩, |+⟩, |+i⟩}^⊗N are run through `play`, as one density-matrix
run or `shots` quantum trajectories, with the same random draws for every input: the same
sampled positions, velocities and parameters, shot by shot. Each output is reduced to the
qubits' `output_levels` (by default `levels`; other levels describe a process that moves the
qubit, e.g. ground → metastable) and the channel is reconstructed by linear inversion. Other
atoms of `sys` are traced out.

# Keywords
- `leakage = true`: each atom's output is {|0⟩, |1⟩, |L⟩}, |L⟩ collecting its population
  outside `output_levels` (coherence with it dropped); the other atoms keep their coherence.
  Without it, that population is discarded and the channel is not trace preserving.
- `frame`: angular frequencies `[ω₀, ω₁]` (rad/s) of the output qubit levels, one pair for all
  atoms or one per atom. Outputs are taken in the frame rotating with them, `|k⟩ → e^{iωₖT}|k⟩`
  at the end `T` of the run — e.g. to remove a qubit's Larmor precession in a field.
- `lost`: a function `(out, shot) -> Vector{Bool}` (one entry per atom of `atoms`) evaluated on
  the `play` result `out` of each input; atoms it flags are counted as |L⟩ in that shot (e.g.
  atoms that left the trap, from a `MotionDetectorSpec`). Needs `leakage = true`.
- `initial_state`: the per-atom initial state of every atom of `sys`; entries of `atoms` are
  replaced by the inputs. Needed only when `sys` holds atoms other than `atoms`.
Other keywords go to `compile`/`play`.

# Returns
A named tuple:
- `input_states` — the 4ᴺ inputs, per-atom states, atom 1 outermost;
- `output_states` — the reduced output density matrices on (output qubit [⊕ L])^⊗N, atom 1
  outermost;
- `choi_matrix` — `J[(i,k),(j,l)] = 𝓔(|i⟩⟨j|)[k,l]`, `i, j` over the 2ᴺ computational states;
- `kraus_operators` — `dout × din` matrices, `𝓔(ρ) = Σ K ρ K†`;
- `ptm_matrix` — Pauli transfer matrix over Pauli strings (atom 1 outermost); `nothing` with
  `leakage`;
- `leakage` — population in |L⟩ (any atom) for each computational-basis input; `nothing`
  without `leakage`;
- `dims` — `(din, dout)`.

```julia
res = process_tomography(sys, seq, atom, [g, e]; shots = 256)
res = process_tomography(sys, seq, [a1, a2], [q0, q1]; leakage = true, shots = 200)
res.kraus_operators            # 9 × 4: (0, 1, L)⊗(0, 1, L) ← (0, 1)⊗(0, 1)
```
"""
function process_tomography(sys, seq, atoms, levels; output_levels = levels, leakage = false,
                            frame = nothing, lost = nothing, initial_state = nothing,
                            shots = 1, density_matrix = nothing, rng = nothing, kwargs...)
    atoms = atoms isa AbstractVector ? collect(atoms) : [atoms]
    N = length(atoms)
    per_atom(x) = first(x) isa AbstractVector ? collect(x) : fill(x, N)
    lv_in, lv_out = per_atom(levels), per_atom(output_levels)
    (length(lv_in) == N && length(lv_out) == N && all(length.(lv_in) .== 2) && all(length.(lv_out) .== 2)) ||
        throw(ArgumentError("levels and output_levels: a pair [|0⟩, |1⟩], or one pair per atom"))
    lost === nothing || leakage || throw(ArgumentError("`lost` needs `leakage = true`"))
    ω = frame === nothing ? nothing : per_atom(frame)
    dm = isnothing(density_matrix) ? shots == 1 : density_matrix

    pos = [findfirst(b -> b === a, sys.atoms) for a in atoms]
    any(isnothing, pos) && throw(ArgumentError("every atom must belong to `sys`"))
    if initial_state === nothing
        N == length(sys.atoms) || throw(ArgumentError(
            "`sys` holds atoms besides `atoms`: give their states in `initial_state`"))
        initial_state = Vector{Any}(nothing, N)
    end
    kets = [pauli_input_states(collect(l)) for l in lv_in]
    αs = [reverse(Tuple(c)) for c in vec(CartesianIndices(ntuple(_ -> 4, N)))]   # atom 1 outermost
    inputs = map(αs) do α
        st = Any[initial_state...]
        for n in 1:N; st[pos[n]] = kets[n][α[n]]; end
        st
    end

    dq = leakage ? 3 : 2
    dout, din = dq^N, 2^N
    out_idx = [[atoms[n].level_indices[l] for l in lv_out[n]] for n in 1:N]
    groups = Dict{BitVector, Any}()                     # per lost-mask: environment => [(basis, reduced)]
    function grouping(mask)
        get!(groups, mask) do
            g = Dict{Vector{Int}, Vector{Tuple{Int,Int,Vector{Int}}}}()
            for (k, el) in enumerate(sys.basis.elements)
                env = collect(Int, el); qs = zeros(Int, N); ok = true
                for n in 1:N
                    li = el[pos[n]]
                    q = mask[n] ? nothing : findfirst(==(li), out_idx[n])
                    if q === nothing
                        leakage || (ok = false; break)
                        qs[n] = 3
                    else
                        qs[n] = q; env[pos[n]] = 0
                    end
                end
                ok || continue
                r = 1 + sum((qs[n] - 1) * dq^(N - n) for n in 1:N)
                push!(get!(g, env, Tuple{Int,Int,Vector{Int}}[]), (k, r, qs))
            end
            collect(values(g))
        end
    end
    phase(qs, T) = ω === nothing ? one(ComplexF64) :
        prod(qs[n] <= 2 ? cis(ω[n][qs[n]] * T) : one(ComplexF64) for n in 1:N)
    function reduce_state!(ρr, x, mask, T)
        for grp in grouping(mask)
            if x isa AbstractVector
                v = zeros(ComplexF64, dout)
                for (k, r, qs) in grp; v[r] += x[k] * phase(qs, T); end
                ρr .+= v * v'
            else
                for (k, r, qs) in grp, (k2, r2, qs2) in grp
                    ρr[r, r2] += x[k, k2] * phase(qs, T) * conj(phase(qs2, T))
                end
            end
        end
        ρr
    end

    # Copied here, on the calling task: a task-local RNG copied inside each thread's
    # task would give every input a different draw.
    master = copy(something(rng, Random.Xoshiro(rand(Random.default_rng(), UInt))))
    saved_state = sys.state[]
    job = compile(sys, seq; initial_state = inputs[1], density_matrix = dm, rng = copy(master), kwargs...)
    # One trajectory is exact without jumps (a coherent run); with them it is one sample.
    !dm && shots == 1 && !isempty(job.jumps) && @warn "Too few shots to construct density matrix" maxlog=1
    run_input(j, st) = play(j, sys; initial_state = st, savefinalstate = true, shots = shots,
                            rng = copy(master), kwargs...)
    # Few shots per input (`play` would run them serially): spread the inputs over
    # the threads instead, one job copy per thread. Every input seeds from its own
    # `copy(master)`, so the result does not depend on the thread count.
    if shots < PARALLEL_THRESH && Threads.nthreads() > 1 && !_in_threaded_region()
        outs = Vector{Any}(undef, length(inputs))
        copies = Vector{typeof(job)}(undef, Threads.maxthreadid())
        Threads.@threads :static for i in eachindex(inputs)
            tid = Threads.threadid()
            isassigned(copies, tid) || (copies[tid] = _snapshot(job))
            outs[i] = run_input(copies[tid], inputs[i])
        end
    else
        outs = (run_input(job, st) for st in inputs)
    end
    outputs = map(outs) do out
        T = out.times[end]
        ρr = zeros(ComplexF64, dout, dout)
        for (s, x) in enumerate(out.final_states)
            mask = lost === nothing ? falses(N) : BitVector(lost(out, s))
            reduce_state!(ρr, x, mask, T)
        end
        ρr ./ length(out.final_states)
    end
    sys.state[] = saved_state

    # 𝓔(|i⟩⟨j|) per atom from the outputs for ρ₀, ρ₁, ρ₊, ρ₊ᵢ
    coef = Dict((1, 1) => ComplexF64[1, 0, 0, 0], (2, 2) => ComplexF64[0, 1, 0, 0],
                (1, 2) => ComplexF64[-(1 + im) / 2, -(1 + im) / 2, 1, im],
                (2, 1) => ComplexF64[-(1 - im) / 2, -(1 - im) / 2, 1, -im])
    comp = [reverse(Tuple(c)) for c in vec(CartesianIndices(ntuple(_ -> 2, N)))]
    choi = zeros(ComplexF64, din * dout, din * dout)
    for (I, iv) in enumerate(comp), (J, jv) in enumerate(comp)
        E = zeros(ComplexF64, dout, dout)
        for (a, α) in enumerate(αs)
            c = prod(coef[(iv[n], jv[n])][α[n]] for n in 1:N)
            c == 0 || (E .+= c .* outputs[a])
        end
        choi[(I-1)*dout+1:I*dout, (J-1)*dout+1:J*dout] = E
    end
    F = eigen(Hermitian(choi))
    kraus = [sqrt(λ) * reshape(v, dout, din) for (λ, v) in zip(F.values, eachcol(F.vectors)) if λ > 1e-12]

    ptm = leakage ? nothing : let P = pauli_matrices()
        strings = [reduce(kron, [P[p] for p in reverse(Tuple(c))]) for c in vec(CartesianIndices(ntuple(_ -> 4, N)))]
        Eof(M) = sum(M[I, J] * choi[(I-1)*dout+1:I*dout, (J-1)*dout+1:J*dout] for I in 1:din, J in 1:din)
        ComplexF64[tr(Pa * Eof(Pb)) / din for Pa in strings, Pb in strings]
    end
    basis_in = [findfirst(==(Tuple(iv)), αs) for iv in comp]
    inq = [r for r in 1:dout if all(digits(r - 1; base = dq, pad = N) .< 2)]
    leak = leakage ? [1 - real(sum(outputs[b][r, r] for r in inq)) for b in basis_in] : nothing

    return (input_states = inputs, output_states = outputs, choi_matrix = choi,
            kraus_operators = kraus, ptm_matrix = ptm, leakage = leak, dims = (din, dout))
end

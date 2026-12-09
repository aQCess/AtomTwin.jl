## Process tomography (one or several atoms, leakage, frame, lost) and the centred position sampler.
using LinearAlgebra

@testset "gaussian centre" begin
    g = [0.3e-6, 0.0, -1e-6] + gaussian(0.1e-6, 0.2e-6, 0.0)
    @test g.center == gaussian(0.1e-6, 0.2e-6, 0.0; center = [0.3e-6, 0.0, -1e-6]).center == [0.3e-6, 0.0, -1e-6]
    @test AtomTwin._resolve_node_default(g) == [0.3e-6, 0.0, -1e-6]
    xs = [AtomTwin._resolve_node_value(g, Dict{Symbol,Any}(), MersenneTwister(k)) for k in 1:4000]
    @test isapprox(mean(xs), [0.3e-6, 0, -1e-6]; atol = 3e-8)
    @test isapprox(std(xs)[2], 0.2e-6; rtol = 0.05)
    @test all(x -> x[3] == -1e-6, xs)
    ## an uncentred sampler draws as before
    @test AtomTwin._resolve_node_value(gaussian(1e-6), Dict{Symbol,Any}(), MersenneTwister(1)) ==
          1e-6 .* randn(MersenneTwister(1), 3)
end

@testset "process tomography" begin
    g, e = Level("g"), Level("e")
    a = Atom(; levels = [g, e]); sys = System(a)
    c = add_coupling!(sys, a, g => e, 2π * 1e6; active = false)
    seq = Sequence(1e-9); push!(seq, Pulse(c, 0.5e-6))                     # π pulse: X
    r = process_tomography(sys, seq, a, [g, e])
    @test isapprox(real(diag(r.ptm_matrix)), [1, 1, -1, -1]; atol = 1e-4)
    @test isapprox(r.ptm_matrix, AtomTwin.choi_to_ptm(r.choi_matrix); atol = 1e-10)
    @test r.dims == (2, 2) && r.leakage === nothing

    ## Two atoms: a phase on atom 1's |1⟩ (H = −δ), decay |1⟩ → x on atom 2.
    lv = [Level("0"), Level("1"), Level("x")]
    a1 = Atom(; levels = lv, x_init = [0.0, 0, 0]); a2 = Atom(; levels = lv, x_init = [5e-6, 0, 0])
    s2 = System([a1, a2])
    δ = 2π * 0.25e6
    d = add_detuning!(s2, a1, lv[2], δ; active = false)
    add_decay!(s2, a2, lv[2] => lv[3], 1e6)
    q = Sequence(1e-9); push!(q, Pulse([d], 1e-6))
    pL = 1 - exp(-1)
    r2 = process_tomography(s2, q, [a1, a2], lv[1:2]; leakage = true)
    @test r2.dims == (4, 9)
    @test isapprox(r2.leakage, [0, pL, 0, pL]; atol = 1e-6)
    @test maximum(abs, sum(k' * k for k in r2.kraus_operators) - I) < 1e-8          # trace preserving
    ## atom 1's coherence survives atom 2's leak: input |+⟩ ⊗ |1⟩ → (|0⟩ + i|1⟩)/√2 ⊗ |L⟩ (H₁₁ = −δ, δT = π/2)
    ρ = r2.output_states[4 * 2 + 2]; o(i, j) = 3(i - 1) + j
    @test isapprox(ρ[o(1, 3), o(2, 3)], -im * pL / 2; atol = 1e-6)
    ## frame: the level energy −δ removes the phase; atom 1 is then the identity
    rf = process_tomography(s2, q, [a1, a2], lv[1:2]; leakage = true, frame = [[0.0, -δ], [0.0, 0.0]])
    ρf = rf.output_states[4 * 2 + 2]
    @test isapprox(ρf[o(1, 3), o(2, 3)], pL / 2; atol = 1e-6)
    ## lost: atom 1 flagged in every shot is all |L⟩
    rl = process_tomography(s2, q, [a1, a2], lv[1:2]; leakage = true, lost = (out, s) -> [true, false])
    @test all(isapprox.(rl.leakage, 1; atol = 1e-9))
    @test_throws ArgumentError process_tomography(s2, q, [a1, a2], lv[1:2]; lost = (out, s) -> [true, false])
    @test_throws ArgumentError process_tomography(s2, q, [a1], lv[1:2])                 # a2 has no state
    r1 = process_tomography(s2, q, [a1], lv[1:2]; initial_state = [lv[1], lv[1]])       # a2 traced out
    @test r1.dims == (2, 2) && isapprox(abs(r1.ptm_matrix[4, 4]), 1; atol = 1e-6)

    ## Trajectories: every input sees the same sampled positions.
    b = Atom(; levels = [g, e], x_init = gaussian(1e-6))
    s3 = System(b); add_detector!(s3, MotionDetectorSpec(b; dims = 1:3, name = "x"))
    w = Sequence(1e-9); push!(w, Wait(10e-9))
    seen = Vector{Any}()
    process_tomography(s3, w, b, [g, e]; shots = 6, density_matrix = false, rng = MersenneTwister(3),
                       leakage = true, lost = (out, s) -> (s == 1 && push!(seen, out.detectors["x"][end, 1, :]); [false]))
    @test length(seen) == 4 && all(==(seen[1]), seen)
end

@testset "process tomography: every input sees the same draws with the default rng" begin
    g, e = Level("g"), Level("e")
    b = Atom(; levels = [g, e], x_init = gaussian(1e-6))
    s = System(b); add_detector!(s, MotionDetectorSpec(b; dims = 1:3, name = "x"))
    w = Sequence(1e-9); push!(w, Wait(10e-9))
    seen = Vector{Any}()
    lk = ReentrantLock()
    process_tomography(s, w, b, [g, e]; shots = 2, density_matrix = false,
                       rng = Random.default_rng(), leakage = true,
                       lost = (out, k) -> (k == 1 && lock(() -> push!(seen, out.detectors["x"][end, 1, :]), lk); [false]))
    @test length(seen) == 4 && all(==(seen[1]), seen)
end

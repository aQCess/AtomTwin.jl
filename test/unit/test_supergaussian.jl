# SuperGaussianBeam: profile, normalisation, analytic gradients, force and coupling.

import AtomTwin.Dynamiq
using AtomTwin.Units: c, ε0

const SG = AtomTwin.Dynamiq

@testset "SuperGaussianBeam of order 2 is the Gaussian beam in the focal plane and on axis" begin
    λ, w, P = 578e-9, 2e-6, 0.1
    sg = SuperGaussianBeam(λ, w, 1.5w, P, [0.0, 0.2, 1], [1.0, 0, 0]; p = 2, r0 = [0.1e-6, 0, 0])
    gg = GeneralGaussianBeam(λ, w, 1.5w, P, [0.0, 0.2, 1], [1.0, 0, 0]; r0 = [0.1e-6, 0, 0])
    @test sg.I0 ≈ gg.I0 rtol = 1e-10
    rng = MersenneTwister(3)
    loc(x, y, z) = gg.r0 .+ x .* gg.u .+ y .* gg.v .+ z .* gg.k
    pts = [loc(w * randn(rng), w * randn(rng), 0.0) for _ in 1:20]       # focal plane
    append!(pts, [loc(0.0, 0.0, z) for z in (-3e-6, 1e-6, 7e-6)])        # on axis
    for r in pts
        @test SG.intensity(sg, r) ≈ SG.intensity(gg, r) rtol = 1e-10
        @test SG.efield_scalar(sg, r) ≈ SG.efield_scalar(gg, r) rtol = 1e-10
        @test collect(SG.dEdr(sg, r)) ≈ collect(SG.dEdr(gg, r)) rtol = 1e-8 atol = 1e-6 * abs(SG.efield_scalar(gg, r)) / w
        @test collect(SG.dIdx(sg, r)) ≈ collect(SG.dIdx(gg, r)) rtol = 1e-8 atol = 1e-9 * gg.I0 / w
    end
end

@testset "SuperGaussianBeam: power, flat top and edge" begin
    λ, R, P, p = 578e-9, 2.1e-6, 0.165, 12
    b = SuperGaussianBeam(λ, R, R, P, [0.0, 0, 1], [1.0, 0, 0]; p = p)
    ## power through the focal plane
    h = 0.01e-6
    tot = sum(SG.intensity(b, [x, y, 0.0]) for x in -4e-6:h:4e-6, y in -4e-6:h:4e-6) * h^2
    @test tot ≈ P rtol = 1e-3
    ## profile: flat inside, e⁻² at R, zero beyond the cutoff
    @test SG.intensity(b, [0.0, 0, 0]) == b.I0
    @test SG.intensity(b, [R / 2, 0, 0]) / b.I0 ≈ exp(-2 * 0.5^p) rtol = 1e-12
    @test SG.intensity(b, [0.0, R, 0]) / b.I0 ≈ exp(-2) rtol = 1e-12
    @test SG.intensity(b, [1.3R, 0, 0]) == 0.0                           # (1.3)^12 = 23 > 16
    ## |E|² c ε₀ / 2 = I, also off focus
    for r in ([0.5e-6, -0.3e-6, 0.4e-6], [1.9e-6, 0.4e-6, -2e-6])
        @test abs2(SG.efield_scalar(b, r)) * c * ε0 / 2 ≈ SG.intensity(b, r) rtol = 1e-12
        @test sum(abs2, SG.Efield(b, r)) * c * ε0 / 2 ≈ SG.intensity(b, r) rtol = 1e-12
    end
    @test_throws ErrorException SuperGaussianBeam(λ, R, R, P, [0.0, 0, 1], [1.0, 0, 0]; p = 1.5)
    ## keyword form
    bk = SuperGaussianBeam(; λ = λ, Rx = R, P = P, p = p)
    @test bk.I0 == b.I0 && bk.Ry == R
end

@testset "SuperGaussianBeam: analytic gradients match finite differences" begin
    for (p, Rx, Ry, k, pol) in ((12.0, 2.1e-6, 2.1e-6, [0.0, 0, 1], [1.0, 0, 0]),
                                (7.5, 2.0e-6, 3.0e-6, [0.0, 0.3, 1], [1.0, 0, 0]),
                                (4.0, 1.5e-6, 2.5e-6, [1.0, 0.2, 0.1], [0.0, 1, 0]))
        b = SuperGaussianBeam(578e-9, Rx, Ry, 0.1, k, pol; p = p, r0 = [0.1e-6, -0.2e-6, 0.05e-6])
        b._coeff[] = 0.7 * cis(0.4)
        rng = MersenneTwister(11)
        for _ in 1:10
            r = [1.0e-6 * randn(rng), 1.0e-6 * randn(rng), 1.5e-6 * randn(rng)]
            SG.intensity(b, r) > 1e-6 * b.I0 || continue
            hstep = 1e-11
            fdE = [(SG.efield_scalar(b, r .+ hstep .* e) - SG.efield_scalar(b, r .- hstep .* e)) / 2hstep
                   for e in ([1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1])]
            fdI = [(SG.intensity(b, r .+ hstep .* e) - SG.intensity(b, r .- hstep .* e)) / 2hstep
                   for e in ([1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1])]
            scaleE = abs(SG.efield_scalar(b, r)) * 2π / 578e-9
            scaleI = SG.intensity(b, r) / 1e-6
            @test maximum(abs, collect(SG.dEdr(b, r)) .- fdE) < 1e-5 * scaleE
            @test maximum(abs, collect(SG.dIdx(b, r)) .- fdI) < 1e-5 * scaleI
        end
    end
end

@testset "SuperGaussianBeam: copy, restore_beam!, polarization and accessors" begin
    b = SuperGaussianBeam(578e-9, 2e-6, 2e-6, 0.1, [0.0, 0, 1], [1.0, 1.0im, 0.3]; r0 = [1e-6, 0, 0])
    @test abs(sum(b.pol .* b.k)) < 1e-12 && sum(abs2, b.pol) ≈ 1
    s = copy(b)
    b.r0[1] = 5e-6; b._coeff[] = 0.0
    @test s.r0[1] == 1e-6 && s._coeff[] == 1.0
    SG.restore_beam!(b, s)
    @test b.r0[1] == 1e-6 && b._coeff[] == 1.0
    @test SG._pol3(b) == (b.pol[1], b.pol[2], b.pol[3])
    @test getwavelength(b) == 578e-9 && getposition(b) === b.r0
    @test SG.peak_intensity(b) == b.I0 && only(SG.getbeams(b)) === b
end

@testset "SuperGaussianBeam as a trap: F = α ∇I / (2cε₀), and no allocation per beam" begin
    λ = 759e-9
    b = SuperGaussianBeam(λ, 2e-6, 2e-6, 20e-3, [0.0, 0, 1], [0.0, 1, 0]; p = 8)
    a = Ytterbium171Atom(; levels = [Level("1S0")], x = [1.6e-6, 0.4e-6, 0.3e-6])
    bs = AbstractBeam[b]
    AtomTwin._init_species_data!(a, a.inner, bs)
    a.inner._P[1] = 1.0
    α = real(a.inner.alpha[λ][1])
    F = collect(SG.force(a.inner, bs))
    @test F ≈ α .* collect(SG.dIdx(b, a.inner.x)) ./ (2c * ε0) rtol = 1e-9
    @test F[1] < 0                                   # pulled back towards the flat top
    f(atom, beams) = AtomTwin.Dynamiq.force(atom, beams)
    bs5  = AbstractBeam[[GaussianBeam(λ, 1e-6, 1e-3; r0 = [1e-6 * k, 0, 0]) for k in 0:3]; b]
    bs20 = AbstractBeam[[GaussianBeam(λ, 1e-6, 1e-3; r0 = [1e-6 * k, 0, 0]) for k in 0:18]; b]
    ## a fourth beam type must not push the field functions past inference's method limit
    ## (see the @max_methods declarations in Dynamiq.jl)
    f(a.inner, bs5); f(a.inner, bs20)
    @test (@allocated f(a.inner, bs20)) == (@allocated f(a.inner, bs5))
end

@testset "SuperGaussianBeam drives a coupling with its flat profile" begin
    lg, le = Level("g"), Level("e")
    R, p = 2.1e-6, 12
    beam = SuperGaussianBeam(578e-9, R, R, 0.1, [0.0, 0, 1], [1.0, 0, 0]; p = p)
    Ω = 2π * 1e6
    for x in (0.0, 1.0e-6, 2.4e-6)
        a = Atom(; levels = [lg, le], x_init = [x, 0.0, 0.0])
        s = System(a)
        cp = add_coupling!(s, a, lg => le, Ω; beam = beam, active = false)
        add_detector!(s, PopulationDetectorSpec(a, le; name = "Pe"))
        seq = Sequence(1e-9)
        @sequence seq begin
            Pulse(cp, π / Ω)
        end
        job = compile(s, seq; initial_state = [lg])
        gc = only(f for f in job.fields if f isa AtomTwin.Dynamiq.GaussianCoupling)
        @test abs(gc.Ω0) ≈ Ω * exp(-(x / R)^p) rtol = 1e-9
        Pe = play(s, seq; initial_state = lg, frozen = true).detectors["Pe"][end]
        @test Pe ≈ sin(π / 2 * exp(-(x / R)^p))^2 atol = 1e-3
    end
end

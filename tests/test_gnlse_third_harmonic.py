"""The opt-in third-harmonic term (Genty 2007 Eq. 4): coefficient, placement,
grid policy, refusals, scheme coverage, conservation semantics, and the limit
test that keeps every pre-change number reproducible.

The coefficient is ``⅓``. It is pinned three ways — the constant, the analytic
one-step closed form, and the exact shock symbol at the harmonic — because the
number is the one thing in this change a reader must be able to re-check from
the page:

    E(t) = ½[A e^{−iω₀t} + c.c.]   is real, so |E|²E IS E³, and

    E³ ⊃ ⅛A³ e^{−3iω₀t}  +  ⅜A²A* e^{−iω₀t}

so the ``3ω₀`` envelope source is ``⅛A³e^{−2iω₀t}`` against the Kerr source
``⅜|A|²A``: ``(⅛)/(⅜) = ⅓``. The ``½`` in some restatements comes from keeping
only the ``2|A|²`` centre term of ``|E|²`` and dropping the ``⅛A²A*``
cross-term, which under-states the Kerr coefficient by 3/2.

Two facts about the geometry that the tests rely on:

* ``2ω₀`` must land exactly on a bin for "the harmonic bin" to mean anything,
  so the decks use ``Tmax = Mπ/ω₀``, which puts ``2ω₀`` at bin offset ``M``.
* ``Ω_max ≥ 2ω₀ + 3Ω_edge`` is disjoint from the shock grid's ``Ω_max < ω₀``:
  every grid that can carry the harmonic samples ``ω = ω₀ + Ω ≤ 0``, so the
  Blow & Wood (A5) photon number does not exist on it, and a run with shock +
  harmonic needs the existing ``allow_out_of_band_shock=True`` opt-out.
"""

import pathlib
import re
from fractions import Fraction

import numpy as np
import pytest

from photonics_helper.base import Area, Length, Time, Wavelength
from photonics_helper.gnlse import (
    THG_KERR_RATIO,
    Fiber,
    GNLSESolver,
    SplitStepEngine,
    _conserves_photon_number,
)
from photonics_helper.pulse import Envelope, TemporalGrid, Wave
from photonics_helper.raman import RamanSpec

import _gnlse_ref_decks

WL0 = 2.4e-6
OM0 = Wavelength(WL0, "m").to_omega().as_rad_s
M = 1000  # 2ω₀ sits at bin offset M; Ω_max = N·ω₀/M
N_CW = 4096  # Ω_max = 4.096 ω₀
GAMMA_FIBER_N2 = 2.6e-20
A_EFF = Area(1e-13, "m^2")
FIXTURE = pathlib.Path(__file__).with_name("fixtures") / "gnlse_ref_fa2760f.npz"


# --------------------------------------------------------------------------
# decks
# --------------------------------------------------------------------------


def _cw_grid(N: int = N_CW) -> TemporalGrid:
    return TemporalGrid(N=N, Tmax=Time(M * np.pi / OM0, "s"))


def _cw_pulse(A0: float = 1.0, N: int = N_CW) -> Wave:
    grid = _cw_grid(N)
    env = Envelope(
        shape="custom",
        func=lambda t, T0, A: A * np.ones_like(t),
        peak_amplitude=A0,
        pulse_width=Time(1e-12, "s"),
    )
    return Wave(grid=grid, envelope=env, central_wavelength=Wavelength(WL0, "m"))


def _fiber(length_m: float, n2: float = GAMMA_FIBER_N2) -> Fiber:
    return Fiber(n2=n2, alpha=0.0, A_eff=A_EFF, length=Length(length_m, "m"))


def _engine(
    *,
    length_m: float = 1e-4,
    steps: int = 50,
    thg: bool = True,
    shock: bool = False,
    scheme: str = "strang",
    raman_response=None,
    pulse: Wave | None = None,
    fiber: Fiber | None = None,
    dz: float | None = None,
) -> SplitStepEngine:
    kwargs = {}
    if dz is not None:
        kwargs["step_size"] = Length(dz, "m")
    return SplitStepEngine(
        pulse=_cw_pulse() if pulse is None else pulse,
        fiber=_fiber(length_m) if fiber is None else fiber,
        betas=np.array([0.0]),
        include_third_harmonic=thg,
        include_self_steepening=shock,
        allow_out_of_band_shock=shock,
        include_raman=raman_response is not None,
        raman_response=raman_response,
        scheme=scheme,
        **kwargs,
    )


def _propagate(engine: SplitStepEngine, steps: int) -> SplitStepEngine:
    engine.propagate(steps, nsaves=2)
    return engine


def _spectrum(engine: SplitStepEngine) -> np.ndarray:
    """Amplitude spectrum on ``grid.w``, normalised so a CW pump reads as A₀.

    ``grid.fft`` already multiplies by ``dt``; the remaining factor for a DC
    line is ``N``, so dividing by ``N·dt = Tmax`` makes the amplitudes physical.
    """
    return np.abs(engine.grid.fft(np.asarray(engine.A))) / (
        engine.grid.N * engine.grid.dt
    )


def _harmonic_bin(engine: SplitStepEngine) -> int:
    """Index of the ``Ω = +2ω₀`` bin (exact by construction of Tmax)."""
    return int(np.argmin(np.abs(engine.grid.w - 2.0 * engine.omega0)))


def _harmonic_moment(engine: SplitStepEngine, A0: float = 1.0) -> complex:
    """Amplitude of the ``e^{−2iω₀t}`` component of ``A − A0``.

    The plain time-domain projection, so the number is independent of any FFT
    scaling convention: ``A(t) = A0 + h e^{−2iω₀t}`` ⇒ ``mean((A−A0)e^{+2iω₀t})
    = h``.
    """
    field = np.asarray(engine.A)
    return complex(np.mean((field - A0) * np.exp(2j * OM0 * engine.grid.t)))


def _raman(response_grid: TemporalGrid):
    spec = RamanSpec(
        name="Silica", raman_shift_cm=440.0, raman_linewidth_cm=45.0, fR=0.18
    )
    return spec.response(response_grid, fR=0.18, tau1=12.2e-15, tau2=32e-15)


# --------------------------------------------------------------------------
# 1.2 / 3.2 — the coefficient
# --------------------------------------------------------------------------


def test_coefficient_is_one_third_from_the_page_and_the_algebra():
    """``THG_KERR_RATIO`` is ⅓, and ⅓ is what the χ⁽³⁾ expansion gives.

    Genty, Kinsler, Kibler & Dudley, *Opt. Express* **15**, 5382 (2007),
    Eq. (4), p. 5385 prints ``(1−f_R)[|U|² + ⅓e^{−i2ω₀t}U²]U``. The two
    executable claims below are the expansion it rests on: the ``3ω₀`` and
    ``ω₀`` coefficients of ``E³`` are ``⅛A³`` and ``⅜A²A*``.
    """
    assert Fraction(THG_KERR_RATIO).limit_denominator(1000) == Fraction(1, 3)
    assert THG_KERR_RATIO == 1.0 / 3.0

    coefficient_3w = Fraction(1, 8)  # of A³
    coefficient_1w = Fraction(3, 8)  # of A²A*
    assert coefficient_3w / coefficient_1w == Fraction(1, 3)
    # The ½ belongs to the incomplete expansion that drops the ⅛A²A* term.
    assert Fraction(1, 8) / Fraction(1, 4) == Fraction(1, 2)


def test_analytic_single_step_matches_the_closed_form():
    """One step from a CW pump: ``A₃ = iγ⅓A₀³e^{−2iω₀t}Δz`` to O(Δz²).

    No dispersion, no Raman, no self-steepening. The relative error is required
    below 1e-2 at Δz = 1 µm and to *fall* as Δz shrinks (measured 1.7e-6 at
    1 µm, halving with each halving of Δz).
    """
    errors = []
    for dz in (1e-6, 5e-7, 2.5e-7):
        engine = _propagate(_engine(length_m=dz, thg=True, dz=dz), 1)
        gamma = engine._get_gamma(0.0)
        harmonic = _harmonic_moment(engine)
        predicted = 1j * gamma * THG_KERR_RATIO * 1.0**3 * dz
        assert predicted.imag > 0.0 and predicted.real == 0.0
        errors.append(abs(harmonic - predicted) / abs(predicted))

    assert errors[0] < 1e-2, errors
    assert errors[1] < errors[0] / 1.5, errors
    assert errors[2] < errors[1] / 1.5, errors


# --------------------------------------------------------------------------
# 1.6 / 3.1 — placement and the exact shock symbol
# --------------------------------------------------------------------------


def test_harmonic_lands_at_one_third_of_the_pump_wavelength():
    """The source is at ``Ω = +2ω₀`` (``λ₀/3``), with no image at ``−2ω₀``."""
    engine = _propagate(_engine(), 50)
    spectrum = _spectrum(engine)
    i_plus = _harmonic_bin(engine)
    i_minus = int(np.argmin(np.abs(engine.grid.w + 2.0 * engine.omega0)))

    # The pump dominates the global peak, so compare the *generated* region:
    # above the pump's own band there must be one feature, at +2ω₀.
    above_pump = np.abs(engine.grid.w) > engine.omega0
    peak = int(np.argmax(np.where(above_pump, spectrum, -np.inf)))
    assert peak == i_plus

    wavelength = 2.0 * np.pi * 299792458.0 / (engine.omega0 + engine.grid.w[i_plus])
    assert abs(wavelength - WL0 / 3.0) < 1e-9  # 800.000 nm
    assert spectrum[i_minus] < 1e-3 * spectrum[i_plus]


def test_shock_symbol_is_exact_at_the_harmonic():
    """``τ_shock = 1/ω₀`` gives ``1 + 2ω₀τ = 3 = ω/ω₀`` with no special case."""
    plain = _propagate(_engine(shock=False), 50)
    steep = _propagate(_engine(shock=True), 50)
    i_plus = _harmonic_bin(plain)
    ratio = _spectrum(steep)[i_plus] / _spectrum(plain)[i_plus]
    assert abs(ratio - 3.0) < 2e-3, ratio


# --------------------------------------------------------------------------
# 2.1 / 3.1 — the grid condition
# --------------------------------------------------------------------------


def test_grid_refusal_names_an_n_that_works():
    """A 4096/20 ps grid at 2.4 µm is refused; the ``N`` it names constructs
    and carries the harmonic without aliasing."""
    narrow = TemporalGrid(N=4096, Tmax=Time(20e-12, "s"))
    env = Envelope(shape="sech", peak_amplitude=1.0, pulse_width=Time(100e-15, "s"))
    pulse = Wave(grid=narrow, envelope=env, central_wavelength=Wavelength(WL0, "m"))

    with pytest.raises(ValueError, match=r"Ω_max"):
        SplitStepEngine(
            pulse=pulse,
            fiber=_fiber(1e-4),
            betas=np.array([0.0]),
            include_third_harmonic=True,
        )

    try:
        SplitStepEngine(
            pulse=pulse,
            fiber=_fiber(1e-4),
            betas=np.array([0.0]),
            include_third_harmonic=True,
        )
    except ValueError as exc:
        suggested = int(re.search(r"raising N to (\d+)", str(exc)).group(1))
    assert suggested > 4096

    wide = TemporalGrid(N=suggested, Tmax=Time(20e-12, "s"))
    pulse_wide = Wave(grid=wide, envelope=env, central_wavelength=Wavelength(WL0, "m"))
    engine = SplitStepEngine(
        pulse=pulse_wide,
        fiber=_fiber(1e-4),
        betas=np.array([0.0]),
        include_third_harmonic=True,
    )
    engine.propagate(20, nsaves=2)

    spectrum = _spectrum(engine)
    i_plus = _harmonic_bin(engine)
    i_minus = int(np.argmin(np.abs(engine.grid.w + 2.0 * engine.omega0)))
    # 2ω₀ does not land on a bin on this grid (Tmax is not Mπ/ω₀), so the
    # source is a three-bin feature: check the neighbourhood, not one bin.
    assert spectrum[i_plus - 1 : i_plus + 2].max() > 1e3 * spectrum[i_minus]


def test_the_grid_condition_is_disjoint_from_the_shock_grid():
    """Every grid that carries the harmonic samples ``ω ≤ 0``.

    ``Ω_max ≥ 2ω₀ > ω₀``, so the (A5) photon number is undefined on it and a
    shock run there needs the existing ``allow_out_of_band_shock=True``.
    """
    engine = _engine(shock=True)
    assert engine.grid.omega_max > engine.omega0
    assert engine.shock_domain_ok is False

    with pytest.raises(ValueError, match=r"Ω_max < ω₀"):
        SplitStepEngine(
            pulse=_cw_pulse(),
            fiber=_fiber(1e-4),
            betas=np.array([0.0]),
            include_third_harmonic=True,
            include_self_steepening=True,
        )


# --------------------------------------------------------------------------
# 2.2 / 2.3 — refusals and the inert flag
# --------------------------------------------------------------------------


def test_refuses_conserving_shock():
    with pytest.raises(ValueError, match=r"conserving_shock=False"):
        SplitStepEngine(
            pulse=_cw_pulse(),
            fiber=_fiber(1e-4),
            betas=np.array([0.0]),
            include_third_harmonic=True,
            conserving_shock=True,
        )


def test_refuses_active_gamma_omega():
    gamma_w = np.full(N_CW, 0.68)
    with pytest.raises(ValueError, match=r"drop include_third_harmonic"):
        SplitStepEngine(
            pulse=_cw_pulse(),
            fiber=_fiber(1e-4),
            betas=np.array([0.0]),
            include_third_harmonic=True,
            gamma_omega=gamma_w,
        )


def test_inert_flag_warns_and_applies_nothing():
    """γ = 0: a loud warning, and a run bit-identical to the flag being off."""
    zero_gamma = _fiber(1e-4, n2=0.0)
    with pytest.warns(UserWarning, match=r"applies nothing"):
        inert = _propagate(_engine(fiber=zero_gamma, thg=True), 20)
    silent = _propagate(_engine(fiber=zero_gamma, thg=False), 20)
    assert np.array_equal(np.asarray(inert.A), np.asarray(silent.A))


# --------------------------------------------------------------------------
# 1.5 / 2.4 / 3.4 / 3.5 — schemes and conservation semantics
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["strang", "yoshida4", "etdrk4", "rk4ip"])
def test_every_scheme_carries_the_term(scheme):
    """No scheme refuses the term, and all four agree on its amplitude.

    Measured spread across the four schemes: 3e-15 on a 2.2689e-5 amplitude
    (1e-10 relative), i.e. the four schemes carry the same operator.
    """
    engine = _propagate(_engine(scheme=scheme), 50)
    amplitude = _spectrum(engine)[_harmonic_bin(engine)]
    expected = abs(1j * engine._get_gamma(0.0) * THG_KERR_RATIO * 1e-4)
    assert amplitude == pytest.approx(expected, rel=0.05)
    assert (
        amplitude
        > 1e3
        * _spectrum(engine)[int(np.argmin(np.abs(engine.grid.w + 2.0 * engine.omega0)))]
    )


def test_conservation_gate_judges_energy():
    """``3hν → hν`` conserves energy, not photons: the gate must use energy.

    Covers the predicate (all four flag combinations) and the real
    ``propagate_auto`` report, because reporting "photon" — or "n/a (A5
    undefined)" — on a THG run would be a wrong verdict, not a safe one.
    """
    for shock in (True, False):
        for thg in (True, False):
            assert _conserves_photon_number(
                include_self_steepening=shock, include_third_harmonic=thg
            ) is bool(shock and not thg)

    pulse = _cw_pulse()
    solver = GNLSESolver(
        pulse=pulse,
        fiber=_fiber(1e-4),
        betas=np.array([0.0]),
        include_raman=False,
        include_third_harmonic=True,
        include_self_steepening=True,
        allow_out_of_band_shock=True,
    )
    with pytest.warns(UserWarning):
        report = solver.propagate_auto(
            energy_tol=1.0, edge_tol=1.0, max_rounds=1, start_steps=20, nsaves=2
        )
    assert report["drift_metric"] == "energy"
    assert report["invariant"] == "energy"


def test_photon_invariant_is_undefined_on_every_thg_grid():
    """The (A5) photon number does not exist on any grid that carries ω₀ and 3ω₀.

    This is the reason the gate cannot use it, and the reason the photon
    series is ``nan`` rather than a drifting number when the shock is also on.
    """
    engine = _propagate(_engine(shock=True), 5)
    assert engine.grid.omega_max >= 2.0 * engine.omega0
    series = np.asarray(engine.photon_number_vs_z, dtype=float)
    assert np.all(np.isnan(series))
    assert engine.shock_domain_ok is False
    assert not _conserves_photon_number(
        include_self_steepening=True, include_third_harmonic=True
    )


def test_energy_is_conserved_for_a_cw_pump():
    """No loss, no Raman, CW pump: the envelope energy is the invariant.

    Measured +5.1e-10 relative over 100 µm (flag off: 5.5e-15).
    """
    on = _propagate(_engine(thg=True), 50)
    off = _propagate(_engine(thg=False), 50)
    drift_on = abs(on.energy_vs_z[-1] / on.energy_vs_z[0] - 1.0)
    drift_off = abs(off.energy_vs_z[-1] / off.energy_vs_z[0] - 1.0)
    assert drift_off < 1e-12
    assert drift_on < 1e-6, drift_on


def test_pulsed_pump_energy_growth_is_the_model_not_the_integrator():
    """Characterisation, deliberately pinned: a *pulsed* run's Σ|A|² grows.

    ``3hν → hν`` is elastic, but the published term is a one-way source: it
    creates the harmonic with no Manley–Rowe partner at the same order, so the
    envelope energy rises by the harmonic's own energy — ``∝ L²``.

    What makes this the equation's property rather than a truncation error is
    the invariance: the drift is identical for all four schemes (measured
    spread 5e-9 relative) and for step sizes 30× apart (1.4e-6 relative). A
    future change that adds the partner term must delete this test, not loosen
    it — and until then the convergence gate's energy branch reports this
    drift on pulsed harmonic runs, which no step count can remove.
    """
    pump = Envelope(
        shape="sech", peak_amplitude=np.sqrt(500.0), pulse_width=Time(50e-15, "s")
    )
    grid = TemporalGrid(N=32768, Tmax=Time(5000 * np.pi / OM0, "s"))
    pulse = Wave(grid=grid, envelope=pump, central_wavelength=Wavelength(WL0, "m"))

    def drift(dz: float, scheme: str = "strang", length_m: float = 1e-4) -> float:
        engine = SplitStepEngine(
            pulse=pulse,
            fiber=_fiber(length_m),
            betas=np.array([0.0]),
            include_third_harmonic=True,
            scheme=scheme,
            step_size=Length(dz, "m"),
        )
        engine.propagate(1, nsaves=2)
        energy = np.asarray(engine.energy_vs_z)
        return float(energy[-1] / energy[0] - 1.0)

    reference = drift(1.25e-7)
    assert reference > 1e-5, reference
    for scheme in ("yoshida4", "etdrk4", "rk4ip"):
        assert abs(drift(1.25e-7, scheme) - reference) / reference < 1e-6
    assert abs(drift(4e-6) - reference) / reference < 1e-5

    # ∝ L²: the harmonic's own energy, not a loss term.
    ratio = drift(1.25e-7, length_m=1e-4) / drift(1.25e-7, length_m=1e-5)
    assert 90.0 < ratio < 110.0, ratio


def test_raman_bracket_scales_the_harmonic_by_one_minus_fR():
    """The term sits inside ``(1−f_R)[…]``: the harmonic is scaled by it.

    For a CW pump the normalised response convolves to the pump itself, so the
    Kerr phase is unchanged and the ratio isolates the bracket exactly
    (measured 0.820000 for f_R = 0.18).
    """
    response = _raman(_cw_grid())
    assert np.sum(
        np.asarray(response.h_R(_cw_grid().t))
    ) * _cw_grid().dt == pytest.approx(1.0)
    without = _propagate(_engine(length_m=1e-6, raman_response=None, dz=1e-6), 1)
    with_raman = _propagate(_engine(length_m=1e-6, raman_response=response, dz=1e-6), 1)
    ratio = abs(_harmonic_moment(with_raman)) / abs(_harmonic_moment(without))
    assert ratio == pytest.approx(1.0 - 0.18, abs=1e-3)


# --------------------------------------------------------------------------
# 3.3 — the limit test: the flag off must reproduce the recorded reference
# --------------------------------------------------------------------------


@pytest.fixture
def numpy_fft_backend():
    """The reference was recorded on ``numpy.fft``.

    Backends agree only to ~1e-14 (``_fftw`` module docstring), so a
    bit-identical comparison has to name the backend it was recorded on. Pin it
    here and restore the caller's choice afterwards.
    """
    from photonics_helper import _fftw

    previous = _fftw.active_backend()
    _fftw.set_backend("numpy")
    try:
        yield
    finally:
        _fftw.set_backend(previous)


@pytest.mark.parametrize("name", sorted(_gnlse_ref_decks.DECKS))
def test_limit_flag_off_is_bit_identical_to_the_recorded_reference(
    name, numpy_fft_backend
):
    """Flag off ⇒ bit-for-bit the pre-change output, not merely "close".

    ``tests/fixtures/gnlse_ref_fa2760f.npz`` was recorded from the pristine
    ``fa2760f`` source (a checkout of the commit before the third-harmonic
    term) with ``PHOTONICS_FFT_BACKEND=numpy``, using these same deck builders
    in ``tests/_gnlse_ref_decks.py``. ``np.array_equal`` is the assertion on
    purpose: a tolerance here would hide exactly the leak this test exists to
    catch, and pinning the backend keeps the CI leg without ``pyfftw`` green.
    """
    reference = np.load(FIXTURE)
    engine, steps = _gnlse_ref_decks.DECKS[name]()
    assert engine.include_third_harmonic is False  # the default, untouched
    engine.propagate(steps, nsaves=2)

    assert np.array_equal(
        np.asarray(engine.A, dtype=np.complex128),
        reference[f"{name}__field"],
    ), f"{name}: flag-off run is not bit-identical to the fa2760f reference"
    assert np.array_equal(
        np.asarray(engine.energy_vs_z, dtype=np.float64),
        reference[f"{name}__energy"],
    )


def test_explicit_false_equals_the_default():
    """Passing the flag as ``False`` is the same run as omitting it."""
    default_engine = _propagate(_engine(thg=False), 10)
    explicit = SplitStepEngine(
        pulse=_cw_pulse(),
        fiber=_fiber(1e-4),
        betas=np.array([0.0]),
        include_third_harmonic=False,
    )
    explicit.propagate(10, nsaves=2)
    assert np.array_equal(np.asarray(default_engine.A), np.asarray(explicit.A))

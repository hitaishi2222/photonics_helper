"""Tests for photonics_helper.gnlse.engine.SplitStepEngine."""

import numpy as np
import pytest

from photonics_helper.base import Area, Length, Time, Wavelength
from photonics_helper.gnlse import Fiber, SplitStepEngine
from photonics_helper.pulse import Envelope, TemporalGrid, Wave


@pytest.fixture
def setup():
    """Create a basic pulse and fiber for testing."""
    grid = TemporalGrid(N=256, Tmax=Time(20e-12, "s"))
    env = Envelope(shape="gaussian", peak_amplitude=1.0, pulse_width=Time(1, "ps"))
    pulse = Wave(
        grid=grid,
        envelope=env,
        central_wavelength=Wavelength(1550, "nm"),
    )
    fiber = Fiber(
        n2=1e-19, alpha=1e-5, A_eff=Area(5e-11, "m^2"), length=Length(1e-3, "m")
    )
    betas = np.array([0.02])  # beta2 = +20 ps²/km (= 0.02 ps²/m)
    return pulse, fiber, betas


def test_engine_construction(setup):
    """Engine constructs without error."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(pulse=pulse, fiber=fiber, betas=betas)
    assert engine.A is not None
    assert len(engine.A) == 256


def test_engine_propagate_returns_evolution(setup):
    """propagate() populates evolution list."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(pulse=pulse, fiber=fiber, betas=betas)
    engine.propagate(num_steps=5, nsaves=None)
    assert len(engine.evolution) == 6  # initial + 5 steps


def test_engine_propagate_produces_spectra(setup):
    """propagate() produces spectra_vs_z."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(pulse=pulse, fiber=fiber, betas=betas)
    engine.propagate(num_steps=5, nsaves=None)
    omega, spectra = engine.spectra_vs_z
    assert omega.shape[0] == 256
    assert spectra.shape == (6, 256)


def test_engine_constant_step_size(setup):
    """Engine uses constant step size when specified."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(
        pulse=pulse, fiber=fiber, betas=betas, step_size=Length(1e-4, "m")
    )
    assert engine.step_size.as_m == 1e-4


def test_engine_energy_conservation_pure_kerr(setup):
    """Pure Kerr GNLSE conserves pulse energy."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(
        pulse=pulse,
        fiber=fiber,
        betas=betas,
        include_raman=False,
        include_self_steepening=False,
        include_tpa=False,
    )
    initial_energy = np.sum(np.abs(pulse.envelope_field) ** 2) * pulse.grid.dt
    engine.propagate(num_steps=10)
    final_energy = np.sum(np.abs(engine.A) ** 2) * pulse.grid.dt
    assert np.isclose(final_energy, initial_energy, rtol=1e-6)


def test_engine_dispersion_spreads_pulse(setup):
    """Dispersion broadens a Gaussian pulse over propagation."""
    pulse, fiber, betas = setup
    engine = SplitStepEngine(
        pulse=pulse,
        fiber=fiber,
        betas=betas,
        include_raman=False,
        include_self_steepening=False,
        include_tpa=False,
    )
    initial_width = np.sqrt(
        np.sum(pulse.grid.t**2 * np.abs(pulse.envelope_field) ** 2)
        / np.sum(np.abs(pulse.envelope_field) ** 2)
    )
    engine.propagate(num_steps=50)
    final_field = engine.A
    final_width = np.sqrt(
        np.sum(pulse.grid.t**2 * np.abs(final_field) ** 2)
        / np.sum(np.abs(final_field) ** 2)
    )
    # Pulse should broaden due to dispersion
    assert final_width > initial_width


def test_confinement_factor_backward_compatibility():
    """Γ=1.0 gives same γ as fiber-only formula (task 2.5)."""
    from photonics_helper.gnlse import _gamma

    n2 = 1e-19
    omega0 = Wavelength(1550, "nm").to_omega().as_rad_s
    A_eff = Area(5e-11, "m^2")

    gamma_default = _gamma(n2, omega0, A_eff)  # confinement_factor defaults to 1.0
    gamma_explicit = _gamma(n2, omega0, A_eff, confinement_factor=1.0)

    assert np.isclose(gamma_default, gamma_explicit)


def test_confinement_factor_reduces_gamma():
    """Γ=0.8 reduces γ by 20% (task 2.6)."""
    from photonics_helper.gnlse import _gamma

    n2 = 1e-19
    omega0 = Wavelength(1550, "nm").to_omega().as_rad_s
    A_eff = Area(5e-11, "m^2")

    gamma_full = _gamma(n2, omega0, A_eff, confinement_factor=1.0)
    gamma_partial = _gamma(n2, omega0, A_eff, confinement_factor=0.8)

    assert np.isclose(gamma_partial / gamma_full, 0.8, rtol=1e-10)


def _alpha_deck(*, alpha: float = 0.0, length_m: float = 10.0):
    """A loss/gain-only deck where energy is analytic: E(z) = E0·exp(-αz)."""
    grid = TemporalGrid(N=64, Tmax=Time(10e-12, "s"))
    env = Envelope(shape="gaussian", peak_amplitude=1.0, pulse_width=Time(1, "ps"))
    pulse = Wave(grid=grid, envelope=env, central_wavelength=Wavelength(1550, "nm"))
    fiber = Fiber(gamma=0.0, alpha=alpha, length=Length(length_m, "m"))
    return SplitStepEngine(
        pulse,
        fiber,
        betas=np.array([0.0]),
        include_raman=False,
        step_size=Length(length_m / 7, "m"),
    )


def test_snapshots_record_the_z_they_were_taken_at():
    """7 steps, nsaves=5: labels are the real step z (audit finding 4)."""
    engine = _alpha_deck(alpha=0.5)
    engine.propagate(7, nsaves=5)
    z = engine.z_array
    assert len(z) == len(engine.evolution)
    assert np.all(np.diff(z) > 0.0)
    energy = np.array(engine.energy_vs_z)
    assert np.allclose(energy / energy[0], np.exp(-0.5 * z), rtol=1e-9)


def test_propagate_twice_starts_from_the_input_pulse():
    """A second propagate() must not continue from the first run (finding 5)."""
    engine = _alpha_deck(alpha=0.5)
    engine.propagate(7, nsaves=5)
    engine.propagate(7, nsaves=5)
    a0 = np.asarray(engine.evolution[0].envelope_field)
    assert np.array_equal(a0, np.asarray(engine.pulse.envelope_field))
    assert engine.z_array[0] == 0.0
    assert engine.w3pa == 0.0


def test_spectra_vs_z_is_a_power_spectral_density(setup):
    """`spectra_vs_z` stores |A_w|², so 10·log10 is already the power dB (U1).

    A second square would be exactly 2× the power dB — the downstream D21
    defect this contract exists to stop.
    """
    pulse, fiber, betas = setup
    engine = SplitStepEngine(pulse=pulse, fiber=fiber, betas=betas)
    engine.propagate(num_steps=5, nsaves=3)
    omega, psd = engine.spectra_vs_z

    assert psd.shape == (3, engine.grid.N)
    assert psd.min() >= 0.0
    # Parseval: Σ psd·dω/2π = Σ|A|²·dt on the exit slice.
    energy = np.sum(np.abs(engine.A) ** 2) * float(engine.grid.dt)
    assert np.sum(psd[-1] * float(engine.grid.dw) / (2.0 * np.pi)) == pytest.approx(
        energy, rel=1e-12
    )
    # The stored row is the PSD of the exit field, not its square.
    A_w = np.asarray(engine.grid.fft(engine.A))
    assert np.array_equal(psd[-1], np.abs(A_w) ** 2)
    db = 10.0 * np.log10(psd[-1] / psd[-1].max())
    expected = 10.0 * np.log10(np.abs(A_w) ** 2 / (np.abs(A_w) ** 2).max())
    np.testing.assert_allclose(db, expected, atol=1e-12)

    doc = SplitStepEngine.spectra_vs_z.__doc__.lower()
    for token in ("power spectral density", "fft order", "omega0"):
        assert token in doc

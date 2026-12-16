"""Decks whose output is pinned bit-for-bit across the third-harmonic change.

Imported by ``tests/test_gnlse_third_harmonic.py`` *and* by the one-off
generator that recorded ``tests/fixtures/gnlse_ref_fa2760f.npz`` from the
pristine 0.1.12 install — both therefore build the identical deck. Keep this
module free of any API newer than 0.1.12 (no ``include_third_harmonic``), or
the generator can no longer run against the reference library.

Why a fixture at all: the new term is opt-in, and the strongest statement the
change can make is that leaving the flag off reproduces the pre-change output
*exactly* — not "to within a tolerance". A recorded field compared with
``np.array_equal`` is that statement; a freshly computed reference is not.
"""

import numpy as np

from photonics_helper.base import Area, Length, Time, Wavelength
from photonics_helper.gnlse import Fiber, SplitStepEngine
from photonics_helper.pulse import Envelope, TemporalGrid, Wave
from photonics_helper.raman import RamanResponse, RamanSpec

WL0 = 1550e-9
BETA2 = -21e-27  # s^2/m
GAMMA = 2.0
T0 = 50e-15 / 1.763
PEAK_POWER = 9.0 * abs(BETA2) / (GAMMA * T0**2)  # N = 3 soliton, P_PEAK W
BETAS = np.array([BETA2 * 1e24, 0.0])  # ps^2/m, ps^3/m


def _pulse(N: int, Tmax_s: float) -> Wave:
    grid = TemporalGrid(N=N, Tmax=Time(Tmax_s, "s"))
    env = Envelope(
        shape="sech", peak_amplitude=np.sqrt(PEAK_POWER), pulse_width=Time(T0, "s")
    )
    return Wave(grid=grid, envelope=env, central_wavelength=Wavelength(WL0, "m"))


def _raman_response(grid: TemporalGrid) -> RamanResponse:
    spec = RamanSpec(
        name="Silica", raman_shift_cm=440.0, raman_linewidth_cm=45.0, fR=0.18
    )
    return spec.response(grid, fR=0.18, tau1=12.2e-15, tau2=32e-15)


def _build(N: int, Tmax_s: float, *, scheme: str, shock: bool, raman: bool):
    pulse = _pulse(N, Tmax_s)
    fiber = Fiber(
        n2=2.6e-20,
        alpha=0.0,
        A_eff=Area(1e-13, "m^2"),
        length=Length(0.02, "m"),
    )
    kwargs = {}
    if raman:
        kwargs["raman_response"] = _raman_response(pulse.grid)
    return SplitStepEngine(
        pulse=pulse,
        fiber=fiber,
        betas=BETAS,
        include_raman=raman,
        include_self_steepening=shock,
        scheme=scheme,
        **kwargs,
    )


def _strang_shock_raman():
    """Strang + shock + Raman: the interaction-picture path the term joins."""
    return _build(4096, 60e-12, scheme="strang", shock=True, raman=True), 120


def _etdrk4_plain():
    """etdrk4 without shock: the ``N(A)`` path the term joins."""
    return _build(4096, 60e-12, scheme="etdrk4", shock=False, raman=False), 60


def _rk4ip_plain():
    """rk4ip without shock: the other ``N(A)`` path."""
    return _build(4096, 60e-12, scheme="rk4ip", shock=False, raman=False), 60


DECKS = {
    "strang_shock_raman": _strang_shock_raman,
    "etdrk4_plain": _etdrk4_plain,
    "rk4ip_plain": _rk4ip_plain,
}


def run(name: str):
    """Propagate ``name`` and return ``(field, energy_vs_z)`` as recorded."""
    engine, steps = DECKS[name]()
    engine.propagate(steps, nsaves=2)
    return (
        np.asarray(engine.A, dtype=np.complex128),
        np.asarray(engine.energy_vs_z, dtype=np.float64),
    )


def run_all():
    return {name: run(name) for name in DECKS}

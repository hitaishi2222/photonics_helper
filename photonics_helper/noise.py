"""Stochastic noise sources for GNLSE / NLSE simulations.

Deterministic split-step solvers cannot reproduce the noise-driven physics of
spontaneous modulation instability, supercontinuum coherence, or Raman-induced
spectral fluctuations.  This module provides reproducible (seedable) stochastic
sources that can be added to a :class:`~photonics_helper.pulse.Wave`.

Two conventions are supported:

* **Amplitude contrast** (:func:`complex_gaussian_noise` / :func:`add_noise`) —
  time-domain complex Gaussian noise with a standard deviation fixed as a
  fraction of the field amplitude.  This is the natural way to write "a CW with
  < 5 % intensity contrast".
* **Spectral level** (:func:`ase_noise_field` / :func:`add_ase_noise`) — flat
  amplified-spontaneous-emission (ASE) background whose **per-bin** power is a
  given number of dB below the pump's DC line, with random spectral phase.  The
  total is ``(N - 1) * 10**(level_dB/10)`` times the reference power and grows
  with the bin count — a per-bin level, not a fraction of the pump.  This
  mirrors the noise model used in supercontinuum and MI experiments (e.g. Närhi
  et al. 2016, whose ASE background is ``-50 dB`` per bin relative to the pump).

.. note::

   Fields are built with :meth:`~photonics_helper.pulse.TemporalGrid.fft` /
   :meth:`~photonics_helper.pulse.TemporalGrid.ifft`, which are a scaled pair
   (``fft(A) = raw_fft(A)·dt``, ``ifft(A_w) = raw_ifft(A_w)/dt``).  A spectrum
   constructed with arbitrary units and mapped back with ``grid.ifft`` is
   therefore scaled by ``1/dt``.  :func:`ase_noise_field` handles this
   internally; if you build a spectrum yourself, carry the ``dt`` factor (or
   construct the field in the time domain with :func:`complex_gaussian_noise`).

References
----------
- G. P. Agrawal, *Nonlinear Fiber Optics*, 5th ed., Sec. 5.2 (noise and MI).
- J. M. Dudley, G. Genty, S. Coen, *Rev. Mod. Phys.* **78**, 1135 (2006), Eq. 5.
- M. Närhi et al., *Nat. Commun.* **7**, 13675 (2016) (ASE seeding).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .base import Wavelength
    from .pulse import TemporalGrid, Wave

__all__ = [
    "add_ase_noise",
    "add_noise",
    "add_opm_noise",
    "ase_noise_field",
    "coherence_g12",
    "complex_gaussian_noise",
    "opm_noise_field",
    "raman_noise_field",
]


def _make_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Pass at most one of rng and seed, not both.")
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def complex_gaussian_noise(
    grid: TemporalGrid,
    rms: float,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    remove_mean: bool = True,
) -> NDArray:
    """White complex-Gaussian noise with standard deviation ``rms``.

    The noise is generated in the **time domain** (so no FFT scaling enters) and
    is unit-variance per quadrature: ``Re(n)`` and ``Im(n)`` each have rms
    ``rms / sqrt(2)``.

    Parameters
    ----------
    grid : TemporalGrid — defines the number of samples ``N``.
    rms : float — target RMS amplitude in the same units as the envelope field
        (i.e. ``sqrt(W)`` for power-based ``Wave`` objects).
    rng, seed : optional generator / seed for reproducibility.
    remove_mean : bool — subtract the mean so no DC pump is added.

    Returns
    -------
    ndarray — complex noise samples, shape ``(grid.N,)``.
    """
    generator = _make_rng(rng, seed)
    n = (
        generator.standard_normal(grid.N) + 1j * generator.standard_normal(grid.N)
    ) / np.sqrt(2.0)
    if remove_mean:
        n = n - n.mean()
    n = n / np.std(n) * float(rms)
    return np.asarray(n, dtype=complex)


def add_noise(
    wave: Wave,
    rms_relative: float,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    remove_mean: bool = True,
) -> Wave:
    """Return a copy of ``wave`` with additive complex-Gaussian noise.

    The noise RMS is ``rms_relative * sqrt(peak_power)``, i.e. ``rms_relative``
    is the fractional **amplitude** contrast relative to the peak of the field.
    For a CW background of power ``P0`` and ``A = sqrt(P0)(1 + n)``, an
    intensity contrast of ~5 % corresponds to ``rms_relative ≈ 0.025``.

    The input ``wave`` is not modified.
    """
    from .pulse import Wave

    field = np.asarray(wave.envelope_field, dtype=complex)
    scale = np.sqrt(wave.peak_power()) if field.size else 0.0
    if scale == 0.0:
        raise ValueError("Cannot scale noise for a zero field.")
    noise = complex_gaussian_noise(
        wave.grid,
        float(rms_relative) * scale,
        rng=rng,
        seed=seed,
        remove_mean=remove_mean,
    )
    out = Wave(
        grid=wave.grid,
        envelope=wave.envelope,
        central_wavelength=wave.central_wavelength,
        refractive_index=wave.refractive_index,
        repetition_rate=wave.repetition_rate,
    )
    out.with_field(field + noise)
    return out


def ase_noise_field(
    grid: TemporalGrid,
    reference_power: float,
    level_dB: float,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> NDArray:
    """Flat amplified-spontaneous-emission background with random phase.

    Builds a spectral field whose **per-bin** amplitude is ``level_dB`` below
    the DC line of a continuous wave of power ``reference_power``, then returns
    the corresponding time-domain field using the grid's (scaled) inverse FFT.  The
    DC bin is removed so the returned field carries no net pump.

    The level is per bin, not a fraction of the pump: each of the ``N - 1``
    stored bins carries ``10**(level_dB/10)`` of the DC line's power, so the
    summed background power is
    ``(N - 1) * 10**(level_dB/10) * reference_power`` and grows with the FFT bin
    count. On a 4096-bin, 20 ps window at a 44.075 W reference, ``-50 dB`` is
    ~36 pJ of noise against a 10 pJ pulse — a strong-noise control, not a seed.

    Parameters
    ----------
    grid : TemporalGrid
    reference_power : float — CW power in W whose DC line sets the reference.
    level_dB : float — noise level relative to that line (e.g. ``-50``).
    rng, seed : optional generator / seed.

    Returns
    -------
    ndarray — complex time-domain noise field, shape ``(grid.N,)``.
    """
    generator = _make_rng(rng, seed)
    pump = np.full(grid.N, np.sqrt(float(reference_power)), dtype=complex)
    pump_spec = np.asarray(grid.fft(pump), dtype=complex)
    dc = abs(pump_spec[grid.N // 2])
    if dc == 0.0:
        raise ValueError("Reference spectrum has a zero DC component.")
    amplitude = dc * 10.0 ** (float(level_dB) / 20.0)
    phase = generator.uniform(0.0, 2.0 * np.pi, size=grid.N)
    spec = amplitude * np.exp(1j * phase)
    spec[grid.N // 2] = 0.0
    return np.asarray(grid.ifft(spec), dtype=complex)


def add_ase_noise(
    wave: Wave,
    level_dB: float,
    *,
    reference_power: float | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> Wave:
    """Return a copy of ``wave`` with an ASE background added.

    Parameters
    ----------
    wave : Wave — input field.
    level_dB : float — per-bin background power relative to the pump's DC line
        (see :func:`ase_noise_field`); the summed background is
        ``(N - 1) * 10**(level_dB/10) * reference_power``, so it grows with the
        bin count.
    reference_power : float, optional — CW reference power; defaults to the
        peak power of ``wave``.
    rng, seed : optional generator / seed.

    Warns
    -----
    UserWarning
        When the injected background's energy exceeds the pulse's own energy
        (both printed in pJ): that is a strong-noise control, not a seed.

    Notes
    -----
    The input ``wave`` is not modified.
    """
    from .pulse import Wave

    field = np.asarray(wave.envelope_field, dtype=complex)
    ref = (
        float(reference_power)
        if reference_power is not None
        else float(wave.peak_power())
    )
    noise = ase_noise_field(wave.grid, ref, level_dB, rng=rng, seed=seed)
    dt = float(wave.grid.dt)
    e_noise = float(np.sum(np.abs(noise) ** 2) * dt)
    e_pulse = float(np.sum(np.abs(field) ** 2) * dt)
    ratio = e_noise / e_pulse if e_pulse > 0.0 else float("inf")
    if ratio > 1.0:
        warnings.warn(
            f"add_ase_noise: injected ASE energy {e_noise * 1e12:.3g} pJ exceeds "
            f"the pulse's {e_pulse * 1e12:.3g} pJ ({ratio:.2g}x). The level is "
            f"per bin, so the summed background grows with the {wave.grid.N} "
            "FFT bins; lower level_dB by 10*log10(ratio) if this was meant to "
            "be a seed.",
            UserWarning,
            stacklevel=2,
        )
    out = Wave(
        grid=wave.grid,
        envelope=wave.envelope,
        central_wavelength=wave.central_wavelength,
        refractive_index=wave.refractive_index,
        repetition_rate=wave.repetition_rate,
    )
    out.with_field(field + noise)
    return out


def opm_noise_field(
    grid: TemporalGrid,
    central_wavelength: Wavelength,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> NDArray:
    """One-photon-per-mode (OPM) broadband seed with a uniform random phase.

    Builds a spectral field with one quantum per bin, ``|q_n|² = ℏω_n/Δν``
    (``Δν = grid.dw/2π`` is the grid's Hz bin spacing, i.e. ``1/Tmax``), and a
    phase uniform on ``[0, 2π)``, then returns the time-domain field with the
    grid's (scaled) inverse FFT.  Because ``fft``/``ifft`` are a scaled pair,
    the injected energy is ``∫|A|²dt = Σ_n |q_n|²·Δν = Σ_n ℏω_n`` over the
    seeded bins — one photon per mode, as the name says.  Time-domain and DC
    bins are not seeded: the DC bin (``grid.w`` is FFT-ordered, so index
    ``N//2``) is zeroed exactly as :func:`ase_noise_field` does, so the field
    carries no net pump.

    **``ℏω`` is not ``ℏω/2``.**  This seed injects a full quantum per mode,
    ``ℏω_n``.  :func:`raman_noise_field` (the per-step Raman Langevin source)
    and the reference ``gnlse.m`` driver use the ``ℏω/2`` vacuum-fluctuation
    convention instead.  The two differ by 3 dB in variance; pick the one that
    matches the ensemble you are comparing against, and say which in the write-up.

    The carrier is an explicit argument because ``ℏω_n`` needs the absolute
    frequency ``ω_n = ω₀ + Ω_n`` while the grid carries only the offset ``Ω``.

    Parameters
    ----------
    grid : TemporalGrid — defines ``N``, ``dw`` and the ``fft``/``ifft`` pair.
    central_wavelength : Wavelength — carrier; sets ``ω₀``.  A ``Wavelength``
        rather than a bare number because the repo mixes nm and µm.
    rng, seed : optional generator / seed (at most one, as in the other
        noise sources).

    Returns
    -------
    ndarray — complex time-domain noise field, shape ``(grid.N,)``.

    Raises
    ------
    ValueError — if any bin has ``ω₀ + Ω ≤ 0`` (a negative absolute frequency
        has no photon number), or if both ``rng`` and ``seed`` are given.
    TypeError — if ``central_wavelength`` is not a ``Wavelength`` (a bare number
        carries no unit, and the repo mixes nm and µm).
    """
    from scipy.constants import hbar

    if not hasattr(central_wavelength, "to_omega"):
        raise TypeError(
            "central_wavelength must be a Wavelength (e.g. "
            "Wavelength(1550, 'nm')), got "
            f"{type(central_wavelength).__name__}: a bare number carries no "
            "unit, and this repo mixes nm and µm."
        )
    generator = _make_rng(rng, seed)
    omega0 = float(central_wavelength.to_omega().as_rad_s)
    omega = omega0 + np.asarray(grid.w, dtype=float)
    if np.any(omega <= 0.0):
        raise ValueError(
            "OPM seed requires positive absolute frequency, but the grid "
            f"reaches ω₀ + Ω = {float(omega.min()):.4e} rad/s for "
            f"ω₀ = {omega0:.4e} rad/s and Ω_min = {float(grid.w.min()):.4e} "
            "rad/s. A negative-frequency bin has no photon number: widen the "
            "time window (smaller Ω_max) or use a lower carrier."
        )
    dnu = float(grid.dw) / (2.0 * np.pi)
    amplitude = np.sqrt(hbar * omega / dnu)
    phase = generator.uniform(0.0, 2.0 * np.pi, size=grid.N)
    spec = amplitude * np.exp(1j * phase)
    spec[grid.N // 2] = 0.0
    return np.asarray(grid.ifft(spec), dtype=complex)


def add_opm_noise(
    wave: Wave,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> Wave:
    """Return a copy of ``wave`` with a one-photon-per-mode seed added.

    The carrier is taken from ``wave.central_wavelength``; see
    :func:`opm_noise_field` for the ``ℏω`` per-mode convention.  The input
    ``wave`` is not modified.
    """
    from .pulse import Wave

    field = np.asarray(wave.envelope_field, dtype=complex)
    noise = opm_noise_field(wave.grid, wave.central_wavelength, rng=rng, seed=seed)
    out = Wave(
        grid=wave.grid,
        envelope=wave.envelope,
        central_wavelength=wave.central_wavelength,
        refractive_index=wave.refractive_index,
        repetition_rate=wave.repetition_rate,
    )
    out.with_field(field + noise)
    return out


def raman_noise_field(
    grid: TemporalGrid,
    h_R_fft: NDArray,
    seed: int | None = None,
    *,
    omega0: float,
    temperature: float = 300.0,
    rng: np.random.Generator | None = None,
) -> NDArray:
    """Spontaneous-Raman noise field for one GNLSE step (Dudley Eq. 5 ``Γ_R``).

    Semi-classical one-photon-per-mode seed: each frequency bin gets a complex
    Gaussian with variance ``σ² = (ℏω₀/2)·Im[h̃_R]·(n_th+1)·(2π/Δω)``, shaped by the
    (positive) Raman gain ``Im[h̃_R]`` — bins with ``Im[h̃_R] ≤ 0``
    (anti-Stokes side) carry no spontaneous Stokes seed. ``n_th`` is the
    thermal phonon occupation ``1/(exp(ħΩ_R/k_B T) − 1)`` (Boer, *Quantum
    Optics* / Shen, *The Principles of Nonlinear Optics*, Ch. 7);
    ``n_th + 1 = 1/(1 − exp(−ħΩ_R/k_B T))`` is the spontaneous + stimulated
    emission factor of the quantum Langevin treatment (Drummond & Hardman,
    *Eur. Phys. J. D* **21**, 49 (2003)).

    **Note on ``n_th``:** at silica's 440 cm⁻¹ Raman shift the energy is
    ``ħΩ_R/k_B = 96 K``, so at 300 K ``n_th = 0.138`` and ``n_th + 1 = 1.138``;
    at 600 K it is ``0.534`` / ``1.534``. The Bose factor is a 35 % correction
    at room temperature — not a negligible one. The semi-classical ``n_th → 0``
    limit needs ``T ≫ 96 K``. The factor is built from ``grid.w`` in **rad/s**,
    while Raman shifts are quoted in Hz or cm⁻¹ — evaluating it at 13.2 THz
    instead of ``2π × 13.2 THz`` misprices the floor by 2.8× in the variance
    ratio. The factor is applied per bin at each bin's ``|Ω|``, so it runs
    from ~625 in the first bin down to ~1 far out, and the product
    ``Im[h̃_R]·(n_th+1)`` — not either factor alone — is what a bin receives.  The ``2π/Δω``
    factor is the grid's FFT-pair normalization (``fft(A) = raw_fft(A)·dt``,
    ``ifft(A_w) = raw_ifft(A_w)/dt``): it makes the time-domain noise
    variance ``ℏω₀/(2·dt)·Im[h̃_R]``, i.e. PSD ``ℏω₀/2`` per unit angular
    frequency.  The caller scales the returned field by ``sqrt(dz)``
    (Langevin ``δ(z−z′)`` discretization) and adds it to the envelope once
    per step.

    Parameters
    ----------
    grid : TemporalGrid — defines ``N``, ``dt`` and the ``fft``/``ifft`` pair.
    h_R_fft : array — FFT of the Raman response on the grid (same ordering as
        ``grid.fft`` output), shape ``(grid.N,)``.
    seed : int, optional — reproducibility seed (mutually exclusive with rng).
    omega0 : float — carrier angular frequency in rad/s (keyword-only; sets
        the photon energy ``ℏω₀``).
    temperature : float, optional — lattice/medium temperature in kelvin
        (keyword-only; default 300). Sets the thermal factor ``n_th + 1``.
    rng : Generator, optional — externally threaded generator for per-step
        draws (mutually exclusive with seed).

    Returns
    -------
    ndarray — complex time-domain noise field, shape ``(grid.N,)``.
    """
    from scipy.constants import hbar
    from scipy.constants import k as k_B

    generator = _make_rng(rng, seed)
    h_R = np.asarray(h_R_fft, dtype=complex)
    if h_R.shape != (grid.N,):
        raise ValueError(f"h_R_fft must have shape ({grid.N},), got {h_R.shape}")
    if not omega0 > 0.0:
        raise ValueError(f"omega0 must be positive, got {omega0!r}")
    if not temperature > 0.0:
        raise ValueError(f"temperature must be positive (kelvin), got {temperature!r}")
    dw = float(grid.dw)
    gain = np.clip(h_R.imag, 0.0, None)
    # Thermal factor n_th + 1 = 1/(1 − exp(−ℏΩ_R/k_B T)), evaluated per bin
    # at the Raman shift |Ω| carried by Im[h̃_R].  For bins with zero gain the
    # factor is irrelevant; guard the exponent against overflow.
    omega_shift = np.abs(grid.w)
    expo = np.clip(hbar * omega_shift / (k_B * temperature), 0.0, 700.0)
    with np.errstate(divide="ignore"):
        thermal = np.where(expo > 0.0, 1.0 / (1.0 - np.exp(-expo)), 1.0)
    thermal = np.where(gain > 0.0, thermal, 1.0)
    gauss = (
        generator.standard_normal(grid.N) + 1j * generator.standard_normal(grid.N)
    ) / np.sqrt(2.0)
    spec = (
        np.sqrt(hbar * float(omega0) / 2.0 * gain * thermal * (2.0 * np.pi / dw))
        * gauss
    )
    return np.asarray(grid.ifft(spec), dtype=complex)


def coherence_g12(runs: NDArray) -> NDArray:
    """First-order ensemble coherence ``g₁₂`` over stochastic realizations.

    implements the Dudley coherence formalism (Dudley, Genty & Coen, *Rev.
    Mod. Phys.* **78**, 1135 (2006), Eq. (23)): for each frequency bin,

    ``g₁₂ = |⟨E_m* · E_n⟩_{m≠n}| / ⟨|E|²⟩``,

    where the pair average is taken over all distinct realization pairs and
    the **modulus of the complex pair average** is used (not its real part),
    matching the convention of Dudley Fig. 19.  Identical runs give
    ``g₁₂ = 1``; partially decohered ensembles give ``g₁₂ < 1``.

    Parameters
    ----------
    runs : array — complex field spectra ``A_w``, shape ``(n_runs, n_bins)``
        with ``n_runs >= 2``. A real, everywhere non-negative array is rejected:
        that is a power spectrum ``|A_w|²`` (``solver.spectra_vs_z`` rows) or an
        amplitude ``|A_w|``, and neither carries phase between realisations.

    Returns
    -------
    ndarray — ``g₁₂`` per bin, shape ``(n_bins,)``, values in ``[0, 1]``.
    """
    raw = np.asarray(runs)
    arr = np.asarray(raw, dtype=complex)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"runs must have shape (n_runs>=2, n_bins), got {arr.shape}")
    if np.isrealobj(raw) and bool(np.all(raw >= 0)):
        raise ValueError(
            "coherence_g12 needs complex field spectra A_w, not power or "
            "magnitude: the input is real and non-negative everywhere, i.e. "
            "|A_w|^2 (e.g. solver.spectra_vs_z rows) or |A_w| (np.abs). A power "
            "spectrum carries no phase between runs, so its 'g12' is a spectral "
            "similarity. Pass grid.fft(field) for each realisation."
        )
    n = arr.shape[0]
    # Accumulate the complex off-diagonal pair sum directly:
    #   Σ_{m≠n} conj(E_m)·E_n  per frequency bin
    # (the |ΣE|²−Σ|E|² shortcut discards the pair-average phase, so it can
    # only give Re⟨conj(E_m)E_n⟩, not |⟨…⟩|; n_runs is small so O(n²) is fine).
    cross = np.zeros(arr.shape[1], dtype=complex)
    total = arr.sum(axis=0)
    for m in range(n):
        cross += np.conj(arr[m]) * (total - arr[m])
    mean_cross = cross / (n * (n - 1))
    mean_auto = np.mean(np.abs(arr) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g12 = np.where(mean_auto > 0.0, np.abs(mean_cross) / mean_auto, 0.0)
    clipped = np.clip(np.asarray(g12, dtype=float), 0.0, None)
    return np.asarray(clipped, dtype=float)

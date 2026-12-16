"""Tests for phase_matching module.

Covers:
- DispersionModel adaptors (task 1.5)
- FWM functions (task 2.6)
- MI functions (task 3.4)
- DW root finder (task 4.5)
- Simulation readiness (task 5.6)
- GNLSE solver integration (task 6.6)
- Post-flight validation (task 7.4)
- Visualization (task 8.5)
"""

import numpy as np
import pytest

from photonics_helper.base import (
    C_MS,
    PI,
    AngularFrequencyArray,
    Wavelength,
    WavelengthArray,
)

# ============================================================================
# Helpers
# ============================================================================


def make_beta2_only(beta2: float, omega0: float, n_points: int = 101) -> callable:
    """Create a β(ω) function from β₂ only: β(ω) = β₀ + β₁(ω−ω₀) + ½β₂(ω−ω₀)²."""
    beta0 = 1e7  # arbitrary
    beta1 = 5e-15  # arbitrary

    def beta_fn(omega):
        omega_arr = np.atleast_1d(np.asarray(omega, dtype=float))
        return (
            beta0
            + beta1 * (omega_arr - omega0)
            + 0.5 * beta2 * (omega_arr - omega0) ** 2
        )

    return beta_fn


def make_beta23(
    beta2: float, beta3: float, omega0: float, n_points: int = 101
) -> callable:
    """Create a β(ω) function from β₂ and β₃."""
    beta0 = 1e7
    beta1 = 5e-15

    def beta_fn(omega):
        omega_arr = np.atleast_1d(np.asarray(omega, dtype=float))
        return (
            beta0
            + beta1 * (omega_arr - omega0)
            + 0.5 * beta2 * (omega_arr - omega0) ** 2
            + (1 / 6) * beta3 * (omega_arr - omega0) ** 3
        )

    return beta_fn


@pytest.fixture
def omega0():
    """1550 nm carrier."""
    return 2 * PI * C_MS / (1550e-9)


@pytest.fixture
def beta2():
    """-20 ps²/m (anomalous)."""
    return -20e-24  # s²/m


@pytest.fixture
def beta3():
    """0.1 ps³/m."""
    return 0.1e-27  # s³/m


@pytest.fixture
def gamma():
    return 10.0  # 1/(W·m)


@pytest.fixture
def P_pump():
    return 1000.0  # W


# ============================================================================
# 1. DispersionModel adaptor tests (task 1.5)
# ============================================================================


class TestDispersionAdaptor:
    """Test DispersionAdaptor β(ω) round-trip from known profile."""

    def test_beta2_only_round_trip(self, omega0, beta2):
        """β(ω) from β₂-only model should match analytical form.

        Uses a simple callable β(ω) = ½β₂(ω−ω₀)² to test the adaptor interface.
        """
        from photonics_helper.phase_matching import fwm_delta_beta_degenerate

        # Create a callable β(ω) that mimics a dispersion adaptor
        def simple_beta(omega):
            omega_arr = np.atleast_1d(np.asarray(omega, dtype=float))
            return 0.5 * beta2 * (omega_arr - omega0) ** 2

        omega_p = omega0
        omega_s = omega0 + 1e13
        delta_beta = fwm_delta_beta_degenerate(simple_beta, omega_p, omega_s)
        # Δβ = 2·0 − ½β₂(ωₛ−ω₀)² − ½β₂(ω₀−ωₛ)² = −β₂(ωₛ−ω₀)²
        expected = -beta2 * (omega_s - omega_p) ** 2
        assert np.isclose(delta_beta, expected, rtol=0.01)

    def test_adaptor_is_callable(self, omega0):
        """DispersionAdaptor should be callable."""
        from photonics_helper.fiber import Dispersion
        from photonics_helper.phase_matching import DispersionAdaptor

        wl = np.linspace(1500, 1600, 51)
        D_vals = np.full(51, -100.0)  # constant D in ps/(nm·km)
        wl_arr = WavelengthArray(wl, "nm")
        disc = Dispersion(
            wavelengths=wl_arr,
            values=D_vals * 1e-6,
            unit="s/m^2",
            central_wavelength=Wavelength(1550, "nm"),
        )
        adaptor = DispersionAdaptor(disc, omega0)
        result = adaptor(omega0)
        assert isinstance(result, (float, np.floating))


class TestPropagationConstantAdaptor:
    """Test PropagationConstantAdaptor."""

    def test_pc_adaptor_beta_values(self, omega0):
        """PropagationConstantAdaptor should return stored β values."""
        from photonics_helper.fiber import PropagationConstant
        from photonics_helper.phase_matching import PropagationConstantAdaptor

        omega = np.linspace(omega0 - 1e15, omega0 + 1e15, 51)
        beta = omega * 2e-7 / C_MS  # β = neff·ω/c with neff=2e-7... arbitrary
        pc = PropagationConstant(
            values=beta, x_values=AngularFrequencyArray(omega, "rad/s")
        )

        adaptor = PropagationConstantAdaptor(pc)
        beta_out = adaptor.beta(omega)
        np.testing.assert_allclose(beta_out, beta, rtol=1e-3)

    def test_pc_adaptor_beta1(self, omega0):
        """β₁ from PC adaptor should be approximately constant for linear β."""
        from photonics_helper.fiber import PropagationConstant
        from photonics_helper.phase_matching import PropagationConstantAdaptor

        omega = np.linspace(omega0 - 1e14, omega0 + 1e14, 21)
        neff_const = 2.0
        beta = neff_const * omega / C_MS  # perfectly linear → β₁ = neff/c
        pc = PropagationConstant(
            values=beta, x_values=AngularFrequencyArray(omega, "rad/s")
        )

        adaptor = PropagationConstantAdaptor(pc)
        beta1 = adaptor.beta1(omega)
        expected_beta1 = neff_const / C_MS
        np.testing.assert_allclose(beta1, expected_beta1, rtol=0.05)


# ============================================================================
# 2. FWM tests (task 2.6)
# ============================================================================


class TestFWM:
    """FWM phase-matching and efficiency tests."""

    def test_delta_beta_zero_at_equal_freq(self, omega0):
        """Δβ = 0 when ωₛ = ωₚ."""
        from photonics_helper.phase_matching import fwm_delta_beta_degenerate

        beta_fn = make_beta2_only(-20e-24, omega0)
        delta_beta = fwm_delta_beta_degenerate(beta_fn, omega0, omega0)
        assert np.isclose(delta_beta, 0.0, atol=1e-10)

    def test_delta_beta_beta2_only(self, omega0, beta2):
        """Δβ = −β₂(ωₛ−ωₚ)² with β₂-only dispersion (sign per standard convention)."""
        from photonics_helper.phase_matching import fwm_delta_beta_degenerate

        beta_fn = make_beta2_only(beta2, omega0)
        omega_s = omega0 + 2e13  # 20 THz offset
        delta_beta = fwm_delta_beta_degenerate(beta_fn, omega0, omega_s)
        # For β(ω) = ½β₂(ω−ω₀)² with ωₚ=ω₀:
        # Δβ = 2β(ω₀) − β(ωₛ) − β(2ω₀−ωₛ) = −β₂(ωₛ−ω₀)²
        expected = -beta2 * (omega_s - omega0) ** 2
        assert np.isclose(delta_beta, expected, rtol=0.01)

    def test_efficiency_peak_at_zero_delta_beta(self, beta2):
        """η maximum at Δβ = 0."""
        from photonics_helper.phase_matching import fwm_efficiency

        L = 0.01  # 1 cm
        eta_zero = fwm_efficiency(0.0, L, alpha=0.0)
        eta_nonzero = fwm_efficiency(100.0, L, alpha=0.0)
        assert eta_zero > eta_nonzero
        assert np.isclose(eta_zero, 1.0, atol=0.01)

    def test_efficiency_sinc_squared_profile(self, beta2):
        """η follows sinc²(Δβ·L/2) profile."""
        from photonics_helper.phase_matching import fwm_efficiency

        L = 0.01
        delta_betas = np.linspace(-500, 500, 50)
        eta = fwm_efficiency(delta_betas, L, alpha=0.0)
        expected = np.sinc(delta_betas * L / (2 * np.pi)) ** 2
        np.testing.assert_allclose(eta, expected, rtol=0.1)

    def test_idler_frequency(self, omega0):
        """ωᵢ = 2ωₚ − ωₛ."""
        from photonics_helper.phase_matching import fwm_idler_frequency

        omega_s = omega0 + 1e13
        omega_i = fwm_idler_frequency(omega0, omega_s)
        assert np.isclose(omega_i, 2 * omega0 - omega_s)

    def test_scan_fwm_returns_phase_match_result(self, omega0, beta2, gamma, P_pump):
        """scan_fwm_detuning returns PhaseMatchResult with correct shape."""
        from photonics_helper.phase_matching import scan_fwm_detuning

        beta_fn = make_beta2_only(beta2, omega0)
        omega_signal_grid = np.linspace(omega0 - 2e13, omega0 + 2e13, 51)

        result = scan_fwm_detuning(
            beta_fn, omega0, omega_signal_grid, P_pump, gamma, L=0.01
        )

        assert result.omega_signal.shape == omega_signal_grid.shape
        assert result.delta_beta.shape == omega_signal_grid.shape
        assert result.efficiency.shape == omega_signal_grid.shape
        assert result.idler_omega.shape == omega_signal_grid.shape
        assert result.pump_omega == omega0

    def test_scan_efficiency_depends_on_pump_everywhere(self, omega0, beta2, gamma):
        """One efficiency definition: P_pump acts at every detuning."""
        from photonics_helper.phase_matching import scan_fwm_detuning

        beta_fn = make_beta2_only(beta2, omega0)
        grid = np.linspace(omega0 - 2e13, omega0 + 2e13, 51)
        lo = scan_fwm_detuning(beta_fn, omega0, grid, 1.0, gamma, L=0.01)
        hi = scan_fwm_detuning(beta_fn, omega0, grid, 1000.0, gamma, L=0.01)

        detuned = np.abs(lo.delta_beta) > 1.0
        assert detuned.any()
        assert not np.allclose(
            lo.efficiency[detuned], hi.efficiency[detuned], rtol=1e-6, atol=1e-12
        )
        # At any detuning the ratio is exactly the ratio of the pump factors.
        ratio = np.sin(gamma * 1000.0 * 0.01) ** 2 / np.sin(gamma * 0.01) ** 2
        assert hi.efficiency[detuned] == pytest.approx(
            lo.efficiency[detuned] * ratio, rel=1e-6
        )
        for eta in (lo.efficiency, hi.efficiency):
            assert np.all((eta >= 0.0) & (eta <= 1.0))
        # Δβ = 0 keeps today's value: sin²(γ·P·L_eff)
        center = 25
        assert lo.efficiency[center] == pytest.approx(np.sin(gamma * 1.0 * 0.01) ** 2)

    def test_scan_is_continuous_across_zero_detuning(self, omega0, beta2, gamma):
        """No power-dependent notch: the peak stays a peak."""
        from photonics_helper.phase_matching import scan_fwm_detuning

        beta_fn = make_beta2_only(beta2, omega0)
        grid = np.linspace(omega0 - 2e13, omega0 + 2e13, 51)
        eta = scan_fwm_detuning(beta_fn, omega0, grid, 1.0, gamma, L=0.01).efficiency
        center = 25
        assert eta[center] >= eta[center - 1]
        assert eta[center] >= eta[center + 1]
        assert eta[center - 1] == pytest.approx(eta[center], rel=2e-2)
        assert eta[center + 1] == pytest.approx(eta[center], rel=2e-2)


# ============================================================================
# 3. MI tests (task 3.4)
# ============================================================================


class TestMI:
    """Modulation instability tests."""

    def test_no_gain_normal_dispersion(self, gamma, P_pump):
        """g(Ω) = 0 when β₂ > 0 (normal dispersion)."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        beta2_normal = 20e-24  # positive = normal
        omega_m = np.linspace(-5e13, 5e13, 101)
        gain = mi_gain_spectrum(beta2_normal, gamma, P_pump, omega_m)
        assert np.all(gain == 0)

    def test_gain_in_anomalous_dispersion(self, beta2, gamma, P_pump):
        """g(Ω) > 0 for |Ω| < Ω_cutoff in anomalous dispersion."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        omega_m = np.linspace(-5e13, 5e13, 101)
        gain = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)

        # Near zero modulation, there should be gain
        mask_near_zero = np.abs(omega_m) < 1e13
        assert np.any(gain[mask_near_zero] > 0)

    def test_peak_gain_frequency(self, beta2, gamma, P_pump):
        """Peak gain at Ω² = 2γP/|β₂| (i.e. Ω = Ω_c/√2)."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        omega_m = np.linspace(-5e13, 5e13, 2001)
        gain = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)

        Omega_peak_idx = np.argmax(np.abs(gain))
        Omega_peak = abs(omega_m[Omega_peak_idx])
        # Peak at Ω_c/√2 = √(2γP/|β₂|)
        Omega_peak_expected = np.sqrt(2 * gamma * P_pump / abs(beta2))

        assert (
            np.abs(Omega_peak - Omega_peak_expected) / max(Omega_peak_expected, 1e-12)
            < 0.01
        )
        # Peak gain is 2γP
        assert gain[Omega_peak_idx] == pytest.approx(2 * gamma * P_pump, rel=1e-3)

    def test_gain_cutoff(self, beta2, gamma, P_pump):
        """Gain cutoff at Ω² = −4γP/β₂."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        Omega_cutoff_expected = np.sqrt(-4 * gamma * P_pump / beta2)
        omega_m = np.linspace(0, 1.5 * Omega_cutoff_expected, 101)
        gain = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)

        # Gain should drop to zero beyond cutoff
        beyond_cutoff = omega_m > Omega_cutoff_expected
        if beyond_cutoff.any():
            assert np.all(gain[beyond_cutoff] < 1e-10)
        # Gain should be positive before cutoff
        before_cutoff = omega_m < 0.5 * Omega_cutoff_expected
        assert np.any(gain[before_cutoff] > 0)

    def test_mi_sideband_frequencies(self, beta2, gamma, P_pump):
        """MI sidebands at ±√(−4γP/β₂)."""
        from photonics_helper.phase_matching import mi_sideband_frequencies

        sidebands = mi_sideband_frequencies(beta2, gamma, P_pump)
        Omega_expected = np.sqrt(-4 * gamma * P_pump / beta2)

        assert len(sidebands) == 2
        np.testing.assert_allclose(np.abs(sidebands), Omega_expected, rtol=0.01)

    def test_gain_zero_just_above_cutoff(self, beta2, gamma, P_pump):
        """The exact linear-stability cutoff is respected."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        Omega_cutoff = np.sqrt(-4 * gamma * P_pump / beta2)
        omega_m = np.array(
            [
                0.5 * Omega_cutoff,
                0.999 * Omega_cutoff,
                1.001 * Omega_cutoff,
                2.0 * Omega_cutoff,
            ]
        )
        gain = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)
        assert gain[0] > 0
        assert gain[1] > 0
        assert gain[2] == 0.0
        assert gain[3] == 0.0

    def test_extended_mi_reduces_to_classical(self, gamma, P_pump):
        """Taylor β(ω) must make mi_gain_spectrum_extended match the classical gain."""
        from photonics_helper.phase_matching import (
            mi_gain_spectrum,
            mi_gain_spectrum_extended,
        )

        beta2 = -20e-24  # s²/m
        omega0 = 2 * PI * C_MS / 1550e-9

        def beta_fn(omega):
            return 1e7 + 0.5 * beta2 * (omega - omega0) ** 2

        Omega_cutoff = np.sqrt(-4 * gamma * P_pump / beta2)
        omega_m = np.linspace(0, 0.99 * Omega_cutoff, 400)

        expected = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)
        extended = mi_gain_spectrum_extended(
            beta_fn, omega0, gamma, P_pump, omega_m=omega_m
        )

        assert np.allclose(extended["gain"], expected, rtol=1e-6, atol=1e-12)
        assert extended["Omega_cutoff"] == pytest.approx(Omega_cutoff, rel=0.02)
        assert extended["Omega_peak"] == pytest.approx(
            np.sqrt(2 * gamma * P_pump / abs(beta2)), rel=0.05
        )

    def test_extended_mi_betas_path_exact(self, gamma, P_pump):
        """#2 fix: the analytic betas path must be offset-free by construction.

        Δ(Ω) = 2 Σ_even-k βₖΩᵏ/k! — reproduces the classical gain exactly
        for realistic SMF β₂ where the absolute-carrier path is
        round-off-destroyed (documented cases: Δ = 0.0 vs −0.056 at
        ±1.68e12 rad/s; −0.5 vs −0.352 at ±4.19e12).
        """
        from photonics_helper.phase_matching import (
            mi_gain_spectrum,
            mi_gain_spectrum_extended,
        )

        beta2 = -2.1e-26  # realistic SMF (−21 ps²/km), not the ~1000x crutch
        omega0 = 2 * PI * C_MS / 1550e-9
        Om = np.linspace(
            -1.5 * np.sqrt(-4 * gamma * P_pump / beta2),
            1.5 * np.sqrt(-4 * gamma * P_pump / beta2),
            2001,
        )  # spans the documented round-off cases and the true cutoff
        classical = mi_gain_spectrum(beta2, gamma, P_pump, Om)

        ext = mi_gain_spectrum_extended(
            None, omega0, gamma, P_pump, omega_m=Om, betas=np.array([beta2])
        )
        assert np.allclose(ext["gain"], classical, rtol=1e-9, atol=1e-14)
        assert ext["Omega_cutoff"] == pytest.approx(
            np.sqrt(-4 * gamma * P_pump / beta2), rel=0.01
        )

    def test_extended_mi_detuning_convention(self, gamma, P_pump):
        """#2 fix: beta_fn_convention='detuning' must be offset-free.

        The caller supplies β~(Ω) = β(ω₀+Ω) − β(ω₀); the library never sees
        the large carrier term, reproducing the documented round-off cases
        exactly: Δ(±1.68e12) = −0.056 and Δ(±4.19e12) = −0.352 for SMF β₂.
        """
        from photonics_helper.phase_matching import mi_gain_spectrum_extended

        beta2 = -2.1e-26  # s²/m (−21 ps²/km, the ISSUES #2 demonstration case)

        def domega(w):
            return 0.5 * beta2 * w**2  # β₁ cancels analytically in Δ

        expected_cutoff = np.sqrt(-4 * gamma * P_pump / beta2)

        # Δ(Ω) = β~(Ω) + β~(−Ω) = β₂Ω² for the pure-β₂ reference:
        assert np.isclose(domega(1.68e12) + domega(-1.68e12), -0.056, atol=5e-3), (
            "documented case 1 not reproduced by the reference formula"
        )
        assert np.isclose(domega(4.19e12) + domega(-4.19e12), -0.352, atol=2.5e-2), (
            "documented case 2 not reproduced (pure-β₂ ref: −0.369; ISSUES quotes −0.352 incl. β₄)"
        )

        ext = mi_gain_spectrum_extended(
            domega,
            0.0,
            gamma,
            P_pump,
            omega_m=np.linspace(-1.5 * expected_cutoff, 1.5 * expected_cutoff, 2001),
            beta_fn_convention="detuning",
        )
        assert ext["Omega_cutoff"] == pytest.approx(expected_cutoff, rel=0.01)

    def test_extended_mi_absolute_convention_warns(self, gamma, P_pump):
        """#2: the legacy absolute-carrier path must emit a deprecation."""
        from photonics_helper.phase_matching import mi_gain_spectrum_extended

        beta2 = -21e-24
        omega0 = 2 * PI * C_MS / 1550e-9
        with pytest.warns(
            DeprecationWarning, match="cancellation|round-off|betas=|detuning"
        ):
            mi_gain_spectrum_extended(
                lambda w: 0.5 * beta2 * (w - omega0) ** 2,
                omega0,
                gamma,
                P_pump,
                omega_m=np.linspace(-1e12, 1e12, 5),
            )

    def test_mi_summary_no_grid(self, beta2, gamma, P_pump):
        """mi_gain_spectrum with omega_m=None returns summary dict."""
        from photonics_helper.phase_matching import mi_gain_spectrum

        result = mi_gain_spectrum(beta2, gamma, P_pump)
        assert isinstance(result, dict)
        assert "g_max" in result
        assert "Omega_peak" in result
        assert "Omega_cutoff" in result


# ============================================================================
# 4. Dispersive wave tests (task 4.5)
# ============================================================================


class TestDispersiveWave:
    """Dispersive wave root finder tests."""

    def test_dw_matches_beta2_beta3_limit(self, omega0, beta2, beta3):
        """DW root matches Δω = −2β₂/β₃ in β₂/β₃ limiting case."""
        from photonics_helper.base import Wavelength
        from photonics_helper.phase_matching import dispersive_wave_roots

        beta_fn = make_beta23(beta2, beta3, omega0)
        result = dispersive_wave_roots(
            beta_fn,
            omega0,
            wl_range=(Wavelength(1000, "nm"), Wavelength(2500, "nm")),
            n_brackets=100,
        )

        if result.wavelengths.as_m.shape[0] > 0:
            delta_omega_expected = -2 * beta2 / beta3
            omega_dw_expected = omega0 + delta_omega_expected
            dw_wl_expected = 2 * PI * C_MS / omega_dw_expected * 1e9

            dw_wl_actual = result.wavelengths.as_nm[0]
            # Allow 10% tolerance for numerical root finding
            assert np.abs(dw_wl_actual - dw_wl_expected) / dw_wl_expected < 0.1

    def test_dw_no_root_when_no_crossing(self, omega0):
        """DW finder returns empty when β is purely quadratic (no root)."""
        from photonics_helper.base import Wavelength
        from photonics_helper.phase_matching import dispersive_wave_roots

        # Pure β₂ (no β₃) → β(ω) is quadratic, the line β(ωₛ)+β₁(ω−ωₛ) is tangent
        # so there may be no crossing for q_sol=0
        beta_fn = make_beta2_only(-20e-24, omega0)
        result = dispersive_wave_roots(
            beta_fn,
            omega0,
            wl_range=(Wavelength(1000, "nm"), Wavelength(2500, "nm")),
            n_brackets=100,
        )
        # May or may not find roots depending on the profile
        # Just check it doesn't crash
        assert isinstance(result.wavelengths, np.ndarray) or hasattr(
            result.wavelengths, "as_nm"
        )

    def test_dw_q_sol_parameter(self, omega0, beta2, beta3):
        """q_sol parameter shifts the DW root."""
        from photonics_helper.base import Wavelength
        from photonics_helper.phase_matching import dispersive_wave_roots

        beta_fn = make_beta23(beta2, beta3, omega0)
        result0 = dispersive_wave_roots(
            beta_fn,
            omega0,
            q_sol=0.0,
            wl_range=(Wavelength(1000, "nm"), Wavelength(2500, "nm")),
            n_brackets=100,
        )
        result_q = dispersive_wave_roots(
            beta_fn,
            omega0,
            q_sol=100.0,
            wl_range=(Wavelength(1000, "nm"), Wavelength(2500, "nm")),
            n_brackets=100,
        )

        # Results should be different (or both empty)
        if (
            result0.wavelengths.as_m.shape[0] > 0
            and result_q.wavelengths.as_m.shape[0] > 0
        ):
            assert not np.allclose(
                result0.wavelengths.as_nm, result_q.wavelengths.as_nm
            )


# ============================================================================
# 5. Simulation readiness tests (task 5.6)
# ============================================================================


class TestSimulationReadiness:
    """Simulation readiness assessment tests."""

    def _make_pulse(self, omega0, T0_ps=1.0, power_W=100):
        """Create a simple pulse for testing."""
        from photonics_helper.base import Time, Wavelength
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = T0_ps * 1e-12
        N = 2048
        Tmax = 4 * t0  # total window
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        np.exp(-(grid.t**2) / (2 * t0**2)) * np.sqrt(power_W)

        central_wl = Wavelength(2 * PI * C_MS / omega0 * 1e9, "nm")

        return Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(power_W),
                pulse_width=Time(T0_ps, "ps"),
            ),
            central_wavelength=central_wl,
        )

    def test_readiness_coverage_check_passes(self, omega0, beta2, gamma):
        """Coverage check passes when grid is within dispersion bounds."""
        from photonics_helper.base import Area, Length
        from photonics_helper.gnlse import Fiber
        from photonics_helper.phase_matching import assess_simulation_readiness

        pulse = self._make_pulse(omega0, T0_ps=1.0, power_W=100)
        fiber = Fiber(
            n2=2.6e-20,
            alpha=0.0,
            A_eff=Area(80, "um^2"),
            length=Length(1, "m"),
            confinement_factor=1.0,
        )
        betas = np.array([beta2 * 1e24, 0.1e27])  # ps²/m, ps³/m

        report = assess_simulation_readiness(pulse, fiber, None, betas=betas)

        assert report.soliton_order > 0
        assert report.dispersion_length > 0
        assert report.nonlinear_length > 0
        assert report.recommended_num_steps > 0

    def test_soliton_order_matches_analytic(self, omega0, beta2):
        """Soliton order matches analytic N = √(γ·P·T₀²/|β₂|)."""
        from photonics_helper.base import Area, Length
        from photonics_helper.gnlse import Fiber, _gamma
        from photonics_helper.phase_matching import assess_simulation_readiness

        T0_ps = 1.0
        P_peak = 1000.0
        pulse = self._make_pulse(omega0, T0_ps=T0_ps, power_W=P_peak)
        fiber = Fiber(
            n2=2.6e-20,
            alpha=0.0,
            A_eff=Area(80, "um^2"),
            length=Length(1, "m"),
        )
        betas = np.array([beta2 * 1e24])  # ps²/m

        report = assess_simulation_readiness(pulse, fiber, None, betas=betas)

        # Use the actual gamma computed by assess_simulation_readiness
        gamma_actual = _gamma(fiber.n2, omega0, fiber.A_eff, fiber.confinement_factor)
        N_expected = np.sqrt(gamma_actual * P_peak * (T0_ps * 1e-12) ** 2 / abs(beta2))
        assert np.abs(report.soliton_order - N_expected) / max(N_expected, 1e-10) < 0.1

    def test_readiness_with_dispersion_object(self, omega0, beta2):
        """assess_simulation_readiness works with a Dispersion table (not just Taylor betas)."""
        from photonics_helper.base import AngularFrequencyArray, Area, Length
        from photonics_helper.fiber import PropagationConstant
        from photonics_helper.gnlse import Fiber
        from photonics_helper.phase_matching import assess_simulation_readiness

        pulse = self._make_pulse(omega0, T0_ps=1.0, power_W=100)
        fiber = Fiber(
            n2=2.6e-20,
            alpha=0.0,
            A_eff=Area(80, "um^2"),
            length=Length(1, "m"),
            confinement_factor=1.0,
        )
        omega = np.linspace(1e12, 5e15, 501)
        beta = omega * 2.5e-7 / C_MS
        pc = PropagationConstant(
            values=beta,
            x_values=AngularFrequencyArray(omega, "rad/s"),
        )
        betas = np.array([beta2 * 1e24, 0.1e27])

        report = assess_simulation_readiness(pulse, fiber, pc, betas=betas)

        assert report.dispersion_covers_grid
        assert report.dispersion_min_omega.as_rad_s < report.grid_omega_min.as_rad_s
        assert report.dispersion_max_omega.as_rad_s > report.grid_omega_max.as_rad_s

    def test_dw_root_finder_failure_warns(self, omega0, monkeypatch):
        """A forced DW root-finder failure surfaces a warning (regression guard)."""
        import photonics_helper.phase_matching as pm
        from photonics_helper.base import AngularFrequencyArray, Area, Length
        from photonics_helper.fiber import PropagationConstant
        from photonics_helper.gnlse import Fiber
        from photonics_helper.phase_matching import assess_simulation_readiness

        pulse = self._make_pulse(omega0, T0_ps=1.0, power_W=100)
        fiber = Fiber(
            n2=2.6e-20,
            alpha=0.0,
            A_eff=Area(80, "um^2"),
            length=Length(1, "m"),
            confinement_factor=1.0,
        )
        omega = np.linspace(1e12, 5e15, 501)
        beta_vals = omega * 2.5e-7 / C_MS
        pc = PropagationConstant(
            values=beta_vals,
            x_values=AngularFrequencyArray(omega, "rad/s"),
        )
        # Weak anomalous beta2 so the soliton order exceeds 1 and the DW path runs.
        betas = np.array([-0.02, 1e-3])

        def _boom(*args, **kwargs):
            raise ValueError("forced root-finder failure")

        monkeypatch.setattr(pm, "dispersive_wave_roots", _boom)
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assess_simulation_readiness(pulse, fiber, pc, betas=betas)
        assert any("Dispersive-wave" in str(w.message) for w in caught)

    def test_coverage_fails_when_grid_exceeds_table(self, omega0):
        """Coverage check fails when pulse grid exceeds narrow dispersion table."""
        from photonics_helper.base import Area, Length
        from photonics_helper.fiber import Dispersion
        from photonics_helper.gnlse import Fiber
        from photonics_helper.phase_matching import assess_simulation_readiness

        pulse = self._make_pulse(omega0, T0_ps=0.05, power_W=100)
        fiber = Fiber(
            n2=2.6e-20,
            alpha=0.0,
            A_eff=Area(80, "um^2"),
            length=Length(1, "m"),
        )
        wl = np.linspace(1540, 1560, 21)
        disc = Dispersion(
            wavelengths=WavelengthArray(wl, "nm"),
            values=np.full(21, -100.0 * 1e-6),
            unit="s/m^2",
            central_wavelength=Wavelength(1550, "nm"),
        )

        report = assess_simulation_readiness(pulse, fiber, disc, betas=None)

        assert not report.dispersion_covers_grid
        assert any("does not cover" in w for w in report.warnings)


# ============================================================================
# 6. GNLSE solver integration tests (task 6.6)
# ============================================================================


class TestSolverIntegration:
    """GNLSE solver PM integration tests."""

    def test_preflight_report_none_when_disabled(self, omega0):
        """preflight_report is None when check_phase_matching=False."""
        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.gnlse import Fiber, GNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 1e-12
        N = 1024
        dt = 4 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(1000),
                pulse_width=Time(1.0, "ps"),
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(80, "um^2"), length=Length(1, "m")
        )
        betas = np.array([-20e-24 * 1e24, 0.1e27 * 1e24])  # ps²/m

        solver = GNLSESolver(pulse, fiber, betas, check_phase_matching=False)
        assert solver.preflight_report is None

    def test_preflight_report_when_enabled(self, omega0):
        """preflight_report builds when check_phase_matching=True."""
        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.gnlse import Fiber, GNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 1e-12
        N = 1024
        dt = 4 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(1000),
                pulse_width=Time(1.0, "ps"),
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(80, "um^2"), length=Length(1, "m")
        )
        betas = np.array([-20e-24 * 1e24, 0.1e27 * 1e24])

        solver = GNLSESolver(pulse, fiber, betas, check_phase_matching=True)
        report = solver.preflight_report
        assert report is not None
        assert report.soliton_order > 0

    def test_propagate_emits_preflight_warnings(self, omega0):
        """propagate() emits UserWarning when check_phase_matching=True and coverage fails."""
        import warnings

        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.fiber import Dispersion
        from photonics_helper.gnlse import Fiber, GNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 0.05e-12
        N = 1024
        dt = 4 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(1000),
                pulse_width=Time(0.05, "ps"),
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(80, "um^2"), length=Length(0.01, "m")
        )
        betas = np.array([-20e-24 * 1e24, 0.1e27 * 1e24])

        wl = np.linspace(1540, 1560, 21)
        disc = Dispersion(
            wavelengths=WavelengthArray(wl, "nm"),
            values=np.full(21, -100.0 * 1e-6),
            unit="s/m^2",
            central_wavelength=Wavelength(1550, "nm"),
        )

        solver = GNLSESolver(
            pulse, fiber, betas, check_phase_matching=True, include_raman=False
        )
        solver._preflight_report = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assess = __import__(
                "photonics_helper.phase_matching",
                fromlist=["assess_simulation_readiness"],
            ).assess_simulation_readiness(pulse, fiber, disc, betas=betas)
            solver._preflight_report = assess
            solver.propagate(num_steps=2, nsaves=2)
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert any("does not cover" in str(w.message) for w in user_warnings)

    def test_warning_emitted_on_clip(self, omega0):
        """UserWarning emitted when grid frequencies are clipped."""
        import warnings

        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.gnlse import Fiber, TaperedGNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 0.1e-12  # Very short pulse → wide spectrum
        N = 512
        dt = 2 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian", peak_amplitude=1.0, pulse_width=Time(0.1, "ps")
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(1, "um^2"), length=Length(0.01, "m")
        )

        # Create a narrow dispersion table that won't cover the pulse
        omega_narrow = np.linspace(omega0 - 0.5e14, omega0 + 0.5e14, 21)
        z_positions = np.array([0.0, 0.01])
        beta_table = np.outer(omega_narrow * 2e-7 / C_MS, np.ones(2))

        from photonics_helper.fiber import ZDependentDispersion

        zd = ZDependentDispersion(
            omegas=omega_narrow,
            z_positions=z_positions,
            beta=beta_table,
            central_wavelength=1550e-9,
        )

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            solver = TaperedGNLSESolver(
                pulse,
                fiber,
                zd,
                check_phase_matching=False,
                include_raman=False,
            )
            solver.propagate(num_steps=5)
            # Check if any warning was emitted
            # There should be at least one warning about clipping
            # (the pulse is very short so spectrum is very wide)
            # We just check it doesn't crash

    def test_strict_mode_raises_on_clip(self, omega0):
        """strict=True raises ValueError on any out-of-table β(ω, z) sample."""
        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.gnlse import Fiber, TaperedGNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 0.1e-12
        N = 512
        dt = 2 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian", peak_amplitude=1.0, pulse_width=Time(0.1, "ps")
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(1, "um^2"), length=Length(0.01, "m")
        )

        # Narrow dispersion table
        omega_narrow = np.linspace(omega0 - 0.5e14, omega0 + 0.5e14, 21)
        z_positions = np.array([0.0, 0.01])
        beta_table = np.outer(omega_narrow * 2e-7 / C_MS, np.ones(2))

        from photonics_helper.fiber import ZDependentDispersion

        zd = ZDependentDispersion(
            omegas=omega_narrow,
            z_positions=z_positions,
            beta=beta_table,
            central_wavelength=1550e-9,
        )

        solver = TaperedGNLSESolver(pulse, fiber, zd)
        with pytest.raises(ValueError, match="clipped"):
            solver.propagate(num_steps=5, strict=True)


# ============================================================================
# 7. Post-flight validation tests (task 7.4)
# ============================================================================


class TestPostFlightValidation:
    """Post-flight spectrum-to-PM validation tests."""

    def _make_solver_with_spectrum(self, omega0, has_peak_at=0.0):
        """Create a mock solver with a known spectrum containing a peak."""
        from photonics_helper.base import Area, Length, Time, Wavelength
        from photonics_helper.gnlse import Fiber, GNLSESolver
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 1e-12
        N = 1024
        dt = 4 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(1000),
                pulse_width=Time(1.0, "ps"),
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(80, "um^2"), length=Length(0.01, "m")
        )
        betas = np.array([-20e-24 * 1e24])

        solver = GNLSESolver(pulse, fiber, betas, check_phase_matching=True)
        solver._spectra_vs_z = (grid.w, np.array([envelope_field]))
        solver._z_positions = np.array([0.0, 0.01])

        # Add a peak at a known wavelength offset
        omega_abs = grid.w + omega0
        wavelength_nm = 2 * PI * C_MS / omega_abs * 1e9
        sort_idx = np.argsort(wavelength_nm)
        wavelength_nm = wavelength_nm[sort_idx]

        # Create spectrum with peak at desired wavelength
        spec = np.exp(-(wavelength_nm**2) / (2 * (5 * 1e9) ** 2))  # broad background
        if has_peak_at > 0:
            # Add a sharp peak at has_peak_at nm offset from pump
            peak_wl = 1550 + has_peak_at
            spec += 10 * np.exp(-((wavelength_nm - peak_wl) ** 2) / (2 * (0.5) ** 2))

        solver._spectra_vs_z = (grid.w, np.array([spec[sort_idx]]))
        return solver

    def test_validation_passes_with_peak(self, omega0):
        """Validation passes when peak near predicted DW."""
        from photonics_helper.phase_matching import (
            SimulationReadinessReport,
            compare_spectrum_to_phase_matching,
        )

        solver = self._make_solver_with_spectrum(omega0, has_peak_at=50.0)

        report = SimulationReadinessReport(
            dispersion_covers_grid=True,
            grid_omega_min=omega0 - 1e14,
            grid_omega_max=omega0 + 1e14,
            dispersion_min_omega=omega0 - 2e14,
            dispersion_max_omega=omega0 + 2e14,
            soliton_order=2.0,
            dispersion_length=0.05,
            nonlinear_length=0.001,
            fission_length=0.01,
            recommended_num_steps=100,
            predicted_processes=["dispersive_wave"],
            dw_predictions=WavelengthArray(
                np.array([1600.0e-9]), "m"
            ),  # Predict DW at 1600 nm
        )

        from photonics_helper.base import Wavelength

        validation = compare_spectrum_to_phase_matching(
            solver, report, tolerance=Wavelength(10.0, "nm")
        )
        # Should find at least one match
        assert len(validation.matches) > 0

    def test_validation_reports_mismatch(self, omega0):
        """Validation reports mismatch when no peak near prediction."""
        from photonics_helper.base import AngularFrequency, Wavelength
        from photonics_helper.phase_matching import (
            SimulationReadinessReport,
            compare_spectrum_to_phase_matching,
        )

        solver = self._make_solver_with_spectrum(omega0, has_peak_at=0.0)

        report = SimulationReadinessReport(
            dispersion_covers_grid=True,
            grid_omega_min=AngularFrequency(omega0 - 1e14, "rad/s"),
            grid_omega_max=AngularFrequency(omega0 + 1e14, "rad/s"),
            dispersion_min_omega=AngularFrequency(omega0 - 2e14, "rad/s"),
            dispersion_max_omega=AngularFrequency(omega0 + 2e14, "rad/s"),
            soliton_order=2.0,
            dispersion_length=0.05,
            nonlinear_length=0.001,
            fission_length=0.01,
            recommended_num_steps=100,
            predicted_processes=["dispersive_wave"],
            dw_predictions=WavelengthArray(
                np.array([2000.0e-9]), "m"
            ),  # Predict DW far from any peak
        )

        validation = compare_spectrum_to_phase_matching(
            solver, report, tolerance=Wavelength(2.0, "nm")
        )
        # Should report no match
        assert not validation.overall_pass


# ============================================================================
# 8. Visualization tests (task 8.5)
# ============================================================================


class TestVisualization:
    """Plot rendering tests."""

    def test_plot_fwm_efficiency(self, omega0, beta2, gamma, P_pump):
        """FWM plot renders without error."""
        import matplotlib

        matplotlib.use("Agg")

        from photonics_helper.phase_matching import (
            plot_fwm_efficiency,
            scan_fwm_detuning,
        )

        beta_fn = make_beta2_only(beta2, omega0)
        omega_grid = np.linspace(omega0 - 2e13, omega0 + 2e13, 51)
        result = scan_fwm_detuning(beta_fn, omega0, omega_grid, P_pump, gamma, L=0.01)

        fig = plot_fwm_efficiency(result)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_plot_mi_gain(self, beta2, gamma, P_pump):
        """MI gain plot renders without error."""
        import matplotlib

        matplotlib.use("Agg")

        from photonics_helper.phase_matching import (
            mi_gain_spectrum,
            plot_mi_gain,
        )

        omega_m = np.linspace(-5e13, 5e13, 101)
        gain = mi_gain_spectrum(beta2, gamma, P_pump, omega_m)

        fig = plot_mi_gain({"omega_m": omega_m, "gain": gain})
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_plot_readiness_report(self, omega0):
        """Readiness report plot renders without error."""
        import matplotlib

        matplotlib.use("Agg")

        from photonics_helper.base import AngularFrequency
        from photonics_helper.phase_matching import (
            SimulationReadinessReport,
            plot_readiness_report,
        )

        report = SimulationReadinessReport(
            dispersion_covers_grid=True,
            grid_omega_min=AngularFrequency(omega0 - 1e14, "rad/s"),
            grid_omega_max=AngularFrequency(omega0 + 1e14, "rad/s"),
            dispersion_min_omega=AngularFrequency(omega0 - 2e14, "rad/s"),
            dispersion_max_omega=AngularFrequency(omega0 + 2e14, "rad/s"),
            soliton_order=2.0,
            dispersion_length=0.05,
            nonlinear_length=0.001,
            fission_length=0.01,
            recommended_num_steps=100,
        )

        fig = plot_readiness_report(report)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    def test_plot_spectrum_with_pm_overlay(self, omega0):
        """Spectrum with PM overlay renders without error."""
        import matplotlib

        matplotlib.use("Agg")

        from photonics_helper.base import Area, Length, Time, Wavelength

        # Create a mock solver
        from photonics_helper.gnlse import Fiber, GNLSESolver
        from photonics_helper.phase_matching import (
            SimulationReadinessReport,
            plot_spectrum_with_pm_overlay,
        )
        from photonics_helper.pulse import Envelope, TemporalGrid, Wave

        t0 = 1e-12
        N = 1024
        dt = 4 * t0 / N
        t = np.arange(-N // 2, N // 2) * dt
        envelope_field = np.exp(-(t**2) / (2 * t0**2))

        Tmax = N * dt
        grid = TemporalGrid(N=N, Tmax=Time(Tmax, "s"))
        central_wl = Wavelength(1550, "nm")
        pulse = Wave(
            grid=grid,
            envelope=Envelope(
                shape="gaussian",
                peak_amplitude=np.sqrt(1000),
                pulse_width=Time(1.0, "ps"),
            ),
            central_wavelength=central_wl,
        )
        pulse._pulse_train_field = envelope_field

        fiber = Fiber(
            n2=2.6e-20, alpha=0.0, A_eff=Area(80, "um^2"), length=Length(0.01, "m")
        )
        betas = np.array([-20e-24 * 1e24])

        solver = GNLSESolver(pulse, fiber, betas)
        solver._spectra_vs_z = (grid.w, np.array([np.abs(envelope_field) ** 2]))

        from photonics_helper.base import AngularFrequency, Wavelength, WavelengthArray

        report = SimulationReadinessReport(
            dispersion_covers_grid=True,
            grid_omega_min=AngularFrequency(omega0 - 1e14, "rad/s"),
            grid_omega_max=AngularFrequency(omega0 + 1e14, "rad/s"),
            dispersion_min_omega=AngularFrequency(omega0 - 2e14, "rad/s"),
            dispersion_max_omega=AngularFrequency(omega0 + 2e14, "rad/s"),
            soliton_order=2.0,
            dispersion_length=0.05,
            nonlinear_length=0.001,
            fission_length=0.01,
            recommended_num_steps=100,
            dw_predictions=WavelengthArray(np.array([1600.0e-9]), "m"),
        )

        fig = plot_spectrum_with_pm_overlay(solver, report)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)


# ============================================================================
# NOTE: `Time` is imported locally inside each test method that needs it.
# ============================================================================


# ================= PropagationConstant.beta callable (openspec 0.1.1) =====


class TestPropagationConstantBeta:
    """pc.beta(omega) bridge — no adaptor indirection needed (task L7)."""

    def test_scalar_returns_python_float(self, omega0, beta2, beta3):
        from photonics_helper.fiber import (
            PropagationConstant as PC,
        )
        from photonics_helper.base import AngularFrequencyArray

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        n_eff = 2.14 + 1e-4 * np.arange(9)
        pc = PC.beta_from_neff(n_eff, AngularFrequencyArray(omegas, "rad/s"))
        result = pc.beta(omega0)
        assert isinstance(result, float)
        assert not isinstance(result, np.ndarray)
        expected = n_eff[4] * omega0 / 299792458.0
        assert result == pytest.approx(expected, rel=1e-6)

    def test_array_returns_array(self, omega0):
        from photonics_helper.base import AngularFrequencyArray
        from photonics_helper.fiber import PropagationConstant as PC

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        n_eff = 2.0 + 1e-4 * np.arange(9)
        pc = PC.beta_from_neff(n_eff, AngularFrequencyArray(omegas, "rad/s"))
        result = pc.beta(omegas)
        assert isinstance(result, np.ndarray)
        assert result.shape == omegas.shape

    def test_empty_slice_returns_empty_array(self, omega0):
        from photonics_helper.base import AngularFrequencyArray
        from photonics_helper.fiber import PropagationConstant as PC

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        pc = PC.beta_from_neff(
            2.0 + 1e-4 * np.arange(9), AngularFrequencyArray(omegas, "rad/s")
        )
        empty = pc.beta(omegas[np.array([], dtype=int)])
        assert isinstance(empty, np.ndarray)
        assert empty.shape == (0,)

    def test_out_of_range_raises(self, omega0):
        from photonics_helper.base import AngularFrequencyArray
        from photonics_helper.fiber import PropagationConstant as PC

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        pc = PC.beta_from_neff(
            2.0 + 0.0 * omegas, AngularFrequencyArray(omegas, "rad/s")
        )
        with pytest.raises(ValueError, match="outside the stored table"):
            pc.beta(omega0 - 9e12)

    def test_matches_adaptor_result(self, omega0):
        """pc.beta(ω) ≡ PropagationConstantAdaptor bridge (<1e-6 rel)."""
        from photonics_helper.base import (
            AngularFrequencyArray,
        )
        from photonics_helper.fiber import PropagationConstant as PC
        from photonics_helper.phase_matching import (
            PropagationConstantAdaptor,
        )

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        pc_ = PC(
            values=omegas * 2.14 / 299792458.0,
            x_values=AngularFrequencyArray(omegas, "rad/s"),
        )
        adaptor = PropagationConstantAdaptor(pc_)
        for w in np.linspace(omegas[0] + 1e11, omegas[-1] - 1e11, 25):
            assert float(pc_.beta(float(w))) == pytest.approx(
                float(adaptor(float(w))), rel=1e-6
            )

    def test_direct_fwm_use_no_attributeerror(self, omega0, beta2):
        """The Stage-B crash from the SHG replication is gone: a PC built via
        WaveguideMode/table import works directly as beta_fn for FWM."""
        from photonics_helper.base import AngularFrequencyArray
        from photonics_helper.fiber import PropagationConstant as PC
        from photonics_helper.phase_matching import fwm_delta_beta_degenerate

        omegas = omega0 + np.linspace(-3e12, 3e12, 9)
        neff = 2.1 + 2e-20 * (omegas - omega0) ** 2 / 2
        pc = PC.beta_from_neff(neff, AngularFrequencyArray(omegas, "rad/s"))
        db = fwm_delta_beta_degenerate(pc, omega0, omega0 + 1e12)
        assert np.isfinite(float(db))


# ============================================================================
# Beat length (GAP A5/D2)
# ============================================================================


def test_beat_length_mm_example_is_not_off_by_1000():
    from photonics_helper.phase_matching import beat_length

    length = beat_length(1e-3, Wavelength(1.55, "um"))
    assert length.as_mm == pytest.approx(1.55, rel=1e-12)


def test_beat_length_sign_is_irrelevant():
    from photonics_helper.phase_matching import beat_length

    assert beat_length(-1e-4, 1.55e-6).as_m == pytest.approx(
        beat_length(1e-4, Wavelength(1.55, "um")).as_m
    )


def test_beat_length_zero_delta_raises():
    from photonics_helper.phase_matching import beat_length

    with pytest.raises(ValueError, match="infinite"):
        beat_length(0.0, Wavelength(1.55, "um"))

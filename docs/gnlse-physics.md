---
quadrant: explanation
---

# GNLSE physics: shock invariant, multi-mode Raman, free carriers, validation

> Not sure whether this is the right engine? See **[Choosing a solver](choose-a-solver.md)**.

This page documents four pieces of solver physics added in 0.1.9, each stated
against the literature and validated by an independent analytic or invariant
check. Docstrings remain the source of truth; this page gives the derivations
and *honest caveats* in one place.

## 1. Interaction-picture self-steepening (RK4IP)

The nonlinear GNLSE term (Dudley, Genty & Coen, *Rev. Mod. Phys.* **78**, 1135
(2006), Eq. (3); Blow & Wood, *IEEE J. Quantum Electron.* **25**, 2665 (1989))
is

```text
∂A/∂z |_NL = iγ (1 + (i/ω₀)∂_t) [ A · P_NL ] ,   P_NL = (1−f_R)|A|² + f_R (h_R ⊛ |A|²)
```

The step integrates the exactly-integrable phase `exp(iγP_NL Δz)` in two
symmetric half-steps (Strang splitting) and advances only the much smaller
shock correction `iγτ_shock ∂_t(A·P_NL)` with frequency-domain RK4, the
interaction-picture (RK4IP) idea of Hult, *J. Lightwave Technol.* **25**, 3770
(2007) and Hochbruck & Ostermann, *Acta Numerica* **19**, 209 (2010). No
Runge–Kutta stage ever integrates the stiff nonlinear phase, and **no
spectral bin is clamped**.

**Photon-number balance: an honest caveat.** A draft of this change claimed
the shock term is a total time derivative, making the photon number
`∫|A|²dt` an exact invariant. That identity is **false in general**: with a
real response,

```text
d/dz ∫|A|² dt = −2γτ_shock ∫ P_NL · Im(A* ∂_t A) dt ,
```

which vanishes only when the field evolves under a *time-independent* `P_NL`
(pure SPM with a frozen drive; then the step is exactly conservative,
verified to machine precision). In general the residual is a **physical**
error of the first-order `ω/ω₀` expansion itself, `O(τ_shock·Ω_max)` at the
band edge: a fully-resolved (heavily substepped) reference of the *same flow*
drifts identically on fissioned states, while the RK4IP step matches that
reference to ≈1e-5 in the field. No integrator can conserve what the model
does not conserve; the historical `max(1 + Ω·τ_shock, 0)` clamp, by contrast,
was a *numerical* corruption of valid bins and is removed.

### Spectral validity guard

The factor `1 + Ω·τ_shock` is the first-order form of `ω/ω₀` and is only
meaningful for channels with positive absolute frequency, `ω = ω₀ + Ω > 0`.
When self-steepening is enabled the engine therefore requires
**`Ω_max < ω₀`** and raises a `ValueError` naming the grid values (`N`,
`Tmax`), the ratio `Ω_max/ω₀`, and the remedy (increase `Tmax`, reduce `N`,
or disable self-steepening). The grid must resolve only physical frequencies;
nothing is silently discarded.

Two knobs exist for a grid that cannot be changed, and both are policy only,
the operator is the same either way:

* `allow_out_of_band_shock=True` (default `False`) downgrades that hard bound
to a loud `UserWarning`, so a published grid can be reproduced for comparison.
The run then flags itself: `SplitStepEngine.shock_domain_ok` is `False` and
`photon_number_vs_z` reports `nan`, because Blow & Wood's (A5) invariant has no
meaning where `ω₀ + Ω ≤ 0` is sampled. `GNLSESolver.verify_convergence`
reports the conservation gate as `n/a` and the verdict as
`CONVERGED (conservation n/a)` rather than letting that `nan` read as a failed
run, and `propagate_auto` keeps the grid you asked for instead of widening it.
Never use it for production numbers.
* `shock_bandwidth_limit=` (default `0.2`) sets the *soft* `τ_shock·Ω_max`
bound, namely the small-bandwidth regime the GNLS is derived in. It warns when
exceeded; raising it is the honest way to silence the warning for a deck that
intentionally lives near `Ω ~ ω₀/3`.

Both knobs are on every engine that carries a shock term (`SplitStepEngine`,
`GNLSESolver`, `TaperedGNLSESolver` (which builds the first) and
`MultimodeSplitStepEngine`), and they share one implementation,
`gnlse._enforce_shock_grid`, so the four cannot drift apart in policy,
threshold or message. `MultimodeSplitStepEngine.shock_domain_ok` and its (A5)
`nan` behave exactly as the scalar engine's.

References: Blow & Wood (1989); Agrawal, *Nonlinear Fiber Optics*, 5th ed.,
§2.3; Hult (2007).

## 2. Multi-phonon Raman response

`PhononResponse.h_R(t)` builds a causal, unit-integral delayed response from
the material's phonon modes (a compound-glass / multi-vibrational-mode model,
Hollenbeck & Cantrell, *JOSA B* **19**, 2886 (2002)):

```text
h_R(t) = Z⁻¹ Σ_i w_i e^{−t/τ_i} sin(ω_i t) θ(t),   τ_i = 2/γ_i,   ω_i = 2πc·ν̃_i
```

with `γ_i` the angular-frequency FWHM of mode *i* (Lorentzian ↔ damped
oscillator relation `Δω = 2/τ`, Agrawal §2.3.2) and `Z` fixed by
`∫₀^∞ h_R dt = 1`. The solver's Raman dispatch reads `fR` and `h_R(t)` from
whatever response object the `Fiber` carries: the single-mode silica
Blow–Wood `RamanResponse` or a multi-mode `PhononResponse`, so crystalline
materials (LiNbO₃, YAG, KTP, …) can be propagated with their real multi-mode
response. Single-mode behaviour is unchanged.

### Linear loss and gain

Every linear step applies the field-amplitude factor
`exp(−α(z)·Δz/2)` with `α(z)` resolved once per step: the `alpha_fn(z)`
hook when supplied, else `fiber.alpha`. This holds on every dispersion
path (`betas`, static `full_beta`, z-dependent `dispersion_profile`) and
every scheme (`strang`, `rk4ip`, `etdrk4`), so the schemes agree on the
same deck. A negative α is gain and is applied exactly like loss; a zero
α applies no factor. The separate per-bin `alpha_w(Ω)` term composes
additively and still refuses a nonzero scalar α (no double counting).

## 3. Time-resolved TPA / free carriers (opt-in)

The legacy TPA model spatially averages the carrier density (one scalar `U`
per step). SplitStepEngine additionally offers
`include_free_carriers=True`, which resolves the carrier population
**per retarded-time sample** (Soref & Bennett, *IEEE J. Quantum Electron.*
**23**, 123 (1987); Cowan, Rieger & Young, *Appl. Phys. Lett.* **82**, 1745
(2003); Yin & Agrawal, *Opt. Lett.* **32**, 2951 (2007)):

```text
|A|²(z+dz) = |A|² / (1 + β_TPA |A|² dz)        (exact TPA attenuation)
∂N/∂t     = β_TPA I²/(2 ħω₀) − N/τ_c           (generation − recombination)
∂A/∂z|_FCA = −(σ_FCA/2) N A                    (free-carrier absorption)
```

with `I = |A|²/A_eff`. The carrier equation is integrated **along retarded
time** at the current position, not along `z`: `N` is the causal,
unit-normalised convolution of the local generation rate
(`N[i] = N[i−1]e^{−dt/τ_c} + S[i]τ_c(1 − e^{−dt/τ_c})`, one `lfilter` pass),
so carriers made by the leading edge of a pulse are still there when the
trailing edge arrives and a long `τ_c` leaves a plateau after the pulse. In the
co-propagating frame the material at each `z` sees the pulse once, so `N` is a
property of that position (a diagnostic on the engine), not a state carried
between steps. Carrier density is reported in SI units (m⁻³); with `a_eff` set
the generation term carries the `1/A_eff` conversion. The legacy `include_tpa`
path is untouched; both models are documented side by side.

`beta_tpa_pointwise=True` is the **carrier-free half** of that model: the same
exact TPA attenuation `|A|² → |A|²/(1 + β_TPA|A|²dz)` with no `N(t)` state, so
it needs no carrier bookkeeping and is available on *every* scheme, including
`etdrk4`/`rk4ip`, which refuse the history-dependent carrier model. It is
refused together with `include_free_carriers` (that would apply β_TPA twice).

**Which flag applies which coefficient, and in whose units.** The engine takes
`|A|²` in watts, so the absorption coefficients it acts on are *normalised*:
`β_TPA/A_eff`, `σ/A_eff`, `α₃/A_eff²`. Pass a measured (physical) coefficient
together with `Fiber(a_eff=Area(...))` and the conversion is internal; without
`a_eff` the numbers are used exactly as given (engine-normalised).

| Coefficient | Physical unit | Applied by | Engine symbol |
|---|---|---|---|
| `beta_tpa` | m/W | `include_free_carriers=True` or `beta_tpa_pointwise=True` (**not** `include_tpa`) | `β_TPA/A_eff` |
| `sigma_tpa` | m²/W | `include_tpa=True` | `σ/A_eff` |
| `sigma_fca` | m² | `include_free_carriers=True` | `σ_FCA` (no area) |
| `three_photon_alpha_3` | m³/W² | `three_photon_alpha_3=` (any scheme) | `α₃/A_eff²` |

`include_tpa=True` with `beta_tpa > 0` and `sigma_tpa == 0` warns: that flag
carries no β_TPA, so it used to be a silent no-op (GAP §17).

Out of scope by design: free-carrier **refraction** (the `μ` index term),
carrier diffusion and drift, all listed as follow-ups.

## 4. Convergence and validation harness

`photonics_helper.gnlse_validation` (exported from the package root) is the
"demonstrate grid independence on *your* configuration" tool the original
code review called out as missing.

**Grid/step convergence**: `convergence_study(build_solver, refinements,
observables, tolerance, shared)` runs a caller-supplied GNLSE factory at
successively refined resolutions and returns, per caller-selected observable,
the value at each resolution, the relative change between successive
refinements, and a `converged` verdict at a caller tolerance (Sinkin,
Holzlöhner, Zweck & Menyuk, *J. Lightwave Technol.* **21**, 61 (2003);
Agrawal §2.4). Built-in observables: `peak_intensity`, `pulse_energy`,
`rms_bandwidth`, `rms_width`; pass a `{name: callable}` mapping for anything
else.

**Cited analytical checks** raise `ValidationFailure` when a closed form is
violated, so they can be wired into an application's own test suite:

| Check | Reference | Closed form |
|---|---|---|
| `check_spm` | Stolen & Lin, *Phys. Rev. A* **17**, 1448 (1978) | Fourier-integral spectrum + `N_peaks = ⌊φ_max/π⌋+1` |
| `check_mi` | Agrawal §5.1, Eq. 5.1.9 | `g(Ω)=\|β₂Ω\|√(Ω_c²−Ω²)`, `Ω_c²=4γP/\|β₂\|`, `g_max=2γP` (power-gain convention, propagated sideband intensity `∝ e^{gz}`) |
| `check_soliton` | Agrawal §5.2 | fundamental soliton returns after `z_sol = (π/2)L_D` |
| `check_gordon_ssfs` | Gordon, *Opt. Lett.* **11**, 662 (1986) | `dΩ/dz = −8\|β₂\|T_R/(15T₀⁴)`, `T_R = f_R ∫t·h_R dt` |

Example:

```python
from photonics_helper import convergence_study

report = convergence_study(
    build,  # your factory → propagated GNLSESolver
    refinements=[
        {"N": 8192, "Tmax_s": 8e-12, "num_steps": 1000},
        {"N": 16384, "Tmax_s": 8e-12, "num_steps": 2000},
        {"N": 32768, "Tmax_s": 8e-12, "num_steps": 2000},
    ],
    observables=["peak_intensity", "rms_bandwidth"],
    tolerance=2e-3,
)
assert report.converged, report.summary()
```

Regression coverage: `tests/test_gnlse_convergence.py`,
`tests/test_gnlse_unitarity.py` (shock integrator fidelity + the
constant-drive conservation limit), `tests/test_gnlse_phonon_raman.py`
(multi-mode response), `tests/test_gnlse_free_carrier.py` (analytic TPA
attenuation `I₀/(1+βI₀z)` and the legacy-path contract).

## 5. Static full-β(ω) for the scalar engines

`SplitStepEngine` and `GNLSESolver` accept `full_beta=` alongside the Taylor
`betas`. Pass either a callable `β(ω_abs)` (rad/m) or an array sampled on
`grid.w`; `betas` may then be `None`.

```python
engine = SplitStepEngine(
    wave, fiber, None, full_beta=beta_curve, step_size=Length(1e-3, "m")
)
```

The linear step applies the retarded-frame phase

```
φ(Ω) = [β(ω₀+Ω) − β(ω₀)] − β₁(ω₀)·Ω
```

with a 4th-order centre slope and a cubic centre value. This is the same
operator as `MultimodeSplitStepEngine(full_beta=[...])`; on a single mode the
two engines agree to machine precision, and in the narrowband limit the
operator agrees with an order-10 Taylor expansion.

- `full_beta` and `dispersion_profile` are mutually exclusive: the former is
  static, the latter is the z-dependent `β(ω,z)` path.
- `scheme="etdrk4"` uses the same precomputed phase.
- The adaptive step heuristic estimates β₂ from the curve at the carrier.
- `TaperedGNLSESolver` remains the z-dependent API; use `SplitStepEngine` /
  `GNLSESolver` for a static full-β deck.

Regression coverage: `tests/test_gnlse_full_beta.py` (Taylor agreement,
callable/array parity, N=1 multimode equivalence, ETDRK4, validation).

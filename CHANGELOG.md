# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

_nothing yet_

## [0.1.13] - 2026-12-07

### Added

- **`include_third_harmonic`: the opt-in third-harmonic (GNEE) term** on
  `SplitStepEngine` and `GNLSESolver`
  (`openspec/changes/add-gnlse-third-harmonic-term`). Adds
  `iγ(1 + iτ_shock ∂_t)[(1−f_R)·⅓·A³·e^{−2iω₀t}]` to the nonlinear RHS at
  `Ω = +2ω₀` (i.e. `λ₀/3`, blue side), the `U³` term of Genty, Kinsler,
  Kibler & Dudley, *Opt. Express* **15**, 5382 (2007), **Eq. (4), p. 5385**,
  whose printed coefficient is `⅓`. That `⅓` is re-derived in
  `THG_KERR_RATIO` from `E³ ⊃ ⅛A³e^{−3iω₀t} + ⅜A²A*e^{−iω₀t}`; the `½` some
  restatements carry drops the `⅛A²A*` cross-term and under-states the Kerr
  coefficient by 3/2. Every scheme carries the term, an explicit RK4
  correction beside the shock one for `strang`/`yoshida4` (with its own
  substep control), part of `N(A)` for `etdrk4`/`rk4ip`, and the exact shock
  symbol gives `1 + 2ω₀τ = 3 = ω/ω₀` at the harmonic with no special case.

  **Grid:** construction raises unless `Ω_max ≥ 2ω₀ + 3·Ω_edge(input)` (the
  source is `𝔉{A³}` shifted by `−2ω₀`, so its half-width is at least three
  times the input's); the message names the `N`/`Tmax` that satisfy it. No
  opt-out: an aliased source is a wrong number, not a degraded sample. Note
  this is disjoint from the shock grid's `Ω_max < ω₀`, so a run with both
  terms needs `allow_out_of_band_shock=True`.

  **Refused** with `conserving_shock=True` (the pcGNLSE arms are real phases;
  the harmonic is a complex source) and with an active `gamma_omega` (the
  symmetrised `√γ(Ω)` ordering is derived for a phase). Warns, applying
  nothing, when `γ == 0`.

  **Conservation semantics.** `3hν → hν` conserves energy and not photons, so
  with the term armed the drift gate judges the unweighted energy
  (`_conserves_photon_number`) even with the shock on, and
  `photon_number_vs_z` is a diagnostic that cannot exist on a harmonic grid at
  all (`Ω_max ≥ 2ω₀` always samples `ω ≤ 0`). **Caveat, measured and pinned:**
  the published term is a one-way source with no Manley–Rowe partner at the
  same order, so a *pulsed* run's `Σ|A|²` grows by the generated harmonic's
  own energy (`∝ L²`; 6.9e-5 at 100 µm, 500 W, 50 fs). That drift is identical
  across all four schemes and step sizes 30× apart, i.e. it is the equation's
  property, and the energy branch of the gate will report it on pulsed
  harmonic runs. The flag defaults to `False` and the flag-off path is pinned
  bit-for-bit against the `fa2760f` output (`tests/fixtures/
  gnlse_ref_fa2760f.npz`). Tests: `tests/test_gnlse_third_harmonic.py`.

- **`beta_tpa_pointwise`: carrier-free two-photon absorption** on
  `SplitStepEngine` and `GNLSESolver` (`openspec/changes/add-pointwise-tpa-term`).
  Applies `−β_TPA/2·|A|²·A` with **no** carrier state: an exact per-sample
  sub-step on the split-step schemes and part of `N(A)` for `etdrk4`/`rk4ip`,
  which is the only route to 2PA on an exponential integrator. Refused together
  with `include_free_carriers=True` (the same coefficient twice); a no-op warning
  when `fiber.beta_tpa == 0`. Tests: `tests/test_gnlse_pointwise_tpa.py`.

- **`clip_dispersion` on `SplitStepEngine`** (correctness change, item A5):
  `False` raises on *any* out-of-table β(ω, z) sample, `True` holds the edge and
  warns, `None` (default) follows the table's own `out_of_range`. A callable
  `β(ω, z)` that returns a non-finite value now raises in every mode: there is no
  edge to clip to.

- **`Span.bin_nm`**: the bin width the crossings were interpolated on, so a span
  measured on a coarse grid cannot be compared to a fine one without saying why.

- **A new phase-M selenide cladding row: `GeSbSe_clad` (Ge₁₅Sb₁₀Se₇₅).**
  Sellmeier from Wu, Ding & Peng, *Appl. Sci.* 13, 12923 (2023), Table 2, the
  same ellipsometry fit as the `GeSbSe` core, so a core/clad stack can be built
  from one source. Dispersion only: no `n₂`, `E_g` or Raman row, so it cannot
  enter a nonlinear model by accident. n(1.55 µm) = 2.6021, −0.16 % against
  Wang et al., *Opt. Mater. Express* 4, 1011 (2014) n₀ = 2.598. Golden/drift
  tests updated (`tests/test_material_data_golden.py`), `DATABASE.md` §1b
  records it as shipped.

### Changed

- **BREAKING (numerical): `α(z)` loss and gain apply on every linear path and
  every scheme.** `SplitStepEngine._linear_step` now resolves
  `alpha = _get_alpha(z)` once and applies `exp(−α dz/2)` whenever `α != 0`, in
  the static `full_beta` branch too. Previously `alpha_fn=` was ignored without
  a `dispersion_profile`, a negative `alpha` (gain) was dropped, and Strang
  disagreed with ETDRK4. A gain fiber now amplifies instead of running
  lossless. Tests: `tests/test_gnlse_loss_spectrum.py`.

- **BREAKING (numerical): the free-carrier model is time-ordered.** The carrier
  density is now the causal recursion of `∂N/∂t = β_TPA I²/(2ħω₀) − N/τ_c`
  along retarded time (one `lfilter` pass, SI units, `1/A_eff` when `a_eff` is
  set), not a per-sample state integrated along `z`. Carriers now persist
  after the pulse for a long `τ_c` and absorb the trailing edge; silicon
  waveguide FCA numbers change. `N` is a local diagnostic, not a state carried
  between steps; `group_velocity` is retained but unused. Tests:
  `tests/test_gnlse_free_carrier.py`.

- **Snapshots are labelled with the z they were taken at.**
  `propagate(nsaves=N)` records the real step-end z in `z_array` instead of
  overwriting it with the nominal save grid, and takes one snapshot per step
  (no repeated fields when a step spans several save points).
  `SplitStepEngine.propagate()` also resets `A`, `_U` and `_N`, so a second
  call starts from the input pulse.

- **BREAKING (numerical): the vector and multimode engines get the same three
  fixes.** `VectorSplitStepEngine`, `RandomBirefringenceEngine` and
  `MultimodeSplitStepEngine` apply `exp(−α dz/2)` whenever `α != 0` (gain
  included, and per-channel `channel_alpha` for the multimode engine), label
  each snapshot with the real step-end z (one snapshot per step, no
  `save_z` overwrite), and reset every field and per-run ledger on a second
  `propagate()`. The vector engine also refuses `amplitude_convention="field"`
  envelopes, like the scalar and multimode engines already did. Gain decks and
  any code reading `z_array` on these engines change. Tests:
  `tests/test_vector_gnlse.py`, `tests/test_multimode_gnlse.py`.

- **`scan_fwm_detuning` reports one efficiency definition.** Every detuning is
  `sin²(γ·P·L_eff)·fwm_efficiency(Δβ, L, α)` instead of a pump-dependent
  `sin²` at Δβ = 0 and a pump-independent `sinc²` everywhere else. `P_pump` and
  `gamma` now act at detuned points too, the notch at perfect phase matching is
  gone, and the phase-matched peak keeps its old value. `fwm_efficiency` itself
  is unchanged (phase-only contract). Tests: `tests/test_phase_matching.py`.

- **`nk_data` is unique per `(material, wavelength_um, source)`.** A migration
  dedupes an older file (highest rowid wins) and creates `nk_data_unique`, so a
  repeated `add_nk_data` replaces instead of duplicating the wavelength grid
  (`RefractiveIndex.from_material_database` no longer fails with "wl must be
  strictly increasing"). `add_material` and `import_from_dict` are partial
  upserts: unspecified columns keep their value, a new row gets NULL only for
  fields never supplied, and unknown keys raise `ValueError`. Tests:
  `tests/test_material_data_integrity.py`.

- **Read-only installs work.** `MaterialsDatabase` inspects the schema first and
  opens the bundled `materials.db` read-only when nothing needs migrating, so
  `material()`, `RamanSpec.from_database` and phonon lookups no longer fail with
  `attempt to write a readonly database` on root-owned/container/HPC installs.
  The migration is cached per resolved path, and `RamanSpec.from_database` only
  falls back (with a warning) for a SQLite error on the default path, an
  explicit `db_path` failure raises.

- **Phonon seeding is transactional and idempotent.** A unique index on
  `(material, shift_cm, COALESCE(symmetry,''))` (after dedupe) stops a
  `symmetry=None` mode from being inserted twice, and `seed_phonon_data`
  deletes and re-inserts in one transaction. `update_material` rejects unknown
  column keys; `delete_material` clears `nk_data`, `sellmeier` and
  `phonon_modes`; `seed_db.py --nk` validates the whole manifest before it
  deletes or writes.

- **Dashboard zeros are honoured** (`gamma=0`, `p0=0`, `length=0` stay zero),
  step count and length are bounded, and debug mode is opt-in with a
  localhost-only caveat.

- **Releases are gated by ruff, mypy and pytest**, and a tag that does not match
  `pyproject.toml`'s version is refused. `pytest` no longer ignores every
  `UserWarning`, so the library's own conservation/step-size warnings surface.

- **BREAKING (numerical): `spectral_evolution_on_wavelength_grid` takes `per=`**
  and defaults to the per-wavelength density `S_λ = S_ν·2πc/λ²`, matching
  `interpolated_spectrum_db`: a waterfall's −50 dB edge moves by up to 13 dB near
  9 µm relative to the old un-Jacobianed curve. `per="frequency"` reproduces the
  old figure deliberately. Both functions share `metrics.to_wavelength_density`,
  and so do both panels of `plot_spectral_temporal_summary` (its output spectrum
  is a per-λ density too now). Tests: `tests/test_upstream_gap_fixes.py`,
  `tests/test_gnlse_visualize.py`.

- **BREAKING (behaviour): `TaperedGNLSESolver.propagate(strict=True)`** now maps
  to `clip_dispersion=False`: it raises on **any** out-of-table sample (1 % is
  enough) instead of the old 5 % grace threshold, which hid exactly the band edge
  a dispersive-wave run exists to model. `strict=False` follows the table, so the
  documented warn-and-continue is unchanged and a table's `out_of_range="raise"`
  opt-in still raises.

### Changed (Raman catalogue, C5)

- **BREAKING (numerical): `As2S3`'s Raman response moves: `f_R` 0.15 → 0.10**,
  with the published `tau1 = 15.5 fs`, `tau2 = 230.5 fs` (Xiong 2009, fitted to
  the measured C-band
  gain spectrum) now *used* by `RamanResponse` instead of being re-derived from
  the 345 cm⁻¹ line and its 56 cm⁻¹ width. `As2Se3` gains the same treatment
  (23 / 164.5 fs) and the paper-specific `AsSe2 (Raman only)` row
  (f_R 0.148, 23 / 164.5 fs) is added rather than overwriting `As2Se3`. Any deck
  whose soliton self-frequency shift or Raman gain depends on `f_R` should be
  re-run; the catalogue integrity is pinned by `tests/test_raman_reference.py`.

### Deprecated

- **`TaperedGNLSESolver(betas_unit=...)`**: the flag cannot rescale anything on
  that solver (β comes from the SI `dispersion_profile`), so a non-default value
  now emits one `DeprecationWarning` per process (since 0.1.12, removed in 0.3.0).
  Still accepted and still validated, so no caller breaks.

### Fixed

- **`propagate_auto` no longer refuses a lossy shock-on run for its own
  absorption** (`openspec/changes/close-caller-trap-gaps`, upstream GAPS U7).
  The (A5) photon-number branch is guarded by the same `_absorption_is_active`
  predicate as the energy branch: an absorbing run reports
  `drift_metric="n/a"`, `drift=0`, `photon_drift=None` and converges on its
  edges alone. On 0.3 dB/cm × 5 mm the old code reported a 0.03396
  "photon_drift" = `1 − exp(−αL)` at every step count and refused the run.
  **BREAKING** for consumers matching `drift_metric` to exactly
  `{"photon", "energy"}`. Tests: `tests/test_gnlse_auto.py`.

- **`coherence_g12` refuses power spectra** (GAPS U2). A real, everywhere
  non-negative input (a PSD such as `spectra_vs_z` rows, or `|A_w|`) now
  raises `ValueError` naming the required complex field spectra `A_w` instead
  of returning a spectral similarity labelled `g₁₂`. Every complex array is
  still accepted. **BREAKING** for callers that passed power. Tests:
  `tests/test_noise_opm.py`.

- **`add_ase_noise` states what `-50 dB` means and reports its energy**
  (GAPS U3). `ase_noise_field`/`add_ase_noise` docstrings now give the per-bin
  convention and the summed `(N − 1)·10^(level_dB/10)·reference_power`; the
  latter warns with both energies when the injected background exceeds the
  pulse's own (36.1 pJ into a 10 pJ launch at −50 dB on 4096 bins: 3.6×, and
  silent at −80 dB). Tests: `tests/test_noise.py`.

- **`spectra_vs_z` states its units** (GAPS U1). The engine, solver and
  tapered-solver docstrings now name the power spectral density `|A_w|²`, the
  offset Ω in unshifted FFT order (`omega + omega0` is absolute) and the
  `(n_saves, N)` shape; a dB axis is `10·log10`, so squaring again is 2× the
  power dB. Tests: `tests/test_gnlse_engine.py`.

- **Evolution resamplers warn when only the endpoints are stored** (GAPS U8).
  `spectral_evolution_on_wavelength_grid` and `_on_frequency_grid` warn with
  `n_z` when the solver holds fewer than 3 slices (the `nsaves=2` default), so
  the z axis is no longer a silent straight interpolation; the `nsaves`
  docstrings say storage-only, 2 = input + exit, ≥ 101 for a z–λ map. Tests:
  `tests/test_gnlse_visualize.py`.

- **The conservation guard no longer mis-reports its own cause**
  (correctness change, item 16). The "lossless" predicate behind the energy-drift
  warning, `GNLSESolver.verify_convergence`, `propagate_auto` and
  `TaperedGNLSESolver.verify_convergence` is now one function,
  `gnlse._absorption_is_active`, read off the armed operators: `alpha`, `alpha_w`,
  `include_tpa` only with `sigma_tpa > 0`, `include_free_carriers`,
  `three_photon_alpha_3` and `beta_tpa_pointwise`. An `alpha_w` or 2PA run is no
  longer reported as "with loss/TPA disabled", and an inert `beta_tpa` switch no
  longer silences a real drift alarm. Tests:
  `tests/test_gnlse_loss_spectrum.py`,
  `tests/test_tapered_gnlse_engine.py::TestTaperedConservationGuardPredicate`.

## [0.1.12] - 2026-11-06

### Added

- **`photonics_helper.metrics.span_at_level`: a span metric that carries its
  level and its numeraire.** Returns `Span(short_nm, long_nm, octaves,
  level_db, numeraire)` with the crossing interpolated linearly in dB, and
  applies the Jacobian `S_λ = S_ν·|dω/dλ|` when the input density is per Hz.
  Without it every group writes "N octaves at −M dB" differently; with it the
  three choices travel with the number. `None` crossings come back as `nan`,
  never as a guess. Tests: `tests/test_upstream_gap_fixes.py`.
- **`ZDependentDispersion.from_sections(z_positions, sections)`**: assemble a
  β(ω, z) table from one `WaveguideMode` per taper section. `centered=True`
  subtracts `β₀ + β₁(ω−ω₀)` for callers whose solver does *no* retarded-frame
  subtraction; `SplitStepEngine`'s z-dependent path does its own, so the
  default is `False` (double subtraction is a silent β₁L walk).
- **`TaperedGNLSESolver.verify_convergence`**: the scalar solver's
  conservation + self-convergence table, for a taper. It re-runs at
  `probe_factor` steps, compares the two output spectra, and restores the coarse
  run afterwards. The note it emits says exactly what it certifies: the step
  count, not the section discretisation.
- **`Dispersion.sigma` and `Dispersion.from_neff(neff_sigma=…)`**: propagate a
  known `n_eff` uncertainty into `σ_D = (λ/c)·4σ_n/Δλ²`. `sigma=None` means
  unknown, which is not the same as zero, and that distinction is now expressible.
- **`ZDependentDispersion.out_of_range`**: `"nan"` (historical default),
  `"raise"` (names the offending fraction and the table bounds) or `"clip"`
  (flattens to the edges and reports `last_clipped_fraction`).
  `SplitStepEngine` honours `"raise"` and records the clipped fraction either
  way.
- **Bimodal chalcogenide Raman rows.** `RAMAN_MATERIALS["AsSe2"]`
  (`f_R = 0.148, τ₁ = 23 fs, τ₂ = 164.5 fs`, Phys. Scr. 101, 385502 (2026)
  Eq. (10) and its ref [39]) and explicit τ's on `As2Se3`, so the rounded
  single-Lorentzian `f_R = 0.55` entry is no longer the only thing a caller can
  pick. `RamanSpec.from_database` fills a missing τ from the reference table
  instead of letting the silica defaults through.
- **`allow_out_of_band_shock`: an explicit opt-in past the hard shock-grid
  bound.** The `Ω_max < ω₀` guard (Blow & Wood: the shock symbol `1 + Ω·τ` is
  only meaningful for positive absolute frequency) raised unconditionally, so a
  *published* grid could not be reproduced at all, the Naskar 2026 deck
  (64 000 points / 32 ps) sits at `Ω_max/ω₀ = 6.67`. `SplitStepEngine` and
  `GNLSESolver` now take `allow_out_of_band_shock: bool = False`; the default
  still raises, and `True` emits a loud `UserWarning` naming the ratio instead.
  The override cannot hide its own cost: `SplitStepEngine.shock_domain_ok` goes
  `False`, `photon_number_vs_z` reports `nan` (the (A5) invariant does not exist
  where `ω₀ + Ω ≤ 0` is sampled) and `GNLSESolver.verify_convergence` reports
  the conservation gate as `n/a` instead of turning that `nan` into an `inf`
  drift. Tests: `tests/test_gnlse_shock_override.py`.
- **`shock_bandwidth_limit=`: the soft GNLS bandwidth bound is per run.**
  `τ_shock·Ω_max ≤ 0.2` (`Ω_max ≤ ω₀/5`, the small-bandwidth regime Blow & Wood
  derive the GNLS in) was a module constant, so a deck that intentionally lives
  near `Ω ~ ω₀/3` had no honest way to acknowledge it. Keyword on both solvers,
  default unchanged at `_SHOCK_TAYLOR_LIMIT = 0.2`; the warning now names the
  configured bound. Tests: `tests/test_gnlse_shock_override.py`.
- **The two shock knobs reach every engine, through one implementation.**
  `TaperedGNLSESolver` (the class an actual taper replication runs) did not
  forward them and still refused the paper's grid; it now takes
  `allow_out_of_band_shock` / `shock_bandwidth_limit`, validates the bound at
  construction, forwards both to its `SplitStepEngine` and reports the
  conservation gate as `n/a` in :meth:`TaperedGNLSESolver.verify_convergence`
  (plus a grid-derived `shock_domain_ok`). `MultimodeSplitStepEngine` had a
  *second, divergent copy* of the guard (short message, hard-coded `0.2`, no
  domain flag, no `nan` photon number); its `_validate_shock_grid` now delegates
  to the same `gnlse._enforce_shock_grid`, so policy, thresholds and messages
  are one object. `propagate_auto` no longer widens a grid the caller
  deliberately kept, and reports which invariant it actually checked. Tests:
  `tests/test_gnlse_shock_override.py` (parity: both engines raise, warn and
  silence identically).
- **`ConvergenceDiagnostics.verdict` carries the conservation state.** A bare
  `verdict: CONVERGED` on a run whose invariant does not exist (an
  `allow_out_of_band_shock` grid) was the misleading line in the table people
  skim. New `invariant_undefined` field and `verdict` property yield
  `CONVERGED (conservation n/a)`; `CONVERGED`, `NOT CONVERGED` and the lossy
  run's plain `CONVERGED` are unchanged, and the field defaults to `False`.
  Tests: `tests/test_gnlse_shock_override.py`.
- **`RefractiveIndex.from_samples(wl_um, n, k=None)`: register a custom
  `n(λ)` table.** The catalogue ships an entry only when a primary index source
  exists, so `AsSe2` (Naskar 2026's core: one calibration point `n(2 µm) =
  2.818`, no published Sellmeier coefficients, cf. its refs [25, 34]) has no
  row. This is the one-call path for a table a user *can* cite: it validates
  `≥ 4` points and a strictly increasing `λ`, defaults `k` to zero, and returns
  a normal `RefractiveIndex`, so `Material(name=…, index=…)`, the
  `extrapolate=` policy and `Dispersion.from_neff(index.n, index.wl, …)` all
  work on it. Nothing is written to `materials.db`, so a user table can never
  be mistaken for a catalogue entry. `docs/api/materials.md` records the data
  gap next to the new path. Tests: `tests/test_materials_custom_dataset.py`.
- **Raman normalization is pinned against the paper's printed eq. (10).**
  Naskar et al. print `h_R = (τ₁²+τ₂²)/(τ₁τ₂)·e^{−t/τ₂}·sin(t/τ₁)`, which
  integrates to `τ₂ = 164.5 fs`, not 1: a missing `τ₂` in the denominator. The
  implemented standard (Agrawal) form is asserted to give `∫h_R dt = 1` and
  `∫delayed_response dt = f_R` on a real grid, and the literal transcription is
  asserted to *miss* by exactly `τ₂`. A future edit that copies the paper now
  fails a test instead of rescaling every Raman gain by 1.6e-13. Tests:
  `tests/test_raman.py::TestRamanNormalization`.

### Fixed

- **The z-dependent linear step was not in the retarded frame.** It formed
  `φ = [β(ω₀+Ω,z) − β(ω₀,z)]·dz` with no `β₁(ω₀,z)·Ω` subtraction, so a taper run
  walked out of the time window at `β₁L`, 28.78 ps over 3 mm for a
  chalcogenide rib, i.e. **most of a 32 ps window, which then wraps and
  self-interacts**. The two paths disagreed on the temporal centroid while
  their spectra matched to 4e-11 dB, so no spectrum plot could see it. Fixed to
  match `_full_beta_phase`. Tests:
  `tests/test_gnlse_frame_and_shock_guard.py`.
- **`min(1 + Ω·τ_shock) ≤ 0` was silent.** The guard tested `Ω_max < ω₀`, which
  is the correct condition *only* for `τ = 1/ω₀`; with a τ override the operator
  `1 + Ωτ` can change sign bin by bin (701 of 8192 bins at `τ = 1.5 fs` on
  N=8192/T=32 ps) and nothing said so. It now warns with the bin count and
  `1/τ`. It warns rather than raises because an override above `1/ω₀` (Dudley's
  0.56 fs) is a documented extrapolation the caller may make on purpose.
- **`interpolated_spectrum_db` had no Jacobian.** It interpolated `S_ν` onto a
  wavelength axis and took `10·log10`, so a −50 dB crossing moved by up to 13 dB
  between 2 µm and 9 µm. Now `per="wavelength"` (default) returns the per-nm
  density; `per="frequency"` reproduces the old curve deliberately.
- **`WaveguideMode.to_dispersion()` disabled its own guard silently.** The
  `ignore_fit_error=True` default now warns when the bypass actually mattered
  (the fit would have failed the guard), with `None` as the "default + warn"
  sentinel and `True`/`False` unchanged.
- **`include_raman=True` with no response failed at engine build**, one layer
  away from the object carrying the flag. Both solvers now raise at
  construction, naming the three ways to fix it.

- **One-photon-per-mode seed: `opm_noise_field` / `add_opm_noise`.** A
  broadband input seed with one quantum per frequency bin (`|q_n|² = ħω_n/Δν`,
  `Δν = grid.dw/2π`) and a uniform random phase, in the module's existing
  `grid.fft`/`grid.ifft` convention with the DC bin zeroed; reproducible under
  `rng`/`seed`. The carrier is an explicit `Wavelength` (the grid carries only
  the offset `Ω`), the per-mode energy is a full `ħω` (not the `ħω/2`
  vacuum-fluctuation convention of `raman_noise_field` and the reference
  driver, a 3 dB difference the docstrings now state), and grids reaching
  negative absolute frequency are refused. `docs/api/noise.md` no longer
  advertises a seed the module did not provide. Tests:
  `tests/test_noise_opm.py`.
- **`gamma_omega` composes with `include_self_steepening`.** The shock factor
  `(1 + τ·Ω)` now joins the **outer** `√γ` of the symmetrised operator,
  `N = i√γ(Ω)(1 + τΩ)·F{P_NL·F⁻¹[√γ(Ω)A]}`, so the frequency dependence of
  the nonlinearity weights the shock source instead of being applied to it
  afterwards; the naive diagnostic form takes the same factor. Constant
  `γ(Ω)` reduces to the scalar-γ shock *remainder* to round-off (on ETDRK4 the
  two propagated runs agree to 3e-15; on Strang the scalar path's exact
  `exp(iγτΩΔz)` shock stage integrates the remainder differently, so a
  constant-γ deck is not bit-comparable at the same `dz`). The
  `NotImplementedError` that refused the pair is gone, and
  `conserving_shock=True` together with `gamma_omega` is now rejected at
  construction (the pcGNLSE arms used to be silently dropped). Tests:
  `tests/test_gnlse_gamma_omega_shock.py`.
- **Tagged extrapolation: `n_func(…, extrapolate=…)` and `valid_range_um`.**
  `RefractiveIndex.n_func`/`k_func`/`nk_func`/`dn_dlambda`/`group_index`/
  `group_velocity` and the `Material` wrappers take a policy for lookups
  outside the fitted window:
  `"raise"` (default, unchanged), `"warn"` (the value plus one deduplicated
  `UserWarning`) or `"allow"` (silent). `valid_range_um` exposes the `(min, max)`
  bounds in μm on both objects and on the `OpticalMaterial` protocol, so a caller
  can tag an extrapolated value instead of guessing. The strict message keeps
  "Index valid only between … μm" and the wrapper adds the material name. The
  catalogue still has no `AsSe2` row (no primary index source), and the
  unknown-material error now says so instead of only listing near matches.
  `docs/api/materials.md` documents both. Tests:
  `tests/test_materials_extrapolation.py`.
- **`Fiber(a_eff=Area(...))`: measured nonlinear coefficients, converted
  once.** With `a_eff` set, `beta_tpa`, `sigma_tpa` (and the engine's
  `three_photon_alpha_3`) are read as **physical** coefficients (`m/W`,
  `m²/W`, `m³/W²`) and applied as `β/A_eff`, `σ/A_eff`, `α₃/A_eff²`; the
  engine's `|A|²` is in watts, so a bare measured coefficient used to be weak
  by `A_eff` (or `A_eff²`) and read as "negligible". With `a_eff=None`
  (default) the numbers are used exactly as before, bit-identically: those are
  engine-normalised coefficients. Deliberately separate from the existing
  `A_eff`, which only feeds the `n₂` → γ derivation. `Fiber.beta_tpa_engine` /
  `Fiber.sigma_tpa_engine` expose the resolved values. Tests:
  `tests/test_gnlse_tpa_units.py`.
- **`GNLSESolver` and `TaperedGNLSESolver` accept `gamma_omega`,
  `gamma_omega_naive` and `three_photon_alpha_3`.** Gaps J/K landed those on
  `SplitStepEngine` only, so the documented wrapper path could not reach the
  dispersive-γ model or the 3PA term. Bit-identical to the engine on the same
  deck. Test: `tests/test_gnlse_tpa_units.py`.
- **`SplitStepEngine.photon_number(A=None)`.** Public Blow & Wood (1989)
  Eq. (A5) invariant for the per-run `Q_in` / `Q_out` a validation gate needs
  (`A=None` uses the current field); `_photon_number` stays the
  implementation.
- **`UserWarning` on the ETDRK4 z-dependent-hook trap.** `scheme="etdrk4"`
  evaluates `gamma_fn` / `alpha_fn` / `a_eff_fn` once per step, so a hook that
  varies in z silently costs the scheme its fourth order. It now warns (the
  hooks stay allowed, a static callable being legitimate); the order is
  regression-tested at ≥ 3.5 for a static hook.

### Fixed

- **`gnlse_spectrogram` and the SCG-dashboard hover labels used the wrong
  transform sign.** Both called a raw `np.fft.fft` (`e^{−iΩt}`) on a centred
  field after the 2026-09 `TemporalGrid` convention swap (ISSUES.md #0), which
  registers a complex field at `−Ω`: the spectrogram was **mirrored in
  wavelength** (a 1616 nm soliton peak appeared at 1489 nm) and every
  `plotly` hover cell was labelled with the mirror-image band (a 1140 nm Raman
  soliton read as a blue dispersive wave). Both now use the engine's paired
  transform (`grid.fft` / `grid.ifft`, `e^{+iΩt}`), matching
  `reproductions/dudley_2006_scg/common.py`, which already carried the fix.
  `gnlse_spectrogram`'s docstring now states the kernel and the
  `λ = 2πc/(ω₀+Ω)` map. Test:
  `tests/test_gnlse_visualize.py::test_spectrogram_axis_matches_field_spectrum`
  (a symmetric test field cannot see this, so the regression uses an offset
  complex field and requires the trace peak to stay on the field's side).
- **`propagate_auto` estimated its starting step count without the deck's own
  operators.** It called `estimate_num_steps(...)` with default flags, so a
  self-steepening deck started at `1/(1+Ω_max/ω₀)` of the steps the engine's
  own adaptive cap allows (the shock factor is the stricter nonlinear-phase
  limit). On the Dudley 835 nm/10 kW deck that meant 442 steps instead of 804,
  and the under-resolved field's numerical spill tripped the edge detector:
  `propagate_auto` then doubled `N` and `Tmax` three times (8192 → 65536,
  12.5 → 100 ps, 8× the cost) and returned a spectrum 13.7 dB RMS away from
  laserfun versus 7.6 dB for the plain 804-step run. It now passes
  `include_self_steepening` / `include_raman` through.
- **`include_tpa=True` was a silent no-op for `fiber.beta_tpa`**
  (correctness fix, not a behaviour change for existing numbers):
  `tpa_step` consumes `sigma_tpa` only, while `beta_tpa` is carried by
  `include_free_carriers`. `include_tpa=True` with `beta_tpa > 0` and
  `sigma_tpa == 0` now warns and names `include_free_carriers=True` instead of
  propagating with no absorption at all. Also, the `omega0 <= 0` demand in
  `tpa_step` moved after the `sigma_tpa <= 0` early return, so an inactive TPA
  call no longer demands a carrier frequency. `include_tpa` docstring, the
  GNLSE physics page and a new units table say which flag applies which
  coefficient and in whose units.


- **OAM measurement in `mode_analysis`.** `azimuthal_spectrum`,
  `spin_azimuthal_spectrum`, `azimuthal_purity` and `azimuthal_charge`
  (the spin-resolved `(σ, ℓ)` spectrum and the phase-winding number). The
  deck builder's `oam_l` was only ever copied from export metadata and never
  measured; these make it checkable and give the purity metric `P_ℓ` that
  OAM / vortex work has to quote. Controls are regression-tested in
  `tests/test_mode_azimuthal.py` (circularly polarised `LG(0, ℓ)` → 1.000;
  linearly polarised → exactly 0.500; C₄ leakage < 1e-3). The promoted
  `azimuthal_charge` also fixes a sign convention: its predecessor in
  `multimode_scg/prototypes/mode_analysis.py` sampled `φ = arctan2(x, y)`
  while indexing the grid `[y, x]`, so it reported the opposite charge to an
  azimuthal spectrum of the same field.
- **Exact circular-fibre vector modes (OAM gap A1).**
  `photonics_helper.vector_modes.vector_modes(n_core, n_clad, radius, wavelength,
  kinds=...)` solves the Okamoto hybrid/TE/TM equations for any `HE`/`EH` order
  with a pole-aware full root scan, and returns
  `(kind, ℓ, ν, m, u, n_eff, β)`. It replaces the ±0.5-around-the-LP-guess
  bracket that returned NaN for `HE21`/`TM01` on strongly guiding guides, and
  removes the reference solver's dependency on a reproduction. Tests:
  `tests/test_vector_modes.py`.
- **Launch-field projection onto solved modes (OAM gap A7).**
  `mode_analysis.project_field_onto_modes` returns `a_m = ∬ conj(F_m)E dA`,
  the coupling efficiency, and the residual power. This is the field-level
  `E = Σ a_m F_m` launch model. Tests: `tests/test_mode_projection.py`.
- **Per-OAM-class power budget (OAM gap A4).**
  `MultimodeSplitStepEngine.power_by_l()` and `power_by_l_vs_z` report
  `∫|A_m|²dt` per `oam_l` class, so a changing budget is a measurable exchange
  or symmetry break. Tests: `tests/test_oam_power.py`.
- **`phase_matching.beat_length` (OAM gap A5).** `L = λ/|Δn_eff|` as a `Length`
  (SI in, `Wavelength` or metres), replacing three hand-written expressions.
  One of them shipped a 1000× error. `lp_neff` was added to the Poletti
  reproduction's `overlap.py` with an explicit weakly-guiding warning.
- **Solver-selection guide.** `docs/choose-a-solver.md` compares the scalar,
  vector, multimode and tapered engines (fields, dispersion input, physics
  flags, stepping), gives a fast-path table, minimal examples, and the
  model limits; linked from the docs home, quick start, README and the
  three engine pages.
- **GeSbSe (Ge₁₂.₅Sb₁₅Se₇₂.₅) material.** Sellmeier (Wu, Ding & Peng,
  *Appl. Sci.* 13, 12923 (2023), Table 2), a seven-mode Hollenbeck–Cantrell
  phonon model, and a Raman spec with published `f_R = 0.4615`; `n₂` from
  Wang et al., *Opt. Mater. Express* 4, 1011 (2014). Golden/drift tests
  updated. Tests: `tests/test_material_data_golden.py`,
  `tests/test_raman.py`. *(Later correction: the 0.17–0.46 bracket recorded
  here was withdrawn, the inversion behind it is convention-sensitive and
  unreproduced, see `DATABASE.md` §1b.)*
- **Documented PEP 810 (Python 3.15) lazy-import path.** `docs/install.md` now
  covers `lazy from photonics_helper import …` and the process-wide
  `-X lazy_imports=all` / `sys.set_lazy_imports("all")` opt-ins, which defer the
  `from`-imported submodule (and its numpy/scipy/pydantic chain) until first use,
  the one eager path the PEP 562 lazy surface does not cover. The `lazy`
  keyword is a `SyntaxError` below 3.15.
- **`photonics_helper.__version__`.** Resolved lazily from installed-package
  metadata on first access so the eager import surface stays unchanged.
- **`SplitStepEngine(gamma_omega=…)`: first-class per-bin γ(Ω).** An array on
  `grid.w` (or a callable `γ(Ω)`) applies the energy-conserving **symmetrised**
  Kerr/Raman operator `i√γ(Ω)·F{P_NL·F⁻¹[√γ(Ω)·A]}`, whose constant-γ limit is
  the scalar `iγP_NL·A` operator to FFT round-off. The non-Hermitian
  `iγ(Ω)·F{P_NL·A}` form (~10 % energy drift on a 20 mm SCG deck, independent
  of step size) is reachable only through `gamma_omega_naive=True`, which
  warns. Works on the Strang compositions (midpoint RK2 on the nonlinear
  remainder) and on `scheme="etdrk4"`; `include_self_steepening` with
  `gamma_omega` is refused rather than silently dropping the shock.
  Tests: `tests/test_gnlse_etdrk4.py` (Gap-J section).
- **`scheme="etdrk4"` on the dispersive-model path (Gap J).** The scope guard
  was testing *feature names*, not the structure ETDRK4 needs, so it refused a
  static `full_beta` curve, `gamma_omega`, `gamma_fn`, `a_eff_fn` and
  `alpha_fn`, every route to the exponential integrator. It now refuses only
  what is genuinely not a diagonal-plus-pointwise pair, and the error names the
  exact feature: `dispersion_profile` (the φ-weights assume a step-constant
  `L`), `include_tpa` (the legacy step carries a spatially averaged carrier
  density from earlier steps) and `include_free_carriers` (history-dependent
  `N(t)`). The `−α₂/2` loss term now enters through `alpha_fn(z)` as well.
  Measured on a 20 mm, 10 pJ, 200 fs full-β + γ(Ω) + Raman deck: energy drift
  8.5e-8 → 2.2e-11 over 1000 → 8000 steps (fitted order 3.98), and ETDRK4
  agrees with Strang in the field to 3.7e-8 at dz = 2 µm.
- **`SplitStepEngine(three_photon_alpha_3=…)` and the `w3pa` ledger (Gap K).**
  Three-photon absorption with the field form `−α₃|A|⁴A/2` (`I = |A|²`, i.e.
  `dI/dz = −α₃I³`, closed form `I₀/√(1+2α₃I₀²z)`), available on **every**
  scheme (Strang applies the exact per-sample sub-step symmetrically around the
  Kerr phase, so the composition stays second order; ETDRK4/rk4ip carry it as
  the pointwise functional it is). No free carriers: 3PA-generated carriers are
  not modelled. `engine.w3pa = ∫∫|A|⁴dt dz` and
  `engine.w3pa_energy = ∫∫|A|⁶dt dz` (`E_out = E_in − α₃·w3pa_energy`) plus
  `w3pa_vs_z` are exposed after `propagate`; `α₃ = 0` is bit-identical to
  omitting the term. Tests: `tests/test_gnlse_three_photon.py`.

### Fixed

- **Correction register restored (`ISSUES.md`).** The register had been
  retired in 0.1.11, but module docstrings, tests and reproduction READMEs cite
  its issue numbers (`ISSUES.md #N`), so it is restored verbatim as a stable
  historical register (all items resolved; new issues go to GitHub).
- **Docs nav** no longer lists the removed `api/raman-multipump.md` and
  `api/raman-cascade-ss.md` pages, and the defunct `polyfill.io` CDN script was
  dropped from `mkdocs.yml`.
- **Count/provenance sync**: material counts (45 materials, 41 Sellmeier,
  45 Raman specs, 59 phonon modes / 11 crystals) aligned across `README.md`,
  `NOTICE`, `docs/data-provenance.md` and the paper; example count (45) and
  reproduction count (27) in `README.md`; examples 44–45 added to
  `examples/README.md`.
- **Citation of the `shg_lnoi_shg` reproduction verified** via Crossref:
  Wang, Xiong, Andrade, Venkataraman, Ren, Guo & Lončar, *Opt. Express* **25**(6),
  6963–6974 (2017), doi:10.1364/OE.25.006963; `paper.bib` author list corrected
  accordingly.
- **Release-date metadata**: `CITATION.cff` `date-released` and the `.zenodo.json`
  `publication_date` corrected to the actual release date (2026-10-22).
- **3.15-gated regression tests** in `tests/test_lazy_import.py`
  (`test_pep810_lazy_from_import_defers_submodule`,
  `test_pep810_lazy_import_reifies_to_same_object`). They skip below 3.15 and
  activate automatically once CI has a 3.15 interpreter; they assert the
  deferred statement loads no heavy dependency and reifies to the same object
  as the PEP 562 attribute path.

## [0.1.11] - 2026-10-21

### Added

- **Static full-β(ω) for the scalar engines (Gap E).** `SplitStepEngine` and
  `GNLSESolver` now accept `full_beta=` (callable `β(ω_abs)` or an array on
  `grid.w`); `betas` may be `None`. The retarded-frame phase uses the same
  4th-order centre value/slope as the multimode engine, is supported by
  `scheme="etdrk4"`, and the adaptive step heuristic estimates β₂ from the
  curve. `full_beta` and `dispersion_profile` are mutually exclusive. N=1
  multimode ≡ scalar to machine precision. Tests:
  `tests/test_gnlse_full_beta.py`.
- **`Envelope.from_energy` (Gap F1).** Builds an envelope directly in the
  engines' power convention (`E = A0²·T0·F_shape`, `|A|²` in W) for gaussian,
  sech, lorentzian, rectangular, super-gaussian, triangular, parabolic,
  cosine and exponential. Per-shape energy factors are derived from
  `Envelope.field` (the external GAP draft's lorentzian/triangular/
  exponential/super-gaussian values were wrong). Airy is rejected: the
  oscillating tail is not in L². Tests: `tests/test_pulse_energy.py`.
- **`raman_response=` kwarg on the scalar engines (Gap F3).** `SplitStepEngine`
  and `GNLSESolver` accept a response override, with `fiber.raman_response` as
  the fallback, parity with `MultimodeSplitStepEngine`.

### Fixed

- **Amplitude-convention guard (Gap F2).** `from_peak_power` /
  `from_fwhm_peak_power` mark their envelopes `amplitude_convention="field"`
  (V/m). Both engines now raise a clear error instead of silently treating a
  field-unit amplitude as √W (a 13–14 order-of-magnitude error for a
  high-index rib). `Wave.to_engine_units(A_eff)` /
  `Envelope.to_engine_units` convert to the engine convention.
- **Airy metadata vs measurement + parabolic FWHM (Gap G).** `Envelope` grows
  `measured_width()` (shape-aware; Airy is documented as the main-lobe FWHM)
  and `Envelope.calc_width` / `Wave.calc_width` defer to it for canonical
  shapes, so `env.fwhm` and the measured width can no longer disagree. The
  parabolic FWHM had been falling through to `T0`; it now uses
  `2√(1−1/√2)·T0`. Tests: `tests/test_pulse_energy.py` and the updated
  `tests/test_pulse.py`.
- **Multimode GNLSE literature audit (2026-10): coefficient scale, XPM
  basis, tensor scaling, stability estimate.** Four conformance defects
  found against Poletti & Horak (2008) Eq. 6/7, Mumtaz, Essiambre &
  Agrawal (2013) Eq. 6/8, and Wright et al. (2018) Eq. 1:
  1. `mode_analysis.overlap_tensors_from_fields` built the absolute
     `coupling_tensor` as `½(γ_i+γ_j)·xpm`. That underestimates SPM on a
     larger mode by `A_eff,0/A_eff,i` (0.75× on the committed rib deck) and
     averages a quantity the overlap tensor already symmetrises. The
     literature form is `C_ij = γ₀·xpm_ij = (n₂ω₀/c)·Q⁽¹⁾_iijj`, whose
     diagonal is exactly the per-mode `γ_i`. Fixed, with a new regression
     asserting `diag(C) == gamma`.
  2. The default `coef_model="lp_degenerate"` (SPM 1, XPM 2/3) is the
     **two-polarization** vector-GNLSE strip-down, not the XPM of two
     co-polarized spatial modes. Added `coef_model="co_polarized"`
     (SPM 1, XPM 2, FWM 1; Mumtaz Eq. 6 scalar limit) and made the
     `mode_analysis` bridge default to `xpm_model="co_polarized"`, which
     doubles only the off-diagonal `S⁽¹⁾` ratio. `xpm_model="vector"`
     keeps the bare tensor ratio for polarization-resolved users.
  3. `S⁽²⁾/S_0000`-normalised `fwm_weights`/`raman_tensors` inherited the
     caller's `Fiber.A_eff`. Added an engine `gamma_reference` override and
     returned `gamma_reference = γ₀`, `gamma`, `A_eff` from
     `build_multimode_deck`, so the tensor arms keep their absolute scale
     independent of the fiber choice.
  4. `_fwm_rate_max` estimated RK4 stability with `γ·f` and ignored an
     absolute `fwm_coupling_tensor`; the substep count could be
     underestimated. It now uses `_fwm_coupling` on both exchange arms.
  5. `MultimodeSplitStepEngine._photon_number` omitted the spectral measure
     `dω` that the scalar engine carries (relative drift was unaffected,
     absolute photon number was low by `dω`). Fixed and cross-checked
     against the scalar `_photon_number` at N=1.
  Tests: `tests/test_multimode_audit.py` (14). Docs updated in
  `docs/multimode-gnlse.md` and `docs/api/mode-analysis.md`.
- **`GNLSESolver.propagate_auto` converges on the conserved quantity**: with
  `include_self_steepening=True` the drift check now runs on the Blow & Wood
  App. Eq. (A5) photon number (`report["photon_drift"]`,
  `report["drift_metric"] == "photon"`) instead of the unweighted energy,
  which Raman scattering legitimately changes. Previously a shock+Raman run
  with 15 % physical energy drift and 1e-6 photon drift burned every round
  doubling steps and reported non-convergence; it now converges in round 1.
  `report["drift"]` keeps the raw energy drift for inspection; behaviour
  without self-steepening is unchanged.

### Changed (smooth-UX pass)

- **`Envelope.from_peak_power` / `from_fwhm_peak_power`**: build envelopes from
  physical `Power` + `A_eff` (`A0 = sqrt(P / (½·n·c·ε₀·A_eff))`) instead of raw V/m
  amplitude. Raw `peak_amplitude` constructors are unchanged.
- **`Wave.from_envelope`** (new, auto-grid) + **`Wave.from_pulse_train` with optional
  `grid`/`repetition_rate`**: single pulses never need a grid or rep-rate;
  trains auto-build via `TemporalGrid.for_pulse_train`. `average_power(rate=None)`
  falls back to the stored rate.
- **`ElectricField.from_array`** (new) + **`ElectricField.from_envelope(Envelope, ...)`**:
  the old `from_envelope(array, ...)` still works with a deprecation warning.
- **`Fiber` renames `FiberProfile`** (`FiberProfile` kept as alias); **gamma-first**
  `Fiber.from_gamma(gamma, A_eff=...)` / `Fiber.from_gamma(gamma, ...)` needs no
  `n2` (legacy `from_gamma(gamma, n2, omega0)` still works with a warning), plus
  `Fiber.from_n2`, `Fiber.effective_gamma`, and `float | AngularFrequency` omega0
  everywhere.
- **Raman single entry point**: `RamanSpec.response()` → `RamanResponse`,
  `RamanResponse.frequency` / `RamanSpec.frequency_response()` →
  `RamanFrequencyResponse`, plus `plot_response` / `plot_frequency_response`
  delegates. The three classes stay separate internally.
- Docs (`quickstart`, `gnlse-physics`, `README`) updated to the new forms.
- **`TemporalGrid.for_gnlse` + `GNLSESolver.propagate_auto`**: fission-aware grid
  sizing (dispersive spread × soliton order) plus a converge-and-retry loop 
  doubles steps on energy drift, doubles the window at fixed dt on edge-energy
  (wrap-around) detection. Returns a report dict; warns instead of raising
  when `max_rounds` is exhausted.
- **Reproductions migrated to the new syntax** (`Fiber`, gamma-first
  `from_gamma` without `n2`/`omega0`, `spec.response()` facade). No numerics
  changed: every migrated `from_gamma` stored the same γ the legacy path
  back-computed, and all grids/steps are untouched.
- **Examples migrated too**, plus hand-rolled `2πc/λ` conversions now go
  through `Wavelength.to_omega()` (scalars), `AngularFrequency.to_wl()` /
  `AngularFrequencyArray.to_wl()` (spectra/plot axes) and `WavelengthArray`
  (tabulated spectra). Verified bit-identical except three plot axes that
  used the truncated `3e8`/`2.99792458e8` and now use exact *c*. Composite
  physics formulas (D→β₂, detunings) are deliberately untouched.

- **`photonics_helper.mode_analysis`** (step7): mode-solver → multimode-engine bridge: `load_modes` (N-mode export, permutation-invariant ordering, fundamental first by mid-grid `n_eff`; cross-λ continuation is the solver-export contract, one physical mode per file), `mode_dispersion` (per-mode Taylor betas, `group_delays[0] == 0`, GRIN-only `phase_offsets` note), `overlap_tensors_from_fields` (grid quadrature, no circular symmetry; `S⁽²⁾` kept complex when the fields are, never clipped, and the engine accepts complex `fwm_weights` accordingly; confinement `Γ_m` honestly unity, the export contract carries no core mask), `build_multimode_deck` (one call to engine kwargs). Per-mode γ routed through existing `coupling_tensor` slots (no engine change). Honesty note: MM-SCG runs state Raman/shock/full-β as off until steps 8–10. Tests: `tests/test_mode_analysis.py` (7 tests).
- **`MultimodeSplitStepEngine` Raman** (step8): per-channel intramodal `include_raman` + `raman_response` (N=1 == scalar engine) plus intermodal delayed-coupling `raman_tensors` memory kernel on the RK4 path (Wright JSTQE Eq. 1, `S^R = S^K`; step7 `S⁽²⁾` admissible as `T_R`, hand-supplied fallback documented). `docs/multimode-gnlse.md` Raman claim now matches code; stale pump-depletion future-work line corrected. Honesty note: shock/TPA/full-β still off until steps 9–10. `raman_tensors` requires `include_raman=True` (they share the h_R kernel): enforced at init. Multi-peak ChG phonon sets (Wu et al. 2023) deferred as follow-up. Tests: `tests/test_multimode_raman.py` (4 tests).
- **`MultimodeSplitStepEngine` shock + TPA/carriers** (step9): per-channel `include_shock` self-steepening (`τ_shock ≈ 1/ω₀`, Wright JSTQE §III spectral form on coupled paths, scalar-identical Strang scheme on the default path: N=1 == scalar shock deck; `conserving_shock` pcGNLSE variant mirrored) with shock-grid guards and Blow & Wood photon tracking, plus opt-in time-resolved TPA/FCA (`include_tpa`/`include_free_carriers`; per-mode `beta_tpa`/`sigma_fca` are caller-scaled, since step7 `Γ_m` is unity). `conserving_shock` is pcGNLSE-only: rejected at init on the coupled (tensor/FWM) paths. Honesty note: full-β/FWM-widening still off until step10. Tests: `tests/test_multimode_shock_tpa.py` (5 tests).
- **`MultimodeSplitStepEngine` full-β + full-tensor FWM** (step10): per-mode full-β(ω) spectral dispersion operator (`full_beta`, scalar `TaperedGNLSESolver` precedent; decision: full operator, not Taylor 8–10) agreeing with high-order Taylor in the narrowband limit, plus full-`S⁽²⁾_mnpq` FWM contraction (`fwm_full_tensor=True`, Wright Eq. 1 tensor term image-verified, Poletti Eq. 18/19 + `oam_l` selection preserved, diagonal arms excluded). Phase 3/4 check: degenerate-only weights reproduce the slice exactly; off-slice entries add arms the slice misses. With `include_shock` the shock operator is applied once to the assembled nonlinear RHS: never pre-applied inside the FWM arm (regression test enforces exactly-once). Octave deck stable at dt ≤ 1 fs. **Retires the switched-off-physics disclaimer, all four GAP steps landed.** Tests: `tests/test_multimode_full_beta_fwm.py` (5 tests).
- **Reproductions 38/38 green**: `scripts/test_reproductions.py` all pass post-convention-fix; the 3 dudley-SCG failures were the pre-existing missing `C_MS` import in `reproductions/dudley_2006_scg/common.py` (re-added as an explicit `# noqa: F401` re-export: the fig* modules read `common.C_MS`; figure suite re-run green). Guasoni walk-off audit closed (linear layer vindicated, no new arm); Wright gain figure re-render as measured-vs-analytic (task 6.4), renderer shipped, sweep run pending (render is slow; do not block the release on it); PINN closure-count correction landed (accepted-otherwise).

### Added

- **`photonics_helper.raman_cavity`**: N-channel Raman cavity solver: arbitrary orders, per-channel direction, per-end FBG mirrors, **six steady-state solvers** (bidirectional fixed point with under-relaxation; Newton on the shooting residual; continuation in launched power; **trapezoidal collocation with a sparse Newton**; **null-vector branch switching**; and **full continuation that also ladders the backward-pump fraction**), an implicit `method="BDF"` integrator, and a linearized noise transfer solved by superposition. All are validated against the single-order RFL (exact 0.12449 W). Key numerical finding: a bidirectional pump breaks a plain collocation Newton even at 0.01 W backward power, and the backward-fraction continuation fixes it, see PLAN.md.
- **`benchmarks/raman_noise/alcon-camas2010/fixture.json`**: ref [14] of Rizzelli 2016 (Alcon-Camas & Ania-Castanon, doi:10.1364/OE.18.023569), Table 1 read directly: the Raman gain coefficients and losses the Rizzelli paper defers to it. Ref [15] (Nuno, Alcon-Camas & Ania-Castanon, doi:10.1364/OE.20.027376) is also in `literature/`.
- **`tests/test_raman_cavity.py`** (13 tests).

- **`photonics_helper.raman_rfl`**: Raman fiber laser cavity model: steady-state BVP with FBG boundaries, threshold, exact linear-superposition pump-to-Stokes RIN transfer, and the Krause 2006 Q-factor penalty. **Krause 2006 is now fully reproduced** (FSR comb spacing = `v_g/(2L)`, transfer falls with pump power, and the output-coupler, gain and length design rules), turning the stage 2 cavity target from *attempted* into *reproduced*.
- **`benchmarks/raman_noise/generate_raman_dataset.py`** and **`tests/test_raman_dataset.py`**: the stage 3 coarse RFL sweep dataset (60 samples, resumable, atomic shards) and its gates. The Krause 2006 experimental configuration is recovered from the dataset alone to 1e-9.
- **Three sweep-driver correctness fixes**: atomic shards were written zero-byte because `np.savez` appended `.npz` to a `.tmp` name; results were stored as pickled object arrays that `allow_pickle=False` could not load; and the resume trusted the manifest without verifying shard integrity, so a truncated shard was never repaired. The resume now verifies every shard and recomputes affected shards in full.
- **`tests/test_raman_rfl.py`** (8 tests) and **`tests/test_raman_dataset.py`** (5 tests).
- **Mermelstein 2003 Fig. 7 interaction lengths now reproduced.** `interaction_length_km` measured the *relative* modulation index from the peak; Fig. 7 plots the *absolute* pump power fluctuation `dP_2 = m_2 P_2` and marks the *full width at 1/e* of its peak. With the correct measurement the model gives 20.6 km direct (published 20.5) and 27.8 km indirect (published 25.5); the `xfail` is removed. This was a measurement-definition error, not a physics change.

- **`photonics_helper.raman_multipump`**, **`photonics_helper.raman_materials`**, **`photonics_helper.raman_reproductions`**: stage 2 multiple-pump cascade, material-parameterized Raman coupling, and four published reproductions. Additive; the amplifier default is unchanged.
  - `RamanChannel` now carries a `direction` (`PropagationDirection.FORWARD`/`BACKWARD`), so an arbitrary pump set can be forward, backward, or a mixture. Inter-channel coupling includes pump-to-pump and signal-to-signal pairs, not only pump-to-signal.
  - Coherent and incoherent pump combination are both implemented (`combine_coherent`, `combine_incoherent`, `virtual_equivalent_pump`). The incoherent rule is the square root of the summed mean squares and is the physically typical case; the coherent equivalent pump modulation is larger, so the coherent mean RIN transfer is smaller, matching Zhu 2007 Fig. 1.
  - `load_material_raman_gain` builds Raman coupling from `materials.db` rows and fails loudly (`ProvenanceError`) when a row lacks a reference or DOI. `raman_shift_ratio("Si", "Silica")` returns 1.18 (520/440 cm⁻¹); the design document's "roughly three times" claim is recorded as unsupported rather than tuned.
  - `assert_not_tuned` and `ReproductionReport` enforce that a target requiring tuned parameters cannot pass, and report attempted targets separately from passed ones with the missing parameter named.
  - New fixtures `benchmarks/raman_noise/{krause2006,rizzelli2016,ma2012}/fixture.json`; `zhu2007` extended with `tuned_parameters` and parameter-sufficiency records.
  - Reproduced: Zhu 2007 Eq. 7 corner (within 1 kHz) and roll-off (within 3 dB/decade of −20), the real-versus-virtual gap direction, and the pump-count trend; the silicon/silica Raman-shift ratio. Marked **attempted** with the missing parameter named: the Zhu absolute DC levels (inter-pump gain matrix deferred to refs [11],[12]) and the Krause/Rizzelli/Ma cavity-dependent targets (reflective cavity, stage 3). No parameter was tuned.
  - `examples/46_cascade_rin_vs_published.py`, `tests/test_raman_reproduction.py` (29 tests).

- **`photonics_helper.raman_transfer`**: continuous-wave multi-order Raman cascade, analytic RIN transfer closed forms (Keita 2006 Eqs. 4.5–4.7, 4.9–4.10; Zhu 2007 Eq. 7), and a linearized noise response with a double-pole fit (Mermelstein 2003 Eqs. 2, 5, 6, 7, 10). Purely additive; no existing public behaviour changes.
  - `CWWCascade` solves the cascade in both geometries, with a `photon_consistent` flag selecting between Mermelstein's power-coupled Eqs. 5 and a photon-number-conserving transfer. Both conservation diagnostics hold to better than 1e-6 in the mode they apply to, and warn above it.
  - `benchmarks/raman_noise/{keita2006,mermelstein2003,zhu2007}/fixture.json` carry every published target with its DOI, its location in the source document, and whether it was read from a table or a figure. `load_benchmark` raises `ProvenanceError` on a missing or blank DOI.
  - Reproduced: the 60 km Mermelstein configuration's ~13 dB on-off gain; all four DC transfer levels within 2 dB (counter 13.9/−0.4 dB and co 14.0/−0.3 dB against 15.6/0.04 and 15.4/0.7 dB published), including the published ~15 dB first-to-second-order gap; and all four 6 dB corners within 13–28 percent.
  - Recorded as **not reproduced**, with an `xfail` test naming the discrepancy: the Fig. 7 direct/indirect interaction lengths.
  - `examples/44_cw_cascade_rin_transfer.py`, `docs/raman-cascade.md`, `docs/raman-noise.md`.

- **12 new examples** (30, 34, 35–43): breather families, wave breaking, GNLSE validation, noise/ASE/Raman, vector polarization, multimode/few-mode, conserving shock, MI gain offset, multi-phonon Raman, inverse design QPM/FWM, material catalog query.
- **Material database key split fix** (#17): longest-known-material-prefix match in `from_material_database`; all 30 source keys now load.
- **`list_nk_materials()`** method added to `MaterialsDatabase`.
- **`RamanSpec.model_fields()`** classmethod added.
- **`n_func`/`k_func`/`nk_func`/`dn_dlambda`** now accept `Wavelength` objects.
- **`mi_gain_spectrum_extended`'s `beta_fn`** now has default `None`.

### Known limitations

- **Keita 2006 strongly walk-off-limited regime is ill-conditioned.** The solver vs. closed-form cross-check now **passes** (see Fixed), agreeing with Eq. 4.5 to ~1 dB over `Δk·L = 0.2` to `66` rad. Once `Δk·L ≳ 220` rad the transfer is below −45 dB and sits on a `sinc²` null where the closed form is hypersensitive to the exact walk-off; those points are reported by `benchmarks/raman_noise/keita2006/dispersion_solver_vs_closed.py` but not gated, and results there remain unvalidated against an independent solver.

### Fixed

- **Keita 2006 dispersion cross-check (was a false failure).** The reported −17.6 dB offset and 2π-early roll-off were three benchmark convention errors, not a physics limit: the monochromatic-pump solver was compared against the large-bandwidth Eq. 4.9/4.10 instead of Eq. 4.5; the walk-off omitted the 2π that turns the offset frequency into the paper's angular `ν_s`; and the demodulation used `4|F|/(P₀·T)` instead of the `|F|/(P₀·T)` the field-based Eq. 2.16 needs. With all three corrected the solver matches Eq. 4.5 to ~1 dB and reproduces Eq. 4.6's low-frequency 13 dB. The `D·f` invariance still holds exactly.
- **#22:** `conserving_shock=True` ComplexWarning flood eliminated (`.real` added to delayed intensity convolution); docstring documents γ < 0 requirement.
- **#24:** `fit_shg_autodiff` docstring corrected: does not reliably recover (σ, P₀) even with power term.
- **#25:** `design_efficiency` docstring documents monotonicity assumption and `residual_norm` check.
- **#16:** `VectorSplitStepEngine` docstring corrected: both axes must be specified explicitly.
- **#19:** Three API papercuts fixed (n_func Wavelength, RamanSpec.model_fields, beta_fn default).
- **#20:** DeprecationWarning duplication consolidated to one.
- **#21:** Manakov docstring now states 8/9 equivalence holds only for single channel.
- **#23:** `fit_two_wave` docstring documents sign symmetry of Δk.
- **#26:** `_validate_shock_grid` docstring documents resolution floor.
- **#27:** `raman_noise_field` docstring corrected (n_th = 0.138 at 300 K); `peak_power` docstring documents unit hazard.

### Changed

- **ISSUES.md** shrunk from 1560 lines to 159 lines (93% reduction).
- **REPORT.md** shrunk from 1334 lines to 70 lines (95% reduction).
- **REVIEW.md** shrunk from 568 lines to 60 lines (89% reduction).

---

## [0.1.9] - 2026-09-19

### Added

- **Vector GNLSE:** `VectorSplitStepEngine`: coupled two-polarization split-step Fourier solver with per-axis Taylor dispersion, PMD walk-off, 2/3 XPM anisotropy, coherent polarization FWM, and Manakov mode.
- **Multimode GNLSE:** `MultimodeSplitStepEngine`: N coupled modal envelopes with per-mode dispersion, LP/isotropic SPM-XPM models, and opt-in inter-modal FWM with angular-momentum gating.
- **Cascaded χ⁽²⁾–χ⁽³⁾:** `chi2.solve_cascaded_shg` couples Kerr SPM/XPM into the degenerate SHG three-wave integrator.
- **Inverse design:** `fit_two_wave` and `design_efficiency` in `inverse_design.py`.
- **PINN/autodiff training:** `fit_shg_autodiff` torch layer.

### Fixed

- **#0:** GNLSE linear operator convention swap (conjugated transform pair + plain causal h_R convolution).
- **#1:** Self-steepening photon-number drift: grid-validity artifact diagnosed and documented.
- **#2:** `mi_gain_spectrum_extended` catastrophic cancellation: offset-aware contract.
- **#3:** `TaperedGNLSESolver` inert `betas_unit`: UserWarning added.
- **#4:** `plot_waterfall` non-standard rendering: re-drawn as true ridge.
- **#6:** Raissi-2019 PINN rel-L2: metric-definition mismatch resolved.
- **#8:** Guasoni-2015 IM-MI flat readout: saturation artifact resolved.

---

## [0.1.8] - 2026-09-12

### Added

- Second-pass verification with test suite executed.
- New defects N1–N9 found and fixed (transfer-matrix ordering, field profile, `_estimate_beta2`, MEEP `from_meep`, stale `.pyi` stubs, Si₃N₄ material data, `PhononResponse.fR`, README counts, silent exception swallowing).

---

## [0.1.0] - 2026-08-30

### Added

- Initial release: split-step Fourier engine for GNLSE propagation, vector GNLSE, multimode GNLSE, pulse/fiber/materials modules, noise sources, inverse design, breathers, solitons, phase matching, validation harness.

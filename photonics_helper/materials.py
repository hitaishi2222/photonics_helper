"""Refractive index data with spline interpolation and Sellmeier models."""

import difflib
import math
import sqlite3
import warnings
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import model_validator
from pydantic.dataclasses import dataclass
from scipy.interpolate import BSpline, make_splrep

from .base import PI, WavelengthArray

# ``RamanDatabase`` is imported lazily inside methods to avoid a circular
# import (``raman`` imports ``materials`` at runtime). It is only referenced
# in type annotations here, so a ``TYPE_CHECKING`` guard is sufficient and adds
# no runtime import.
if TYPE_CHECKING:
    from .core.data import MaterialsDatabase as RamanDatabase

# ─── Known materials ─────────────────────────────────────────────────────────
# Canonical material names stored in ``materials.db`` (the ``raman_specs`` table).
# Exposed as a constant plus a ``Literal`` alias so callers get IDE
# autocompletion and can catch typos at type-check time.
NK_MATERIALS: tuple[str, ...] = (
    "AgGaS2",
    "AgGaSe2",
    "Al2O3",
    "AlGaAs",
    "AlN",
    "As2S3",
    "As2Se3",
    "BaF2",
    "BaTiO3",
    "CaF2",
    "CdS",
    "CdTe",
    "Diamond",
    "F2",
    "Ga2O3",
    "GaAs",
    "GaN",
    "Ge",
    "GeAsS",
    "GeAsSe",
    "GeO2",
    "GeSbSe",
    "GeSbSe_clad",
    "InGaAs",
    "InP",
    "KBr",
    "KTP",
    "LBO",
    "LiNbO3",
    "LiTaO3",
    "MgF2",
    "N-BK7",
    "N-F2",
    "N-SF11",
    "PMMA",
    "Si",
    "Si3N4",
    "Si3N4-Ligentec",
    "SiC_4H",
    "Silica",
    "YAG",
    "YLF",
    "YVO4",
    "ZBLAN",
    "Zerodur",
    "ZnO",
    "ZnSe",
)

# A material name known to the database. Use this instead of ``str`` for the
# base-material parameters so unknown/misspelled names are caught by type checkers.
NKMaterial = Literal[
    "AgGaS2",
    "AgGaSe2",
    "Al2O3",
    "AlGaAs",
    "AlN",
    "As2S3",
    "As2Se3",
    "BaF2",
    "BaTiO3",
    "CaF2",
    "CdS",
    "CdTe",
    "Diamond",
    "F2",
    "Ga2O3",
    "GaAs",
    "GaN",
    "Ge",
    "GeAsS",
    "GeAsSe",
    "GeO2",
    "GeSbSe",
    "GeSbSe_clad",
    "InGaAs",
    "InP",
    "KBr",
    "KTP",
    "LBO",
    "LiNbO3",
    "LiTaO3",
    "MgF2",
    "N-BK7",
    "N-F2",
    "N-SF11",
    "PMMA",
    "Si",
    "Si3N4",
    "Si3N4-Ligentec",
    "SiC_4H",
    "Silica",
    "YAG",
    "YLF",
    "YVO4",
    "ZBLAN",
    "Zerodur",
    "ZnO",
    "ZnSe",
]

# Minimum number of points required for a cubic spline to be meaningful.
_MIN_POINTS = 4


def validate_nk_dataset(entry: Any) -> list[str]:
    """Validate a tabulated n/k dataset record.

    This is the single shared gate used both by the collector
    (``nk_datasets/collect.py``) and by the database seeder (``seed_db.py``) so
    that invalid datasets are rejected in exactly one place.

    The validator inspects a manifest-style dataset record::

        {
            "material": "Si",
            "source": "si-aspnes",
            "citation": "...",
            "wavelengths": [...],   # um, strictly increasing
            "n": [...],
            "k": [...],
        }

    and returns a list of human-readable error strings. An empty list means the
    dataset is valid and may be seeded.
    """
    errors: list[str] = []

    wl = np.asarray(entry.get("wavelengths", []), dtype=float)
    n = np.asarray(entry.get("n", []), dtype=float)
    k = np.asarray(entry.get("k", []), dtype=float)
    source = entry.get("source")
    citation = entry.get("citation")
    material = entry.get("material")

    # Lengths.
    if not (len(wl) == len(n) == len(k)):
        errors.append(f"wavelength/n/k length mismatch: {len(wl)}/{len(n)}/{len(k)}")
        return errors

    # Presence / attribution (the user's requirement: keep the references).
    if not material:
        errors.append("missing material")
    if not source:
        errors.append("missing source (material–author provenance)")
    if not citation:
        errors.append("missing citation (reference for the n, k values)")

    # Point count.
    if len(wl) < _MIN_POINTS:
        errors.append(f"fewer than {_MIN_POINTS} points ({len(wl)})")
        return errors

    # Finiteness.
    if not (
        np.all(np.isfinite(wl)) and np.all(np.isfinite(n)) and np.all(np.isfinite(k))
    ):
        errors.append("contains non-finite (NaN/inf) values")

    # Monotonic, strictly increasing, positive wavelength grid.
    if np.any(np.diff(wl) <= 0):
        errors.append("wavelengths are not strictly increasing")
    if wl.min() <= 0:
        errors.append("wavelength grid contains non-positive values")

    # Physical sanity: extinction must be non-negative and the real part must
    # exceed vacuum (n > 1) somewhere — a solid that never refracts more than
    # vacuum is not physical.
    if np.any(k < 0):
        errors.append("extinction coefficient k is negative somewhere")
    if np.all(n <= 1.0):
        errors.append("real refractive index n <= 1 across the whole range")

    return errors


#: Accepted extrapolation policies for scalar index lookups.
_EXTRAPOLATION_POLICIES: tuple[str, ...] = ("raise", "warn", "allow")


def _as_um(wavelength: Any) -> float:
    """Numeric wavelength in μm, accepting ``Wavelength`` objects."""
    return (
        float(wavelength.as_um) if hasattr(wavelength, "as_um") else float(wavelength)
    )


def _check_extrapolation(
    valid_range_um: tuple[float, float],
    wavelength_um: float,
    extrapolate: str,
    name: str | None = None,
) -> None:
    """Apply the extrapolation policy to one wavelength lookup.

    The message names the window (and ``name``, when the caller knows it) but
    **not** the wavelength, so it is constant per object and Python's default
    filter registry collapses a wavelength sweep into a single line; with
    ``simplefilter("always")`` it fires per call.

    ``stacklevel=4`` points the warning at the user's call: the frames are this
    function, ``RefractiveIndex._validate_range`` (or ``Material._value``), the
    public method, and the caller.
    """
    if extrapolate not in _EXTRAPOLATION_POLICIES:
        raise ValueError(
            f"extrapolate must be one of {_EXTRAPOLATION_POLICIES}, got {extrapolate!r}"
        )
    lo, hi = valid_range_um
    if lo <= wavelength_um <= hi:
        return
    msg = f"Index valid only between {lo} μm and {hi} μm"
    if name:
        msg = f"{name}: {msg}"
    if extrapolate == "raise":
        raise ValueError(msg)
    if extrapolate == "warn":
        warnings.warn(msg, UserWarning, stacklevel=4)


@dataclass(config={"arbitrary_types_allowed": True})
class RefractiveIndex:
    """Wavelength-dependent complex refractive index (n + ik).

    Stores tabulated n and k values and interpolates via cubic splines.

    Attributes
    ----------
    n : real part of refractive index.
    k : imaginary part (extinction coefficient).
    wl : wavelength array (um).
    """

    n: NDArray
    k: NDArray
    wl: WavelengthArray

    @model_validator(mode="after")
    def _setup_splines(self) -> "RefractiveIndex":
        n_arr = np.asarray(self.n)
        k_arr = np.asarray(self.k)
        wl_arr = np.asarray(self.wl.as_um)

        if not (len(n_arr) == len(k_arr) == len(wl_arr)):
            raise ValueError(
                f"n, k and wl must have equal lengths, got "
                f"n={len(n_arr)}, k={len(k_arr)}, wl={len(wl_arr)}"
            )
        if len(wl_arr) < 4:
            raise ValueError(
                "cubic spline interpolation requires at least 4 wavelength "
                f"points, got {len(wl_arr)}"
            )
        if not np.all(np.diff(wl_arr) > 0):
            raise ValueError(
                "wl must be strictly increasing (sorted, no duplicate values)"
            )

        self._wl_min = float(wl_arr.min())
        self._wl_max = float(wl_arr.max())
        return self

    @cached_property
    def nk(self) -> NDArray:
        return self.n + 1j * self.k

    @cached_property
    def _n_spline(self) -> BSpline:
        try:
            return make_splrep(self.wl.as_um, self.n)
        except Exception as e:
            raise ValueError(f"failed to build n-spline: {e}") from e

    @cached_property
    def _k_spline(self) -> BSpline:
        try:
            return make_splrep(self.wl.as_um, self.k)
        except Exception as e:
            raise ValueError(f"failed to build k-spline: {e}") from e

    @classmethod
    def from_complex(cls, nk: ArrayLike, wl: WavelengthArray) -> Self:
        """Construct from a complex refractive index array."""
        return cls(n=np.real(nk), k=np.imag(nk), wl=wl)

    @classmethod
    def from_samples(
        cls,
        wl_um: ArrayLike,
        n: ArrayLike,
        k: ArrayLike | float | None = None,
    ) -> Self:
        """Construct from a tabulated ``(λ [μm], n[, k])`` dataset.

        This is the registration path for an index source the bundled
        ``materials.db`` does not carry: hold the numbers you can cite, wrap
        them here, and the result is a first-class, splined, range-checked
        index — usable directly or as ``Material(name=…, index=…)`` with a
        provenance string. Nothing is written to the database, so a user table
        can never be mistaken for a catalogue entry.

        Parameters
        ----------
        wl_um : wavelengths in μm; at least 4, strictly increasing (the spline
            and ":attr:`valid_range_um`" need both, and both are validated).
        n : real refractive index at each ``wl_um``.
        k : extinction coefficient — array matching ``n``, or a scalar for an
            index-only table (default ``None`` → zero absorption).

        Notes
        -----
        An absent catalogue entry means "no primary index source was found",
        not "the library forgot": ``material("AsSe2")`` fails by name for that
        reason. A table passed here is the caller's data, and the citation the
        caller attaches is the only provenance it has.

        Examples
        --------
        >>> idx = RefractiveIndex.from_samples([1.5, 2.0, 3.0, 4.0], [2.90, 2.818, 2.79, 2.76])
        >>> round(idx.n_func(2.0), 3)
        2.818
        """
        n_arr = np.asarray(n, dtype=float)
        if k is None:
            k_arr = np.zeros_like(n_arr)
        else:
            k_arr = np.asarray(k, dtype=float)
            if k_arr.ndim == 0:
                k_arr = np.full(n_arr.shape, float(k_arr))
        return cls(
            n=n_arr,
            k=k_arr,
            wl=WavelengthArray(np.asarray(wl_um, dtype=float), "um"),
        )

    def _validate_range(self, wavelength: float, extrapolate: str = "raise") -> float:
        """Apply the extrapolation policy; return the wavelength in μm."""
        wl = _as_um(wavelength)
        _check_extrapolation(self.valid_range_um, wl, extrapolate)
        return wl

    @property
    def valid_range_um(self) -> tuple[float, float]:
        """``(min, max)`` wavelengths of the underlying table, in μm.

        Data, not a message: a caller that extrapolated (``extrapolate="allow"``)
        can tag the value by comparing its wavelength against this window.
        """
        return (self._wl_min, self._wl_max)

    def n_func(self, wavelength: float, *, extrapolate: str = "raise") -> float:
        """Interpolated real refractive index n at wavelength (μm).

        ``extrapolate`` sets what happens outside :attr:`valid_range_um`:
        ``"raise"`` (default, a ``ValueError`` naming the window), ``"warn"``
        (return the value, one ``UserWarning``) or ``"allow"`` (silent).
        """
        wl = self._validate_range(wavelength, extrapolate)
        return float(self._n_spline(wl).item())

    def k_func(self, wavelength: float, *, extrapolate: str = "raise") -> float:
        """Interpolated extinction coefficient k at wavelength (μm).

        See :meth:`n_func` for the ``extrapolate`` policy.
        """
        wl = self._validate_range(wavelength, extrapolate)
        return float(self._k_spline(wl).item())

    def nk_func(self, wavelength: float, *, extrapolate: str = "raise") -> complex:
        """Interpolated complex refractive index n+ik at wavelength (μm).

        See :meth:`n_func` for the ``extrapolate`` policy.
        """
        wl = self._validate_range(wavelength, extrapolate)
        return complex(self._n_spline(wl).item(), self._k_spline(wl).item())

    def dn_dlambda(self, wavelength: float, *, extrapolate: str = "raise") -> float:
        """Derivative dn/dλ at a scalar wavelength (μm). Returns value in μm⁻¹."""
        wl = self._validate_range(wavelength, extrapolate)
        return float(self._dn_spline(wl).item())

    def group_index(self, wavelength: float, *, extrapolate: str = "raise") -> float:
        """Group index n_g = n - λ·(dn/dλ) at a scalar wavelength (μm). Dimensionless."""
        wl = self._validate_range(wavelength, extrapolate)
        n_val = float(self._n_spline(wl).item())
        return n_val - wl * float(self._dn_spline(wl).item())

    def group_index_array(self) -> NDArray:
        """Group index n_g across the full wavelength grid. Dimensionless."""
        wl_um = self.wl.as_um
        n_arr = np.asarray(self._n_spline(wl_um), dtype=float)
        dn_dl_arr = np.asarray(self._dn_spline(wl_um), dtype=float)
        return np.asarray(n_arr - wl_um * dn_dl_arr, dtype=float)

    def group_velocity(self, wavelength: float, *, extrapolate: str = "raise") -> float:
        """Group velocity v_g = c / n_g at a scalar wavelength (μm). Returns m/s.

        Warns if n_g approaches zero (division-by-zero guard).
        """
        wl = self._validate_range(wavelength, extrapolate)
        n_g = self.group_index(wl, extrapolate="allow")
        if abs(n_g) < 1e-10:
            warnings.warn(
                f"group_index ≈ 0 at {wavelength} μm — group_velocity will diverge",
                stacklevel=2,
            )
        return self._C / n_g

    def group_velocity_array(self) -> NDArray:
        """Group velocity v_g across the full wavelength grid. Returns m/s."""
        n_g_arr = self.group_index_array()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._C / n_g_arr

    @cached_property
    def _dn_spline(self) -> BSpline:
        """Cached derivative of the n-spline."""
        return self._n_spline.derivative()

    _C = 2.99792458e8  # speed of light in vacuum (m/s)

    def plot(self, include_k: bool = True):
        """Plot n (and optionally k) versus wavelength."""
        import matplotlib.pyplot as plt

        plt.plot(self.wl.as_um, self.n, label="n")
        if include_k:
            plt.plot(self.wl.as_um, self.k, label="k")

        plt.xlabel("wavelength [μm]")
        plt.ylabel("n, k" if include_k else "n")
        plt.legend()
        plt.show()

    @classmethod
    def from_sellmeier(
        cls,
        A0: float,
        A: list[float],
        B: list[float],
        wl_from_to_in_um: tuple[float, float],
        n_points=200,
    ) -> Self:
        """Construct from a Sellmeier equation: n² = A₀ + Σ Aᵢλ²/(λ² - Bᵢ).

        Note: ``B`` entries must be **squared** resonance wavelengths
        (Bᵢ = λ_res²) in μm², matching the convention in materials.db.
        """
        if len(A) != len(B):
            raise ValueError("Length of A and B should be same")
        else:
            wl = np.linspace(wl_from_to_in_um[0], wl_from_to_in_um[1], n_points)
            wls = WavelengthArray(wl, "um")
            wl_arr = np.array(wls.as_um)
            A_arr = np.array(A)
            B_arr = np.array(B)
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = A_arr * wl_arr[:, None] ** 2 / (wl_arr[:, None] ** 2 - B_arr)
                n_squared = A0 + terms.sum(axis=1)
            invalid = ~np.isfinite(n_squared) | (n_squared < 0)
            if np.any(invalid):
                bad = wl_arr[invalid]
                raise ValueError(
                    "Sellmeier sum is negative/undefined for some wavelengths "
                    f"(λ² approaches a resonance pole Bᵢ); offending range: "
                    f"{bad.min():.4g}–{bad.max():.4g} μm. Restrict "
                    "wl_from_to_in_um to the valid transparency window."
                )
            n = np.sqrt(n_squared)
            k = np.zeros(len(wls.value))  # type: ignore[arg-type]

        return cls(n=np.array(n), k=k, wl=wls)

    @classmethod
    def from_alt_sellmeier(
        cls,
        A0: float,
        A: list[float],
        B: list[float],
        wl_from_to_in_um: tuple[float, float],
        n_points=200,
    ) -> Self:
        """Construct from an alternative Sellmeier form: n² = A₀ + Σ Aᵢ/(λ² - Bᵢ²).

        Note: unlike :meth:`from_sellmeier`, ``B`` entries here are the
        **unsquared** resonance wavelengths in μm (they are squared internally).
        """
        if len(A) != len(B):
            raise ValueError("Length of A and B should be same")
        else:
            n = []
            wl = np.linspace(wl_from_to_in_um[0], wl_from_to_in_um[1], n_points)
            wls = WavelengthArray(wl, "um")
            for wl in wls.as_um:
                sum = 0.0
                for i in range(len(A)):
                    sum += A[i] / (wl**2 - B[i] ** 2)
                n.append(np.sqrt(A0 + sum))
            k = np.zeros(len(wls.value))  # type: ignore[arg-type]

        return cls(n=np.array(n), k=k, wl=wls)

    @classmethod
    def _resolve_canonical_name(cls, prefix: str, db: "RamanDatabase") -> str | None:
        """Resolve a (possibly lower-cased) material prefix to its canonical
        name, matching case-insensitively. Checks both ``raman_specs`` and
        ``nk_data`` tables. Returns None if no material matches."""
        # Check raman_specs first (canonical source)
        for name in db.list_materials():
            if name.lower() == prefix.lower():
                return name
        # Fall back to nk_data materials
        for name in db.list_nk_materials():
            if name.lower() == prefix.lower():
                return name
        return None

    @classmethod
    def _from_tabulated(cls, wl_um, n, k) -> Self:
        """Build a RefractiveIndex from tabulated (λ, n, k) arrays in μm."""
        wls = WavelengthArray(np.asarray(wl_um, dtype=float), "um")
        nk = np.asarray(n, dtype=float) + 1j * np.asarray(k, dtype=float)
        return cls.from_complex(nk, wls)

    @classmethod
    def from_material_database(
        cls,
        material: str,
        n_points: int = 200,
        axis: str | None = None,
        db: "RamanDatabase | None" = None,
    ) -> Self:
        """Build a RefractiveIndex from materials.db.

        Resolution order:

        1. If ``material`` is given as a ``material–author`` key (contains ``-``),
           load the matching **tabulated** n/k spectrum from ``nk_data``. A
           missing key raises ``ValueError`` (no silent Sellmeier fallback),
           so callers are steered to the dataset browser.
        2. Otherwise (no author requested) fall back to Sellmeier dispersion,
           preserving the original behavior.

        Parameters
        ----------
        material : canonical material name, or a ``material-author`` key.
        n_points : number of samples when interpolating a Sellmeier equation.
        axis : str | None — for birefringent crystals (e.g. LiNbO₃) the
            Sellmeier-table sub-row to load: ``"extraordinary"`` (or ``"e"``)
            and ``"ordinary"`` (or ``"o"``) select ``<material>_er`` /
            ``<material>_or`` rows (raises ``ValueError`` when the sub-row is
            not seeded). The no-axis canonical row of an axis-bearing material
            is the *extraordinary* index by convention (d33-active for x-cut
            LiNbO₃ χ⁽²⁾ work).
        db : optional existing ``RamanDatabase`` instance to reuse (mainly for
            tests and for callers that already hold a handle).

        Raises
        ------
        ValueError
            With an actionable message when the material is unknown, the axis
            is unknown or unavailable, or the database is missing/empty/corrupt.
        """
        from .core.data import MaterialsDatabase as RamanDatabase

        if not isinstance(material, str) or not material.strip():
            raise ValueError(
                "material name must be a non-empty string, e.g. 'Silica' or "
                f"'si-aspnes'; got {material!r}"
            )

        if db is None:
            db = RamanDatabase()

        try:
            available = db.list_materials()
        except sqlite3.Error as exc:
            raise ValueError(
                f"could not read the material database at {db.db_path}: {exc}. "
                "If the file is missing or corrupt, reinstall photonics-helper "
                "or regenerate it with `python seed_db.py` from a source "
                "checkout."
            ) from exc
        if not available:
            raise ValueError(
                f"the material database at {db.db_path} contains no materials. "
                "The bundled database ships with photonics-helper; if it is "
                "missing, reinstall the package, or run `python seed_db.py` "
                "from a source checkout to seed one."
            )

        # A full string that is itself a known material (e.g. "N-BK7", whose
        # name contains a hyphen) is treated as a canonical name, not a
        # material–author key.
        canonical_full = cls._resolve_canonical_name(material, db)
        if canonical_full is not None:
            # A plain canonical material name (e.g. "N-BK7", "Silica").
            pass
        elif "-" in material:
            # Longest-known-material-prefix match: try the full key first,
            # then progressively shorter prefixes. This handles author fields
            # that themselves contain hyphens (e.g. "si3n4-vogt-1-91" →
            # material "si3n4" + author "vogt-1-91").
            canonical = None
            # Build candidate prefixes from longest to shortest
            parts = material.split("-")
            for i in range(len(parts), 0, -1):
                candidate = "-".join(parts[:i])
                resolved = cls._resolve_canonical_name(candidate, db)
                if resolved is not None:
                    canonical = resolved
                    break
            if canonical is None:
                first_guess = parts[0]
                raise ValueError(
                    f"Unknown material in '{material}' "
                    f"(tried longest-known-material-prefix match; "
                    f"first-hyphen split would give material={first_guess!r}). "
                    "Known materials: "
                    f"{', '.join(db.list_materials())}"
                )
            wl, n_tab, k_tab = db.get_nk_by_source(
                cast(NKMaterial, canonical), material
            )
            if len(wl) > 0:
                return cls._from_tabulated(wl, n_tab, k_tab)
            raise ValueError(
                f"No tabulated n/k data for '{material}' in materials.db. "
                f"Available sources for '{canonical}': "
                f"{', '.join(db.list_nk_sources(cast(NKMaterial, canonical))) or 'none'}"
            )

        # No author requested (or unknown name): preserve legacy Sellmeier
        # fallback so existing callers keep working.
        if axis is not None:
            ax = axis.lower()
            if ax in ("extraordinary", "e", "er", "extra"):
                suffix = "_er"
            elif ax in ("ordinary", "o", "or", "ord"):
                suffix = "_or"
            else:
                raise ValueError(
                    f"Unknown axis {axis!r} (use 'extraordinary'/'ordinary')"
                )
            sellmeier = db.get_sellmeier(f"{material}{suffix}")
            if sellmeier is None:
                birefringent = [
                    name
                    for name in available
                    if db.get_sellmeier(f"{name}_or") is not None
                    or db.get_sellmeier(f"{name}_er") is not None
                ]
                raise ValueError(
                    f"No {ax} Sellmeier row '{material}{suffix}' in "
                    f"materials.db. {material!r} has no ordinary/extraordinary "
                    "rows; birefringent materials in the database are: "
                    f"{', '.join(birefringent) if birefringent else 'none'}."
                )
        else:
            sellmeier = db.get_sellmeier(cast(NKMaterial, material))
        if sellmeier is None:
            suggestions = difflib.get_close_matches(
                material, available, n=3, cutoff=0.5
            )
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            raise ValueError(
                f"No Sellmeier data for {material!r} in materials.db.{hint} "
                "The catalogue carries an entry only when a primary index "
                "source exists; a composition with no such source is absent "
                "rather than filled with an untraceable fit. "
                "Available materials: RamanDatabase().list_materials(); a "
                "specific tabulated dataset is loaded with the "
                "'material-author' key (e.g. 'si-aspnes')."
            )

        wl_range = (sellmeier["valid_from_um"], sellmeier["valid_to_um"])
        form = sellmeier["form"]
        if form == "standard":
            return cls.from_sellmeier(
                sellmeier["a0"],
                sellmeier["coefficients"],
                sellmeier["wavelengths"],
                wl_range,
                n_points=n_points,
            )
        elif form == "alt":
            return cls.from_alt_sellmeier(
                sellmeier["a0"],
                sellmeier["coefficients"],
                sellmeier["wavelengths"],
                wl_range,
                n_points=n_points,
            )
        raise ValueError(
            f"Unknown Sellmeier form {form!r} for {material} in materials.db"
        )

    def propagation_loss(self) -> NDArray:
        """Compute propagation loss (dB/m) from the extinction coefficient k.

        Uses intensity attenuation α(λ) = 4πk(λ)/λ, then converts to dB/m:
            loss = 10·log₁₀(e)·α ≈ 4.343·α
        """
        k_arr = np.asarray(self.k)
        if np.any(k_arr < 0):
            bad = self.wl.as_um[k_arr < 0]
            raise ValueError(
                f"k must be non-negative for loss calculation; found k < 0 "
                f"at wavelengths {bad.min():.4g}–{bad.max():.4g} μm"
            )
        if not np.any(k_arr):
            warnings.warn(
                "RefractiveIndex has no imaginary index values (k = 0); "
                "computed propagation loss will be zero.",
                stacklevel=2,
            )
        alpha = 4 * PI * self.k / self.wl.as_m  # 1/m (intensity attenuation)
        return np.asarray(10 * np.log10(math.e) * alpha, dtype=float)  # dB/m


# ─── Material catalogue ──────────────────────────────────────────────────────


@dataclass
class MaterialDataset:
    """One dataset available for a material.

    A material may have several: tabulated ``n``/``k`` spectra (one per
    literature source) and/or a Sellmeier equation.
    """

    material: str
    kind: Literal["tabulated", "sellmeier"]
    axis: Literal["extraordinary", "ordinary"] | None = None
    source: str | None = None
    source_key: str | None = None
    wl_min_um: float | None = None
    wl_max_um: float | None = None
    n_points: int | None = None
    doi: str | None = None
    citation: str | None = None
    license: str | None = None

    @property
    def wavelength_range_um(self) -> tuple[float, float] | None:
        """``(min, max)`` wavelength in µm, or ``None`` when unknown."""
        if self.wl_min_um is None or self.wl_max_um is None:
            return None
        return (self.wl_min_um, self.wl_max_um)


def material_catalog(name: str | None = None) -> list[MaterialDataset]:
    """List every dataset available in the bundled material database.

    Covers both tabulated ``n``/``k`` spectra and Sellmeier equations, so it is
    the single place to discover what material data the library ships.

    Parameters
    ----------
    name : optional case-insensitive substring filter on the material name
        (``"sil"`` matches ``Silica``; ``"sin"`` matches ``Si3N4``). ``None``
        returns everything.

    Returns
    -------
    list[MaterialDataset]
        One entry per tabulated dataset and per Sellmeier equation, sorted by
        material name then kind. Each entry carries the wavelength range, the
        source/citation, a DOI when the citation provides one, and the licence.

    Examples
    --------
    >>> [d.material for d in material_catalog("Silica")]
    ['Silica', 'Silica']  # a Sellmeier equation and (if seeded) spectra
    """
    from ._provenance import extract_doi
    from .core.data import MaterialsDatabase as RamanDatabase

    db = RamanDatabase()
    provenance = {rec["source_key"]: rec for rec in db.list_provenance()}
    needle = name.strip().lower() if name else None

    datasets: list[MaterialDataset] = []

    for summary in db.list_nk_dataset_summaries():
        record = provenance.get(summary["source"], {})
        citation = record.get("citation")
        datasets.append(
            MaterialDataset(
                material=summary["material"],
                kind="tabulated",
                source=summary["source"],
                source_key=summary["source"],
                wl_min_um=summary["wl_min_um"],
                wl_max_um=summary["wl_max_um"],
                n_points=summary["n_points"],
                doi=record.get("doi") or extract_doi(citation),
                citation=citation,
                license=record.get("license"),
            )
        )

    for entry in db.list_sellmeier_datasets():
        stored = entry["material"]
        material = stored
        axis: Literal["extraordinary", "ordinary"] | None = None
        if stored.endswith("_er"):
            material, axis = stored[:-3], "extraordinary"
        elif stored.endswith("_or"):
            material, axis = stored[:-3], "ordinary"
        datasets.append(
            MaterialDataset(
                material=material,
                kind="sellmeier",
                axis=axis,
                source=entry.get("source"),
                wl_min_um=entry.get("valid_from_um"),
                wl_max_um=entry.get("valid_to_um"),
                doi=extract_doi(entry.get("source")),
                citation=entry.get("source"),
                license=entry.get("license"),
            )
        )

    if needle:
        datasets = [d for d in datasets if needle in d.material.lower()]

    return sorted(datasets, key=lambda d: (d.material.lower(), d.kind, d.source or ""))


def print_material_catalog(name: str | None = None) -> None:
    """Print :func:`material_catalog` as a rich table.

    Parameters
    ----------
    name : optional case-insensitive substring filter on the material name.

    Examples
    --------
    >>> print_material_catalog("sil")   # doctest: +SKIP
    """
    from rich.console import Console
    from rich.table import Table

    rows = material_catalog(name)
    title = "Available material datasets"
    if name:
        title += f" matching {name!r}"

    table = Table(title=title, header_style="bold")
    table.add_column("Material", style="cyan", no_wrap=True)
    table.add_column("Type")
    table.add_column("Wavelength (\u00b5m)", justify="right")
    table.add_column("DOI")
    table.add_column("Licence")

    for dataset in rows:
        wl_range = dataset.wavelength_range_um
        wavelength = (
            f"{wl_range[0]:.3f}\u2013{wl_range[1]:.3f}" if wl_range else "\u2014"
        )
        table.add_row(
            dataset.material,
            f"{dataset.kind} ({dataset.axis})" if dataset.axis else dataset.kind,
            wavelength,
            dataset.doi or "\u2014",
            dataset.license or "\u2014",
        )

    console = Console()
    console.print(table)
    console.print(f"{len(rows)} dataset(s)")

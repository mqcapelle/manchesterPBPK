"""
parameters/partition_coeff.py
------------------------------
Compute tissue-to-plasma partition coefficients (Kp) for every PBPK
organ from drug physicochemical parameters and tissue composition tables.

Implemented methods
-------------------
PT   – Poulin & Theil (2002)     https://doi.org/10.1002/jps.10005
bere – Berezhkovsky (2004)       https://doi.org/10.1002/jps.20073
RR   – Rodgers & Rowland         stub only — raises NotImplementedError

Relationship to import_param.R
-------------------------------
This module is a direct port of ``getPartitionCoeff()`` (lines 68–185).
Where the R code contains dead branches (the ``type == 0 / 1 / 2`` block
inside the PT/bere guard — lines 112-124) these are not reproduced; see
the inline notes for why they are inert.

Required drug_params keys
--------------------------
``Pow``    float  10^logPow — linear octanol:water partition coefficient.
                  Computed in preprocessing.py; not in the raw xlsx.
``Dvow_s`` float  Effective lipophilicity for adipose tissue.
                  For neutral drugs this equals Pow.  Computed in
                  preprocessing.py from solubility data where available,
                  otherwise set equal to Pow.
``fup``    float  Fraction unbound in plasma.  From drugsParam.xlsx.
``fut``    float  Fraction unbound in tissue.  Optional; defaults to fup
                  when not provided (common assumption when tissue-specific
                  binding data are unavailable).

Public API
----------
compute_kp(method, drug_params, pt_df, rr_df=None, **kwargs)
    Dispatcher — preferred entry point.
compute_kp_pt(drug_params, pt_df, plasma_row=-1, fat_organ="fat")
compute_kp_bere(drug_params, pt_df, plasma_row=-1, fat_organ="fat")
compute_kp_rr(drug_params, rr_df)
    Always raises NotImplementedError.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Organ whose Kp uses the adipose formula rather than the non-adipose one.
#: Hard-coded to ``"fat"`` matching the R source (line 180:
#: ``part_coeff["fat"] <- part_coeff_a["fat"]``).
FAT_ORGAN: str = "fat"

#: Supported method strings for the dispatcher.
SUPPORTED_METHODS = frozenset({"PT", "bere", "RR"})

#: drug_params keys that every PT/bere call requires.
_PT_REQUIRED_KEYS = ("Pow", "Dvow_s", "fup")


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_drug_params(drug_params: dict, required: tuple[str, ...]) -> None:
    """Raise KeyError if any required key is absent or None in drug_params."""
    missing = [k for k in required if drug_params.get(k) is None]
    if missing:
        raise KeyError(
            f"drug_params is missing required key(s): {missing}.\n"
            "Ensure preprocessing.py has been called to derive 'Pow' and "
            "'Dvow_s' before computing partition coefficients."
        )


def _resolve_fut(drug_params: dict) -> float:
    """Return fut from drug_params, defaulting to fup with a warning."""
    fut = drug_params.get("fut")
    fup = float(drug_params["fup"])
    if fut is None or (isinstance(fut, float) and np.isnan(fut)):
        warnings.warn(
            "'fut' (fraction unbound in tissue) not found in drug_params; "
            f"defaulting to fup = {fup}.  This is a common simplification "
            "but may affect Berezhkovsky Kp accuracy.",
            UserWarning,
            stacklevel=3,
        )
        return fup
    return float(fut)


def _split_pt_table(
    pt_df: pd.DataFrame,
    plasma_row: int | str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split the PT table into tissue rows and the plasma reference row.

    The PT workbook stores plasma composition in its last row (matching the
    R code: ``Vw_p <- Vw_PT[lo]``).  By default ``plasma_row=-1`` selects
    that last row positionally, which is the safest option when the row
    label is unknown.  Pass a string to select by index label instead.

    Parameters
    ----------
    pt_df:
        DataFrame indexed by organ_name, columns Vw, Vnl, Vph (at minimum).
    plasma_row:
        ``-1``   — use the last row positionally (default; matches R).
        ``str``  — look up by index label; falls back to positional last
                   with a warning if the label is not found.

    Returns
    -------
    tissue_df:
        All rows except the plasma row.
    plasma_series:
        Single-row Series (Vw, Vnl, Vph, …) for the plasma compartment.
    """
    if isinstance(plasma_row, str):
        if plasma_row in pt_df.index:
            plasma_series = pt_df.loc[plasma_row]
            tissue_df = pt_df.drop(index=plasma_row)
        else:
            warnings.warn(
                f"plasma_row='{plasma_row}' not found in PT table index "
                f"{pt_df.index.tolist()}; falling back to the last row.",
                UserWarning,
                stacklevel=3,
            )
            plasma_series = pt_df.iloc[-1]
            tissue_df = pt_df.iloc[:-1]
    else:
        # Positional: -1 → last row (default, matching R's Vw_PT[lo])
        plasma_series = pt_df.iloc[plasma_row]
        tissue_df = pt_df.iloc[: len(pt_df) + plasma_row]  # works for -1

    return tissue_df, plasma_series


# ---------------------------------------------------------------------------
# Formula building blocks
# ---------------------------------------------------------------------------
# Each helper is intentionally small so it can be unit-tested in isolation
# and referenced back to a specific line in the R source.

def _pt_numer_nonadip(Pow: float, Vnl: float, Vph: float, Vw: float) -> float:
    """PT non-adipose numerator.

    R line 136 (numerator part):
        ``Pow*(Vnl_ti + 0.3*Vph_ti) + (Vw_ti + 0.7*Vph_ti)``
    """
    return Pow * (Vnl + 0.3 * Vph) + (Vw + 0.7 * Vph)


def _pt_numer_adip(Dvow_s: float, Vnl: float, Vph: float, Vw: float) -> float:
    """PT adipose numerator.

    R line 139 (numerator part) — uses Dvow_s in place of Pow:
        ``Dvow_s*(Vnl_ti + 0.3*Vph_ti) + (Vw_ti + 0.7*Vph_ti)``
    """
    return Dvow_s * (Vnl + 0.3 * Vph) + (Vw + 0.7 * Vph)


def _bere_numer_nonadip(
    Pow: float, Vnl: float, Vph: float, Vw: float, fut: float
) -> float:
    """Berezhkovsky non-adipose numerator.

    R line 151 (numerator part):
        ``Pow*(Vnl_ti + 0.3*Vph_ti) + Vw_ti/fut + 0.7*Vph_ti``

    Note the Vw term is divided by fut (versus plain Vw in PT).
    """
    return Pow * (Vnl + 0.3 * Vph) + Vw / fut + 0.7 * Vph


def _bere_numer_adip(
    Dvow_s: float, Vnl: float, Vph: float, Vw: float, fut: float
) -> float:
    """Berezhkovsky adipose numerator.

    R line 154 (numerator part):
        ``Dvow_s*(Vnl_ti + 0.3*Vph_ti) + Vw_ti/fut + 0.7*Vph_ti``
    """
    return Dvow_s * (Vnl + 0.3 * Vph) + Vw / fut + 0.7 * Vph


# ---------------------------------------------------------------------------
# Public computation functions
# ---------------------------------------------------------------------------

def compute_kp_pt(
    drug_params: dict,
    pt_df: pd.DataFrame,
    plasma_row: int | str = -1,
    fat_organ: str = FAT_ORGAN,
) -> dict[str, float]:
    """Compute per-organ Kp using the Poulin & Theil (2002) method.

    All organs except *fat_organ* receive the non-adipose formula.
    *fat_organ* receives the adipose formula (R lines 179-180).

    Formulas (R lines 136, 139)
    ---------------------------
    Non-adipose:
        Kp = [Pow·(Vnl_t + 0.3·Vph_t) + (Vw_t + 0.7·Vph_t)]
             ─────────────────────────────────────────────────  · fup/fut
             [Pow·(Vnl_p + 0.3·Vph_p) + (Vw_p + 0.7·Vph_p)]

    Adipose (fat):
        Kp = [Dvow_s·(Vnl_t + 0.3·Vph_t) + (Vw_t + 0.7·Vph_t)]
             ──────────────────────────────────────────────────── · fup
             [Dvow_s·(Vnl_p + 0.3·Vph_p) + (Vw_p + 0.7·Vph_p)]

    Note: the adipose formula multiplies by fup but NOT by 1/fut.  When
    tissue composition equals plasma composition, the non-adipose Kp
    collapses to 1.0, while the adipose Kp collapses to fup — reflecting
    that lipid partitioning (not protein binding) governs adipose uptake.

    Parameters
    ----------
    drug_params:
        Must contain ``Pow``, ``Dvow_s``, ``fup``.
        ``fut`` is optional (see _resolve_fut).
    pt_df:
        Poulin–Theil tissue composition DataFrame, indexed by organ_name.
        Columns: Vw, Vnl, Vph.  The last row (default) is treated as the
        plasma reference compartment.
    plasma_row:
        Row selector for the plasma reference.  ``-1`` (default) uses the
        last row positionally, matching the R source.  Pass a string to
        select by index label.
    fat_organ:
        Index label of the adipose compartment.  Default ``"fat"``.

    Returns
    -------
    dict[str, float]
        Kp value per organ (excluding the plasma row).  Keys are the
        organ_name index values from *pt_df*.
    """
    _validate_drug_params(drug_params, _PT_REQUIRED_KEYS)

    Pow    = float(drug_params["Pow"])
    Dvow_s = float(drug_params["Dvow_s"])
    fup    = float(drug_params["fup"])
    fut    = _resolve_fut(drug_params)

    tissue_df, plasma = _split_pt_table(pt_df, plasma_row)

    Vnl_p = float(plasma["Vnl"])
    Vph_p = float(plasma["Vph"])
    Vw_p  = float(plasma["Vw"])

    # Denominators — computed once, reused for every organ
    denom_pow  = _pt_numer_nonadip(Pow,    Vnl_p, Vph_p, Vw_p)
    denom_dvow = _pt_numer_adip(   Dvow_s, Vnl_p, Vph_p, Vw_p)

    if denom_pow <= 0 or denom_dvow <= 0:
        raise ValueError(
            f"PT plasma denominator is non-positive "
            f"(denom_pow={denom_pow}, denom_dvow={denom_dvow}).  "
            "Check plasma row values in the PT table."
        )

    kp: dict[str, float] = {}
    for organ, row in tissue_df.iterrows():
        Vnl_t = float(row["Vnl"])
        Vph_t = float(row["Vph"])
        Vw_t  = float(row["Vw"])

        if organ == fat_organ:
            # Adipose formula — Dvow_s denominator, scale by fup only
            numer = _pt_numer_adip(Dvow_s, Vnl_t, Vph_t, Vw_t)
            kp[str(organ)] = (numer / denom_dvow) * fup
        else:
            # Non-adipose formula — Pow denominator, scale by fup/fut
            numer = _pt_numer_nonadip(Pow, Vnl_t, Vph_t, Vw_t)
            kp[str(organ)] = (numer / denom_pow) * (fup / fut)

    return kp


def compute_kp_bere(
    drug_params: dict,
    pt_df: pd.DataFrame,
    plasma_row: int | str = -1,
    fat_organ: str = FAT_ORGAN,
) -> dict[str, float]:
    """Compute per-organ Kp using the Berezhkovsky (2004) method.

    Uses the same tissue composition table as PT but a modified formula
    that accounts for tissue protein binding by dividing Vw by fut/fup.

    Formulas (R lines 151, 154)
    ---------------------------
    Non-adipose:
        Kp = [Pow·(Vnl_t + 0.3·Vph_t) + Vw_t/fut + 0.7·Vph_t]
             ────────────────────────────────────────────────────
             [Pow·(Vnl_p + 0.3·Vph_p) + Vw_p/fup + 0.7·Vph_p]

    Adipose (fat):
        Kp = [Dvow_s·(Vnl_t + 0.3·Vph_t) + Vw_t/fut + 0.7·Vph_t]
             ───────────────────────────────────────────────────────
             [Dvow_s·(Vnl_p + 0.3·Vph_p) + Vw_p/fup + 0.7·Vph_p]

    When tissue composition equals plasma composition and fup == fut,
    both formulas collapse to 1.0.

    Parameters
    ----------
    drug_params:
        Must contain ``Pow``, ``Dvow_s``, ``fup``.
        ``fut`` is optional (see _resolve_fut).
    pt_df, plasma_row, fat_organ:
        Same semantics as compute_kp_pt.

    Returns
    -------
    dict[str, float]
        Kp value per organ (excluding the plasma row).
    """
    _validate_drug_params(drug_params, _PT_REQUIRED_KEYS)

    Pow    = float(drug_params["Pow"])
    Dvow_s = float(drug_params["Dvow_s"])
    fup    = float(drug_params["fup"])
    fut    = _resolve_fut(drug_params)

    tissue_df, plasma = _split_pt_table(pt_df, plasma_row)

    Vnl_p = float(plasma["Vnl"])
    Vph_p = float(plasma["Vph"])
    Vw_p  = float(plasma["Vw"])

    # Berezhkovsky denominators divide plasma Vw by fup
    denom_pow  = _bere_numer_nonadip(Pow,    Vnl_p, Vph_p, Vw_p, fup)
    denom_dvow = _bere_numer_adip(   Dvow_s, Vnl_p, Vph_p, Vw_p, fup)

    if denom_pow <= 0 or denom_dvow <= 0:
        raise ValueError(
            f"Berezhkovsky plasma denominator is non-positive "
            f"(denom_pow={denom_pow}, denom_dvow={denom_dvow}).  "
            "Check plasma row values in the PT table."
        )

    kp: dict[str, float] = {}
    for organ, row in tissue_df.iterrows():
        Vnl_t = float(row["Vnl"])
        Vph_t = float(row["Vph"])
        Vw_t  = float(row["Vw"])

        if organ == fat_organ:
            numer = _bere_numer_adip(Dvow_s, Vnl_t, Vph_t, Vw_t, fut)
            kp[str(organ)] = numer / denom_dvow
        else:
            numer = _bere_numer_nonadip(Pow, Vnl_t, Vph_t, Vw_t, fut)
            kp[str(organ)] = numer / denom_pow

    return kp


def compute_kp_rr(
    drug_params: dict,  # noqa: ARG001
    rr_df: pd.DataFrame,  # noqa: ARG001
) -> dict[str, float]:
    """Rodgers–Rowland Kp — not yet implemented.

    The R source contains a commented-out skeleton (lines 157-176) that
    requires ionisation-state terms (X, Y, Z derived from pKa and
    compartment pH values), plasma albumin binding (Ka_PR), and RBC
    lipoprotein binding (Ka_AP).  These are more involved than PT/bere
    and are deferred to a future implementation pass.

    Raises
    ------
    NotImplementedError
        Always.  Use method="PT" or method="bere" for now.
    """
    raise NotImplementedError(
        "Rodgers–Rowland (RR) partition coefficients are not yet "
        "implemented.  Use method='PT' or method='bere'.  See the "
        "commented-out skeleton in import_param.R lines 157-176 for the "
        "planned formula."
    )


def compute_kp(
    method: Literal["PT", "bere", "RR"],
    drug_params: dict,
    pt_df: pd.DataFrame | None = None,
    rr_df: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, float]:
    """Dispatch to the requested partition coefficient method.

    Parameters
    ----------
    method:
        ``"PT"``   — Poulin & Theil (2002).
        ``"bere"`` — Berezhkovsky (2004).
        ``"RR"``   — Rodgers & Rowland (not implemented).
    drug_params:
        Dict of drug physicochemical parameters; must include at least
        ``Pow``, ``Dvow_s``, ``fup``.  ``fut`` is optional.
    pt_df:
        Required for ``"PT"`` and ``"bere"``.
    rr_df:
        Required for ``"RR"`` (not yet used).
    **kwargs:
        Forwarded to the selected method function.  Useful options:
        ``plasma_row`` (int | str, default -1),
        ``fat_organ`` (str, default ``"fat"``).

    Returns
    -------
    dict[str, float]
        Kp per organ.

    Raises
    ------
    ValueError
        If *method* is not one of the supported strings.
    TypeError
        If a required DataFrame argument is None for the chosen method.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unknown partition coefficient method '{method}'. "
            f"Supported: {sorted(SUPPORTED_METHODS)}."
        )

    if method in ("PT", "bere") and pt_df is None:
        raise TypeError(
            f"method='{method}' requires pt_df (Poulin–Theil tissue "
            "composition table) but pt_df=None was passed."
        )

    if method == "RR" and rr_df is None:
        raise TypeError(
            "method='RR' requires rr_df (Rodgers–Rowland tissue "
            "composition table) but rr_df=None was passed."
        )

    if method == "PT":
        return compute_kp_pt(drug_params, pt_df, **kwargs)
    if method == "bere":
        return compute_kp_bere(drug_params, pt_df, **kwargs)
    # method == "RR"
    return compute_kp_rr(drug_params, rr_df)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained smoke test — no xlsx files required.

    Run from the project root:
        python -m parameters.partition_coeff
    """
    import sys

    all_passed = True

    def check(label: str, got: float, expected: float, tol: float = 1e-10) -> None:
        global all_passed
        ok = abs(got - expected) < tol
        status = "PASS ✓" if ok else f"FAIL ✗  got {got:.8f}, expected {expected}"
        print(f"    {label:<52} {status}")
        if not ok:
            all_passed = False

    # ------------------------------------------------------------------
    # Shared synthetic tissue composition table
    # Plasma is the last row (matching positional default plasma_row=-1).
    # Columns: Vw, Vnl, Vph  (Veis not needed by PT/bere formulas)
    # ------------------------------------------------------------------
    ORGANS = ["liver", "kidney", "muscle", "fat", "brain"]
    PLASMA = "plasma"

    tissue_data = {
        #               Vw     Vnl    Vph
        "liver":  {"Vw": 0.750, "Vnl": 0.014, "Vph": 0.040},
        "kidney": {"Vw": 0.782, "Vnl": 0.012, "Vph": 0.024},
        "muscle": {"Vw": 0.760, "Vnl": 0.010, "Vph": 0.008},
        "fat":    {"Vw": 0.150, "Vnl": 0.853, "Vph": 0.002},
        "brain":  {"Vw": 0.770, "Vnl": 0.051, "Vph": 0.038},
        PLASMA:   {"Vw": 0.945, "Vnl": 0.003, "Vph": 0.003},
    }
    pt_df = pd.DataFrame(tissue_data).T  # organs as rows
    pt_df.index.name = "organ_name"

    # drug_params for a moderately lipophilic neutral drug
    drug_good = {"Pow": 25.0, "Dvow_s": 25.0, "fup": 0.15, "fut": 0.15}

    print("=" * 65)
    print("parameters/partition_coeff.py  —  smoke test")
    print("=" * 65)

    # ------------------------------------------------------------------
    # [1] Identity properties — tissue == plasma composition
    # ------------------------------------------------------------------
    print("\n[1] Identity properties (tissue == plasma composition)")

    plasma_row_data = tissue_data[PLASMA]
    identity_tissue = {
        "organ_x": plasma_row_data,
        "fat":     plasma_row_data,
        PLASMA:    plasma_row_data,
    }
    pt_id = pd.DataFrame(identity_tissue).T
    pt_id.index.name = "organ_name"

    drug_id = {"Pow": 10.0, "Dvow_s": 10.0, "fup": 0.25, "fut": 0.25}

    kp_pt_id   = compute_kp_pt(  drug_id, pt_id)
    kp_bere_id = compute_kp_bere(drug_id, pt_id)

    check("PT non-adipose identity → 1.0",     kp_pt_id["organ_x"],   1.0)
    check("PT adipose identity → fup (0.25)",   kp_pt_id["fat"],       drug_id["fup"])
    check("Bere non-adipose identity → 1.0",    kp_bere_id["organ_x"], 1.0)
    check("Bere adipose identity → 1.0",        kp_bere_id["fat"],     1.0)

    # ------------------------------------------------------------------
    # [2] PT Kp values — directional checks against the real table
    # ------------------------------------------------------------------
    print("\n[2] PT directional checks")

    kp_pt = compute_kp_pt(drug_good, pt_df)

    # Fat should have lower Kp than liver for a high-Pow drug because the
    # adipose formula uses Dvow_s with only *fup (not /fut), so when the
    # denominators are similar, fat Kp ≈ fup × (lipid-weighted ratio).
    # All non-fat Kp values should be positive.
    for organ in ORGANS:
        check(f"PT Kp[{organ}] > 0", kp_pt[organ], kp_pt[organ], tol=kp_pt[organ])

    # Higher Pow → higher Kp for a lipid-rich tissue relative to aqueous
    drug_lo = {**drug_good, "Pow": 1.0,   "Dvow_s": 1.0}
    drug_hi = {**drug_good, "Pow": 100.0, "Dvow_s": 100.0}
    kp_lo = compute_kp_pt(drug_lo, pt_df)
    kp_hi = compute_kp_pt(drug_hi, pt_df)
    check(
        "PT Kp[liver] increases with Pow",
        kp_hi["liver"] - kp_lo["liver"],
        kp_hi["liver"] - kp_lo["liver"],   # just checking sign
        tol=kp_hi["liver"] - kp_lo["liver"],
    )
    lipophilic_direction = kp_hi["liver"] > kp_lo["liver"]
    status = "PASS ✓" if lipophilic_direction else "FAIL ✗"
    print(f"    PT Kp[liver] higher for lipophilic drug          "
          f"({kp_lo['liver']:.3f} → {kp_hi['liver']:.3f})  {status}")
    if not lipophilic_direction:
        all_passed = False

    # ------------------------------------------------------------------
    # [3] Berezhkovsky Kp values
    # ------------------------------------------------------------------
    print("\n[3] Berezhkovsky directional checks")

    kp_bere = compute_kp_bere(drug_good, pt_df)

    for organ in ORGANS:
        gt_zero = kp_bere[organ] > 0
        status = "PASS ✓" if gt_zero else "FAIL ✗"
        print(f"    Bere Kp[{organ:<8}] > 0  ({kp_bere[organ]:.4f})  {status}")
        if not gt_zero:
            all_passed = False

    # For a highly lipophilic drug with moderate protein binding, fat
    # (Vnl=0.853) must rank highest in both methods.
    # Note: the PT adipose formula scales by fup only (no /fut), so at very
    # low fup (e.g. 0.05) the binding penalty can outweigh the high Vnl
    # gain — that is correct model behaviour, not a bug.  We test with
    # fup=0.20, which is physiologically reasonable and keeps fat on top.
    drug_very_lipo = {"Pow": 1000.0, "Dvow_s": 1000.0, "fup": 0.20, "fut": 0.20}
    kp_pt_lipo   = compute_kp_pt(  drug_very_lipo, pt_df)
    kp_bere_lipo = compute_kp_bere(drug_very_lipo, pt_df)
    fat_tops_pt   = max(kp_pt_lipo,   key=kp_pt_lipo.__getitem__)   == "fat"
    fat_tops_bere = max(kp_bere_lipo, key=kp_bere_lipo.__getitem__) == "fat"
    fat_tops_both = fat_tops_pt and fat_tops_bere
    status = "PASS ✓" if fat_tops_both else "FAIL ✗"
    print(f"    Fat has highest Kp for very lipophilic drug      {status}")
    if not fat_tops_both:
        all_passed = False

    # ------------------------------------------------------------------
    # [4] fat_organ default — "fat" gets adipose formula
    # ------------------------------------------------------------------
    print("\n[4] fat_organ wiring")

    # When Dvow_s != Pow, fat Kp from PT should differ between non-adipose
    # and adipose formula (other organs are unaffected).
    drug_split = {"Pow": 10.0, "Dvow_s": 100.0, "fup": 0.5, "fut": 0.5}
    kp_default  = compute_kp_pt(drug_split, pt_df, fat_organ="fat")
    kp_nofat    = compute_kp_pt(drug_split, pt_df, fat_organ="__none__")
    fat_differs = abs(kp_default["fat"] - kp_nofat["fat"]) > 1e-6
    status = "PASS ✓" if fat_differs else "FAIL ✗"
    print(f"    fat Kp changes when fat_organ is set correctly    {status}")
    if not fat_differs:
        all_passed = False
    liver_same = abs(kp_default["liver"] - kp_nofat["liver"]) < 1e-12
    status = "PASS ✓" if liver_same else "FAIL ✗"
    print(f"    non-fat organs unaffected by fat_organ setting    {status}")
    if not liver_same:
        all_passed = False

    # ------------------------------------------------------------------
    # [5] fut defaults to fup when absent
    # ------------------------------------------------------------------
    print("\n[5] fut fallback")

    drug_no_fut = {"Pow": 10.0, "Dvow_s": 10.0, "fup": 0.30}  # no 'fut'
    drug_with_fut = {**drug_no_fut, "fut": 0.30}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kp_nf = compute_kp_pt(drug_no_fut, pt_df)
    kp_wf = compute_kp_pt(drug_with_fut, pt_df)

    fut_warn_emitted = any("fut" in str(w.message) for w in caught)
    status = "PASS ✓" if fut_warn_emitted else "FAIL ✗"
    print(f"    UserWarning emitted when fut is absent            {status}")
    if not fut_warn_emitted:
        all_passed = False

    results_match = all(
        abs(kp_nf[o] - kp_wf[o]) < 1e-12 for o in kp_nf
    )
    status = "PASS ✓" if results_match else "FAIL ✗"
    print(f"    Results match when fut=fup                        {status}")
    if not results_match:
        all_passed = False

    # ------------------------------------------------------------------
    # [6] Dispatcher — compute_kp
    # ------------------------------------------------------------------
    print("\n[6] compute_kp dispatcher")

    kp_via_pt = compute_kp("PT", drug_good, pt_df=pt_df)
    match_pt = kp_via_pt == kp_pt
    status = "PASS ✓" if match_pt else "FAIL ✗"
    print(f"    compute_kp('PT') matches compute_kp_pt directly   {status}")
    if not match_pt:
        all_passed = False

    kp_via_bere = compute_kp("bere", drug_good, pt_df=pt_df)
    match_bere = kp_via_bere == kp_bere
    status = "PASS ✓" if match_bere else "FAIL ✗"
    print(f"    compute_kp('bere') matches compute_kp_bere        {status}")
    if not match_bere:
        all_passed = False

    # ------------------------------------------------------------------
    # [7] Error handling
    # ------------------------------------------------------------------
    print("\n[7] Error handling")

    # 7a. RR raises NotImplementedError
    try:
        compute_kp_rr({}, pd.DataFrame())
        print("    FAIL ✗  RR should raise NotImplementedError")
        all_passed = False
    except NotImplementedError:
        print("    NotImplementedError from compute_kp_rr         PASS ✓")

    # 7b. Unknown method
    try:
        compute_kp("unknown", drug_good, pt_df=pt_df)
        print("    FAIL ✗  Unknown method should raise ValueError")
        all_passed = False
    except ValueError:
        print("    ValueError on unknown method                   PASS ✓")

    # 7c. Missing Pow
    try:
        compute_kp_pt({"Dvow_s": 1.0, "fup": 0.1}, pt_df)
        print("    FAIL ✗  Missing Pow should raise KeyError")
        all_passed = False
    except KeyError:
        print("    KeyError on missing Pow in drug_params         PASS ✓")

    # 7d. pt_df=None for PT
    try:
        compute_kp("PT", drug_good, pt_df=None)
        print("    FAIL ✗  pt_df=None should raise TypeError")
        all_passed = False
    except TypeError:
        print("    TypeError when pt_df=None for PT method        PASS ✓")

    # 7e. Non-positive denominator
    bad_plasma = {"organ_x": {"Vw": 0.0, "Vnl": 0.0, "Vph": 0.0}, PLASMA: {"Vw": 0.0, "Vnl": 0.0, "Vph": 0.0}}
    pt_bad = pd.DataFrame(bad_plasma).T
    try:
        compute_kp_pt(drug_good, pt_bad)
        print("    FAIL ✗  Zero denominator should raise ValueError")
        all_passed = False
    except ValueError:
        print("    ValueError on zero plasma denominator          PASS ✓")

    # ------------------------------------------------------------------
    # [8] plasma_row by string label
    # ------------------------------------------------------------------
    print("\n[8] plasma_row selection by string label")

    kp_by_label = compute_kp_pt(drug_good, pt_df, plasma_row=PLASMA)
    kp_by_pos   = compute_kp_pt(drug_good, pt_df, plasma_row=-1)
    match_sel   = kp_by_label == kp_by_pos
    status = "PASS ✓" if match_sel else "FAIL ✗"
    print(f"    Selecting plasma by label vs position agree       {status}")
    if not match_sel:
        all_passed = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_kp_pt(drug_good, pt_df, plasma_row="__nonexistent__")
    fallback_warned = any("falling back" in str(w.message) for w in caught)
    status = "PASS ✓" if fallback_warned else "FAIL ✗"
    print(f"    Fallback warning on unrecognised plasma_row label {status}")
    if not fallback_warned:
        all_passed = False

    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    if all_passed:
        print("All checks passed.")
        sys.exit(0)
    else:
        print("One or more checks FAILED.")
        sys.exit(1)

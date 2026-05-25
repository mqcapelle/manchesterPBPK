"""
parameters/preprocessing.py
-----------------------------
Derive computed quantities from raw loaded parameters, build ACAT/PBPK
compartment name lists, and assemble the single parameter dict consumed
by the ODE integrator and YAML serialiser.

This module is the Python equivalent of the two remaining blocks inside
``getPBPKParam()`` (import_param.R, lines 245–308) that are not covered
by loaders.py or partition_coeff.py:

    • Stokes–Einstein diffusivity calculation (R lines 252–256)
    • Hintz–Johnson diffusion layer thickness  (R lines 259–264)
    • ACAT compartment name list construction  (R lines 270–287)
    • PBPK compartment name list construction  (R lines 241–243)
    • Output-list assembly                     (R lines 289–306)

The ``reorganizeParam.rxode()`` function (R lines 317–338) is not ported.
That function existed solely to flatten R's named-list structure into a
flat named vector for RxODE's parameter interface.  In Python, parameters
are passed as a nested dict directly into the ODE function.

Public API
----------
compute_pow(logPow)                           -> float
compute_dvow_s(drug_params)                   -> float
compute_diffusivity(drug_params, phys_param)  -> float
compute_diffusion_layer_thickness(r_um)       -> float
build_acat_name_lists(acat_segments)          -> dict[str, list[str]]
build_pbpk_name_lists(organ_names)            -> dict[str, list[str]]
derive_drug_params(drug_params, phys_param)   -> dict
assemble_params(drug, physiology, dosing,
                kp, solver_cfg, ...)          -> dict
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from typing import Literal

import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Hintz–Johnson cap on the diffusion layer thickness [µm].
#: R line 261: ``if(param_drug["r"]>30){ ht <- 30 }``
_HT_MAX_UM: float = 30.0

#: PBPK sink compartment names appended after the organ list.
#: R lines 242–243: ``comp_PBPK_names <- c(comp_PBPK_names, "sink_CLh", "sink_CLr")``
_PBPK_SINKS: list[str] = ["sink_CLh", "sink_CLr"]

#: ACAT sink compartment names appended at the end of the full ACAT list.
#: R line 287: ``c(..., "sink_s", "sink_d")``
_ACAT_SINKS: list[str] = ["sink_s", "sink_d"]

#: drug_params keys that derive_drug_params requires from the raw loader dict.
_REQUIRED_DRUG_KEYS: tuple[str, ...] = ("mw", "rho", "r", "fup", "logPow")

#: physical_param keys that compute_diffusivity requires.
_REQUIRED_PHYS_KEYS: tuple[str, ...] = ("kb", "avogadro_num", "eta_w", "temp")


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def compute_pow(logPow: float) -> float:
    """Convert log₁₀ octanol–water partition coefficient to linear scale.

    Parameters
    ----------
    logPow:
        Decimal logarithm of the octanol–water partition coefficient, as
        stored in ``drugsParam.xlsx`` column ``logPow``.

    Returns
    -------
    float
        ``Pow = 10 ** logPow`` — the linear partition coefficient used
        directly in the Poulin–Theil and Berezhkovsky Kp formulae.
    """
    return 10.0 ** logPow


def compute_dvow_s(drug_params: dict) -> float:
    """Effective lipophilicity for adipose tissue in the PT/bere Kp formula.

    In the R source, ``Dvow_s`` is supplied externally by the calling
    script (which is not provided in the uploaded files).  Based on the
    Poulin & Theil (2002) paper, for *neutral* drugs ``Dvow_s = Pow``
    (the same octanol–water partition coefficient used for non-adipose
    tissues).  For ionised compounds, the true ``Dvow_s`` should reflect
    the effective lipophilicity at physiological pH, but the formula for
    this is not shown in the original code.

    This function therefore computes ``Dvow_s = Pow`` for all drug types
    and emits a ``UserWarning`` for ionised drugs so the simplification is
    visible.  If a more accurate value is available it can be injected
    directly into ``drug_params["Dvow_s"]`` before calling
    ``derive_drug_params``; that value is then preserved unchanged.

    Parameters
    ----------
    drug_params:
        Must contain ``logPow`` and ``type_code`` (0 = neutral, 1 = acid,
        2 = base).

    Returns
    -------
    float
        ``Dvow_s`` to be stored in the derived drug params dict.
    """
    Pow        = compute_pow(float(drug_params["logPow"]))
    type_code  = int(drug_params.get("type_code", 0))
    drug_name  = drug_params.get("name", "<unknown>")

    if type_code != 0:
        type_str = {1: "acid", 2: "base"}.get(type_code, f"type_code={type_code}")
        warnings.warn(
            f"Drug '{drug_name}' is an {type_str} (type_code={type_code}).  "
            "Dvow_s (effective adipose lipophilicity) is approximated as "
            "Pow = 10^logPow.  For ionised drugs the true Dvow_s should "
            "account for pH-dependent ionisation; override "
            "drug_params['Dvow_s'] before calling derive_drug_params() "
            "if a more accurate value is available.",
            UserWarning,
            stacklevel=2,
        )

    return Pow


def compute_diffusivity(
    drug_params: dict,
    physical_param: dict,
) -> float:
    """Aqueous diffusion coefficient via the Stokes–Einstein equation.

    Ports R lines 252–256 from ``getPBPKParam()``::

        Rh   <- ( (3*mw)/(4*pi*an*rho) )^(1/3) * 10^-1   # [m]
        Diff <- (kb*temp/(6*pi*eta_w*Rh)) * 10^4 * 60*60  # [cm²/h]

    Unit note
    ---------
    With ``mw`` [g/mol], ``an`` [mol⁻¹], and ``rho`` [mg/cm³] the bracket
    evaluates in implicit units of 10³ cm³.  Taking the cube-root gives
    units of ``10 cm = 0.1 m``, so the ``×10⁻¹`` factor in the R source
    is exactly the conversion to metres, not an empirical correction.
    Verified numerically: Midazolam-like inputs yield Diff ≈ 0.027 cm²/h,
    consistent with published diffusion coefficients for small-molecule
    drugs in water at 37 °C.

    Parameters
    ----------
    drug_params:
        Must contain ``mw`` [g/mol] and ``rho`` [mg/cm³].
    physical_param:
        Must contain ``kb`` [J/K], ``avogadro_num`` [mol⁻¹],
        ``eta_w`` [Pa·s], ``temp`` [K].

    Returns
    -------
    float
        Diffusion coefficient ``Diff`` in [cm²/h].

    Raises
    ------
    ValueError
        If ``rho`` is zero or negative (would cause division by zero or a
        negative hydrodynamic radius).
    """
    mw   = float(drug_params["mw"])
    rho  = float(drug_params["rho"])

    if rho <= 0:
        raise ValueError(
            f"Drug density rho must be positive; got rho={rho} mg/cm³."
        )

    kb  = float(physical_param["kb"])
    an  = float(physical_param["avogadro_num"])
    eta = float(physical_param["eta_w"])
    T   = float(physical_param["temp"])

    # Hydrodynamic radius [m] — R line 255
    # The bracket (g/mol)/(mol⁻¹·mg/cm³) evaluates in 10³ cm³;
    # cube-root gives 10 cm = 10⁻¹ m, hence the ×10⁻¹ factor.
    Rh = ((3.0 * mw) / (4.0 * math.pi * an * rho)) ** (1.0 / 3.0) * 1e-1

    # Diffusion coefficient [m²/s] → [cm²/h] — R line 256
    # ×10⁴ converts m² → cm²; ×3600 converts s⁻¹ → h⁻¹
    Diff = (kb * T / (6.0 * math.pi * eta * Rh)) * 1e4 * 3600.0

    return Diff


def compute_diffusion_layer_thickness(r_um: float) -> float:
    """Effective hydrodynamic diffusion layer thickness (Hintz–Johnson model).

    Ports R lines 259–264::

        if(param_drug["r"] > 30){ ht <- 30 } else { ht <- param_drug["r"] }

    The thickness equals the particle radius up to a cap of 30 µm.
    For particles larger than 30 µm, dissolution is surface-area limited
    and the layer thickness saturates at 30 µm.

    Parameters
    ----------
    r_um:
        Drug particle radius [µm].

    Returns
    -------
    float
        ``ht`` in [µm].
    """
    return min(float(r_um), _HT_MAX_UM)


# ---------------------------------------------------------------------------
# Compartment name list builders
# ---------------------------------------------------------------------------

def build_acat_name_lists(acat_segments: list[str]) -> dict[str, list[str]]:
    """Generate all ACAT compartment name variants from base segment names.

    Ports the name-construction loop in ``getPBPKParam()`` (R lines
    270–287).  Each base segment name is expanded into up to five
    suffixed variants; the stomach segment has no enterocyte compartment
    so the ``_e`` / ``_ea`` / ``_ec`` lists start from the second segment.

    R source (condensed)::

        comp_ACAT_names_s[i]    <- paste(name, "s",  sep="_")  # all segs
        comp_ACAT_names_d[i]    <- paste(name, "d",  sep="_")  # all segs
        comp_ACAT_names_e[i-1]  <- paste(name, "e",  sep="_")  # segs 2..n
        comp_ACAT_names_ea[i-1] <- paste(name, "ea", sep="_")  # segs 2..n
        comp_ACAT_names_ec[i-1] <- paste(name, "ec", sep="_")  # segs 2..n
        comp_ACAT_names <- c(s, d, e, ea, ec, "sink_s", "sink_d")

    Parameters
    ----------
    acat_segments:
        Ordered GI segment names from the ACAT sheet index, e.g.::

            ["stomach", "duodenum", "jejunum1", "jejunum2",
             "ileum1", "ileum2", "ileum3"]

    Returns
    -------
    dict with keys:

    ``"solid"``        list[str] — all segments with ``_s`` suffix (7)
    ``"dissolved"``    list[str] — all segments with ``_d`` suffix (7)
    ``"enterocytes"``  list[str] — segments[1:] with ``_e`` suffix (6)
    ``"absorbed"``     list[str] — segments[1:] with ``_ea`` suffix (6)
    ``"cleared"``      list[str] — segments[1:] with ``_ec`` suffix (6)
    ``"sinks"``        list[str] — ``["sink_s", "sink_d"]``
    ``"all"``          list[str] — concatenation of all of the above (34)

    Raises
    ------
    ValueError
        If ``acat_segments`` is empty or has fewer than 2 entries (need at
        least one intestinal segment beyond the stomach).
    """
    if len(acat_segments) < 2:
        raise ValueError(
            f"acat_segments must contain at least 2 entries (stomach + one "
            f"intestinal segment); got {acat_segments!r}."
        )

    intestinal = acat_segments[1:]   # skip stomach — no enterocytes there

    solid       = [f"{s}_s"  for s in acat_segments]
    dissolved   = [f"{s}_d"  for s in acat_segments]
    enterocytes = [f"{s}_e"  for s in intestinal]
    absorbed    = [f"{s}_ea" for s in intestinal]
    cleared     = [f"{s}_ec" for s in intestinal]
    sinks       = list(_ACAT_SINKS)

    all_acat = solid + dissolved + enterocytes + absorbed + cleared + sinks

    return {
        "solid":       solid,
        "dissolved":   dissolved,
        "enterocytes": enterocytes,
        "absorbed":    absorbed,
        "cleared":     cleared,
        "sinks":       sinks,
        "all":         all_acat,
    }


def build_pbpk_name_lists(organ_names: list[str]) -> dict[str, list[str]]:
    """Build PBPK organ and sink compartment name lists.

    Ports R lines 241–243::

        comp_PBPK_names <- names(organ_v)
        comp_PBPK_names <- c(comp_PBPK_names, "sink_CLh", "sink_CLr")

    Parameters
    ----------
    organ_names:
        Ordered list of PBPK organ compartment names, taken from the
        ``organ_name`` index of the physiology ``organs`` DataFrame.
        The order must match the xlsx row order (lungs … venous_blood).

    Returns
    -------
    dict with keys:

    ``"organs"``  list[str] — organ names as loaded (15 for standard human)
    ``"sinks"``   list[str] — ``["sink_CLh", "sink_CLr"]``
    ``"all"``     list[str] — organs + sinks (17)
    """
    sinks = list(_PBPK_SINKS)
    return {
        "organs": list(organ_names),
        "sinks":  sinks,
        "all":    list(organ_names) + sinks,
    }


# ---------------------------------------------------------------------------
# Main derivation function
# ---------------------------------------------------------------------------

def derive_drug_params(
    drug_params: dict,
    physical_param: dict,
) -> dict:
    """Add computed quantities to the raw drug parameter dict.

    Performs the derivations scattered through ``getPBPKParam()`` that
    operate solely on drug physicochemical inputs:

    ==========  =========  ============================================
    Key added   Unit       Source
    ==========  =========  ============================================
    ``Pow``     —          ``10 ** logPow``
    ``Dvow_s``  —          Effective adipose lipophilicity (≈ Pow here)
    ``Diff``    cm²/h      Stokes–Einstein diffusivity
    ``ht``      µm         Hintz–Johnson diffusion layer thickness
    ==========  =========  ============================================

    If ``Dvow_s`` already exists in ``drug_params`` (i.e. a more accurate
    value was injected upstream) it is preserved and not overwritten.
    Likewise ``Pow``, ``Diff``, and ``ht`` are not recomputed if already
    present — pass a fresh copy from the loader to force recomputation.

    Parameters
    ----------
    drug_params:
        Dict from ``loaders.load_drug_params()`` (or a copy thereof).
        Required keys: ``mw``, ``rho``, ``r``, ``fup``, ``logPow``.
        Optional keys: ``type_code`` (int), ``name`` (str).
    physical_param:
        Dict from ``physiology["physical_param"]`` as returned by
        ``loaders.load_physiology()``.
        Required keys: ``kb``, ``avogadro_num``, ``eta_w``, ``temp``.

    Returns
    -------
    dict
        A shallow copy of ``drug_params`` augmented with the four derived
        keys listed above.  The original ``drug_params`` is not mutated.

    Raises
    ------
    KeyError
        If any required key is absent from ``drug_params`` or
        ``physical_param``.
    ValueError
        If ``rho`` ≤ 0 or ``r`` < 0.
    """
    # ---- validate inputs ---------------------------------------------------
    missing_drug  = [k for k in _REQUIRED_DRUG_KEYS  if drug_params.get(k) is None]
    missing_phys  = [k for k in _REQUIRED_PHYS_KEYS  if physical_param.get(k) is None]
    if missing_drug:
        raise KeyError(
            f"drug_params is missing required key(s) for preprocessing: "
            f"{missing_drug}."
        )
    if missing_phys:
        raise KeyError(
            f"physical_param is missing required key(s): {missing_phys}.  "
            "Ensure load_physiology() was called and its 'physical_param' "
            "sub-dict is passed here."
        )
    if float(drug_params["r"]) < 0:
        raise ValueError(
            f"Particle radius r must be non-negative; got {drug_params['r']} µm."
        )

    # ---- build derived dict (shallow copy — do not mutate input) -----------
    derived = dict(drug_params)

    if "Pow" not in derived or derived["Pow"] is None:
        derived["Pow"] = compute_pow(float(derived["logPow"]))

    if "Dvow_s" not in derived or derived["Dvow_s"] is None:
        derived["Dvow_s"] = compute_dvow_s(derived)

    if "Diff" not in derived or derived["Diff"] is None:
        derived["Diff"] = compute_diffusivity(derived, physical_param)

    if "ht" not in derived or derived["ht"] is None:
        derived["ht"] = compute_diffusion_layer_thickness(float(derived["r"]))

    return derived


# ---------------------------------------------------------------------------
# Parameter assembly
# ---------------------------------------------------------------------------

def assemble_params(
    drug: dict,
    physiology: dict,
    dosing: dict,
    kp: dict[str, float],
    solver_cfg: dict,
    partition_method: Literal["PT", "bere", "RR"] = "PT",
    layer: int = 1,
) -> dict:
    """Merge all sub-dicts into the single parameter bundle for ODE + YAML.

    This is the Python replacement for the ``output_list`` construction in
    ``getPBPKParam()`` (R lines 289–306).  It does *not* flatten the nested
    structure (that was ``reorganizeParam.rxode()``'s job, which is not
    needed in Python).

    In addition to mirroring the R output list, this function:

    * Computes ``organ_weight_kg`` (= volume × density) and adds it as a
      column to a copy of the organs DataFrame — matching R's ``organ_w``
      (line 221).
    * Builds the full compartment name dicts (PBPK + ACAT) from the loaded
      index names, so the ODE and state-vector index can reference them.

    Parameters
    ----------
    drug:
        Output of ``derive_drug_params()`` — raw drug fields plus ``Pow``,
        ``Dvow_s``, ``Diff``, ``ht``.
    physiology:
        Output of ``loaders.load_physiology()`` — contains ``"general"``,
        ``"organs"``, ``"acat"``, ``"partition_coeff_PT"``,
        ``"partition_coeff_RR"``, ``"physical_param"``, ``"sex"``.
    dosing:
        Dict with keys ``dose`` [mg], ``route`` (``"PO"`` or ``"IV"``),
        ``inf_dur`` (float or None), ``t_start`` [h], ``schedule_id``.
    kp:
        Dict mapping organ name → Kp value, from ``partition_coeff.compute_kp()``.
    solver_cfg:
        Dict with keys ``t_span`` ([t0, t_end] in h), ``t_eval`` (list or
        None), ``method`` (str, e.g. ``"LSODA"``), ``rtol``, ``atol``.
    partition_method:
        String label stored in the YAML and used by the ODE for reference.
    layer:
        Pipeline layer (1 = reproduction, 2 = sensitivity, 3 = population).
        Stored in the ``meta`` sub-dict.

    Returns
    -------
    dict with top-level keys:

    ``"meta"``              dict — layer, run provenance (no run_id yet).
    ``"drug"``              dict — all drug fields including derived ones.
    ``"dosing"``            dict — dosing schedule.
    ``"physiology"``        dict — all physiology sub-tables plus
                            ``"partition_method"`` and ``"organs"`` augmented
                            with ``weight_kg`` column.
    ``"kp"``                dict[str, float] — Kp per organ.
    ``"compartment_names"`` dict — PBPK and ACAT name lists (see below).
    ``"solver"``            dict — integrator settings.

    ``compartment_names`` sub-keys
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ``"pbpk"``   dict — ``"organs"``, ``"sinks"``, ``"all"`` (17 entries)
    ``"acat"``   dict — ``"solid"``, ``"dissolved"``, ``"enterocytes"``,
                        ``"absorbed"``, ``"cleared"``, ``"sinks"``, ``"all"``
    ``"all"``    list[str] — every state variable in ODE order (51 entries
                             for standard human + 7-segment ACAT)

    Raises
    ------
    KeyError
        If required dosing or solver keys are absent.
    ValueError
        If ``partition_method`` is not one of ``"PT"``, ``"bere"``, ``"RR"``.
    """
    if partition_method not in ("PT", "bere", "RR"):
        raise ValueError(
            f"partition_method must be 'PT', 'bere', or 'RR'; "
            f"got '{partition_method}'."
        )

    _require_keys(dosing,      ["dose", "route", "t_start", "schedule_id"],
                  label="dosing")
    _require_keys(solver_cfg,  ["t_span", "method", "rtol", "atol"],
                  label="solver_cfg")

    # ---- organs: add weight_kg derived column (R line 221: organ_w = organ_v*organ_d)
    organs_aug = physiology["organs"].copy()
    organs_aug["weight_kg"] = organs_aug["volume"] * organs_aug["density"]

    # ---- compartment name lists -------------------------------------------
    organ_names   = organs_aug.index.tolist()
    acat_segments = physiology["acat"].index.tolist()

    pbpk_names = build_pbpk_name_lists(organ_names)
    acat_names = build_acat_name_lists(acat_segments)

    # Full state-vector order: PBPK organs, PBPK sinks, then ACAT states
    all_state_names = pbpk_names["all"] + acat_names["all"]

    compartment_names = {
        "pbpk": pbpk_names,
        "acat": acat_names,
        "all":  all_state_names,
    }

    # ---- physiology sub-dict with augmented organs and partition_method ---
    physiology_out = dict(physiology)           # shallow copy of top-level keys
    physiology_out["organs"]           = organs_aug
    physiology_out["partition_method"] = partition_method

    return {
        "meta": {
            "layer": layer,
        },
        "drug":              dict(drug),
        "dosing":            dict(dosing),
        "physiology":        physiology_out,
        "kp":                dict(kp),
        "compartment_names": compartment_names,
        "solver":            dict(solver_cfg),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require_keys(d: dict, keys: list[str], label: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise KeyError(
            f"'{label}' dict is missing required key(s): {missing}."
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained smoke test — no xlsx files required.

    Run from the project root:
        python -m parameters.preprocessing
    """
    import sys
    import warnings as _warnings

    all_passed = True

    def _check(label: str, condition: bool, detail: str = "") -> None:
        global all_passed
        status = "PASS ✓" if condition else f"FAIL ✗  {detail}"
        print(f"    {label:<56} {status}")
        if not condition:
            all_passed = False

    # ---- shared fixtures ---------------------------------------------------
    PHYS = {
        "kb":           1.3807e-23,
        "avogadro_num": 6.0221e23,
        "eta_w":        6.85e-4,
        "temp":         310.15,
    }

    DRUG_BASE = {
        "name":      "TestDrug",
        "mw":        325.77,    # g/mol  — Midazolam-like
        "rho":       1460.0,    # mg/cm³
        "r":         25.0,      # µm
        "logPow":    3.89,
        "fup":       0.03,
        "BP":        0.60,
        "type":      "base",
        "type_code": 2,
        "pKa":       6.15,
        "Csint":     50.0,
        "Clh":       24.0,
        "Clr":       0.0,
        "Clent":     0.0,
        "Peff":      3.0,
    }

    ACAT_SEGS = [
        "stomach", "duodenum", "jejunum1", "jejunum2",
        "ileum1", "ileum2", "ileum3",
    ]
    ORGANS = [
        "lungs", "brain", "heart", "kidneys", "bone", "muscle",
        "stomach", "spleen", "liver", "gut", "pancreas", "skin",
        "fat", "arterial_blood", "venous_blood",
    ]

    print("=" * 68)
    print("parameters/preprocessing.py  —  smoke test")
    print("=" * 68)

    # ------------------------------------------------------------------
    # [1] compute_pow
    # ------------------------------------------------------------------
    print("\n[1] compute_pow")
    _check("10^0 = 1",        abs(compute_pow(0.0) - 1.0) < 1e-12)
    _check("10^1 = 10",       abs(compute_pow(1.0) - 10.0) < 1e-12)
    _check("10^(-1) = 0.1",   abs(compute_pow(-1.0) - 0.1) < 1e-12)
    _check("monotone: 1 < 2", compute_pow(1.0) < compute_pow(2.0))

    # ------------------------------------------------------------------
    # [2] compute_dvow_s
    # ------------------------------------------------------------------
    print("\n[2] compute_dvow_s")

    neutral = {**DRUG_BASE, "type": "neutral", "type_code": 0}
    with _warnings.catch_warnings(record=True) as w_neu:
        _warnings.simplefilter("always")
        dvow_neutral = compute_dvow_s(neutral)
    _check("Neutral: Dvow_s == Pow",
           abs(dvow_neutral - compute_pow(DRUG_BASE["logPow"])) < 1e-12)
    _check("Neutral: no warning emitted", len(w_neu) == 0,
           f"got {[str(x.message) for x in w_neu]}")

    with _warnings.catch_warnings(record=True) as w_base:
        _warnings.simplefilter("always")
        dvow_base = compute_dvow_s(DRUG_BASE)   # type_code=2 (base)
    _check("Base: Dvow_s == Pow",
           abs(dvow_base - compute_pow(DRUG_BASE["logPow"])) < 1e-12)
    warn_text = str(w_base[0].message) if w_base else ""
    _check("Base: UserWarning emitted about ionised approximation",
           len(w_base) >= 1 and "ionis" in warn_text.lower(),
           f"warning text: '{warn_text}'")

    # ------------------------------------------------------------------
    # [3] compute_diffusivity
    # ------------------------------------------------------------------
    print("\n[3] compute_diffusivity")

    Diff_mid = compute_diffusivity(DRUG_BASE, PHYS)
    _check(f"Diff in expected range (0.005–0.5 cm²/h)",
           0.005 < Diff_mid < 0.5,
           f"got {Diff_mid:.4f} cm²/h")

    # Higher mw → larger Rh → smaller Diff
    heavy = {**DRUG_BASE, "mw": 1000.0}
    light = {**DRUG_BASE, "mw":  100.0}
    _check("Higher mw → smaller Diff",
           compute_diffusivity(heavy, PHYS) < compute_diffusivity(light, PHYS))

    # Higher rho → smaller Rh → larger Diff
    dense  = {**DRUG_BASE, "rho": 2000.0}
    sparse = {**DRUG_BASE, "rho":  500.0}
    _check("Higher rho → larger Diff",
           compute_diffusivity(dense, PHYS) > compute_diffusivity(sparse, PHYS))

    try:
        compute_diffusivity({**DRUG_BASE, "rho": 0.0}, PHYS)
        _check("rho=0 raises ValueError", False, "no exception raised")
    except ValueError:
        _check("rho=0 raises ValueError", True)

    # ------------------------------------------------------------------
    # [4] compute_diffusion_layer_thickness  (Hintz–Johnson)
    # ------------------------------------------------------------------
    print("\n[4] compute_diffusion_layer_thickness  (Hintz–Johnson)")

    for r, expected in [(10.0, 10.0), (30.0, 30.0), (30.001, 30.0), (100.0, 30.0)]:
        ht = compute_diffusion_layer_thickness(r)
        _check(f"r={r} µm → ht={expected} µm",
               abs(ht - expected) < 1e-9,
               f"got {ht}")

    # ------------------------------------------------------------------
    # [5] build_acat_name_lists
    # ------------------------------------------------------------------
    print("\n[5] build_acat_name_lists")

    names = build_acat_name_lists(ACAT_SEGS)

    _check("solid has 7 entries",          len(names["solid"])       == 7)
    _check("dissolved has 7 entries",      len(names["dissolved"])   == 7)
    _check("enterocytes has 6 entries",    len(names["enterocytes"]) == 6)
    _check("absorbed has 6 entries",       len(names["absorbed"])    == 6)
    _check("cleared has 6 entries",        len(names["cleared"])     == 6)
    _check("sinks has 2 entries",          len(names["sinks"])       == 2)
    _check("all has 34 entries",           len(names["all"])         == 34,
           f"got {len(names['all'])}")

    # stomach appears in solid/dissolved but NOT in enterocytes/absorbed/cleared
    _check("stomach_s in solid",                 "stomach_s"   in names["solid"])
    _check("stomach_d in dissolved",             "stomach_d"   in names["dissolved"])
    _check("stomach_e NOT in enterocytes",       "stomach_e"   not in names["enterocytes"])
    _check("stomach_ea NOT in absorbed",         "stomach_ea"  not in names["absorbed"])
    _check("duodenum_e IS in enterocytes",       "duodenum_e"  in names["enterocytes"])
    _check("ileum3_ec IS in cleared",            "ileum3_ec"   in names["cleared"])
    _check("sink_s in sinks",                    "sink_s"      in names["sinks"])

    # ordering: solid then dissolved then enterocytes then absorbed then cleared then sinks
    all_names = names["all"]
    _check("all starts with stomach_s",          all_names[0]  == "stomach_s")
    _check("all ends with sink_d",               all_names[-1] == "sink_d")

    try:
        build_acat_name_lists(["stomach"])   # only 1 segment → should raise
        _check("Fewer than 2 segments raises ValueError", False, "no exception")
    except ValueError:
        _check("Fewer than 2 segments raises ValueError", True)

    # ------------------------------------------------------------------
    # [6] build_pbpk_name_lists
    # ------------------------------------------------------------------
    print("\n[6] build_pbpk_name_lists")

    pbpk = build_pbpk_name_lists(ORGANS)

    _check("organs has 15 entries",   len(pbpk["organs"]) == 15)
    _check("sinks has 2 entries",     len(pbpk["sinks"])  == 2)
    _check("all has 17 entries",      len(pbpk["all"])    == 17)
    _check("lungs is first organ",    pbpk["organs"][0]   == "lungs")
    _check("sink_CLr in sinks",       "sink_CLr"          in pbpk["sinks"])
    _check("all ends with sink_CLr",  pbpk["all"][-1]     == "sink_CLr")

    # ------------------------------------------------------------------
    # [7] derive_drug_params
    # ------------------------------------------------------------------
    print("\n[7] derive_drug_params")

    derived = derive_drug_params(DRUG_BASE, PHYS)

    for key in ("Pow", "Dvow_s", "Diff", "ht"):
        _check(f"key '{key}' present after derivation",  key in derived)

    _check("Pow == 10^logPow",
           abs(derived["Pow"] - 10**DRUG_BASE["logPow"]) < 1e-9)
    _check("ht == min(r=25, 30) == 25",
           abs(derived["ht"] - 25.0) < 1e-9)
    _check("Diff is positive",
           derived["Diff"] > 0)

    # Input must not be mutated
    _check("original drug_params not mutated",
           "Pow" not in DRUG_BASE)

    # Pre-existing Dvow_s is preserved
    pre_set = {**DRUG_BASE, "Dvow_s": 999.0}
    derived_pre = derive_drug_params(pre_set, PHYS)
    _check("Pre-existing Dvow_s preserved",
           abs(derived_pre["Dvow_s"] - 999.0) < 1e-9)

    # Missing required key
    try:
        derive_drug_params({**DRUG_BASE, "mw": None}, PHYS)
        _check("Missing mw raises KeyError", False, "no exception")
    except KeyError:
        _check("Missing mw raises KeyError", True)

    # ------------------------------------------------------------------
    # [8] assemble_params
    # ------------------------------------------------------------------
    print("\n[8] assemble_params")

    # Build minimal synthetic physiology dict
    organs_df = pd.DataFrame(
        {o: {"blood_flow": 1.0, "volume": 1.0, "f_vasc_vol": 0.05,
             "f_int_vol": 0.10, "density": 1.04}
         for o in ORGANS}
    ).T
    organs_df.index.name = "organ_name"

    acat_df = pd.DataFrame(
        {s: {"volume_lum": 0.1, "length": 10.0, "diameter": 2.5,
             "pH": 6.5, "volume_ent": 0.01, "fraction_CO": 0.01}
         for s in ACAT_SEGS}
    ).T
    acat_df.index.name = "compartment"

    pt_df = pd.DataFrame(
        {o: {"Vw": 0.7, "Vnl": 0.02, "Vph": 0.02, "Veis": 0.10}
         for o in ORGANS + ["plasma"]}
    ).T

    syn_physio = {
        "sex":     "male",
        "general": {"weight": 73.0, "Htc": 0.45, "GFR": 7.001,
                    "water_po": 0.25, "GET": 0.25, "SITT": 2.1},
        "organs":            organs_df,
        "acat":              acat_df,
        "partition_coeff_PT": pt_df,
        "partition_coeff_RR": pd.DataFrame(),
        "physical_param":    PHYS,
    }

    syn_kp     = {o: 1.0 for o in ORGANS}
    syn_dosing = {"dose": 5.0, "route": "PO", "inf_dur": None,
                  "t_start": 0.0, "schedule_id": "s01"}
    syn_solver = {"t_span": [0.0, 24.0], "t_eval": None,
                  "method": "LSODA", "rtol": 1e-6, "atol": 1e-9}

    params = assemble_params(
        drug=derived,
        physiology=syn_physio,
        dosing=syn_dosing,
        kp=syn_kp,
        solver_cfg=syn_solver,
        partition_method="PT",
        layer=1,
    )

    # Top-level structure
    for key in ("meta", "drug", "dosing", "physiology", "kp",
                "compartment_names", "solver"):
        _check(f"Top-level key '{key}' present", key in params)

    # Compartment name counts
    cn = params["compartment_names"]
    _check("pbpk all = 17",     len(cn["pbpk"]["all"]) == 17)
    _check("acat all = 34",     len(cn["acat"]["all"]) == 34)
    _check("all states = 51",   len(cn["all"])         == 51,
           f"got {len(cn['all'])}")

    # weight_kg column added to organs
    _check("organs has weight_kg column",
           "weight_kg" in params["physiology"]["organs"].columns)

    # partition_method stored
    _check("partition_method stored in physiology",
           params["physiology"]["partition_method"] == "PT")

    # kp propagated
    _check("kp dict propagated correctly",
           params["kp"] == syn_kp)

    # Input physiology not mutated
    _check("original organs DF not mutated (no weight_kg)",
           "weight_kg" not in syn_physio["organs"].columns)

    # layer stored
    _check("layer stored in meta",
           params["meta"]["layer"] == 1)

    # bad partition_method
    try:
        assemble_params(derived, syn_physio, syn_dosing, syn_kp,
                        syn_solver, partition_method="XX")
        _check("Bad partition_method raises ValueError", False, "no exception")
    except ValueError:
        _check("Bad partition_method raises ValueError", True)

    # missing dosing key
    try:
        assemble_params(derived, syn_physio, {"dose": 5.0}, syn_kp, syn_solver)
        _check("Missing dosing key raises KeyError", False, "no exception")
    except KeyError:
        _check("Missing dosing key raises KeyError", True)

    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    if all_passed:
        print("All checks passed.")
        sys.exit(0)
    else:
        print("One or more checks FAILED.")
        sys.exit(1)

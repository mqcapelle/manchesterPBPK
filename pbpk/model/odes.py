"""
model/odes.py
--------------
Coupled PBPK-ACAT ODE system for the ManchesterPBPK model.

This module is the direct Python port of ``PBPK.ACAT <- RxODE({...})``
(``PBPK_model_rxode.R``, lines 78–357).  The RxODE block defines state
variables implicitly through ``d/dt(name)`` syntax; here every variable
maps to a specific index in the flat ``y`` array via
``model.compartments.STATE_INDEX``.

Model overview
--------------
The system has 51 state variables (see ``model/compartments.py`` for the
full index table).  Drug flows through two coupled subsystems:

**ACAT** (Advanced Compartmental Absorption and Transit)
    Stomach → Duodenum → Jejunum1 → Jejunum2 → Ileum1 → Ileum2 → Ileum3
    Each intestinal segment: solid + dissolved (lumen) + enterocytes.
    Absorbed drug enters the hepatic portal blood (``input_GI``).
    The ``*_ea`` compartments are cumulative throughput trackers, not mass
    stores — drug entering them also enters the liver via ``input_GI``.

**PBPK** (Physiologically-Based Pharmacokinetic)
    15-compartment well-stirred organ model.
    Blood circuit: arterial blood → organs → venous blood → lungs → arterial blood.
    Hepatic first-pass: splanchnic outflows drain to portal vein → liver.
    Clearance: hepatic (``sink_CLh``), renal (``sink_CLr``).

Units
-----
Masses [mg], volumes [L], flows [L/h], time [h].  All parameter units
must be consistent with these choices before calling the ODE.

Public API
----------
prepare_ode_params(params)             -> dict
    Pre-extract all ODE parameters into a flat dict (call once).
pbpk_acat_odes(t, y, p)               -> np.ndarray
    scipy-compatible ODE function; pass as ``fun`` to ``solve_ivp``.
compute_plasma_conc(y, p)             -> float | np.ndarray
    Algebraic output: venous plasma concentration [mg/L].

R-source line references
------------------------
All line numbers refer to ``PBPK_model_rxode.R``.  Formula comments in
``pbpk_acat_odes`` cite the corresponding R line.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path fix: allow running as a script from any directory
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pbpk.model.compartments import (
    ACAT_SEGMENTS,
    N_STATES,
    PBPK_ORGANS,
    STATE_INDEX,
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe_float(val) -> float | None:
    """Convert a value to float, returning None if NaN or not convertible."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _henderson_hasselbalch(type_code: int, pH: float, pKa: float | None) -> float:
    """Henderson–Hasselbalch ionisation correction factor Y.

    Ports R lines 88–112.  Y multiplies the nominal solubility ``Csint``
    to give the effective segment-specific solubility for dissolution.

    Parameters
    ----------
    type_code:
        0 = neutral, 1 = acid, 2 = base.
    pH:
        Luminal pH of the GI segment.
    pKa:
        Drug pKa.  Required for type_code 1 or 2; ignored for 0.

    Returns
    -------
    float
        Y ≥ 1.  For neutral drugs Y = 1.0.  For acids/bases Y > 1,
        reflecting increased apparent solubility due to ionisation.

    Raises
    ------
    ValueError
        If type_code is not 0, 1, or 2, or if pKa is None for an ionised
        drug.
    """
    if type_code == 0:          # neutral (R line 88–89)
        return 1.0
    if pKa is None:
        raise ValueError(
            f"pKa is required for an ionised drug (type_code={type_code}) "
            "but is None.  Set drug_params['pKa'] before calling "
            "prepare_ode_params()."
        )
    if type_code == 1:          # acid (R line 96–97)
        return 1.0 + 10.0 ** (pH - pKa)
    if type_code == 2:          # base (R line 104–105)
        return 1.0 + 10.0 ** (pKa - pH)
    raise ValueError(
        f"Unknown type_code {type_code!r}; expected 0 (neutral), "
        "1 (acid), or 2 (base)."
    )


# ---------------------------------------------------------------------------
# Parameter extractor
# ---------------------------------------------------------------------------

def prepare_ode_params(
    params: dict,
    GFR_flag: int = 1,
) -> dict:
    """Pre-extract all ODE parameters into a flat dict.

    Called **once** before ``scipy.integrate.solve_ivp``.  Avoids
    DataFrame and nested-dict lookups inside the ODE hot loop.

    Parameters
    ----------
    params:
        Output of ``parameters.preprocessing.assemble_params()``.  Must
        contain ``"drug"``, ``"physiology"``, ``"kp"``, and ``"dosing"``.
    GFR_flag:
        0 — exclude GFR-mediated filtration from renal clearance.
        1 (default) — include it (R line 273).

    Returns
    -------
    dict
        Flat dict ``p`` consumed by ``pbpk_acat_odes``.  Keys documented
        in the body of this function.

    Raises
    ------
    KeyError
        If any required sub-dict or column is absent.
    ValueError
        If an ionised drug is missing ``pKa``.
    """
    drug   = params["drug"]
    physio = params["physiology"]
    organs = physio["organs"]
    acat   = physio["acat"]
    gen    = physio["general"]
    kp     = params["kp"]
    dosing = params["dosing"]

    p: dict = {}

    # ---- Drug parameters ----
    p["Diff"]    = float(drug["Diff"])       # cm²/h   — diffusion coefficient
    p["rho"]     = float(drug["rho"])        # mg/cm³  — drug density
    p["ht"]      = float(drug["ht"])         # µm      — diffusion layer thickness
    p["r"]       = float(drug["r"])          # µm      — particle radius
    p["Csint"]   = float(drug["Csint"])      # mg/L    — resolved intestinal solubility
    p["type"]    = int(drug["type_code"])    # 0/1/2
    pKa_raw      = drug.get("pKa")
    p["pKa"]     = None if pKa_raw is None else float(pKa_raw)
    p["Peff"]    = float(drug["Peff"])       # units as stored in xlsx (see note)
    p["CLent"]   = float(drug["Clent"])      # L/h
    p["CLh"]     = float(drug["Clh"])        # L/h
    p["CLr"]     = float(drug["Clr"])        # L/h
    p["fup"]     = float(drug["fup"])        # —
    p["BP"]      = float(drug["BP"])         # —

    # Pre-compute dissolution constant [L/(h·mg)] — R line 85
    # Units: 10⁵ absorbs the (cm⁵ → L)×(µm⁻² → cm⁻²) unit mismatch
    # when Diff [cm²/h], rho [mg/cm³], ht [µm], r [µm].
    p["Kd1"] = 1e5 * (3.0 * p["Diff"] / (p["rho"] * p["ht"] * p["r"]))

    # Validate pKa for ionised drugs
    if p["type"] != 0 and p["pKa"] is None:
        raise ValueError(
            f"Drug is ionised (type_code={p['type']}) but pKa is None.  "
            "Set pKa in drug_params before calling prepare_ode_params()."
        )

    # ---- General physiology ----
    p["GET"]      = float(gen["GET"])       # h  — gastric emptying time
    p["SITT"]     = float(gen["SITT"])      # h  — small intestine transit time
    p["water_po"] = float(gen["water_po"]) # L  — co-administered water
    p["GFR"]      = float(gen["GFR"])      # L/h — glomerular filtration rate
    p["GFR_flag"] = int(GFR_flag)

    # ---- PBPK organ parameters ----
    for organ in PBPK_ORGANS:
        row = organs.loc[organ]
        p[f"bf_{organ}"]  = float(row["blood_flow"])
        p[f"vol_{organ}"] = float(row["volume"])
        p[f"kp_{organ}"]  = float(kp.get(organ, 1.0))

    # Cardiac output = venous blood flow [L/h] — R line 131: CO <- organ_bf_venous_blood
    p["CO"] = p["bf_venous_blood"]

    # ---- ACAT compartment parameters ----
    for seg in ACAT_SEGMENTS:
        row = acat.loc[seg]
        p[f"vlum_{seg}"] = float(row["volume_lum"])
        p[f"pH_{seg}"]   = float(row["pH"])
        # These are NaN/absent for stomach; safe because stomach is not
        # part of the intestinal loop (ACAT_SEGMENTS[1:]).
        p[f"len_{seg}"]  = _safe_float(row.get("length"))
        p[f"diam_{seg}"] = _safe_float(row.get("diameter"))
        p[f"vent_{seg}"] = _safe_float(row.get("volume_ent"))
        p[f"fCO_{seg}"]  = _safe_float(row.get("fraction_CO"))

    # Total small-intestine length [cm] — R line 130
    p["length_small_int"] = sum(
        p[f"len_{seg}"] for seg in ACAT_SEGMENTS[1:]   # skip stomach
    )

    # ---- IV infusion forcing term (zero for PO or IV bolus) ----
    route   = str(dosing.get("route", "PO")).upper()
    inf_dur = dosing.get("inf_dur") or 0.0
    dose    = float(dosing.get("dose", 0.0))

    if route == "IV" and inf_dur and inf_dur > 0:
        p["infusion_rate"] = dose / float(inf_dur)  # mg/h
        p["inf_end"]       = float(inf_dur)          # h
    else:
        p["infusion_rate"] = 0.0
        p["inf_end"]       = 0.0

    return p


# ---------------------------------------------------------------------------
# ODE function
# ---------------------------------------------------------------------------

def pbpk_acat_odes(t: float, y: np.ndarray, p: dict) -> np.ndarray:
    """Coupled PBPK-ACAT derivative function for ``scipy.integrate.solve_ivp``.

    Usage::

        from scipy.integrate import solve_ivp
        p   = prepare_ode_params(params)
        y0  = make_y0(dose, route)
        sol = solve_ivp(pbpk_acat_odes, t_span, y0, args=(p,),
                        method="LSODA", dense_output=True)

    Parameters
    ----------
    t:
        Current time [h].
    y:
        State vector of length 51.  All values in [mg] (amounts, not
        concentrations); see ``model/compartments.STATE_INDEX`` for the
        index of each state variable.
    p:
        Flat parameter dict from ``prepare_ode_params``.

    Returns
    -------
    np.ndarray, shape (51,)
        Derivative vector dy/dt in [mg/h].

    Notes
    -----
    The ``*_ea`` compartments (``duodenum_ea`` … ``ileum3_ea``) are
    cumulative absorption trackers.  Drug entering them simultaneously
    enters the liver via ``input_GI``, so they are not physical mass
    stores.  Mass is conserved over the remaining 45 compartments.
    """
    dy = np.zeros(N_STATES, dtype=np.float64)
    SI = STATE_INDEX   # local alias avoids repeated global lookup

    # ==================================================================
    # ACAT model  (R lines 80–247)
    # ==================================================================

    Kd1   = p["Kd1"]     # dissolution constant [L/(h·mg)]  — R line 85
    Csint = p["Csint"]   # intestinal solubility [mg/L]
    CO    = p["CO"]      # cardiac output [L/h]              — R line 131

    # ---- Stomach (R lines 114–125) ------------------------------------
    stomach_s = y[SI["stomach_s"]]
    stomach_d = y[SI["stomach_d"]]

    Ys    = _henderson_hasselbalch(p["type"], p["pH_stomach"], p["pKa"])
    Cs_st = Csint * Ys                                          # R line 117
    Kd_st = Kd1 * (Cs_st - stomach_d / (p["vlum_stomach"] + p["water_po"]))  # R 118
    kst   = 1.0 / p["GET"]                                     # R line 119

    output_s_prev = kst * stomach_s                             # R line 122
    output_d_prev = kst * stomach_d                             # R line 123
    dy[SI["stomach_s"]] = -output_s_prev - Kd_st * stomach_s   # R line 124
    dy[SI["stomach_d"]] = -output_d_prev + Kd_st * stomach_s   # R line 125

    # ---- Intestinal segments (R lines 133–241) -------------------------
    # Each of the 6 segments (duodenum … ileum3) follows the same pattern.
    # The loop replaces the 6 explicit R blocks; output_s_prev/output_d_prev
    # chain the transit cascade (replaces output_s_s → output_s_d → output_s_j1 …).

    input_GI = 0.0

    for seg in ACAT_SEGMENTS[1:]:   # skip stomach

        seg_s = y[SI[f"{seg}_s"]]
        seg_d = y[SI[f"{seg}_d"]]
        seg_e = y[SI[f"{seg}_e"]]

        v_lum = p[f"vlum_{seg}"]
        pH    = p[f"pH_{seg}"]
        L_seg = p[f"len_{seg}"]
        d_seg = p[f"diam_{seg}"]
        v_ent = p[f"vent_{seg}"]
        fCO   = p[f"fCO_{seg}"]

        # Segment-specific dissolution (R lines 134–135, 153–154, …)
        Y     = _henderson_hasselbalch(p["type"], pH, p["pKa"])
        Cs_it = Csint * Y
        Kd_it = Kd1 * (Cs_it - seg_d / v_lum)

        # Transit rate constant [1/h] (R lines 136, 155, 173, 191, 210, 228)
        kit = 1.0 / (p["SITT"] * L_seg / p["length_small_int"])

        # Absorption rate constant [1/h] (R lines 137, 156, 174, 192, 211, 229)
        # ka = 2*Peff / (radius) = 2*Peff / (diameter/2) = 4*Peff / diameter
        ka = 2.0 * p["Peff"] / (d_seg / 2.0)

        # Blood flow to enterocyte layer [L/h] (R lines 138, 157, 175, 193, 212, 230)
        Qe = fCO * CO

        # Drug transfer rate from enterocytes to portal blood [mg/h]
        ent_to_portal = Qe * seg_e / v_ent
        ent_cleared   = p["CLent"] * seg_e / v_ent

        # Solid lumen ODE (R lines 141, 160, 178, 196, 215, 233)
        dy[SI[f"{seg}_s"]] = (output_s_prev
                               - Kd_it * seg_s
                               - kit   * seg_s)

        # Dissolved lumen ODE (R lines 142, 161, 179, 197, 216, 234)
        dy[SI[f"{seg}_d"]] = (output_d_prev
                               + Kd_it * seg_s
                               - kit   * seg_d
                               - ka    * seg_d)

        # Enterocyte ODE (R lines 143, 162, 180, 198, 217, 235)
        dy[SI[f"{seg}_e"]]  = ka * seg_d - ent_to_portal - ent_cleared

        # Cumulative absorption tracker — NOT a mass store (R lines 144, 163, …)
        # Drug entering here also enters liver via input_GI below.
        dy[SI[f"{seg}_ea"]] = ent_to_portal

        # Gut-wall clearance sink — real mass store (R lines 145, 164, …)
        dy[SI[f"{seg}_ec"]] = ent_cleared

        # Cascade outputs for the next segment (R lines 147–149, 166–168, …)
        output_s_prev = kit * seg_s
        output_d_prev = kit * seg_d
        input_GI += ent_to_portal   # accumulates portal drug input to liver

    # ACAT colonic sinks (R lines 246–247)
    dy[SI["sink_s"]] = output_s_prev
    dy[SI["sink_d"]] = output_d_prev

    # ==================================================================
    # PBPK model  (R lines 251–353)
    # ==================================================================

    art_blood = y[SI["arterial_blood"]]
    C_art     = art_blood / p["vol_arterial_blood"]   # arterial blood conc. [mg/L]

    bf_tot      = 0.0
    outflow_tot = 0.0
    outflow_spl = 0.0

    # ---- Parallel tissues (R lines 258–301) ---------------------------
    # Brain, heart, bone, muscle, skin, fat → outflow goes to venous blood.
    # Kidneys handled separately because of extra clearance term.

    _PARALLEL_SIMPLE = ["brain", "heart", "bone", "muscle", "skin", "fat"]

    for organ in _PARALLEL_SIMPLE:
        mass    = y[SI[organ]]
        bf      = p[f"bf_{organ}"]
        vol     = p[f"vol_{organ}"]
        kp      = p[f"kp_{organ}"]
        BP      = p["BP"]

        outflow = bf * (mass / vol) / (kp / BP)          # R line 261 pattern
        dy[SI[organ]] = bf * C_art - outflow             # R line 262 pattern
        bf_tot      += bf
        outflow_tot += outflow

    # ---- Kidneys (R lines 272–277) ------------------------------------
    kidneys = y[SI["kidneys"]]
    bf_k    = p["bf_kidneys"]
    vol_k   = p["vol_kidneys"]
    kp_k    = p["kp_kidneys"]
    BP      = p["BP"]

    # Active secretion + GFR filtration — R line 273
    clear_kid = (
        p["CLr"]  * p["fup"] * (kidneys / vol_k) / kp_k
        + p["GFR"] * p["fup"] * C_art / BP * p["GFR_flag"]
    )
    kidneys_outflow = bf_k * (kidneys / vol_k) / (kp_k / BP)  # R line 274
    dy[SI["kidneys"]] = bf_k * C_art - kidneys_outflow - clear_kid  # R line 275
    bf_tot      += bf_k
    outflow_tot += kidneys_outflow

    # ---- Splanchnic organs (R lines 304–328) -------------------------
    # Stomach (PBPK), spleen, pancreas, gut → drain to portal vein → liver.

    for organ in ["stomach", "spleen", "pancreas", "gut"]:
        mass    = y[SI[organ]]
        bf      = p[f"bf_{organ}"]
        vol     = p[f"vol_{organ}"]
        kp      = p[f"kp_{organ}"]

        outflow = bf * (mass / vol) / (kp / BP)          # R line 307 pattern
        dy[SI[organ]] = bf * C_art - outflow             # R line 308 pattern
        bf_tot      += bf
        outflow_spl += outflow                            # portal drainage

    # ---- Liver (R lines 331–337) --------------------------------------
    liver = y[SI["liver"]]
    vol_l = p["vol_liver"]
    kp_l  = p["kp_liver"]

    # Total liver blood flow = hepatic artery + portal (gut + pancreas + spleen + stomach)
    # R line 332: organ_bf_liv_tot <- organ_bf_liver + organ_bf_gut + …
    bf_portal    = (p["bf_gut"] + p["bf_pancreas"]
                    + p["bf_spleen"] + p["bf_stomach"])
    bf_liver_tot = p["bf_liver"] + bf_portal   # total liver inflow

    outflow_liv = bf_liver_tot * (liver / vol_l) / (kp_l / BP)   # R line 333
    clear_liv   = p["CLh"] * p["fup"] * (liver / vol_l) / kp_l   # R line 334

    dy[SI["liver"]] = (
        outflow_spl                           # portal blood inflow
        + p["bf_liver"] * C_art              # hepatic artery inflow  — R line 335
        - outflow_liv                         # hepatic vein outflow
        - clear_liv                           # hepatic clearance
        + input_GI                            # absorbed drug from ACAT
    )
    # Only hepatic artery adds to bf_tot; portal was counted via splanchnic.
    bf_tot      += p["bf_liver"]              # R line 336
    outflow_tot += outflow_liv                # hepatic vein → venous blood

    # ---- Venous blood (R lines 339–341) --------------------------------
    ven_blood   = y[SI["venous_blood"]]
    vol_ven     = p["vol_venous_blood"]
    outflow_ven = bf_tot * ven_blood / vol_ven     # blood leaving to lungs

    dy[SI["venous_blood"]] = outflow_tot - outflow_ven  # R line 341

    # IV infusion: drug enters venous blood at constant rate during inf_dur
    if p["infusion_rate"] > 0.0 and t < p["inf_end"]:
        dy[SI["venous_blood"]] += p["infusion_rate"]

    # ---- Lungs (R lines 343–345) ----------------------------------------
    lungs     = y[SI["lungs"]]
    vol_lungs = p["vol_lungs"]
    kp_lungs  = p["kp_lungs"]

    outflow_lung = bf_tot * (lungs / vol_lungs) / (kp_lungs / BP)  # R line 344
    dy[SI["lungs"]] = outflow_ven - outflow_lung                    # R line 345

    # ---- Arterial blood (R line 348) ------------------------------------
    dy[SI["arterial_blood"]] = outflow_lung - bf_tot * C_art

    # ---- Systemic clearance sinks (R lines 351–352) --------------------
    dy[SI["sink_CLh"]] = clear_liv    # liver clearance accumulator
    dy[SI["sink_CLr"]] = clear_kid    # kidney clearance accumulator

    return dy


# ---------------------------------------------------------------------------
# Algebraic output
# ---------------------------------------------------------------------------

def compute_plasma_conc(
    y: np.ndarray,
    p: dict,
) -> float | np.ndarray:
    """Venous plasma drug concentration [mg/L].

    Ports R line 354::

        plasma_conc <- venous_blood / BP / organ_v_venous_blood

    Parameters
    ----------
    y:
        State vector (shape ``(N_STATES,)``) or time-series matrix
        (shape ``(N_STATES, n_timepoints)``).
    p:
        Flat ODE parameter dict from ``prepare_ode_params``.

    Returns
    -------
    float | np.ndarray
        Scalar for a single state vector; 1-D array of length
        ``n_timepoints`` for a matrix input.
    """
    y = np.asarray(y)
    ven = y[STATE_INDEX["venous_blood"]]
    return ven / p["BP"] / p["vol_venous_blood"]


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained smoke test — no xlsx files required.

    Run from the project root:
        python -m model.odes
    """
    import warnings as _warnings

    all_passed = True

    def _check(label: str, condition: bool, detail: str = "") -> None:
        global all_passed
        tag = "PASS ✓" if condition else f"FAIL ✗  {detail}"
        print(f"    {label:<62} {tag}")
        if not condition:
            all_passed = False

    print("=" * 72)
    print("model/odes.py  —  smoke test")
    print("=" * 72)

    # ==================================================================
    # [1] _henderson_hasselbalch
    # ==================================================================
    print("\n[1] _henderson_hasselbalch")

    # Neutral: always 1 regardless of pH/pKa
    _check("Neutral Y = 1.0 at any pH",
           _henderson_hasselbalch(0, 7.4, None) == 1.0)
    _check("Neutral Y = 1.0 with no pKa (None)",
           _henderson_hasselbalch(0, 4.5, None) == 1.0)

    # Acid: Y = 1 + 10^(pH - pKa)
    # pH=pKa → Y=2;  pH<<pKa → Y≈1;  pH>>pKa → Y>>1
    _check("Acid Y = 2 when pH == pKa",
           abs(_henderson_hasselbalch(1, 6.0, 6.0) - 2.0) < 1e-12)
    _check("Acid Y > 2 when pH > pKa",
           _henderson_hasselbalch(1, 7.0, 6.0) > 2.0)
    _check("Acid Y < 2 when pH < pKa",
           _henderson_hasselbalch(1, 5.0, 6.0) < 2.0)

    # Base: Y = 1 + 10^(pKa - pH)
    _check("Base Y = 2 when pKa == pH",
           abs(_henderson_hasselbalch(2, 6.0, 6.0) - 2.0) < 1e-12)
    _check("Base Y > 2 when pKa > pH",
           _henderson_hasselbalch(2, 5.0, 6.0) > 2.0)
    _check("Acid and base Y are symmetric around pH=pKa",
           abs(_henderson_hasselbalch(1, 7.0, 6.0) -
               _henderson_hasselbalch(2, 5.0, 6.0)) < 1e-12)

    # Error cases
    try:
        _henderson_hasselbalch(1, 7.0, None)
        _check("Acid with pKa=None raises ValueError", False)
    except ValueError:
        _check("Acid with pKa=None raises ValueError", True)

    try:
        _henderson_hasselbalch(99, 7.0, 6.0)
        _check("Unknown type_code raises ValueError", False)
    except ValueError:
        _check("Unknown type_code raises ValueError", True)

    # ==================================================================
    # [2] Build synthetic prepare_ode_params input
    # ==================================================================
    print("\n[2] prepare_ode_params — structure check")

    import pandas as pd
    from pbpk.model.compartments import N_STATES, SLICES

    # Minimal organs DataFrame
    _organs = pd.DataFrame(
        {o: {"blood_flow": 1.5, "volume": 1.0, "f_vasc_vol": 0.05,
             "f_int_vol": 0.1, "density": 1.04, "weight_kg": 1.04}
         for o in PBPK_ORGANS}
    ).T
    _organs.index.name = "organ_name"

    # Venous blood has higher blood flow (cardiac output)
    _organs.loc["venous_blood", "blood_flow"] = sum(
        1.5 for _ in PBPK_ORGANS if _ != "venous_blood"
    ) - 1.5   # rough CO

    # ACAT DataFrame — stomach has NaN for enterocyte columns
    _acat_data = {}
    for i, seg in enumerate(ACAT_SEGMENTS):
        if seg == "stomach":
            _acat_data[seg] = {
                "volume_lum": 0.25, "pH": 2.0,
                "length": float("nan"), "diameter": float("nan"),
                "volume_ent": float("nan"), "fraction_CO": float("nan"),
            }
        else:
            _acat_data[seg] = {
                "volume_lum": 0.1, "pH": 6.5 + i * 0.1,
                "length": 10.0 + i, "diameter": 2.5,
                "volume_ent": 0.01, "fraction_CO": 0.05,
            }
    _acat = pd.DataFrame(_acat_data).T
    _acat.index.name = "compartment"

    _syn_params = {
        "drug": {
            "Diff": 0.027, "rho": 1460.0, "ht": 25.0, "r": 25.0,
            "Csint": 50.0, "type_code": 0, "pKa": None,
            "Peff": 1.08, "Clent": 0.0, "Clh": 10.0, "Clr": 0.0,
            "fup": 0.15, "BP": 0.6,
        },
        "physiology": {
            "general": {"GET": 0.25, "SITT": 2.1, "water_po": 0.25,
                        "GFR": 7.0},
            "organs":  _organs,
            "acat":    _acat,
        },
        "kp":    {o: 1.5 for o in PBPK_ORGANS},
        "dosing": {"route": "PO", "dose": 5.0, "inf_dur": None},
    }

    p = prepare_ode_params(_syn_params)

    # Check required flat keys are present
    for key in ("Kd1", "Diff", "rho", "ht", "r", "Csint", "type", "pKa",
                "Peff", "CLent", "CLh", "CLr", "fup", "BP",
                "GET", "SITT", "water_po", "GFR", "GFR_flag",
                "CO", "length_small_int", "infusion_rate", "inf_end"):
        _check(f"key '{key}' present in prepared params", key in p)

    for organ in PBPK_ORGANS:
        for prefix in ("bf_", "vol_", "kp_"):
            _check(f"'{prefix}{organ}' present",
                   f"{prefix}{organ}" in p,
                   f"missing key: {prefix}{organ}")

    for seg in ACAT_SEGMENTS:
        for prefix in ("vlum_", "pH_"):
            _check(f"'{prefix}{seg}' present", f"{prefix}{seg}" in p)

    _check("length_small_int > 0",
           p["length_small_int"] > 0,
           f"got {p['length_small_int']}")
    _check("Kd1 is positive",
           p["Kd1"] > 0,
           f"got {p['Kd1']:.3e}")
    _check("PO route → infusion_rate = 0",
           p["infusion_rate"] == 0.0)

    # IV infusion path
    p_inf = prepare_ode_params({
        **_syn_params,
        "dosing": {"route": "IV", "dose": 10.0, "inf_dur": 2.0},
    })
    _check("IV infusion → infusion_rate = dose/inf_dur",
           abs(p_inf["infusion_rate"] - 5.0) < 1e-12)
    _check("IV infusion → inf_end = inf_dur",
           p_inf["inf_end"] == 2.0)

    # ==================================================================
    # [3] pbpk_acat_odes — shape and sign checks
    # ==================================================================
    print("\n[3] pbpk_acat_odes — shape, sign, and basic sanity")

    from pbpk.model.compartments import make_y0

    DOSE   = 5.0
    y0_po  = make_y0(DOSE, "PO")
    dy_po  = pbpk_acat_odes(0.0, y0_po, p)

    _check("dy shape is (51,)",    dy_po.shape == (N_STATES,))
    _check("dy dtype is float64",  dy_po.dtype == np.float64)

    # At t=0 PO: dose is in stomach_s only
    # → stomach_s should be losing mass (negative derivative)
    _check("stomach_s dy < 0 at t=0 (mass leaving solid lumen)",
           dy_po[STATE_INDEX["stomach_s"]] < 0)

    # stomach_d gains from dissolution, loses to transit → sign depends on
    # balance; but it is receiving dissolved drug from Kd_st*stomach_s
    # Kd_st = Kd1*(Csint - 0/(vlum+water)) = Kd1*Csint > 0
    # → dissolution gain dominates transit loss (stomach_d is empty)
    _check("stomach_d dy ≥ 0 at t=0 (dissolution input, no transit loss yet)",
           dy_po[STATE_INDEX["stomach_d"]] >= 0)

    # PBPK compartments should have dy = 0 at t=0 (no drug there yet)
    pbpk_dy_at_0 = dy_po[SLICES["pbpk_all"]]
    _check("All PBPK compartments have dy=0 at t=0 (no drug in blood yet)",
           np.allclose(pbpk_dy_at_0, 0.0, atol=1e-12),
           f"max |dy| = {np.abs(pbpk_dy_at_0).max():.2e}")

    # ==================================================================
    # [4] Mass conservation  (all clearances = 0)
    # ==================================================================
    print("\n[4] Mass conservation (CLh=CLr=CLent=GFR=0, no clearance)")

    p_nc = prepare_ode_params({
        **_syn_params,
        "drug": {**_syn_params["drug"],
                 "Clh": 0.0, "Clr": 0.0, "Clent": 0.0},
    }, GFR_flag=0)

    # Test at t=0 PO (dose in stomach_s only)
    dy_nc = pbpk_acat_odes(0.0, y0_po, p_nc)

    # Physical indices = all except *_ea (indices 37–42)
    ea_idx = list(range(
        SLICES["acat_absorbed"].start,
        SLICES["acat_absorbed"].stop
    ))
    phys_idx = [i for i in range(N_STATES) if i not in ea_idx]
    conservation_sum = dy_nc[phys_idx].sum()

    _check("sum(dy[physical]) ≈ 0 at t=0 (mass conservation)",
           abs(conservation_sum) < 1e-9,
           f"got {conservation_sum:.3e}")

    # Also test at a mid-simulation point with nonzero drug in each section
    y_mid = np.zeros(N_STATES)
    y_mid[STATE_INDEX["stomach_s"]]  = 0.5   # solid in ACAT stomach
    y_mid[STATE_INDEX["duodenum_d"]] = 0.5   # dissolved in duodenum
    y_mid[STATE_INDEX["duodenum_e"]] = 0.2   # in enterocytes
    y_mid[STATE_INDEX["liver"]]      = 1.0   # in liver (PBPK)
    y_mid[STATE_INDEX["venous_blood"]]    = 0.5
    y_mid[STATE_INDEX["arterial_blood"]]  = 0.3
    y_mid[STATE_INDEX["brain"]]      = 0.5

    dy_mid = pbpk_acat_odes(0.0, y_mid, p_nc)
    conservation_mid = dy_mid[phys_idx].sum()

    _check("sum(dy[physical]) ≈ 0 at mid-simulation (mass conservation)",
           abs(conservation_mid) < 1e-9,
           f"got {conservation_mid:.3e}")

    # ==================================================================
    # [5] With clearance: physical mass still conserved; verify
    #     drug actually moves to sink_CLh / sink_CLr
    # ==================================================================
    print("\n[5] Clearance moves drug to sinks (physical sum still 0)")

    y_circ = np.zeros(N_STATES)
    y_circ[STATE_INDEX["liver"]]          = 2.0
    y_circ[STATE_INDEX["venous_blood"]]   = 1.0
    y_circ[STATE_INDEX["arterial_blood"]] = 0.5

    dy_clr = pbpk_acat_odes(0.0, y_circ, p)   # p has CLh=10 L/h

    # Hepatic clearance: CLh * fup * (liver/vol) / kp_liver
    expected_clh = p["CLh"] * p["fup"] * (2.0 / p["vol_liver"]) / p["kp_liver"]
    actual_clh   = dy_clr[STATE_INDEX["sink_CLh"]]

    _check("sink_CLh dy > 0 when liver has drug and CLh > 0",
           actual_clh > 0,
           f"got {actual_clh:.4f}")
    _check("sink_CLh dy matches CLh*fup*Cfree_liver",
           abs(actual_clh - expected_clh) < 1e-10,
           f"got {actual_clh:.6f}, expected {expected_clh:.6f}")
    _check("liver dy includes -clear_liv (negative contribution from CLh)",
           dy_clr[STATE_INDEX["liver"]] < 0,
           f"got {dy_clr[STATE_INDEX['liver']]:.4f}")
    # Physical sum still 0: sink_CLh absorbs exactly what liver loses
    phys_sum_clr = dy_clr[phys_idx].sum()
    _check("sum(dy[physical]) ≈ 0 even with active clearance (sinks included)",
           abs(phys_sum_clr) < 1e-9,
           f"got {phys_sum_clr:.3e}")

    # ==================================================================
    # [6] compute_plasma_conc
    # ==================================================================
    print("\n[6] compute_plasma_conc")

    y_test = np.zeros(N_STATES)
    y_test[STATE_INDEX["venous_blood"]] = 3.0  # mg

    # Expected: 3.0 / BP / vol_venous_blood = 3.0 / 0.6 / 1.0 = 5.0 mg/L
    expected_conc = 3.0 / p["BP"] / p["vol_venous_blood"]
    actual_conc   = compute_plasma_conc(y_test, p)
    _check("compute_plasma_conc correct for known venous_blood mass",
           abs(actual_conc - expected_conc) < 1e-12,
           f"got {actual_conc:.4f}, expected {expected_conc:.4f}")

    # Zero drug → zero concentration
    _check("compute_plasma_conc = 0 for zero state vector",
           compute_plasma_conc(np.zeros(N_STATES), p) == 0.0)

    # 2-D time-series input
    y_ts = np.tile(y_test, (10, 1)).T   # shape (51, 10)
    conc_ts = compute_plasma_conc(y_ts, p)
    _check("compute_plasma_conc returns 1-D array for time-series input",
           isinstance(conc_ts, np.ndarray) and conc_ts.shape == (10,))
    _check("compute_plasma_conc time-series values are all equal",
           np.allclose(conc_ts, expected_conc))

    # ==================================================================
    # [7] IV infusion forcing term
    # ==================================================================
    print("\n[7] IV infusion forcing term")

    y0_iv_inf = make_y0(10.0, "IV", inf_dur=2.0)
    _check("IV infusion y0 is all zeros",
           y0_iv_inf.sum() == 0.0)

    # During infusion (t < inf_end): venous blood should receive dose/inf_dur
    dy_inf_on  = pbpk_acat_odes(1.0, y0_iv_inf, p_inf)  # t=1 < inf_end=2
    dy_inf_off = pbpk_acat_odes(3.0, y0_iv_inf, p_inf)  # t=3 > inf_end=2

    # During infusion the venous blood rate includes +infusion_rate
    ven_rate_on  = dy_inf_on[STATE_INDEX["venous_blood"]]
    ven_rate_off = dy_inf_off[STATE_INDEX["venous_blood"]]

    _check("During infusion: venous_blood dy > dy after infusion ends",
           ven_rate_on > ven_rate_off)
    _check("During infusion: dy increase ≈ infusion_rate",
           abs((ven_rate_on - ven_rate_off) - p_inf["infusion_rate"]) < 1e-9,
           f"diff={ven_rate_on - ven_rate_off:.4f}, "
           f"rate={p_inf['infusion_rate']:.4f}")

    # ==================================================================
    print("\n" + "=" * 72)
    if all_passed:
        print("All checks passed.")
        raise SystemExit(0)
    else:
        print("One or more checks FAILED.")
        raise SystemExit(1)

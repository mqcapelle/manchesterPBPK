"""
parameters/loaders.py
---------------------
Read raw parameter tables from the three source xlsx files defined in
dataset_spec.md §1.  No derived quantities are computed here; see
parameters/preprocessing.py for those.

Public API
----------
load_drug_params(filepath, drug_name, sheet="drug_param") -> dict
load_physiology(filepath, sex)                            -> dict
load_pk_observations(filepath, drug_name)                 -> pd.DataFrame

All functions are pure readers: they open files in read-only mode and
return plain Python dicts or DataFrames.  All warnings about data quality
issues documented in dataset_spec.md §5 are emitted as UserWarnings so
callers can promote them to errors with warnings.filterwarnings("error")
when running tests.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Canonical column names for parameters_partition_coeff_RR.
#: The male file already uses these names; the female file uses the
#: shorter aliases on the left.  Both sets are kept here so the mapping
#: is a single source of truth (dataset_spec §5 #1).
_RR_FEMALE_TO_CANONICAL: dict[str, str] = {
    "f_n_l": "f_neutral_lipid",
    "f_n_p": "f_neutral_phospho",
    "f_ew":  "f_extra_w",
    "f_iw":  "f_intra_w",
    "AR":    "TP_albumin_r",
    "LR":    "TP_lp_r",
    # tc_a_p is identical in both files — no rename needed
}

#: Hard-coded sheet names matching the ManchesterPBPK workbook layout.
#: Modify here if the workbooks are ever restructured.
_PHYSIOLOGY_SHEETS: dict[str, str] = {
    "general":  "parameters_general",
    "organs":   "parameters_organs",
    "acat":     "parameters_ACAT",
    "rr":       "parameters_partition_coeff_RR",
    "pt":       "parameters_partition_coeff_PT",
    "physical": "physical_param_dissolution",
}

#: Ionisation type string → integer code used in the ODE system.
#: 0 = neutral, 1 = acid, 2 = base  (matches PBPK_model_rxode.R type==N logic).
DRUG_TYPE_CODE: dict[str, int] = {
    "neutral": 0,
    "acid":    1,
    "base":    2,
}

#: The thymus row appears in the male RR sheet only.  We exclude it from
#: both sexes to keep compartment lists identical (dataset_spec §5 #2).
_THYMUS = "thymus"


# ---------------------------------------------------------------------------
# Drug parameters  (drugsParam.xlsx)
# ---------------------------------------------------------------------------

def load_drug_params(
    filepath: str | Path,
    drug_name: str,
    sheet: str = "drug_param",
) -> dict:
    """Load one drug's raw parameters from ``drugsParam.xlsx``.

    Parameters
    ----------
    filepath:
        Path to ``drugsParam.xlsx``.
    drug_name:
        Drug name to locate in the ``drug`` column.  Matching is
        case-insensitive and strips leading/trailing whitespace.
    sheet:
        Sheet to read.  ``"drug_param"`` (default) is the active
        library (Digoxin, Midazolam, Atazanavir).  Pass ``"others"``
        for the extended library (Caffeine, Alfentanil, Mefenamic acid).

    Returns
    -------
    dict
        Keys are the column names from dataset_spec §1.1, with two
        additions:

        ``name``
            Drug name as found in the file (replaces the raw ``drug``
            key for clarity).
        ``type_code``
            Integer ionisation code: 0 = neutral, 1 = acid, 2 = base.
            Derived from the ``type`` string column.
        ``Csint``
            Resolved intestinal solubility [mg/L].  Equals ``Cs_int``
            when that cell is not empty, otherwise falls back to ``Cs_w``
            with a UserWarning (dataset_spec §5 #3).

        All other NaN values are replaced by ``None`` so the dict is
        safe to serialise directly to YAML.

    Raises
    ------
    KeyError
        If *drug_name* is not found in *sheet*.
    ValueError
        If the ``type`` cell is not one of neutral / acid / base.
    """
    filepath = Path(filepath)
    df = pd.read_excel(filepath, sheet_name=sheet, engine="openpyxl")

    # ---- locate the drug row ------------------------------------------------
    mask = df["drug"].astype(str).str.strip().str.lower() == drug_name.strip().lower()
    matches = df[mask]

    if matches.empty:
        available = df["drug"].dropna().tolist()
        raise KeyError(
            f"Drug '{drug_name}' not found in sheet '{sheet}' of "
            f"'{filepath.name}'.\nAvailable entries: {available}"
        )
    if len(matches) > 1:
        warnings.warn(
            f"Multiple rows match drug '{drug_name}' in sheet '{sheet}' "
            f"of '{filepath.name}'; using the first match.",
            UserWarning,
            stacklevel=2,
        )

    row: dict = matches.iloc[0].to_dict()

    # ---- rename 'drug' → 'name' ---------------------------------------------
    row["name"] = str(row.pop("drug")).strip()

    # ---- ionisation type → integer code -------------------------------------
    type_str = str(row.get("type", "")).strip().lower()
    if type_str not in DRUG_TYPE_CODE:
        raise ValueError(
            f"Unknown ionisation type '{type_str}' for drug '{drug_name}'. "
            f"Expected one of {list(DRUG_TYPE_CODE)}."
        )
    row["type_code"] = DRUG_TYPE_CODE[type_str]

    # ---- resolve intestinal solubility (dataset_spec §5 #3) -----------------
    cs_int_raw = row.get("Cs_int")
    cs_w_raw   = row.get("Cs_w")

    cs_int_missing = (
        cs_int_raw is None
        or (isinstance(cs_int_raw, float) and np.isnan(cs_int_raw))
    )

    if cs_int_missing:
        if cs_w_raw is None or (isinstance(cs_w_raw, float) and np.isnan(cs_w_raw)):
            raise ValueError(
                f"Both Cs_int and Cs_w are missing for drug '{drug_name}'. "
                "At least one solubility value is required."
            )
        warnings.warn(
            f"Cs_int is missing for '{drug_name}'; falling back to "
            f"Cs_w = {cs_w_raw} mg/L.  Confirm this is appropriate for "
            "the intestinal dissolution model.",
            UserWarning,
            stacklevel=2,
        )
        row["Cs_int"] = None
        row["Csint"]  = float(cs_w_raw)
    else:
        row["Csint"] = float(cs_int_raw)

    # ---- replace float NaN with None for YAML safety ------------------------
    for key, val in row.items():
        if isinstance(val, float) and np.isnan(val):
            row[key] = None

    return row


# ---------------------------------------------------------------------------
# Physiology parameters  (pbpk_parameters_human_{sex}.xlsx)
# ---------------------------------------------------------------------------

def load_physiology(
    filepath: str | Path,
    sex: Literal["male", "female"],
) -> dict:
    """Load all physiology sheets from one of the two physiology workbooks.

    Parameters
    ----------
    filepath:
        Path to ``pbpk_parameters_human_male.xlsx`` or
        ``pbpk_parameters_human_female.xlsx``.  The caller selects the
        correct file; *sex* is used only for validation and metadata.
    sex:
        ``"male"`` or ``"female"``.

    Returns
    -------
    dict with the following keys:

    ``sex``  str
        The *sex* argument, stored for downstream traceability.
    ``general``  dict[str, float]
        Scalar parameters: weight, Htc, water_po, GET, SITT, GFR.
        Source: sheet ``parameters_general`` (key-value layout).
    ``organs``  pd.DataFrame
        15-organ table indexed by ``organ_name``.
        Columns: blood_flow, volume, f_vasc_vol, f_int_vol, density.
    ``acat``  pd.DataFrame
        7-segment GI table indexed by ``compartment``.
        Columns: volume_lum, length, diameter, pH, volume_ent, fraction_CO.
    ``partition_coeff_RR``  pd.DataFrame
        Rodgers–Rowland tissue composition, indexed by ``organ_name``.
        Columns are normalised to the canonical (male) names regardless of
        which file is read.  The ``thymus`` row is excluded from both sexes.
    ``partition_coeff_PT``  pd.DataFrame
        Poulin–Theil tissue composition, indexed by ``organ_name``.
        Columns: Vw, Vnl, Vph, Veis.
    ``physical_param``  dict[str, float]
        Dissolution constants: kb, avogadro_num, eta_w, temp.
        Source: sheet ``physical_param_dissolution`` (key-value layout).

    Raises
    ------
    ValueError
        If *sex* is not ``"male"`` or ``"female"``.
    """
    if sex not in ("male", "female"):
        raise ValueError(f"sex must be 'male' or 'female', got '{sex!r}'.")

    filepath = Path(filepath)

    # ---- general (key-value sheet) ------------------------------------------
    general_raw = _read_key_value_sheet(
        filepath, _PHYSIOLOGY_SHEETS["general"], key_col="parameter", val_col="value"
    )
    general = {k: float(v) for k, v in general_raw.items()}

    # ---- organs --------------------------------------------------------------
    organs_df = pd.read_excel(
        filepath, sheet_name=_PHYSIOLOGY_SHEETS["organs"], engine="openpyxl"
    )
    _require_columns(organs_df, ["organ_name", "blood_flow", "volume",
                                  "f_vasc_vol", "f_int_vol", "density"],
                     sheet=_PHYSIOLOGY_SHEETS["organs"])
    organs_df = organs_df.set_index("organ_name")

    # ---- ACAT ---------------------------------------------------------------
    acat_df = pd.read_excel(
        filepath, sheet_name=_PHYSIOLOGY_SHEETS["acat"], engine="openpyxl"
    )
    _require_columns(acat_df, ["compartment", "volume_lum", "pH"],
                     sheet=_PHYSIOLOGY_SHEETS["acat"])
    acat_df = acat_df.set_index("compartment")

    # ---- Rodgers–Rowland partition coefficients ------------------------------
    rr_df = pd.read_excel(
        filepath, sheet_name=_PHYSIOLOGY_SHEETS["rr"], engine="openpyxl"
    )
    rr_df = _normalise_rr_columns(rr_df, sex)
    rr_df = _drop_thymus(rr_df, sex, id_col="organ_name")
    rr_df = rr_df.set_index("organ_name")

    # ---- Poulin–Theil partition coefficients ---------------------------------
    pt_df = pd.read_excel(
        filepath, sheet_name=_PHYSIOLOGY_SHEETS["pt"], engine="openpyxl"
    )
    _require_columns(pt_df, ["organ_name", "Vw", "Vnl", "Vph", "Veis"],
                     sheet=_PHYSIOLOGY_SHEETS["pt"])
    pt_df = pt_df.set_index("organ_name")

    # ---- physical dissolution constants (key-value sheet) -------------------
    phys_raw = _read_key_value_sheet(
        filepath, _PHYSIOLOGY_SHEETS["physical"], key_col="parameter", val_col="value"
    )
    physical_param = {k: float(v) for k, v in phys_raw.items()}

    return {
        "sex":                sex,
        "general":            general,
        "organs":             organs_df,
        "acat":               acat_df,
        "partition_coeff_RR": rr_df,
        "partition_coeff_PT": pt_df,
        "physical_param":     physical_param,
    }


def _read_key_value_sheet(
    filepath: Path,
    sheet_name: str,
    key_col: str,
    val_col: str,
) -> dict:
    """Read a two-column key→value sheet and return a plain dict."""
    df = pd.read_excel(filepath, sheet_name=sheet_name, engine="openpyxl")
    _require_columns(df, [key_col, val_col], sheet=sheet_name)
    return dict(zip(df[key_col].astype(str), df[val_col]))


def _normalise_rr_columns(df: pd.DataFrame, sex: str) -> pd.DataFrame:
    """Rename female-file RR columns to the canonical (male-file) names.

    Only columns that are present in the DataFrame and appear in the
    rename map are touched.  If the file already uses canonical names
    (e.g. a future unified workbook), the function is a no-op.
    """
    if sex == "female":
        rename_map = {
            old: new
            for old, new in _RR_FEMALE_TO_CANONICAL.items()
            if old in df.columns
        }
        if rename_map:
            warnings.warn(
                f"Renaming female-file RR columns to canonical names: "
                f"{rename_map}",
                UserWarning,
                stacklevel=4,
            )
            df = df.rename(columns=rename_map)
    else:
        # Male file — verify all expected canonical columns are present
        expected_canonical = set(_RR_FEMALE_TO_CANONICAL.values()) | {"tc_a_p"}
        missing = expected_canonical - set(df.columns)
        if missing:
            warnings.warn(
                f"Male RR sheet is missing expected canonical columns: "
                f"{missing}.  Check workbook version.",
                UserWarning,
                stacklevel=4,
            )
    return df


def _drop_thymus(df: pd.DataFrame, sex: str, id_col: str) -> pd.DataFrame:
    """Remove the thymus row from the RR sheet if present.

    The male workbook contains a thymus row absent from the female
    workbook (dataset_spec §5 #2).  Dropping it from both files keeps
    the compartment lists identical across sexes.  If a future version
    of the model should include thymus, remove this function and add
    explicit handling in model/compartments.py instead.
    """
    if id_col in df.columns and _THYMUS in df[id_col].values:
        warnings.warn(
            f"Row '{_THYMUS}' found in {sex} RR sheet and excluded from "
            "both sexes to maintain consistent compartment lists "
            "(dataset_spec §5 #2).  Edit loaders._drop_thymus() to "
            "change this behaviour.",
            UserWarning,
            stacklevel=4,
        )
        df = df[df[id_col] != _THYMUS].reset_index(drop=True)
    return df


def _require_columns(
    df: pd.DataFrame, required: list[str], sheet: str
) -> None:
    """Raise ValueError if any required column is absent from *df*."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Sheet '{sheet}' is missing expected column(s): {missing}. "
            f"Found: {df.columns.tolist()}"
        )


# ---------------------------------------------------------------------------
# Clinical PK observations  (dataPK.xlsx)
# ---------------------------------------------------------------------------

def load_pk_observations(
    filepath: str | Path,
    drug_name: str,
) -> pd.DataFrame:
    """Load observed clinical PK data for one drug from ``dataPK.xlsx``.

    Parameters
    ----------
    filepath:
        Path to ``dataPK.xlsx``.
    drug_name:
        Sheet name matching the drug (e.g. ``"Midazolam"``).
        Case-sensitive, matching the workbook sheet tab name.

    Returns
    -------
    pd.DataFrame
        Columns: ID, time, PK, dose, route, inf_dur, schedule_ID, study,
        plus ``valid_pk`` (bool) — ``True`` where PK is a finite number
        usable for validation metrics.

        ``#N/A`` cells in the PK column (typically at time = 0) are read
        as ``NaN`` and flagged ``valid_pk = False`` (dataset_spec §5 #4).
        These rows are retained so time-zero points are available for
        plotting initial conditions.

    Raises
    ------
    ValueError
        If *drug_name* sheet does not exist in the workbook.
    """
    filepath = Path(filepath)

    xl = pd.ExcelFile(filepath, engine="openpyxl")
    if drug_name not in xl.sheet_names:
        raise ValueError(
            f"Sheet '{drug_name}' not found in '{filepath.name}'.\n"
            f"Available sheets: {xl.sheet_names}\n"
            f"Note: only 'Midazolam' is confirmed available "
            "(dataset_spec §5 #5)."
        )

    df = pd.read_excel(
        filepath,
        sheet_name=drug_name,
        engine="openpyxl",
        # Treat all common NA representations as NaN, including Excel #N/A
        na_values=["#N/A", "#NA", "NA", "N/A", "n/a", ""],
        keep_default_na=True,
    )

    # Coerce PK to numeric — catches any stray string that slipped through
    df["PK"] = pd.to_numeric(df["PK"], errors="coerce")

    df["valid_pk"] = df["PK"].notna()

    n_invalid = int((~df["valid_pk"]).sum())
    if n_invalid:
        warnings.warn(
            f"{n_invalid} row(s) with PK = NaN in sheet '{drug_name}' of "
            f"'{filepath.name}' (typically time = 0 entries).  These rows "
            "have valid_pk = False and must be excluded from RMSE / "
            "validation metric calculations.",
            UserWarning,
            stacklevel=2,
        )

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Minimal smoke test.  Run from the project root with:

        python -m parameters.loaders                           # uses defaults
        python -m parameters.loaders --data-dir /path/to/data # custom dir

    Expected directory layout:
        <data_dir>/
            library_drugs/drugsParam.xlsx
            library_drugs/dataPK.xlsx
            PBPK_parameters/pbpk_parameters_human_male.xlsx
            PBPK_parameters/pbpk_parameters_human_female.xlsx
    """

    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Smoke test for parameters/loaders.py"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the four source xlsx files (default: ./data/)",
    )
    parser.add_argument(
        "--drug",
        default="Midazolam",
        help="Drug name to load from drugsParam.xlsx (default: Midazolam)",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    drug_name: str = args.drug

    DRUGS_FILE    = data_dir / "library_drugs/drugsParam.xlsx"
    PK_OBS_FILE   = data_dir / "library_drugs/dataPK.xlsx"
    PHYS_MALE     = data_dir / "PBPK_parameters/pbpk_parameters_human_male.xlsx"
    PHYS_FEMALE   = data_dir / "PBPK_parameters/pbpk_parameters_human_female.xlsx"

    print("=" * 60)
    print("parameters/loaders.py  —  smoke test")
    print("=" * 60)

    all_passed = True

    # ------------------------------------------------------------------
    # 1. Drug parameters
    # ------------------------------------------------------------------
    print(f"\n[1] load_drug_params  (drug='{drug_name}')")
    if not DRUGS_FILE.exists():
        print(f"    SKIP — file not found: {DRUGS_FILE}")
    else:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                drug = load_drug_params(DRUGS_FILE, drug_name)

            print(f"    name       : {drug['name']}")
            print(f"    mw         : {drug.get('mw')} g/mol")
            print(f"    type       : {drug.get('type')}  (code={drug.get('type_code')})")
            print(f"    logPow     : {drug.get('logPow')}")
            print(f"    fup        : {drug.get('fup')}")
            print(f"    BP         : {drug.get('BP')}")
            print(f"    pKa        : {drug.get('pKa')}")
            print(f"    Cs_w       : {drug.get('Cs_w')} mg/L")
            print(f"    Cs_int     : {drug.get('Cs_int')} mg/L  (raw)")
            print(f"    Csint      : {drug.get('Csint')} mg/L  (resolved)")
            print(f"    Peff       : {drug.get('Peff')} × 10⁻⁴ cm/s")
            print(f"    Clh        : {drug.get('Clh')} L/h")
            print(f"    Clr        : {drug.get('Clr')} L/h")
            print(f"    Clent      : {drug.get('Clent')} L/h")
            if caught:
                for w in caught:
                    print(f"    WARNING: {w.message}")
            print("    PASS ✓")
        except Exception as exc:
            print(f"    FAIL ✗  {exc}")
            all_passed = False

    # ------------------------------------------------------------------
    # 2. Physiology — male
    # ------------------------------------------------------------------
    for sex, phys_file in [("male", PHYS_MALE), ("female", PHYS_FEMALE)]:
        print(f"\n[{'2' if sex == 'male' else '3'}] load_physiology  (sex='{sex}')")
        if not phys_file.exists():
            print(f"    SKIP — file not found: {phys_file}")
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                phys = load_physiology(phys_file, sex)

            g = phys["general"]
            print(f"    weight     : {g.get('weight')} kg")
            print(f"    Htc        : {g.get('Htc')}")
            print(f"    GFR        : {g.get('GFR')} L/h")
            print(f"    GET        : {g.get('GET')} h")
            print(f"    SITT       : {g.get('SITT')} h")

            organs = phys["organs"]
            print(f"    organs     : {len(organs)} rows  {organs.index.tolist()}")

            acat = phys["acat"]
            print(f"    ACAT       : {len(acat)} segments  {acat.index.tolist()}")

            rr = phys["partition_coeff_RR"]
            print(f"    RR columns : {rr.columns.tolist()}")
            print(f"    RR organs  : {rr.index.tolist()}")

            pt = phys["partition_coeff_PT"]
            print(f"    PT columns : {pt.columns.tolist()}")

            phys_p = phys["physical_param"]
            print(f"    kb         : {phys_p.get('kb')}")
            print(f"    eta_w      : {phys_p.get('eta_w')}")
            print(f"    temp       : {phys_p.get('temp')} K")

            if caught:
                for w in caught:
                    print(f"    WARNING: {w.message}")
            print("    PASS ✓")
        except Exception as exc:
            print(f"    FAIL ✗  {exc}")
            all_passed = False

    # ------------------------------------------------------------------
    # 4. Observed PK data
    # ------------------------------------------------------------------
    print(f"\n[4] load_pk_observations  (drug='{drug_name}')")
    if not PK_OBS_FILE.exists():
        print(f"    SKIP — file not found: {PK_OBS_FILE}")
    else:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pk_obs = load_pk_observations(PK_OBS_FILE, drug_name)

            print(f"    rows total : {len(pk_obs)}")
            print(f"    valid PK   : {pk_obs['valid_pk'].sum()}")
            print(f"    invalid PK : {(~pk_obs['valid_pk']).sum()}  (NaN at t=0)")
            print(f"    columns    : {pk_obs.columns.tolist()}")
            routes = pk_obs["route"].unique().tolist()
            print(f"    routes     : {routes}")
            studies = pk_obs["study"].unique().tolist()
            print(f"    studies    : {studies}")

            # Check that NaN rows are not used accidentally
            assert pk_obs.loc[~pk_obs["valid_pk"], "PK"].isna().all(), \
                "valid_pk flag is inconsistent with PK column"

            if caught:
                for w in caught:
                    print(f"    WARNING: {w.message}")
            print("    PASS ✓")
        except Exception as exc:
            print(f"    FAIL ✗  {exc}")
            all_passed = False

    # ------------------------------------------------------------------
    # 5. Error handling checks (no real files needed)
    # ------------------------------------------------------------------
    print("\n[5] Error handling")

    # 5a. Missing drug name
    if DRUGS_FILE.exists():
        try:
            load_drug_params(DRUGS_FILE, "__nonexistent_drug__")
            print("    FAIL ✗  KeyError not raised for unknown drug")
            all_passed = False
        except KeyError:
            print("    KeyError on unknown drug name  PASS ✓")
        except Exception as exc:
            print(f"    FAIL ✗  unexpected exception: {exc}")
            all_passed = False
    else:
        print("    SKIP 5a — drug file not found")

    # 5b. Invalid sex
    try:
        load_physiology("dummy.xlsx", "other")  # type: ignore[arg-type]
        print("    FAIL ✗  ValueError not raised for invalid sex")
        all_passed = False
    except ValueError:
        print("    ValueError on invalid sex               PASS ✓")

    # 5c. Missing PK sheet
    if PK_OBS_FILE.exists():
        try:
            load_pk_observations(PK_OBS_FILE, "__no_such_drug__")
            print("    FAIL ✗  ValueError not raised for missing sheet")
            all_passed = False
        except ValueError:
            print("    ValueError on missing PK sheet         PASS ✓")
        except Exception as exc:
            print(f"    FAIL ✗  unexpected exception: {exc}")
            all_passed = False
    else:
        print("    SKIP 5c — PK obs file not found")

    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    if all_passed:
        print("All checks passed.")
        sys.exit(0)
    else:
        print("One or more checks FAILED.")
        sys.exit(1)
"""
model/compartments.py
----------------------
Canonical state-vector layout for the PBPK-ACAT ODE system.

This module is the single source of truth for:

* The ordered name lists for PBPK organs and ACAT GI segments.
* ``STATE_NAMES`` — the ordered list of all 51 state variable names.
* ``STATE_INDEX`` — the mapping ``name → index`` in the flat ``y`` array
  passed to ``scipy.integrate.solve_ivp``.
* ``SLICES`` — contiguous ``slice`` objects for efficient NumPy sub-array
  extraction without building intermediate index lists.
* ``make_y0`` — builds the initial condition vector for PO and IV routes.
* ``validate_y`` — post-integration sanity check on the state vector.

Relationship to the R source
-----------------------------
RxODE registers state variables implicitly via ``d/dt(name)`` syntax; the
index of each variable within the solver's internal state vector is handled
by the framework.  In Python, ``scipy.integrate.solve_ivp`` requires an
explicit flat array, so the ordering must be declared here and held fixed
for the lifetime of a run.

The ordering reproduces the numbered comment block at the top of
``PBPK_model_rxode.R`` (lines 10–75), translated from 1-based (R) to
0-based (Python) indexing:

    R index  →  Python index  →  name
    ────────────────────────────────────────────────────
     1–15    →   0–14         →  PBPK organs (lungs … venous_blood)
    16–17    →  15–16         →  PBPK sinks  (sink_CLh, sink_CLr)
    18–24    →  17–23         →  ACAT solid  (stomach_s … ileum3_s)
    25–31    →  24–30         →  ACAT dissolved (stomach_d … ileum3_d)
    32–37    →  31–36         →  ACAT enterocytes (duodenum_e … ileum3_e)
    38–43    →  37–42         →  ACAT absorbed (duodenum_ea … ileum3_ea)
    44–49    →  43–48         →  ACAT cleared (duodenum_ec … ileum3_ec)
    50–51    →  49–50         →  ACAT sinks  (sink_s, sink_d)
    ────────────────────────────────────────────────────
    Total: 51 state variables

Note that ``stomach`` (PBPK organ, index 6) and ``stomach_s``/``stomach_d``
(ACAT solid/dissolved, indices 17/24) are *distinct* compartments: the PBPK
stomach is a systemic distribution compartment with blood flow, while the
ACAT stomach is part of the GI absorption cascade.

Public API
----------
PBPK_ORGANS   list[str]        — 15 organ names in xlsx row order
PBPK_SINKS    list[str]        — ["sink_CLh", "sink_CLr"]
ACAT_SEGMENTS list[str]        — 7 GI segment names in transit order
STATE_NAMES   list[str]        — all 51 state variable names in ODE order
STATE_INDEX   dict[str, int]   — name → flat-array index
N_STATES      int              — 51
SLICES        dict[str, slice] — named group slices for NumPy indexing

make_y0(dose, route, inf_dur)  -> np.ndarray
indices_for(group)             -> list[int]
validate_y(y, tol, label)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Final

import numpy as np

# Add project root to path so the module can be run directly as a script
# as well as imported from other packages.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pbpk.parameters.preprocessing import build_acat_name_lists, build_pbpk_name_lists


# ---------------------------------------------------------------------------
# Canonical compartment lists
# ---------------------------------------------------------------------------

#: PBPK organ names in the order they appear in ``parameters_organs`` sheet.
#: This order is fixed for the standard human physiology workbooks and must
#: agree with the xlsx row order — do not reorder without updating the xlsx.
#: Matches R comment lines 11–25 of ``PBPK_model_rxode.R`` (1-indexed).
PBPK_ORGANS: Final[list[str]] = [
    "lungs",          #  R=1,  py=0
    "brain",          #  R=2,  py=1
    "heart",          #  R=3,  py=2
    "kidneys",        #  R=4,  py=3
    "bone",           #  R=5,  py=4
    "muscle",         #  R=6,  py=5
    "stomach",        #  R=7,  py=6   ← PBPK distribution compartment
    "spleen",         #  R=8,  py=7
    "liver",          #  R=9,  py=8
    "gut",            #  R=10, py=9
    "pancreas",       #  R=11, py=10
    "skin",           #  R=12, py=11
    "fat",            #  R=13, py=12
    "arterial_blood", #  R=14, py=13
    "venous_blood",   #  R=15, py=14
]

#: PBPK sink compartments appended after the organ list.
#: R comment lines 28–29: ``16 sink liver``, ``17 sink kidney``.
PBPK_SINKS: Final[list[str]] = ["sink_CLh", "sink_CLr"]

#: ACAT GI segment names in luminal transit order (stomach → ileum3).
#: Enterocyte, absorbed, and cleared sub-lists omit ``stomach`` because
#: the stomach epithelium has no absorption compartment in this model.
ACAT_SEGMENTS: Final[list[str]] = [
    "stomach",    #  R=18/25, py=17/24  — solid/dissolved
    "duodenum",   #  R=19/26, py=18/25
    "jejunum1",   #  R=20/27, py=19/26
    "jejunum2",   #  R=21/28, py=20/27
    "ileum1",     #  R=22/29, py=21/28
    "ileum2",     #  R=23/30, py=22/29
    "ileum3",     #  R=24/31, py=23/30
]


# ---------------------------------------------------------------------------
# Derived state-vector structures (built once at module load)
# ---------------------------------------------------------------------------

_pbpk_names: dict[str, list[str]] = build_pbpk_name_lists(PBPK_ORGANS)
_acat_names: dict[str, list[str]] = build_acat_name_lists(ACAT_SEGMENTS)

#: Ordered list of all 51 state variable names.
#: Index in this list == index in the ``y`` array passed to the ODE.
STATE_NAMES: Final[list[str]] = _pbpk_names["all"] + _acat_names["all"]

#: Total number of state variables (51 for standard human + 7-segment ACAT).
N_STATES: Final[int] = len(STATE_NAMES)

#: Mapping from state variable name to its 0-based position in ``y``.
#:
#: Usage inside the ODE function::
#:
#:     from model.compartments import STATE_INDEX
#:     liver   = y[STATE_INDEX["liver"]]
#:     stomach_s = y[STATE_INDEX["stomach_s"]]
STATE_INDEX: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(STATE_NAMES)
}


# ---------------------------------------------------------------------------
# Contiguous group slices for fast NumPy indexing
# ---------------------------------------------------------------------------

def _build_slices(
    pbpk: dict[str, list[str]],
    acat: dict[str, list[str]],
    si: dict[str, int],
) -> dict[str, slice]:
    """Compute a contiguous ``slice`` for each named state group.

    Every group produced by ``build_pbpk_name_lists`` and
    ``build_acat_name_lists`` is stored contiguously in ``STATE_NAMES``.
    This function verifies contiguity at construction time and raises
    ``AssertionError`` if the layout has been accidentally reordered.
    """
    def _contig_slice(names: list[str]) -> slice:
        indices = [si[n] for n in names]
        expected = list(range(indices[0], indices[-1] + 1))
        assert indices == expected, (
            f"State group {names[0]!r}…{names[-1]!r} is not contiguous in "
            f"STATE_NAMES.  Expected indices {expected}, got {indices}."
        )
        return slice(indices[0], indices[-1] + 1)

    return {
        "pbpk_organs":      _contig_slice(pbpk["organs"]),
        "pbpk_sinks":       _contig_slice(pbpk["sinks"]),
        "pbpk_all":         _contig_slice(pbpk["all"]),
        "acat_solid":       _contig_slice(acat["solid"]),
        "acat_dissolved":   _contig_slice(acat["dissolved"]),
        "acat_enterocytes": _contig_slice(acat["enterocytes"]),
        "acat_absorbed":    _contig_slice(acat["absorbed"]),
        "acat_cleared":     _contig_slice(acat["cleared"]),
        "acat_sinks":       _contig_slice(acat["sinks"]),
        "acat_all":         _contig_slice(acat["all"]),
        "all":              slice(0, len(STATE_NAMES)),
    }


#: Contiguous ``slice`` objects for extracting named groups from ``y``.
#:
#: Usage::
#:
#:     from model.compartments import SLICES
#:     absorbed_total = y[SLICES["acat_absorbed"]].sum()
#:     pbpk_masses    = y[SLICES["pbpk_organs"]]
#:
#: All slices are verified contiguous at module load; an ``AssertionError``
#: at import time means ``STATE_NAMES`` has been reordered inconsistently.
SLICES: Final[dict[str, slice]] = _build_slices(
    _pbpk_names, _acat_names, STATE_INDEX
)


# ---------------------------------------------------------------------------
# Public helper functions
# ---------------------------------------------------------------------------

def indices_for(group: str) -> list[int]:
    """Return the flat-array indices for a named state group.

    Parameters
    ----------
    group:
        One of the keys in ``SLICES``:
        ``"pbpk_organs"``, ``"pbpk_sinks"``, ``"pbpk_all"``,
        ``"acat_solid"``, ``"acat_dissolved"``, ``"acat_enterocytes"``,
        ``"acat_absorbed"``, ``"acat_cleared"``, ``"acat_sinks"``,
        ``"acat_all"``, ``"all"``.

    Returns
    -------
    list[int]
        Indices into the ``y`` state vector for that group.

    Raises
    ------
    KeyError
        If *group* is not a recognised group name.
    """
    if group not in SLICES:
        raise KeyError(
            f"Unknown state group '{group}'.  "
            f"Valid groups: {sorted(SLICES)}."
        )
    s = SLICES[group]
    return list(range(s.start, s.stop))


def make_y0(
    dose: float,
    route: str,
    inf_dur: float | None = None,
) -> np.ndarray:
    """Build the initial condition vector ``y(t=0)`` for a single run.

    Parameters
    ----------
    dose:
        Total administered dose [mg].
    route:
        ``"PO"`` — oral dose; drug enters as solid particles in the ACAT
        stomach (``stomach_s``, index 17).

        ``"IV"`` — intravenous; for a bolus (``inf_dur`` is ``None`` or
        ``0``) the dose is placed directly in venous blood (``venous_blood``,
        index 14).  For an infusion (``inf_dur > 0``) the initial condition
        is all zeros — the drug enters through a time-dependent forcing
        term in the ODE (implemented in ``model/odes.py``).
    inf_dur:
        Infusion duration [h].  ``None`` or ``0`` means bolus.  Ignored
        for ``route="PO"``.

    Returns
    -------
    np.ndarray, shape ``(N_STATES,)``
        Float64 initial condition vector.  All entries are zero except
        for the single entry determined by *route* and *inf_dur*.

    Raises
    ------
    ValueError
        If *dose* is negative or *route* is not ``"PO"`` or ``"IV"``.
    """
    if dose < 0:
        raise ValueError(f"dose must be non-negative; got {dose} mg.")

    route_upper = str(route).strip().upper()
    if route_upper not in ("PO", "IV"):
        raise ValueError(
            f"route must be 'PO' or 'IV'; got '{route}'.  "
            "IV infusion is also 'IV' — use inf_dur > 0 to indicate "
            "an infusion rather than a bolus."
        )

    y0 = np.zeros(N_STATES, dtype=np.float64)

    if route_upper == "PO":
        # Oral dose: all drug starts as undissolved solid in the ACAT stomach.
        # R model: stomach_s receives the dose; dissolution then proceeds
        # according to the Noyes–Whitney equation driven by Kd1 in the ODE.
        y0[STATE_INDEX["stomach_s"]] = dose

    else:  # IV
        is_bolus = inf_dur is None or inf_dur == 0.0
        if is_bolus:
            # Bolus: instantaneous addition to venous blood.
            # R model equivalent: event table with amt at t=0, cmt=venous_blood.
            y0[STATE_INDEX["venous_blood"]] = dose
        else:
            # Infusion: drug enters at a constant rate for inf_dur hours.
            # Initial condition is zeros; the ODE odes.py handles the
            # rate = dose / inf_dur [mg/h] as a time-dependent input.
            if inf_dur < 0:
                raise ValueError(
                    f"inf_dur must be non-negative; got {inf_dur} h."
                )
            warnings.warn(
                f"IV infusion route: y0 is all zeros.  "
                f"Infusion rate = {dose/inf_dur:.4g} mg/h will be applied "
                f"for {inf_dur} h inside the ODE.  Ensure model/odes.py "
                "handles the infusion forcing term correctly.",
                UserWarning,
                stacklevel=2,
            )
            # y0 stays all zeros

    return y0


def validate_y(
    y: np.ndarray,
    tol: float = -1e-9,
    label: str = "y",
) -> None:
    """Check that a state vector is physically plausible.

    Intended for post-integration sanity checks, not as a guard inside
    the ODE itself (which would be called millions of times).

    Parameters
    ----------
    y:
        State vector to validate, shape ``(N_STATES,)`` or
        ``(N_STATES, n_timepoints)``.
    tol:
        Negative values below this threshold trigger an error.  The
        default (``-1e-9``) tolerates tiny numerical negatives produced
        by the ODE solver without alarming on genuine mass-conservation
        violations.  Pass ``0.0`` for strict non-negativity.
    label:
        Name used in error messages (e.g. ``"y_final"`` or ``"result"``).

    Raises
    ------
    ValueError
        If the first dimension of *y* does not equal ``N_STATES``.
    RuntimeWarning
        If any value is below *tol* but above ``-1e-6`` (suspicious but
        possibly acceptable numerical noise).
    ValueError
        If any value is below ``-1e-6`` (likely a genuine mass-conservation
        failure that warrants investigation).
    """
    y = np.asarray(y)
    if y.shape[0] != N_STATES:
        raise ValueError(
            f"Expected first dimension {N_STATES} for '{label}'; "
            f"got shape {y.shape}."
        )

    min_val = float(np.min(y))

    if min_val < -1e-6:
        idx = int(np.argmin(y) % N_STATES)  # works for 1-D and 2-D
        raise ValueError(
            f"'{label}' has a strongly negative value {min_val:.3e} "
            f"at state '{STATE_NAMES[idx]}' (index {idx}).  "
            "This likely indicates a mass-conservation failure; check "
            "ODE parameters and solver tolerances."
        )
    if min_val < tol:
        idx = int(np.argmin(y) % N_STATES)
        warnings.warn(
            f"'{label}' has a mildly negative value {min_val:.3e} at "
            f"state '{STATE_NAMES[idx]}' (index {idx}).  This is within "
            "typical ODE solver numerical noise.",
            RuntimeWarning,
            stacklevel=2,
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained smoke test — no xlsx files required.

    Run from the project root:
        python -m model.compartments
    """
    import warnings as _warnings

    all_passed = True

    def _check(label: str, condition: bool, detail: str = "") -> None:
        global all_passed
        tag = "PASS ✓" if condition else f"FAIL ✗  {detail}"
        print(f"    {label:<60} {tag}")
        if not condition:
            all_passed = False

    print("=" * 70)
    print("model/compartments.py  —  smoke test")
    print("=" * 70)

    # ------------------------------------------------------------------
    # [1] Basic counts
    # ------------------------------------------------------------------
    print("\n[1] Basic counts")

    _check("N_STATES == 51",               N_STATES == 51,
           f"got {N_STATES}")
    _check("len(STATE_NAMES) == 51",       len(STATE_NAMES) == 51)
    _check("len(STATE_INDEX) == 51",       len(STATE_INDEX) == 51)
    _check("len(PBPK_ORGANS) == 15",       len(PBPK_ORGANS) == 15)
    _check("len(PBPK_SINKS) == 2",         len(PBPK_SINKS) == 2)
    _check("len(ACAT_SEGMENTS) == 7",      len(ACAT_SEGMENTS) == 7)

    # ------------------------------------------------------------------
    # [2] STATE_INDEX is a bijection
    # ------------------------------------------------------------------
    print("\n[2] STATE_INDEX is a bijection")

    all_unique_names    = len(set(STATE_NAMES)) == N_STATES
    all_unique_indices  = len(set(STATE_INDEX.values())) == N_STATES
    indices_cover_range = set(STATE_INDEX.values()) == set(range(N_STATES))
    round_trip          = all(STATE_NAMES[STATE_INDEX[n]] == n
                               for n in STATE_NAMES)

    _check("All state names are unique",       all_unique_names)
    _check("All indices are unique",           all_unique_indices)
    _check("Indices cover 0 … 50 exactly",    indices_cover_range)
    _check("Round-trip STATE_NAMES[STATE_INDEX[n]] == n", round_trip)

    # ------------------------------------------------------------------
    # [3] Spot-checks against R comment numbering (R 1-based → py 0-based)
    # ------------------------------------------------------------------
    print("\n[3] R-comment index spot-checks  (R 1-based → Python 0-based)")

    r_checks = [
        # (R_1based, expected_name)
        ( 1,  "lungs"),
        ( 7,  "stomach"),        # PBPK organ, NOT ACAT
        (15,  "venous_blood"),
        (16,  "sink_CLh"),
        (17,  "sink_CLr"),
        (18,  "stomach_s"),      # first ACAT solid — distinct from PBPK stomach
        (24,  "ileum3_s"),
        (25,  "stomach_d"),
        (31,  "ileum3_d"),
        (32,  "duodenum_e"),     # first enterocyte — stomach skipped
        (37,  "ileum3_e"),
        (38,  "duodenum_ea"),
        (43,  "ileum3_ea"),
        (44,  "duodenum_ec"),
        (49,  "ileum3_ec"),
        (50,  "sink_s"),
        (51,  "sink_d"),
    ]

    for r_idx, expected in r_checks:
        py_idx  = r_idx - 1
        actual  = STATE_NAMES[py_idx]
        matches = actual == expected
        _check(f"R={r_idx:2d} → py[{py_idx:2d}] == '{expected}'",
               matches, f"got '{actual}'")

    # ------------------------------------------------------------------
    # [4] SLICES: counts and contiguity
    # ------------------------------------------------------------------
    print("\n[4] SLICES — counts and contiguity")

    expected_counts = {
        "pbpk_organs":      15,
        "pbpk_sinks":        2,
        "pbpk_all":         17,
        "acat_solid":        7,
        "acat_dissolved":    7,
        "acat_enterocytes":  6,
        "acat_absorbed":     6,
        "acat_cleared":      6,
        "acat_sinks":        2,
        "acat_all":         34,
        "all":              51,
    }

    for grp, expected_n in expected_counts.items():
        s = SLICES[grp]
        n = s.stop - s.start
        _check(f"SLICES['{grp}'] has {expected_n} entries",
               n == expected_n, f"got {n}")

    # Sinks abut organs with no gap
    _check("pbpk_organs ends where pbpk_sinks begins",
           SLICES["pbpk_organs"].stop == SLICES["pbpk_sinks"].start)
    _check("pbpk_all ends where acat_solid begins",
           SLICES["pbpk_all"].stop == SLICES["acat_solid"].start)
    _check("acat_solid ends where acat_dissolved begins",
           SLICES["acat_solid"].stop == SLICES["acat_dissolved"].start)
    _check("acat_enterocytes starts where acat_dissolved ends",
           SLICES["acat_dissolved"].stop == SLICES["acat_enterocytes"].start)
    _check("acat_sinks ends at N_STATES",
           SLICES["acat_sinks"].stop == N_STATES)

    # ------------------------------------------------------------------
    # [5] indices_for
    # ------------------------------------------------------------------
    print("\n[5] indices_for")

    pbpk_idx = indices_for("pbpk_organs")
    _check("indices_for('pbpk_organs') has 15 entries", len(pbpk_idx) == 15)
    _check("indices_for('pbpk_organs')[0] == 0",        pbpk_idx[0] == 0)
    _check("indices_for('pbpk_organs')[-1] == 14",      pbpk_idx[-1] == 14)

    acat_e_idx = indices_for("acat_enterocytes")
    _check("indices_for('acat_enterocytes') has 6 entries", len(acat_e_idx) == 6)
    _check("indices_for('acat_enterocytes')[0] == 31",      acat_e_idx[0] == 31)
    _check("indices_for('acat_enterocytes')[-1] == 36",     acat_e_idx[-1] == 36)

    try:
        indices_for("nonexistent_group")
        _check("KeyError on unknown group",  False, "no exception raised")
    except KeyError:
        _check("KeyError on unknown group",  True)

    # ------------------------------------------------------------------
    # [6] make_y0 — PO route
    # ------------------------------------------------------------------
    print("\n[6] make_y0 — PO (oral)")

    DOSE = 5.0   # mg
    y0_po = make_y0(DOSE, "PO")

    _check("y0_po shape is (51,)",           y0_po.shape == (N_STATES,))
    _check("y0_po dtype is float64",         y0_po.dtype == np.float64)
    _check("y0_po sums to dose",             abs(y0_po.sum() - DOSE) < 1e-12)
    _check("stomach_s receives dose",
           abs(y0_po[STATE_INDEX["stomach_s"]] - DOSE) < 1e-12)
    _check("venous_blood is zero",
           y0_po[STATE_INDEX["venous_blood"]] == 0.0)
    _check("all PBPK compartments are zero",
           y0_po[SLICES["pbpk_all"]].sum() == 0.0)
    _check("only one non-zero entry",        (y0_po != 0.0).sum() == 1)

    # Case-insensitive route
    y0_po_lower = make_y0(DOSE, "po")
    _check("Route 'po' accepted (case-insensitive)",
           np.array_equal(y0_po, y0_po_lower))

    # ------------------------------------------------------------------
    # [7] make_y0 — IV bolus
    # ------------------------------------------------------------------
    print("\n[7] make_y0 — IV bolus")

    y0_iv = make_y0(DOSE, "IV")

    _check("y0_iv sums to dose",             abs(y0_iv.sum() - DOSE) < 1e-12)
    _check("venous_blood receives dose",
           abs(y0_iv[STATE_INDEX["venous_blood"]] - DOSE) < 1e-12)
    _check("stomach_s is zero",
           y0_iv[STATE_INDEX["stomach_s"]] == 0.0)
    _check("all ACAT compartments are zero",
           y0_iv[SLICES["acat_all"]].sum() == 0.0)
    _check("only one non-zero entry",        (y0_iv != 0.0).sum() == 1)

    # inf_dur=0 treated as bolus
    y0_bolus = make_y0(DOSE, "IV", inf_dur=0.0)
    _check("inf_dur=0 treated same as bolus",
           np.array_equal(y0_iv, y0_bolus))

    # ------------------------------------------------------------------
    # [8] make_y0 — IV infusion
    # ------------------------------------------------------------------
    print("\n[8] make_y0 — IV infusion")

    with _warnings.catch_warnings(record=True) as w_inf:
        _warnings.simplefilter("always")
        y0_inf = make_y0(DOSE, "IV", inf_dur=2.0)

    _check("y0_inf is all zeros",            y0_inf.sum() == 0.0)
    _check("UserWarning emitted for infusion",
           any("Infusion rate" in str(w.message) for w in w_inf))

    # ------------------------------------------------------------------
    # [9] make_y0 — error cases
    # ------------------------------------------------------------------
    print("\n[9] make_y0 — error cases")

    for bad_route in ("SC", "IM", "", "oral"):
        try:
            make_y0(DOSE, bad_route)
            _check(f"ValueError on route='{bad_route}'", False, "no exception")
        except ValueError:
            _check(f"ValueError on route='{bad_route}'", True)

    try:
        make_y0(-1.0, "PO")
        _check("ValueError on negative dose", False, "no exception")
    except ValueError:
        _check("ValueError on negative dose", True)

    try:
        make_y0(DOSE, "IV", inf_dur=-1.0)
        _check("ValueError on negative inf_dur", False, "no exception")
    except ValueError:
        _check("ValueError on negative inf_dur", True)

    # Zero dose is allowed (e.g. blank run)
    y0_zero = make_y0(0.0, "PO")
    _check("Zero dose accepted", y0_zero.sum() == 0.0)

    # ------------------------------------------------------------------
    # [10] validate_y
    # ------------------------------------------------------------------
    print("\n[10] validate_y")

    y_ok  = make_y0(DOSE, "PO")
    y_neg_small = y_ok.copy(); y_neg_small[0] = -5e-9    # below tol, above -1e-6
    y_neg_bad   = y_ok.copy(); y_neg_bad[0]   = -5e-6    # below -1e-6

    # Valid y passes silently
    try:
        validate_y(y_ok)
        _check("Valid y passes validate_y", True)
    except Exception as exc:
        _check("Valid y passes validate_y", False, str(exc))

    # Mildly negative → RuntimeWarning, no exception
    with _warnings.catch_warnings(record=True) as w_mild:
        _warnings.simplefilter("always")
        try:
            validate_y(y_neg_small, label="y_mild")
            mild_warned = any(issubclass(w.category, RuntimeWarning)
                              for w in w_mild)
            _check("Mild negative → RuntimeWarning, no exception", mild_warned)
        except ValueError as exc:
            _check("Mild negative → RuntimeWarning, no exception",
                   False, str(exc))

    # Strongly negative → ValueError
    try:
        validate_y(y_neg_bad, label="y_bad")
        _check("Strong negative → ValueError", False, "no exception raised")
    except ValueError:
        _check("Strong negative → ValueError", True)

    # Wrong shape
    try:
        validate_y(np.zeros(10))
        _check("Wrong shape → ValueError", False, "no exception raised")
    except ValueError:
        _check("Wrong shape → ValueError", True)

    # 2-D input (time series) accepted
    y_2d = np.tile(y_ok, (50, 1)).T   # shape (51, 50)
    try:
        validate_y(y_2d)
        _check("2-D time-series array accepted", True)
    except Exception as exc:
        _check("2-D time-series array accepted", False, str(exc))

    # ------------------------------------------------------------------
    # [11] PBPK 'stomach' vs ACAT 'stomach_s/stomach_d' are distinct
    # ------------------------------------------------------------------
    print("\n[11] PBPK stomach vs ACAT stomach compartments")

    pbpk_st_idx  = STATE_INDEX["stomach"]
    acat_st_s    = STATE_INDEX["stomach_s"]
    acat_st_d    = STATE_INDEX["stomach_d"]

    _check("PBPK stomach index != ACAT stomach_s index",
           pbpk_st_idx != acat_st_s)
    _check("PBPK stomach index != ACAT stomach_d index",
           pbpk_st_idx != acat_st_d)
    _check("PBPK stomach in pbpk_organs slice",
           SLICES["pbpk_organs"].start <= pbpk_st_idx < SLICES["pbpk_organs"].stop)
    _check("ACAT stomach_s in acat_solid slice",
           SLICES["acat_solid"].start <= acat_st_s < SLICES["acat_solid"].stop)

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    if all_passed:
        print("All checks passed.")
        raise SystemExit(0)
    else:
        print("One or more checks FAILED.")
        raise SystemExit(1)

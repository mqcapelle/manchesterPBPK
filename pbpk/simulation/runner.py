"""
simulation/runner.py
---------------------
Orchestrates a single PBPK-ACAT simulation run end-to-end.

Responsibilities
----------------
1. Build initial conditions from the dosing regimen.
2. Serialise the complete parameter state to a YAML config file **before**
   the solver is called, so every run is reproducible even if it crashes.
3. Solve the ODE with ``scipy.integrate.solve_ivp``.
4. Compute post-processing outputs: plasma concentration, fraction absorbed,
   fraction eliminated, AUC, Cmax, tmax.
5. Write results to a CSV file.

Sensitivity analysis / multiprocessing design
----------------------------------------------
Two primitives make the runner composable for Layer 2 sweeps:

``get_param(params, path)``
    Read a parameter by dot-separated path, e.g. ``"drug.Clh"``.

``mutate_param(params, path, new_value)``
    Return a **deep copy** of ``params`` with one value changed.  The
    original is never touched.  Path supports plain scalars
    (``"drug.Clh"``, ``"kp.liver"``, ``"physiology.general.GFR"``) and
    DataFrame cells (``"physiology.organs.liver.blood_flow"``,
    ``"physiology.acat.duodenum.pH"``).

``simulation_worker(job)``
    Module-level function accepting a plain dict ``job`` — picklable by
    ``multiprocessing.Pool`` without any closure state.

Typical Layer 2 usage::

    from multiprocessing import Pool
    from simulation.runner import (
        run_simulation, get_param, mutate_param,
        build_run_id, simulation_worker
    )

    base = assemble_params(...)
    nominal_clh = get_param(base, "drug.Clh")
    multipliers = np.logspace(-1, 1, 21)        # 0.1× … 10×

    jobs = []
    for m in multipliers:
        p = mutate_param(base, "drug.Clh", nominal_clh * m)
        p["sensitivity"] = {
            "swept_param":       "drug.Clh",
            "swept_multiplier":  float(m),
            "swept_value":       float(nominal_clh * m),
            "nominal_value":     float(nominal_clh),
        }
        jobs.append({"params": p, "run_id": build_run_id(),
                     "exp_dir": "data/simulations/exp_clh_sweep"})

    with Pool(8) as pool:
        rows = pool.map(simulation_worker, jobs)

    pd.DataFrame(rows).to_csv("aggregated_clh.csv", index=False)

Public API
----------
SimulationResult   dataclass
build_run_id()     -> str
get_param()        -> Any
mutate_param()     -> dict
run_simulation()   -> SimulationResult
write_config_yaml()
write_results_csv()
simulation_worker()  (module-level, picklable)
"""

from __future__ import annotations

import copy
import math
import sys
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.integrate import solve_ivp, trapezoid

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pbpk.model.compartments import (
    ACAT_SEGMENTS,
    N_STATES,
    PBPK_ORGANS,
    SLICES,
    STATE_INDEX,
    make_y0,
    validate_y,
)
from pbpk.model.odes import compute_plasma_conc, pbpk_acat_odes, prepare_ode_params


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Indices of all accumulation sinks that count as "eliminated" drug.
#: Includes hepatic clearance (sink_CLh), renal clearance (sink_CLr),
#: gut-wall metabolism (*_ec), and colonic transit (sink_s, sink_d).
#: Excludes *_ea (absorption trackers) — those represent drug in circulation.
_ELIM_SLICE_KEYS = ("pbpk_sinks", "acat_cleared", "acat_sinks")

#: Default solver settings used when params["solver"] is absent.
_DEFAULT_SOLVER: dict = {
    "method": "LSODA",
    "rtol":   1e-6,
    "atol":   1e-9,
    "t_span": [0.0, 24.0],
    "t_eval": None,
}

#: Top-level physiology keys that are plain dicts (not DataFrames).
_PHYSIO_SCALAR_KEYS = (
    "sex", "general", "physical_param", "partition_method"
)

#: Dataset_spec §2 columns included in the YAML physiology/organs sub-dict.
_ORGAN_YAML_COLS = (
    "blood_flow", "volume", "f_vasc_vol", "f_int_vol", "density", "weight_kg"
)
#: Dataset_spec §2 columns included in the YAML physiology/acat sub-dict.
_ACAT_YAML_COLS = (
    "volume_lum", "length", "diameter", "pH", "volume_ent", "fraction_CO"
)


# ---------------------------------------------------------------------------
# YAML serialisation helpers
# ---------------------------------------------------------------------------

def _to_native(obj: Any) -> Any:
    """Recursively convert numpy / pandas types to plain Python for YAML."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return [_to_native(v) for v in obj.tolist()]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    return obj


def _df_rows_to_dict(df: pd.DataFrame, cols: tuple[str, ...]) -> dict:
    """Convert selected DataFrame columns to ``{row_label: {col: value}}``."""
    out: dict = {}
    available = [c for c in cols if c in df.columns]
    for idx_label in df.index:
        row: dict = {}
        for col in available:
            val = df.loc[idx_label, col]
            row[col] = _to_native(val)
        out[str(idx_label)] = row
    return out


class _FloatRepresenter(yaml.Dumper):
    """YAML Dumper that renders None as ``null`` and floats compactly."""
    pass


_FloatRepresenter.add_representer(
    type(None),
    lambda dumper, _: dumper.represent_scalar("tag:yaml.org,2002:null", "null"),
)
_FloatRepresenter.add_representer(
    float,
    lambda dumper, v: dumper.represent_scalar(
        "tag:yaml.org,2002:float", "null" if (math.isnan(v) or math.isinf(v)) else repr(v)
    ),
)


# ---------------------------------------------------------------------------
# SimulationResult
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """Output container for a single PBPK-ACAT simulation run.

    Attributes
    ----------
    run_id : str
        Unique identifier matching the YAML config and CSV results filenames.
    t : np.ndarray, shape (n_t,)
        Time points [h].
    y : np.ndarray, shape (N_STATES=51, n_t)
        Full state matrix [mg].
    C_plasma : np.ndarray, shape (n_t,)
        Venous plasma drug concentration [mg/L].
    f_abs : np.ndarray, shape (n_t,)
        Cumulative fraction absorbed from GI enterocytes into portal blood
        (derived from the ``*_ea`` absorption-tracker states).
    f_elim : np.ndarray, shape (n_t,)
        Cumulative fraction eliminated (hepatic + renal clearance +
        gut-wall metabolism + colonic transit).
    success : bool
        Whether ``solve_ivp`` converged.
    message : str
        Solver status message.
    config_path : Path | None
        Path to the YAML config written before the solve call.
    results_path : Path | None
        Path to the CSV results file written after the solve call.
    """

    run_id:       str
    t:            np.ndarray
    y:            np.ndarray
    C_plasma:     np.ndarray
    f_abs:        np.ndarray
    f_elim:       np.ndarray
    success:      bool
    message:      str
    config_path:  Path | None = None
    results_path: Path | None = None

    @property
    def summary(self) -> dict:
        """Scalar summary metrics computed from ``C_plasma``.

        Returns
        -------
        dict with keys ``AUC`` [mg·h/L], ``Cmax`` [mg/L], ``tmax`` [h],
        ``f_abs_final`` [—], ``f_elim_final`` [—].
        """
        if self.t is None or len(self.t) < 2:
            return {}
        AUC  = float(trapezoid(self.C_plasma, self.t))
        imax = int(np.argmax(self.C_plasma))
        return {
            "AUC":         AUC,
            "Cmax":        float(self.C_plasma[imax]),
            "tmax":        float(self.t[imax]),
            "f_abs_final": float(self.f_abs[-1]),
            "f_elim_final":float(self.f_elim[-1]),
        }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def build_run_id() -> str:
    """Return a unique run identifier (UUID4 hex string)."""
    return uuid.uuid4().hex


def get_param(params: dict, param_path: str) -> Any:
    """Read a parameter value by dot-separated path.

    Parameters
    ----------
    params:
        Assembled parameter dict from ``preprocessing.assemble_params``.
    param_path:
        Dot-separated path.  Supported formats:

        * ``"drug.Clh"`` — scalar in a nested dict
        * ``"kp.liver"`` — scalar in the kp dict
        * ``"physiology.general.GFR"`` — scalar in a nested dict
        * ``"physiology.organs.liver.blood_flow"`` — DataFrame cell
        * ``"physiology.acat.duodenum.pH"`` — DataFrame cell

    Returns
    -------
    Any
        The value at the specified path.

    Raises
    ------
    KeyError
        If any intermediate key is missing.
    """
    parts = param_path.split(".")
    if (
        len(parts) == 4
        and parts[0] == "physiology"
        and parts[1] in ("organs", "acat")
    ):
        df = params["physiology"][parts[1]]
        return df.loc[parts[2], parts[3]]

    target: Any = params
    for part in parts:
        target = target[part]
    return target


def mutate_param(
    params: dict,
    param_path: str,
    new_value: Any,
) -> dict:
    """Return a **deep copy** of ``params`` with one parameter replaced.

    The original ``params`` is never mutated; this is safe for passing
    to separate processes in a multiprocessing pool.

    Parameters
    ----------
    params:
        Source parameter dict.
    param_path:
        Dot-separated path (see ``get_param`` for supported formats).
    new_value:
        Replacement value.

    Returns
    -------
    dict
        New parameter dict with the single change applied.

    Notes
    -----
    If you sweep ``drug.logPow`` or ``drug.fup`` (which affect Kp), you
    must also recompute ``kp`` with ``partition_coeff.compute_kp`` and
    update it in the returned dict before calling ``run_simulation``.
    Changes to clearance parameters (``drug.Clh``, ``drug.Clr``,
    ``drug.Clent``, ``drug.Peff``, etc.) do **not** affect Kp and require
    no further action.
    """
    new_params = copy.deepcopy(params)
    parts = param_path.split(".")

    if (
        len(parts) == 4
        and parts[0] == "physiology"
        and parts[1] in ("organs", "acat")
    ):
        # DataFrame cell: physiology.{organs|acat}.<row>.<col>
        df_key, row_key, col_key = parts[1], parts[2], parts[3]
        df_copy = new_params["physiology"][df_key].copy()
        df_copy.loc[row_key, col_key] = new_value
        new_params["physiology"][df_key] = df_copy
    else:
        # Nested dict scalar
        target = new_params
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = new_value

    return new_params


# ---------------------------------------------------------------------------
# YAML config writer
# ---------------------------------------------------------------------------

def _build_yaml_dict(params: dict, run_id: str) -> dict:
    """Convert params to a YAML-serialisable dict matching dataset_spec §2."""
    physio = params.get("physiology", {})
    dosing = params.get("dosing", {})
    solver = params.get("solver", {})

    # ---- meta -----------------------------------------------------------
    meta = {
        "run_id":      run_id,
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "layer":       params.get("meta", {}).get("layer", 1),
        "random_seed": params.get("meta", {}).get("random_seed", None),
    }

    # ---- drug -----------------------------------------------------------
    drug_keys = (
        "name", "mw", "type", "logPow", "fup", "BP", "pKa",
        "r", "rho", "Cs_w", "Cs_int", "Csint", "pH_ref",
        "Peff", "Clh", "Clr", "Clent", "specie",
        # derived
        "Pow", "Dvow_s", "Diff", "ht",
    )
    drug_yaml = {k: _to_native(params.get("drug", {}).get(k)) for k in drug_keys}

    # ---- dosing ---------------------------------------------------------
    dosing_yaml = _to_native({
        "dose":        dosing.get("dose"),
        "route":       dosing.get("route"),
        "inf_dur":     dosing.get("inf_dur"),
        "t_start":     dosing.get("t_start", 0.0),
        "schedule_id": dosing.get("schedule_id", ""),
    })

    # ---- physiology -----------------------------------------------------
    phys_general = _to_native(physio.get("general", {}))

    organs_df = physio.get("organs")
    organs_yaml = (
        _df_rows_to_dict(organs_df, _ORGAN_YAML_COLS)
        if organs_df is not None else {}
    )

    acat_df = physio.get("acat")
    acat_yaml = (
        _df_rows_to_dict(acat_df, _ACAT_YAML_COLS)
        if acat_df is not None else {}
    )

    physio_yaml = {
        "sex":               physio.get("sex"),
        "partition_method":  physio.get("partition_method"),
        "general":           phys_general,
        "organs":            organs_yaml,
        "acat":              acat_yaml,
        "physical_param":    _to_native(physio.get("physical_param", {})),
    }
    # Flatten common general scalars to the physiology top level
    # (matches dataset_spec §2 schema)
    for k in ("weight", "Htc", "GFR", "water_po", "GET", "SITT"):
        physio_yaml[k] = phys_general.get(k)

    # ---- kp -------------------------------------------------------------
    kp_yaml = _to_native(params.get("kp", {}))

    # ---- solver ---------------------------------------------------------
    t_eval_raw = solver.get("t_eval", _DEFAULT_SOLVER["t_eval"])
    t_eval_yaml = (
        _to_native(t_eval_raw)
        if t_eval_raw is not None
        else None
    )
    solver_yaml = _to_native({
        "t_span":  solver.get("t_span", _DEFAULT_SOLVER["t_span"]),
        "t_eval":  t_eval_yaml,
        "method":  solver.get("method", _DEFAULT_SOLVER["method"]),
        "rtol":    solver.get("rtol",   _DEFAULT_SOLVER["rtol"]),
        "atol":    solver.get("atol",   _DEFAULT_SOLVER["atol"]),
    })

    out = {
        "meta":       meta,
        "drug":       drug_yaml,
        "dosing":     dosing_yaml,
        "physiology": physio_yaml,
        "kp":         kp_yaml,
        "solver":     solver_yaml,
    }

    # ---- optional layer-specific sections -------------------------------
    if "sensitivity" in params:
        out["sensitivity"] = _to_native(params["sensitivity"])
    if "population" in params:
        out["population"] = _to_native(params["population"])

    return out


def write_config_yaml(
    params: dict,
    run_id: str,
    filepath: str | Path,
) -> None:
    """Write a full simulation config to ``filepath`` (dataset_spec §2).

    The file is written **before** the ODE solver is called so every run
    is reproducible even if integration fails.

    Parameters
    ----------
    params:
        Assembled parameter dict from ``preprocessing.assemble_params``.
    run_id:
        Unique run identifier embedded in the YAML ``meta`` block.
    filepath:
        Destination path (created including parent directories).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = _build_yaml_dict(params, run_id)
    with filepath.open("w", encoding="utf-8") as fh:
        yaml.dump(data, fh, Dumper=_FloatRepresenter,
                  default_flow_style=False, allow_unicode=True,
                  sort_keys=False)


# ---------------------------------------------------------------------------
# Fraction calculators
# ---------------------------------------------------------------------------

def _compute_fractions(
    y_matrix: np.ndarray,
    dose: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative fraction absorbed and eliminated at each time point.

    Parameters
    ----------
    y_matrix:
        Shape ``(N_STATES, n_t)`` — the full state matrix from ``solve_ivp``.
    dose:
        Total administered dose [mg].

    Returns
    -------
    f_abs : np.ndarray, shape (n_t,)
        Fraction absorbed = sum of ``*_ea`` tracker states / dose.
        The ``*_ea`` compartments accumulate all drug that crossed the
        enterocyte wall into the portal blood (dataset_spec §3).

    f_elim : np.ndarray, shape (n_t,)
        Fraction eliminated = sum of all irreversible sinks / dose:
        ``sink_CLh`` + ``sink_CLr`` + ``*_ec`` + ``sink_s`` + ``sink_d``.
    """
    if dose == 0.0:
        n_t = y_matrix.shape[1]
        return np.zeros(n_t), np.zeros(n_t)

    # Cumulative fraction absorbed (absorption trackers)
    abs_rows = slice(SLICES["acat_absorbed"].start, SLICES["acat_absorbed"].stop)
    f_abs = y_matrix[abs_rows, :].sum(axis=0) / dose

    # Cumulative fraction eliminated (all irreversible sinks)
    elim_rows = np.r_[
        SLICES["pbpk_sinks"].start : SLICES["pbpk_sinks"].stop,
        SLICES["acat_cleared"].start: SLICES["acat_cleared"].stop,
        SLICES["acat_sinks"].start  : SLICES["acat_sinks"].stop,
    ]
    f_elim = y_matrix[elim_rows, :].sum(axis=0) / dose

    return np.clip(f_abs, 0.0, 1.0), np.clip(f_elim, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Results CSV writer
# ---------------------------------------------------------------------------

def write_results_csv(
    result: SimulationResult,
    filepath: str | Path,
) -> None:
    """Write per-timepoint results to CSV (dataset_spec §3).

    Columns: ``run_id``, ``time``, ``C_plasma``, ``f_abs``, ``f_elim``.

    Parameters
    ----------
    result:
        Completed ``SimulationResult`` instance.
    filepath:
        Destination path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "run_id":   result.run_id,
        "time":     result.t,
        "C_plasma": result.C_plasma,
        "f_abs":    result.f_abs,
        "f_elim":   result.f_elim,
    })
    df.to_csv(filepath, index=False, float_format="%.8g")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_simulation(
    params: dict,
    run_id: str | None = None,
    exp_dir: str | Path | None = None,
    write_files: bool = True,
) -> SimulationResult:
    """Run a single PBPK-ACAT simulation end-to-end.

    Steps
    -----
    1. Generate ``run_id`` if not supplied.
    2. Write the config YAML **before** the solver call.
    3. Build ``y0`` from the dosing regimen.
    4. Prepare the flat ODE parameter dict.
    5. Call ``scipy.integrate.solve_ivp``.
    6. Post-process: plasma concentration, fractions absorbed/eliminated.
    7. Write the results CSV.
    8. Return a ``SimulationResult``.

    Parameters
    ----------
    params:
        Assembled parameter dict from ``preprocessing.assemble_params``.
        Must contain ``"drug"``, ``"dosing"``, ``"physiology"``, ``"kp"``,
        and ``"solver"`` sub-dicts.
    run_id:
        Unique identifier for this run.  A UUID4 hex string is generated
        when ``None``.
    exp_dir:
        Directory for output files.  Defaults to the current directory.
        Created automatically if it does not exist.
    write_files:
        If ``False``, skip YAML and CSV writes (useful for unit tests or
        in-memory sweeps where I/O is the bottleneck).

    Returns
    -------
    SimulationResult
    """
    if run_id is None:
        run_id = build_run_id()

    exp_dir = Path(exp_dir) if exp_dir else Path(".")
    config_path  = exp_dir / f"run_{run_id}.yaml"
    results_path = exp_dir / f"results_{run_id}.csv"

    # ---- Extract solver config ------------------------------------------
    solver_cfg = {**_DEFAULT_SOLVER, **params.get("solver", {})}
    t_span = solver_cfg["t_span"]
    t_eval = solver_cfg.get("t_eval")
    if isinstance(t_eval, np.ndarray):
        t_eval = t_eval.tolist()

    # ---- Write config YAML (before solve — reproducibility) -------------
    if write_files:
        write_config_yaml(params, run_id, config_path)

    # ---- Initial conditions ---------------------------------------------
    dosing   = params.get("dosing", {})
    dose     = float(dosing.get("dose", 0.0))
    route    = str(dosing.get("route", "PO")).upper()
    inf_dur  = dosing.get("inf_dur")
    y0       = make_y0(dose, route, inf_dur=inf_dur)

    # ---- Prepare flat ODE parameter dict --------------------------------
    p = prepare_ode_params(params)

    # ---- Integrate -------------------------------------------------------
    sol = solve_ivp(
        fun     = pbpk_acat_odes,
        t_span  = t_span,
        y0      = y0,
        args    = (p,),
        method  = solver_cfg.get("method", "LSODA"),
        t_eval  = t_eval,
        rtol    = solver_cfg.get("rtol", 1e-6),
        atol    = solver_cfg.get("atol", 1e-9),
        dense_output = False,
    )

    if not sol.success:
        warnings.warn(
            f"[run_id={run_id}] solve_ivp did not converge: {sol.message}",
            RuntimeWarning,
            stacklevel=2,
        )

    # ---- Post-processing ------------------------------------------------
    y_mat    = sol.y                                  # (51, n_t)
    C_plasma = compute_plasma_conc(y_mat, p)          # (n_t,)
    f_abs, f_elim = _compute_fractions(y_mat, dose)  # (n_t,), (n_t,)

    # Light sanity check (warns on mild negatives, raises on severe)
    try:
        validate_y(y_mat, label=f"run_{run_id}")
    except ValueError as exc:
        warnings.warn(
            f"[run_id={run_id}] State vector validation failed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

    result = SimulationResult(
        run_id       = run_id,
        t            = sol.t,
        y            = y_mat,
        C_plasma     = C_plasma,
        f_abs        = f_abs,
        f_elim       = f_elim,
        success      = sol.success,
        message      = sol.message,
        config_path  = config_path  if write_files else None,
        results_path = results_path if write_files else None,
    )

    # ---- Write results CSV ----------------------------------------------
    if write_files:
        write_results_csv(result, results_path)

    return result


# ---------------------------------------------------------------------------
# Multiprocessing worker  (module-level — pickle-safe)
# ---------------------------------------------------------------------------

def simulation_worker(job: dict) -> dict:
    """Picklable worker for ``multiprocessing.Pool.map``.

    Parameters
    ----------
    job : dict
        Required keys:

        ``"params"``
            Full assembled parameter dict.
        ``"run_id"``
            Unique run identifier string.
        ``"exp_dir"``
            String path to the experiment output directory.

        Optional keys:

        ``"write_files"``
            Default ``True``.  Pass ``False`` for in-memory sweeps.

    Returns
    -------
    dict
        Summary row suitable for building the aggregated results CSV
        (dataset_spec §4).  Keys: ``run_id``, ``layer``, ``success``,
        ``AUC``, ``Cmax``, ``tmax``, ``f_abs_final``, ``f_elim_final``,
        plus any ``sensitivity`` or ``population`` sub-dict fields.
    """
    params      = job["params"]
    run_id      = job.get("run_id") or build_run_id()
    exp_dir     = Path(job.get("exp_dir", "."))
    write_files = job.get("write_files", True)

    try:
        result = run_simulation(
            params,
            run_id      = run_id,
            exp_dir     = exp_dir,
            write_files = write_files,
        )
        sm = result.summary
        row: dict = {
            "run_id":       run_id,
            "layer":        params.get("meta", {}).get("layer", 1),
            "success":      result.success,
            "AUC":          sm.get("AUC"),
            "Cmax":         sm.get("Cmax"),
            "tmax":         sm.get("tmax"),
            "f_abs_final":  sm.get("f_abs_final"),
            "f_elim_final": sm.get("f_elim_final"),
        }
        # Layer-2 sensitivity metadata
        for k, v in params.get("sensitivity", {}).items():
            row[k] = v
        # Layer-3 population metadata
        for k in ("sex", "weight", "subject_id"):
            if k in params.get("population", {}):
                row[k] = params["population"][k]

        return row

    except Exception as exc:  # noqa: BLE001
        return {
            "run_id":  run_id,
            "success": False,
            "error":   str(exc),
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained smoke test — runs a real simulation with synthetic params.

    Run from the project root:
        python -m simulation.runner
    """
    import tempfile

    all_passed = True

    def _check(label: str, condition: bool, detail: str = "") -> None:
        global all_passed
        tag = "PASS ✓" if condition else f"FAIL ✗  {detail}"
        print(f"    {label:<64} {tag}")
        if not condition:
            all_passed = False

    print("=" * 74)
    print("simulation/runner.py  —  smoke test")
    print("=" * 74)

    # ------------------------------------------------------------------
    # Shared synthetic params (same structure as odes.py smoke test)
    # ------------------------------------------------------------------
    from pbpk.model.odes import prepare_ode_params as _pop  # noqa: F401

    _organs = pd.DataFrame(
        {o: {"blood_flow": 1.5, "volume": 1.0, "f_vasc_vol": 0.05,
             "f_int_vol": 0.10, "density": 1.04, "weight_kg": 1.04}
         for o in PBPK_ORGANS}
    ).T
    _organs.index.name = "organ_name"
    # Give venous_blood the cardiac output (sum of all other organ flows)
    _organs.loc["venous_blood", "blood_flow"] = 1.5 * (len(PBPK_ORGANS) - 1)

    _acat = pd.DataFrame({
        "stomach":  {"volume_lum": 0.25,  "pH": 2.0, "length": float("nan"),
                     "diameter": float("nan"), "volume_ent": float("nan"),
                     "fraction_CO": float("nan")},
        "duodenum": {"volume_lum": 0.045, "pH": 6.1, "length": 14.0,
                     "diameter": 2.5, "volume_ent": 0.016, "fraction_CO": 0.11},
        "jejunum1": {"volume_lum": 0.18,  "pH": 6.6, "length": 75.0,
                     "diameter": 2.5, "volume_ent": 0.056, "fraction_CO": 0.25},
        "jejunum2": {"volume_lum": 0.18,  "pH": 6.8, "length": 75.0,
                     "diameter": 2.5, "volume_ent": 0.056, "fraction_CO": 0.25},
        "ileum1":   {"volume_lum": 0.12,  "pH": 7.0, "length": 72.5,
                     "diameter": 2.5, "volume_ent": 0.040, "fraction_CO": 0.14},
        "ileum2":   {"volume_lum": 0.12,  "pH": 7.2, "length": 72.5,
                     "diameter": 2.5, "volume_ent": 0.040, "fraction_CO": 0.14},
        "ileum3":   {"volume_lum": 0.12,  "pH": 7.4, "length": 72.5,
                     "diameter": 2.5, "volume_ent": 0.040, "fraction_CO": 0.11},
    }).T
    _acat.index.name = "compartment"

    BASE_PARAMS: dict = {
        "meta":   {"layer": 1, "random_seed": 42},
        "drug": {
            "name": "TestDrug", "mw": 325.77, "rho": 1460.0,
            "r": 25.0, "logPow": 3.89, "fup": 0.15, "BP": 0.6,
            "type": "base", "type_code": 2, "pKa": 6.15,
            "Cs_w": 50.0, "Cs_int": None, "Csint": 50.0, "pH_ref": None,
            "Peff": 1.08, "Clh": 10.0, "Clr": 0.5, "Clent": 0.0,
            "Diff": 0.027, "ht": 25.0, "Pow": 10**3.89,
            "Dvow_s": 10**3.89, "specie": "human",
        },
        "dosing": {
            "dose": 5.0, "route": "PO", "inf_dur": None,
            "t_start": 0.0, "schedule_id": "test_s01",
        },
        "physiology": {
            "sex": "male",
            "general": {"weight": 73.0, "Htc": 0.45, "GFR": 7.001,
                        "water_po": 0.25, "GET": 0.25, "SITT": 2.1},
            "organs":  _organs,
            "acat":    _acat,
            "partition_coeff_PT": pd.DataFrame(),
            "partition_coeff_RR": pd.DataFrame(),
            "physical_param": {"kb": 1.3807e-23, "avogadro_num": 6.0221e23,
                               "eta_w": 6.85e-4, "temp": 310.15},
            "partition_method": "PT",
        },
        "kp": {o: 1.5 for o in PBPK_ORGANS},
        "solver": {
            "t_span": [0.0, 2.0],
            "t_eval": list(np.linspace(0, 2, 25)),
            "method": "LSODA",
            "rtol": 1e-5,
            "atol": 1e-8,
        },
    }

    # ==================================================================
    # [1] build_run_id
    # ==================================================================
    print("\n[1] build_run_id")
    rid1 = build_run_id()
    rid2 = build_run_id()
    _check("Returns a non-empty string",   isinstance(rid1, str) and len(rid1) > 0)
    _check("Two calls produce unique IDs", rid1 != rid2)
    _check("32-character hex string",      len(rid1) == 32)

    # ==================================================================
    # [2] get_param
    # ==================================================================
    print("\n[2] get_param")
    _check("Scalar dict: drug.Clh",
           abs(get_param(BASE_PARAMS, "drug.Clh") - 10.0) < 1e-12)
    _check("Scalar dict: physiology.general.GFR",
           abs(get_param(BASE_PARAMS, "physiology.general.GFR") - 7.001) < 1e-6)
    _check("kp.liver",
           abs(get_param(BASE_PARAMS, "kp.liver") - 1.5) < 1e-12)
    _check("DataFrame: physiology.organs.liver.blood_flow",
           abs(get_param(BASE_PARAMS, "physiology.organs.liver.blood_flow") - 1.5) < 1e-12)
    _check("DataFrame: physiology.acat.duodenum.pH",
           abs(get_param(BASE_PARAMS, "physiology.acat.duodenum.pH") - 6.1) < 1e-12)

    # ==================================================================
    # [3] mutate_param
    # ==================================================================
    print("\n[3] mutate_param")

    mutated = mutate_param(BASE_PARAMS, "drug.Clh", 0.0)
    _check("Scalar mutation applied",
           abs(get_param(mutated, "drug.Clh") - 0.0) < 1e-12)
    _check("Original not mutated",
           abs(get_param(BASE_PARAMS, "drug.Clh") - 10.0) < 1e-12)

    mutated_kp = mutate_param(BASE_PARAMS, "kp.liver", 3.0)
    _check("kp.liver mutation applied",
           abs(get_param(mutated_kp, "kp.liver") - 3.0) < 1e-12)
    _check("kp.brain unchanged after liver mutation",
           abs(get_param(mutated_kp, "kp.brain") - 1.5) < 1e-12)

    mutated_bf = mutate_param(BASE_PARAMS, "physiology.organs.liver.blood_flow", 99.0)
    _check("DataFrame mutation applied",
           abs(get_param(mutated_bf, "physiology.organs.liver.blood_flow") - 99.0) < 1e-12)
    _check("Original DataFrame not mutated",
           abs(get_param(BASE_PARAMS, "physiology.organs.liver.blood_flow") - 1.5) < 1e-12)

    mutated_ph = mutate_param(BASE_PARAMS, "physiology.acat.duodenum.pH", 5.5)
    _check("ACAT DataFrame pH mutation applied",
           abs(get_param(mutated_ph, "physiology.acat.duodenum.pH") - 5.5) < 1e-12)

    # ==================================================================
    # [4] write_config_yaml
    # ==================================================================
    print("\n[4] write_config_yaml")

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = Path(tmpdir) / "run_test.yaml"
        write_config_yaml(BASE_PARAMS, "test_run_001", yaml_path)

        _check("YAML file created",   yaml_path.exists())
        _check("YAML file non-empty", yaml_path.stat().st_size > 0)

        with yaml_path.open() as fh:
            loaded = yaml.safe_load(fh)

        for section in ("meta", "drug", "dosing", "physiology", "kp", "solver"):
            _check(f"Section '{section}' present in YAML", section in loaded)

        _check("meta.run_id correct",       loaded["meta"]["run_id"] == "test_run_001")
        _check("meta.layer correct",        loaded["meta"]["layer"] == 1)
        _check("drug.Clh serialised",       "Clh" in loaded["drug"])
        _check("physiology.organs present", "organs" in loaded["physiology"])
        _check("physiology.acat present",   "acat"   in loaded["physiology"])
        _check("liver in organs YAML",      "liver"  in loaded["physiology"]["organs"])
        _check("duodenum in acat YAML",     "duodenum" in loaded["physiology"]["acat"])
        _check("kp.liver in YAML",          "liver"  in loaded["kp"])
        _check("null Cs_int preserved",     loaded["drug"].get("Cs_int") is None)

        # Layer-2 sensitivity key is written when present
        p_sens = {**BASE_PARAMS, "sensitivity": {
            "swept_param": "drug.Clh", "swept_value": 5.0,
            "swept_multiplier": 0.5,   "nominal_value": 10.0,
        }}
        yaml_s = Path(tmpdir) / "run_sens.yaml"
        write_config_yaml(p_sens, "sens_001", yaml_s)
        loaded_s = yaml.safe_load(yaml_s.open())
        _check("sensitivity key written for Layer-2 params",
               "sensitivity" in loaded_s and
               loaded_s["sensitivity"]["swept_param"] == "drug.Clh")

    # ==================================================================
    # [5] run_simulation (actual integration)
    # ==================================================================
    print("\n[5] run_simulation — PO (oral bolus, 2 h)")

    with tempfile.TemporaryDirectory() as tmpdir:
        result = run_simulation(BASE_PARAMS, run_id="smoke_po",
                                exp_dir=tmpdir, write_files=True)

        _check("result.success is True",
               result.success, f"message: {result.message}")
        _check("t shape is (25,)",          result.t.shape == (25,))
        _check("y shape is (51, 25)",       result.y.shape == (N_STATES, 25))
        _check("C_plasma shape is (25,)",   result.C_plasma.shape == (25,))
        _check("C_plasma[0] == 0 (no drug in blood at t=0)",
               abs(result.C_plasma[0]) < 1e-12)
        _check("C_plasma max > 0 (drug reached plasma)",
               result.C_plasma.max() > 0)
        _check("f_abs in [0, 1]",
               0.0 <= result.f_abs[-1] <= 1.0,
               f"got {result.f_abs[-1]:.4f}")
        _check("f_elim in [0, 1]",
               0.0 <= result.f_elim[-1] <= 1.0,
               f"got {result.f_elim[-1]:.4f}")

        # Summary metrics
        sm = result.summary
        _check("AUC > 0",    sm["AUC"]  > 0, f"got {sm['AUC']:.4f}")
        _check("Cmax > 0",   sm["Cmax"] > 0, f"got {sm['Cmax']:.4f}")
        _check("0 < tmax < 2 h", 0 < sm["tmax"] < 2.0,
               f"got {sm['tmax']:.4f}")

        # Files created
        _check("config YAML created",   result.config_path.exists())
        _check("results CSV created",   result.results_path.exists())

        # CSV structure
        df_csv = pd.read_csv(result.results_path)
        for col in ("run_id", "time", "C_plasma", "f_abs", "f_elim"):
            _check(f"CSV column '{col}' present", col in df_csv.columns)
        _check("CSV has 25 rows",   len(df_csv) == 25)
        _check("CSV run_id correct", df_csv["run_id"].iloc[0] == "smoke_po")

    # ==================================================================
    # [6] run_simulation — IV bolus
    # ==================================================================
    print("\n[6] run_simulation — IV bolus")

    iv_params = mutate_param(BASE_PARAMS, "dosing.route", "IV")
    # mutate_param won't work for "dosing.route" since it's a nested dict
    # Let's do it properly:
    iv_params = copy.deepcopy(BASE_PARAMS)
    iv_params["dosing"]["route"] = "IV"
    iv_params["dosing"]["inf_dur"] = None

    with tempfile.TemporaryDirectory() as tmpdir:
        result_iv = run_simulation(iv_params, run_id="smoke_iv",
                                   exp_dir=tmpdir, write_files=False)

        _check("IV result.success",
               result_iv.success, result_iv.message)
        _check("C_plasma[0] > 0 for IV bolus (drug in blood at t=0)",
               result_iv.C_plasma[0] > 0,
               f"got {result_iv.C_plasma[0]:.4e}")
        _check("f_abs stays 0 for IV (no GI absorption)",
               result_iv.f_abs[-1] < 1e-9,
               f"got {result_iv.f_abs[-1]:.4e}")
        _check("write_files=False → no config_path",
               result_iv.config_path is None)

    # ==================================================================
    # [7] simulation_worker
    # ==================================================================
    print("\n[7] simulation_worker")

    with tempfile.TemporaryDirectory() as tmpdir:
        job = {
            "params":      BASE_PARAMS,
            "run_id":      "worker_001",
            "exp_dir":     tmpdir,
            "write_files": True,
        }
        row = simulation_worker(job)

        for key in ("run_id", "success", "AUC", "Cmax", "tmax",
                    "f_abs_final", "f_elim_final"):
            _check(f"worker result has key '{key}'", key in row, str(row.keys()))
        _check("worker success == True",     row["success"])
        _check("worker AUC > 0",             row["AUC"] > 0)

        # Layer-2 metadata propagation
        p_sens2 = {**BASE_PARAMS, "sensitivity": {
            "swept_param": "drug.Clh", "swept_value": 5.0,
            "swept_multiplier": 0.5,   "nominal_value": 10.0,
        }}
        job_s = {**job, "params": p_sens2, "run_id": "worker_sens"}
        row_s = simulation_worker(job_s)
        _check("swept_param propagated to worker result",
               row_s.get("swept_param") == "drug.Clh")
        _check("swept_multiplier propagated",
               abs(row_s.get("swept_multiplier", -1) - 0.5) < 1e-12)

    # ==================================================================
    # [8] mutate_param used in a mini-sweep (no multiprocessing)
    # ==================================================================
    print("\n[8] Mini sensitivity sweep (Clh × [0.1, 1.0, 10.0])")

    nominal_clh = get_param(BASE_PARAMS, "drug.Clh")   # 10.0
    rows_sweep = []
    for mult in [0.1, 1.0, 10.0]:
        p_s = mutate_param(BASE_PARAMS, "drug.Clh", nominal_clh * mult)
        p_s["sensitivity"] = {
            "swept_param":      "drug.Clh",
            "swept_multiplier": mult,
            "swept_value":      nominal_clh * mult,
            "nominal_value":    nominal_clh,
        }
        with tempfile.TemporaryDirectory() as td:
            r = run_simulation(p_s, run_id=build_run_id(),
                               exp_dir=td, write_files=False)
        rows_sweep.append({"Clh_mult": mult, **r.summary})

    agg = pd.DataFrame(rows_sweep)
    _check("Sweep produced 3 rows",          len(agg) == 3)
    _check("Higher Clh → lower AUC",
           agg.loc[agg.Clh_mult == 10.0, "AUC"].values[0]
           < agg.loc[agg.Clh_mult == 0.1, "AUC"].values[0],
           f"AUC values: {agg['AUC'].tolist()}")
    print(f"    Sweep AUC (Clh × [0.1, 1, 10]): {agg['AUC'].round(4).tolist()}")

    # ==================================================================
    print("\n" + "=" * 74)
    if all_passed:
        print("All checks passed.")
        raise SystemExit(0)
    else:
        print("One or more checks FAILED.")
        raise SystemExit(1)

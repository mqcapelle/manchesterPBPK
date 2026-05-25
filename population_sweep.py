"""
population_sweep.py
===================
Helpers for running the R-based PBPK model across a body-weight
distribution and summarising the results.

Used by main.py (Layer 3 — Uncertainty Analysis).  May also be reused
by future sensitivity sweep scripts.

Public API
----------
run_population_sweep(weights, sim_dir, r_script)
aggregate_results(weights, sim_dir)
weighted_stats(df, weight_prob, ...)
plot_population_exposure(individual_df, stats_df, ...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns

from pbpk.r_bridge import run_r_script


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def run_population_sweep(
    weights: Iterable[float],
    sim_dir: Path | str,
    r_script: str = "main_pbpk_acat_mod.R",
) -> None:
    """Run the R PBPK model for each body weight, skipping cached outputs.

    Parameters
    ----------
    weights:
        Body weights (kg) to simulate.
    sim_dir:
        Directory where per-subject CSVs are written.
        Created automatically if it does not exist.
    r_script:
        Filename of the R entry-point script (resolved inside r_bridge).
    """
    sim_dir = Path(sim_dir)
    sim_dir.mkdir(parents=True, exist_ok=True)

    for weight in weights:
        output_path = sim_dir / f"weight_{int(weight)}.csv"
        if output_path.exists():
            continue
        run_r_script(weight=weight, path=str(output_path), r_script=r_script)
        print(f"Simulated {weight} kg → {output_path}")


def aggregate_results(
    weights: Iterable[float],
    sim_dir: Path | str,
) -> pd.DataFrame:
    """Load per-subject CSVs and concatenate into a single tidy DataFrame.

    Parameters
    ----------
    weights:
        Body weights (kg) whose output files should be loaded.
        Weights with a missing CSV are skipped with a warning.
    sim_dir:
        Directory containing the per-subject CSV files.

    Returns
    -------
    pd.DataFrame
        Columns: ``time`` (h), ``plasma_conc`` (mg/L), ``weight`` (kg).
    """
    sim_dir = Path(sim_dir)
    frames: list[pd.DataFrame] = []

    for weight in weights:
        path = sim_dir / f"weight_{int(weight)}.csv"
        if not path.exists():
            print(f"Warning: result file not found for {weight} kg — skipping.")
            continue
        df = pd.read_csv(path, usecols=["time", "plasma_conc"])
        df["weight"] = weight
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No result CSVs found in {sim_dir}.")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def weighted_stats(
    df: pd.DataFrame,
    weight_prob: Mapping[float, float],
    weight_col: str = "weight",
    value_col: str  = "plasma_conc",
    time_col: str   = "time",
) -> pd.DataFrame:
    """Probability-weighted mean and SD of *value_col* at each time point.

    Parameters
    ----------
    df:
        Tidy DataFrame with columns *time_col*, *value_col*, *weight_col*.
    weight_prob:
        Mapping from body weight (kg) to sampling probability.
        Need not be normalised — re-normalised at each time point.
    weight_col, value_col, time_col:
        Column name overrides.

    Returns
    -------
    pd.DataFrame
        Columns: ``time``, ``mean``, ``std``.
    """
    df = df.copy()
    df["_prob"] = df[weight_col].map(weight_prob)

    rows: list[dict] = []
    for time, group in df.groupby(time_col):
        w = group["_prob"].to_numpy(dtype=float)
        v = group[value_col].to_numpy(dtype=float)
        w = w / w.sum()
        mean = np.average(v, weights=w)
        var  = np.average((v - mean) ** 2, weights=w)
        rows.append({"time": time, "mean": mean, "std": np.sqrt(var)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_population_exposure(
    individual_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    weights: np.ndarray,
    weight_prob: np.ndarray,
    annotate_weights: Sequence[float] | None = None,
    t_end: float = 3 * 24,
    t_ticks: int = 7,
) -> matplotlib.figure.Figure:
    """Two-panel population exposure figure.

    Left panel  — discrete body-weight distribution (bar chart).
    Right panel — individual plasma concentration–time traces (grey) with
                  weighted mean (blue) and ±1 SD band.

    Parameters
    ----------
    individual_df:
        Tidy DataFrame with columns ``time`` (h), ``plasma_conc`` (mg/L),
        ``weight`` (kg).
    stats_df:
        DataFrame with columns ``time``, ``mean``, ``std`` as returned by
        :func:`weighted_stats`.
    weights:
        Array of simulated body weights (kg).
    weight_prob:
        Probability mass for each entry in *weights* (same order).
    annotate_weights:
        Body weights (kg) to annotate with a Cmax arrow label.
    t_end:
        Right limit of the time axis (h).
    t_ticks:
        Number of evenly-spaced tick marks on the time axis.

    Returns
    -------
    matplotlib.figure.Figure
    """
    annotate_weights = annotate_weights or []

    fig, axes = plt.subplots(
        1, 2,
        gridspec_kw={"width_ratios": [1, 5]},
        figsize=(6, 2),
    )

    # Left panel: weight distribution
    ax_dist = axes[0]
    ax_dist.bar(weights, weight_prob, color="tab:blue", width=5)
    ax_dist.set_xlabel("Body weight (kg)")
    ax_dist.set_ylabel("Density")
    ax_dist.set_xlim(35, 120)
    ax_dist.set_xticks(np.arange(30, 121, 30))
    ax_dist.set_yticks([])
    ax_dist.spines["left"].set_visible(False)
    ax_dist.spines["bottom"].set_bounds(30, 120)
    ax_dist.spines["bottom"].set_position(("outward", 5))

    # Right panel: plasma concentration–time profiles
    ax_pk = axes[1]

    sns.lineplot(
        data=individual_df, x="time", y="plasma_conc",
        hue="weight", palette={w: "gray" for w in weights},
        alpha=0.2, legend=False, ax=ax_pk,
    )
    ax_pk.plot(stats_df["time"], stats_df["mean"],
               color="steelblue", label="Weighted mean")
    ax_pk.fill_between(
        stats_df["time"],
        stats_df["mean"] - stats_df["std"],
        stats_df["mean"] + stats_df["std"],
        alpha=0.5, color="steelblue", label="±1 SD",
    )
    ax_pk.plot([], [], color="gray", alpha=0.5, label="Individual simulations")

    # Cmax annotations
    for annot_weight in annotate_weights:
        subset  = individual_df[individual_df["weight"] == annot_weight]
        max_idx = subset["plasma_conc"].idxmax()
        max_t   = individual_df.loc[max_idx, "time"]
        max_c   = individual_df.loc[max_idx, "plasma_conc"]
        y_offset = +10 if annot_weight <= weights.mean() else -20
        ax_pk.annotate(
            f"{int(annot_weight)} kg",
            xy=(max_t, max_c),
            xytext=(0, y_offset), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=8,
        )

    ax_pk.set_xlabel("Time (hr)")
    ax_pk.set_ylabel("Plasma conc.\n(mg/L)")
    ax_pk.set_xlim(0, t_end)
    ax_pk.set_xticks(np.linspace(0, t_end, t_ticks))
    ax_pk.set_ybound(0, None)
    ax_pk.set_yticks(np.arange(0, 1.1, 0.2))
    ax_pk.spines["left"].set_position(("outward", 5))
    ax_pk.spines["bottom"].set_position(("outward", 5))
    ax_pk.legend(frameon=False, fontsize=8, bbox_to_anchor=(0, 1), loc="center left")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    return fig


def plot_population_AUC(
    individual_df: pd.DataFrame,
    weights: np.ndarray,
):
    # Compute AUC for each individual
    aucs = []
    for weight, group in individual_df.groupby("weight"):
        t = group["time"].to_numpy()
        c = group["plasma_conc"].to_numpy()
        auc = np.cumsum(np.diff(t) * (c[:-1] + c[1:]) / 2)[-1]
        aucs.append({"weight": weight, "auc": auc})
    auc_df = pd.DataFrame(aucs)

    fig, axs = plt.subplots(1, 2, figsize=(4, 2), sharey=True)
    ax = axs[0]
    sns.scatterplot(data=auc_df, x="weight", y="auc", ax=ax)
    ax.set_xlabel("Body weight (kg)")
    ax.set_ylabel("AUC (mg·hr/L)")
    ax.set_xlim(30, 130)    
    ax.set_xticks(np.arange(30, 121, 30))
    ax.set_yticks(np.arange(0, 25.1, 5))

    ax = axs[1]
    sns.histplot(
        data=auc_df, y="auc", bins=np.linspace(0, 25, 26),
        ax=ax)
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    ax.spines["bottom"].set_position(("outward", 5))
    ax.spines[["top", "right", "left"]].set_visible(False)
    # Set ytick width to zero to hide them without affecting the gridlines
    ax.tick_params(axis="y", width=0)

    for ax in axs:
        ax.set_ybound(0, 25)
        ax.spines["left"].set_position(("outward", 5))
        ax.spines["bottom"].set_position(("outward", 5))
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    return fig




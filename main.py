"""
Manchester PBPK — population exposure simulation (Layer 3).

Runs the R-based PBPK model across a discrete body-weight distribution,
aggregates per-subject plasma concentration–time profiles, and produces
a summary figure (individual traces + weighted mean ± 1 SD).

Usage
-----
    python main.py
"""

from pathlib import Path
import numpy as np

from population_sweep import (
    run_population_sweep,
    aggregate_results,
    weighted_stats,
    plot_population_exposure,
    plot_population_AUC,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
SIM_DIR      = PROJECT_ROOT / "output" / "sim"

# ---------------------------------------------------------------------------
# Population weight distribution
# Discrete approximation of N(μ=70, σ=15) kg, sampled every 5 kg
# over [35, 120] kg.
# ---------------------------------------------------------------------------
WEIGHTS      = np.arange(35, 121, 5)   # kg
WEIGHT_MU    = 70                       # kg
WEIGHT_SIGMA = 15                       # kg

weight_prob      = np.exp(-0.5 * ((WEIGHTS - WEIGHT_MU) / WEIGHT_SIGMA) ** 2)
weight_prob     /= weight_prob.sum()
weight_prob_dict = dict(zip(WEIGHTS, weight_prob))

# ---------------------------------------------------------------------------
# Simulate → aggregate → summarise → plot
# ---------------------------------------------------------------------------
run_population_sweep(WEIGHTS, SIM_DIR)

all_data = aggregate_results(WEIGHTS, SIM_DIR)
stats    = weighted_stats(all_data, weight_prob=weight_prob_dict)

fig = plot_population_exposure(
    individual_df    = all_data,
    stats_df         = stats,
    weights          = WEIGHTS,
    weight_prob      = weight_prob,
    annotate_weights = [50, 100],
)

fig.savefig(SIM_DIR / "plasma_conc_by_weight.pdf", dpi=300)
fig.savefig(SIM_DIR / "plasma_conc_by_weight.png", dpi=300)

fig = plot_population_AUC(
    individual_df    = all_data,
    weights          = WEIGHTS,
)
fig.savefig(SIM_DIR / "AUC_by_weight.pdf", dpi=300)
fig.savefig(SIM_DIR / "AUC_by_weight.png", dpi=300)

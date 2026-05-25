# ManchesterPBPK — Python Extension

A Python extension of the [ManchesterPBPK](https://github.com/SystemsForecasting/ManchesterPBPK)
R framework for whole-body physiologically based pharmacokinetic (PBPK) modelling.
The original R model is retained as the simulation engine; this project adds
allometric scaling by body weight and a population-level uncertainty analysis.

---

## What was added

### Allometric scaling
The original model uses fixed reference physiology (73 kg male / 60 kg female).
Organ volumes, blood flows, and GFR are now scaled allometrically to an arbitrary
body weight before each simulation run, following standard power-law relationships:

$$V_{\text{organ}} = V_{\text{ref}} \left(\frac{W}{W_{\text{ref}}}\right)^{1} \qquad Q_{\text{organ}} = Q_{\text{ref}} \left(\frac{W}{W_{\text{ref}}}\right)^{0.75}$$

### Population uncertainty analysis
The model is run across a discrete body-weight distribution
(approximating *N*(70 kg, 15 kg) over 35–120 kg in 5 kg steps).
Results are summarised as a **probability-weighted mean** and **±1 SD band**,
giving a direct picture of pharmacokinetic variability driven by body size alone.

![Population plasma concentration](output/figures/plasma_conc_by_weight.png)

*Digoxin oral dose — female physiology. Grey traces: individual simulations.
Blue: weighted mean ± 1 SD. Arrows mark the peak concentration for the
50 kg and 100 kg simulated subjects.*

### AUC vs body weight

<img src="output/figures/AUC_by_weight.png" width="50%">


*Left: AUC decreases monotonically with body weight (35–120 kg), reflecting
the allometric scaling of distribution and clearance — heavier subjects
distribute the drug across a larger physiological volume.
Right: the resulting AUC distribution across the simulated population is
narrow (~18–23 mg·hr/L), indicating that body weight alone drives moderate
but bounded variability in total exposure.*

---

## Project structure

```
manchesterPBPK/
├── main.py                  # Entry point — population sweep
├── population_sweep.py      # Simulation loop, aggregation, stats, plotting
├── pbpk/
│   └── r_bridge.py          # Subprocess wrapper around the R model
├── r/                       # Live R runtime (called via r_bridge)
│   ├── main_pbpk_acat_mod.R # Modified version of original main_pbpk_acat.R
│   └── functions/
├── reference/               # Original ManchesterPBPK R source (read-only)
├── data/
│   ├── PBPK_parameters/     # Physiology tables (male / female, PK-Sim 9)
│   ├── library_drugs/       # Drug parameter library + observed PK data
│   └── simulations/         # Per-run YAML configs and result CSVs
└── output/
    └── figures/             # Selected figures for this README
```

---

## Usage

```bash
python main.py
```

Simulations are cached — re-running skips weights whose CSV already exists.
The output figure is written to `output/sim/plasma_conc_by_weight.pdf`.

---

## Dependencies

| Type | Requirement |
|------|-------------|
| R    | R ≥ 4.0, `rxode2` |
| Python | `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn` |

---

## Credits

R model: [SystemsForecasting/ManchesterPBPK](https://github.com/SystemsForecasting/ManchesterPBPK)  
Physiology tables: PK-Sim 9 (Open Systems Pharmacology)

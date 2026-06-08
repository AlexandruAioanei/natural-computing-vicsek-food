# Environmental Resource Attraction in the Vicsek Model

## Authors

Alexandru Aioanei (s1103357)
Ioan-Radu Bocu (s1104958)

Natural Computing Project 2026

---

# Overview

This project extends the classical Vicsek model of collective motion by introducing environmental food sources and a hunger-based internal state.

The main objective is to investigate how resource attraction influences swarm behaviour and how agents balance two competing goals:

* maintaining alignment with neighbours,
* moving towards food sources.

The project explores how food attraction, food placement, environmental noise, dynamic food sources, and hunger affect swarm cohesion, fragmentation, regrouping behaviour, and resource acquisition.

All experiments, figures, and results reported in the accompanying report can be reproduced using the code provided in this repository.

---

# Repository Structure

```text
project/
│
├── run_experiments.py
├── README.md
├── requirements.txt
│
├── results/
├── results_exp2_random_init/
└── results_exp4_strong_hunger/
```

### Main Script

```text
run_experiments.py
```

Contains:

* Vicsek model implementation
* Food-attraction extension
* Hunger mechanism
* Cluster detection
* Data collection
* Plot generation
* Snapshot generation
* All experiments used in the report

### Results Folders

The repository contains different result folders generated during experimentation.

```text
results/
```

Contains the default experiment outputs.

```text
results_exp2_random_init/
```

Contains the final Experiment 2 results using random initial agent positions and 30 random seeds.

```text
results_exp4_strong_hunger/
```

Contains the final Experiment 4 results using the strengthened hunger mechanism described in the report.

---

# Installation

The project was developed using Python 3.

Install all required packages:

```bash
pip install -r requirements.txt
```

or manually:

```bash
pip install numpy scipy matplotlib
```

---

# Running Experiments

The script can run all experiments used in the report.

General format:

```bash
python run_experiments.py --experiment X
```

where `X` is the experiment number.

---

## Experiment 0 – Baseline Vicsek Model

Investigates the effect of environmental noise on the standard Vicsek model.

Metrics:

* Polarization
* Cluster formation

Command:

```bash
python run_experiments.py --experiment 0
```

---

## Experiment 1 – Food Attraction Strength

Studies how different food-attraction strengths influence swarm behaviour.

Metrics:

* Polarization
* Number of clusters
* Food events
* Time to reach food

Command:

```bash
python run_experiments.py --experiment 1
```

---

## Experiment 2 – Food Placement

Compares different spatial food distributions:

* Symmetric
* Asymmetric
* Single-center
* Four-source

Metrics:

* Polarization
* Number of clusters
* Cluster size
* Regrouping time
* Food collection

Command:

```bash
python run_experiments.py --experiment 2
```

---

## Experiment 3 – Noise and Food Attraction

Compares:

* Standard Vicsek model
* Food-driven Vicsek model

under increasing environmental noise.

Metrics:

* Polarization
* Number of clusters

Command:

```bash
python run_experiments.py --experiment 3
```

---

## Experiment 4 – Dynamic Food Sources and Hunger

Evaluates the influence of hunger on swarm behaviour using dynamic food sources.

Metrics:

* Polarization
* Cluster formation
* Regrouping behaviour
* Food collection

Command:

```bash
python run_experiments.py --experiment 4
```

---

# Command-Line Options

The main option used in this project is:

```bash
--experiment
```

Examples:

```bash
python run_experiments.py --experiment 0
python run_experiments.py --experiment 1
python run_experiments.py --experiment 2
python run_experiments.py --experiment 3
python run_experiments.py --experiment 4
```

Each experiment automatically generates its corresponding figures, summaries, and simulation outputs.

---

# Output Files

Running an experiment generates several output folders.

### configs/

Stores configuration files and parameter settings.

### summaries/

Contains aggregated statistics across all random seeds.

Examples:

* mean polarization
* mean cluster count
* food collection statistics

### histories/

Stores time-series measurements recorded during simulations.

### figures/

Generated plots used for analysis and reporting.

### snapshots/

Final swarm-state visualisations showing:

* agent positions
* detected clusters
* food locations

---

# Reproducing the Report

The report results were generated using:

* 180 agents
* Environment size: 32 × 32
* Agent speed: 0.5
* Interaction radius: 3.0
* Simulation length: 800 steps

Random seeds:

* Most experiments: 10 seeds
* Experiment 2: 30 seeds
* Experiment 4: 30 seeds

The exact parameter settings used in each experiment are stored in the generated configuration files.

---

# Libraries Used

The implementation relies on:

* NumPy – numerical computations
* SciPy – neighbour search and clustering
* Matplotlib – plotting and visualisation

Neighbour detection is performed using a periodic k-d tree to efficiently handle large swarms with periodic boundary conditions.

---

# Reproducibility

All code required to reproduce the experiments, figures, and results reported in the project report is included in this repository.
Running the experiments automatically generates the data, figures, summaries, and swarm snapshots used for analysis.


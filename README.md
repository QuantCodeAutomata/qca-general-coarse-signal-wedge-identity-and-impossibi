# General Coarse-Signal Wedge Identity and Impossibility Result

A self-contained Python repository that analytically and numerically reproduces the
theoretical results from the paper on privacy-noise market microstructure models.

## Overview

Seven experiments cover:

| ID | Title |
|----|-------|
| exp_1 | General Coarse-Signal Wedge Identity and Impossibility |
| exp_2 | Single-Period Kyle Model with Additive Gaussian Privacy Noise |
| exp_3 | Glosten–Milgrom Model with Binary Direction-Flipping Privacy Channel |
| exp_4 | Continuous-Time Kyle–Back Model with Brownian Privacy Noise |
| exp_5 | Fee-Based Break-Even Recovery and Deadweight Loss under Privacy |
| exp_6 | Endogenous Privacy Choice and Differential-Privacy Benefit Tradeoff |
| exp_7 | Appendix Numerical Reproduction and Comparative Plots |

## Repository Structure

```
.
├── data/           # Placeholder (no raw market data committed)
├── exp/            # Experiment runner scripts
├── src/            # Core model implementations
│   ├── wedge_identities.py
│   ├── kyle_model.py
│   ├── glosten_milgrom.py
│   ├── kyle_back_ct.py
│   ├── fee_welfare.py
│   ├── endogenous_privacy.py
│   └── reporting.py
├── tests/          # pytest test suite (108 tests)
├── results/        # Generated tables, plots, and RESULTS.md
└── README.md
```

## Installation

No external market-data dependencies are required. All computations are analytical
or Monte Carlo with synthetic Gaussian draws.

```bash
pip install numpy pandas scipy matplotlib sympy pytest
```

## Running Tests

```bash
pytest tests/ -v
```

## Running Experiments

```bash
# All experiments at once
python exp/run_all.py

# Individual experiments
python exp/run_exp1.py
python exp/run_exp2.py
# ...
```

Outputs (tables and figures) are written to `results/`.

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for a summary of all findings.

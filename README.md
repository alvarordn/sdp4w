# The Fourth Wire

An SDP relaxation of the AC power flow equations for three-phase, four-wire radial distribution networks, explicitly retaining the neutral conductor as an active circuit element.

## Overview

Most convex power flow formulations eliminate the neutral wire through Kron reduction or assume solid grounding at every bus. Neither assumption reflects the reality of European low-voltage (LV) networks, where neutral conductors carry non-trivial currents and grounding is restricted to specific points.

This repository provides:

- A **semidefinite programming (SDP) solver** that retains the full 4×4 branch impedance matrix, capturing all mutual couplings among phase and neutral conductors.
- A **conventional nonlinear solver (NLS)** for benchmarking.
- A **dataset of real European LV networks** from northern Spain, adapted from the non-synthetic dataset described in [Koirala et al. (2020)](https://doi.org/10.1016/j.ijepes.2019.105712) and further processed in [Carmona-Pardo et al. (2025)](https://doi.org/10.1016/j.ijepes.2024.110495).

## Method

The non-convex power flow equations are convexified through a variable-lifting reformulation: quadratic and bilinear voltage products are replaced by Hermitian matrix decision variables subject to a linear matrix inequality (LMI) per branch. Minimizing total active power losses drives the relaxation to an exact (rank-one) solution, recovering the physical AC power flow without an explicit rank constraint.

## Repository structure

```
├── data/
│   └── networks/          # Network JSON files
├── lib_SDP.py             # SDP power flow solver
├── lib_NLS.py             # Nonlinear power flow solver
├── testing_nets.py        # Benchmark script for all networks
└── README.md
```

## Network data format

Each JSON file in `data/networks/` describes a single four-wire LV feeder with the following structure:

```json
{
  "network_id": "65049",
  "nodes": [
    {"id": "3861621", "slack": true},
    {"id": "2519216", "slack": false}
  ],
  "lines": [
    {
      "from": "3861621",
      "to": "2519216",
      "length_m": 1.0,
      "cable_type": "C350",
      "Z": {
        "real": [[...], [...], [...], [...]],
        "imag": [[...], [...], [...], [...]]
      }
    }
  ],
  "powers": [
    {"node": "2519216", "phase": "a", "P_W": -10881.3, "Q_VAR": 4538.6}
  ]
}
```

| Field | Description |
|-------|-------------|
| `nodes` | Bus list. One bus is marked `"slack": true` (substation). |
| `lines` | Branches connecting two buses. `Z` contains the full 4×4 impedance matrix (phases a, b, c and neutral) split into real and imaginary parts, in Ω. `length_m` is the conductor length in meters. |
| `powers` | Net complex power injections per phase at each load bus. `P_W` in watts, `Q_VAR` in var. Negative values denote consumption. |

The dataset contains 14 networks ranging from 18 to 155 buses.

## Requirements

- Python ≥ 3.9
- [CVXPY](https://www.cvxpy.org/) with a solver supporting semidefinite constraints (e.g., MOSEK, SCS, or SDPA)
- NumPy

## Usage

To solve all networks with both methods:

```bash
python testing_nets.py
```


## Acknowledgments

This work is part of the project PID2024-160032OA-I00 funded by MICIU/AEI/10.13039/501100011033 and by ERDF/EU.

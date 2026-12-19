# CARE: Connectivity-Aware Resource Embedding in Dynamic SAGINs via Graph Reinforcement Learning

Official implementation and benchmark suite for **CARE**, a graph reinforcement learning framework for online Virtual Network Embedding (VNE) in dynamic **Space-Air-Ground Integrated Networks (SAGIN)** with continuous SGP4 orbital propagation.

Built on top of the [Virne](https://github.com/GeminiLight/virne) NFV resource allocation simulator.

---

## Key Highlights

- **Continuous SGP4 SAGIN Simulator**: Non-wrapping orbital propagation across Iridium-114, OneWeb-176, and Starlink-264 with a 40-node GEANT ground backbone and 8 HAPS relays.
- **Connectivity-Aware Graph Representation (CG)**: Edge-conditioned Dual-GAT encoding Remaining Contact Time (RCT), delay variation, and 6-class link types.
- **Demand-Aware Path Features (DP / BF)**: Bandwidth-filtered multi-hop anchor features capturing candidate feasibility to mapped virtual neighbors.
- **Connectivity Penalty Reward (CR)**: Linear link-persistence risk penalty guiding PPO to balance resource efficiency and handover resilience.
- **Comprehensive Benchmark Suite**: Multi-seed comparisons against heuristics (`DC-Greedy`, `RCT-Greedy`, `Ground-First`, `PL-Rank`) and learning baselines (`FlagVNE-Adapted`, `ReViNE-Reimpl`, `PPO-DualGAT-Matched`), plus full ablations and sensitivity studies.

---

## Repository Structure

```text
CARE/
├── virne/                          # Core SAGIN simulator, configs & solvers (extended from Virne)
│   ├── configs/                    # Constellation & experiment YAML configurations
│   ├── system/                     # Continuous SGP4 SAGIN environment, recovery & accounting
│   └── solver/
│       ├── heuristic/              # DC-Greedy, RCT-Greedy, Ground-First, GRC/NRM/NEA/PL-Rank
│       └── learning/               # CARE (ppo_dual_gat_enhanced), PPO-DualGAT, FlagVNE-Adapted
├── baselines/
│   └── revine/                     # ReViNE (IEEE TCOMM 2024) DQN reimplementation
├── scripts/                        # End-to-end training, evaluation, ablation & audit scripts
│   ├── run_all_baselines.py        # Master orchestrator for Phases 1–7
│   ├── run_phase1_heuristics.py    # Non-learning heuristics + validation tuning
│   ├── run_phase2_flagvne.py       # FlagVNE-Adapted multi-seed training & evaluation
│   ├── run_phase3_sfc_benchmark.py # Unified 3–5 VNF SFC benchmark (incl. ReViNE)
│   ├── run_phase4_multiseed.py     # CARE & PPO-DualGAT-Matched 3-seed benchmark
│   ├── run_phase5_efficiency.py    # Online latency & runtime breakdown
│   ├── run_phase6_extended.py      # Traffic load sensitivity & shifted orbital epochs
│   ├── run_care_ablation.py        # CARE 4-variant single-component ablation
│   ├── run_horizon_sensitivity.py  # Prediction horizon H sensitivity (3 seeds)
│   ├── run_lambda_sensitivity.py   # Connectivity penalty λ sensitivity (3 seeds)
│   ├── audit_cg_diagnostics.py     # Quantitative CG feature & gradient diagnostics
│   ├── audit_inference_efficiency.py # CUDA-synchronized PyTorch Profiler audit
│   └── generate_baseline_report.py # Aggregator for IEEE LaTeX tables & PDF figures
├── datasets/
│   ├── sagin/                      # SGP4 Walker TLEs & continuous constellation builders
│   └── topology/                   # Ground backbone topologies (GEANT, etc.)
└── tests/                          # Unit tests for dynamic SAGIN simulation
```

---

## Installation

```bash
conda create -n virne python=3.10 -y
conda activate virne
pip install -r requirements.txt
pip install -e .
```

> **Note**: Continuous SGP4 orbital snapshots are generated on demand during simulation runs (ignored in Git due to size). All scripts automatically cache generated datasets under `datasets/sagin/`.

---

## Acknowledgements

This codebase builds upon the open-source [Virne](https://github.com/GeminiLight/virne) simulator and incorporates reference designs from [FlagVNE](https://github.com/GeminiLight/flag-vne) (IJCAI 2024) and ReViNE (IEEE TCOMM 2024) for fair baseline evaluation.

## License

Released under the Apache-2.0 License (see [LICENSE](LICENSE)).

# Encoding Overhead Versus Solver Structure: Railway Platform Reassignment Benchmark

A reproducible, feasibility-centred benchmark suite for **fixed-schedule railway platform reassignment**, comparing exact classical solvers, constructive heuristics, a native categorical simulated annealer (**Cat-SA**), and one-hot (**OH**) / domain-wall (**DW**) QUBO samplers using OpenJij SA and SQA.

> **Important Note on SQA Execution:** All OpenJij simulated quantum annealing (`SQA`) runs in this repository execute **classically on CPU hardware** via path-integral Monte Carlo. No experiment uses a physical quantum processing unit (QPU), minor embedding, or hardware noise model.

---

## Manuscript

The compiled IEEEtran manuscript and all supporting vector figures and tables are included in this repository:

- **Paper PDF:** [`paper/main.pdf`](paper/main.pdf)
- **LaTeX Source & BibTeX:** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib)
- **Generated Figures & Tables:** [`paper/figures/`](paper/figures/), [`paper/tables/`](paper/tables/)
- **Verified Summary Numbers:** [`paper_assets/summary_numbers.md`](paper_assets/summary_numbers.md)

**Title:** *Encoding Overhead Versus Solver Structure: A Feasibility-Centred Benchmark of MILP, CP-SAT, and Annealing for Fixed-Schedule Railway Platform Reassignment*  
**Authors:** Abhinav Mishra, Abhinav A. Mishra, Aditya Jaiswal, and Aman Sharma  
**Affiliation:** Department of Artificial Intelligence and Data Science, Gati Shakti Vishwavidyalaya, Vadodara, Gujarat, India.

---

## Key Findings

Across single-threaded experiments (15 s cap on exact solvers, no post-processing repair on annealers):

1. **Interval-clique MILP dominates across all scales.** Because fixed half-open occupation intervals $[a_i, d_i + 5)$ form an interval graph with the consecutive-ones property, clique-based **HiGHS MILP** certifies `OPTIMAL` on **60/60** Exp 1 instances up to $N = 2{,}048$ (2.81 s median runtime at $N = 2{,}048$) and **50/50** Exp 3 congestion instances ($N = 128$, $u \in [0.40, 0.95]$). **OR-Tools CP-SAT** hits its 15 s single-thread limit on 26/60 Exp 1 instances (31.7% mean optimality gap at $N = 2{,}048$).
2. **Removing QUBO encoding penalties drives major gains.** Operating directly on feasible platform domains with the same move objective and conflict penalty ($\lambda_C = U + 1$), **Cat-SA** retains **64.6%** raw feasibility and a **112.2%** mean gap at $N = 2{,}048$ (beating Interval Greedy's 130.3% gap), and **72.8%** feasibility / **29.1%** gap under extreme congestion ($N = 128$, $u = 0.95$).
3. **OH vs. DW crossover and dynamic-range wall.** Where feasible, **DW** yields markedly lower optimality gaps than **OH** (e.g., 0.0% vs. 7.7% for SQA at $N = 16$; 96.8% vs. 156.8% at $N = 64$; roughly 2.5×–3× lower gaps in Exp 3). However, DW's sufficient wall penalty inflates pre-normalization coefficient dynamic range to **32,280** at $N = 2{,}048$ (vs. **2.00** for OH), collapsing raw DW feasibility to 0.0% at $N = 2{,}048$ (vs. 40.6% OH-SA / 32.3% OH-SQA).
4. **Mechanistic diagnostics isolate fixable bottlenecks (Exp 2a–2c, $N \in \{64, 256\}$):**
   - **Schedule calibration trap (Exp 2a):** Unscaled `fixed` schedules ($\beta_{\max} = 5.0$) after max-abs QUBO normalization collapse feasibility to **0.0%–2.5%** at $N = 256$; scale-adaptive `auto` calibration restores OH-SA to **91.2%** and OH-SQA to **81.2%**.
   - **Penalty relaxation vs. wall-ratio transition (Exp 2b):** Scaling OH penalty from `1.00×` to `0.10×` cuts $N = 64$ OH-SQA mean cost from **44.9** to **14.3** moves (81.2% feasibility). DW exhibits a sharp transition between $\lambda_W/\lambda_C = 1.5$ (0.0% feasibility) and $5.0$ (100.0% at $N = 64$, 28.8% at $N = 256$ for DW-SQA).
   - **Sweep-budget recovery (Exp 2c):** Increasing sweeps from `300` to `3,000` raises $N = 256$ DW-SQA feasibility from **5.0%** to **92.5%** (127.3 mean moves vs. 194.4 for OH-SQA).

### Exp 1 Snapshot (Horizon Scaling, 60 Instances)

| $N$ | Solver | Raw Feas. (%) | Median RT (s) | Mean Rel. Gap (%) |
| ---: | :--- | ---: | ---: | ---: |
| 16 | HiGHS MILP (`exact_milp`) | 100.0 | 0.028 | 0.0 |
| 16 | Cat-SA (`cat_sa`) | 99.2 | 0.213 | 0.0 |
| 16 | OH-SQA (`oh_sqa`) | 98.8 | 0.154 | 7.7 |
| 16 | DW-SQA (`dw_sqa`) | 100.0 | 0.105 | 0.0 |
| 256 | HiGHS MILP (`exact_milp`) | 100.0 | 0.261 | 0.0 |
| 256 | OR-Tools CP-SAT (`exact_cpsat`) | 100.0 | 15.05 | 1.7 |
| 256 | Cat-SA (`cat_sa`) | 87.9 | 7.11 | 58.4 |
| 256 | OH-SA (`oh_sa`) | 90.4 | 0.674 | 381.0 |
| 256 | DW-SQA (`dw_sqa`) | 39.6 | 1.88 | 208.4 |
| 2048 | HiGHS MILP (`exact_milp`) | 100.0 | 2.81 | 0.0 |
| 2048 | OR-Tools CP-SAT (`exact_cpsat`) | 83.3 | 15.4 | 31.7 |
| 2048 | Interval Greedy (`interval_greedy`) | 100.0 | 0.514 | 130.3 |
| 2048 | MRV Greedy (`mrv_greedy`) | 0.0 | 0.093 | -- |
| 2048 | Cat-SA (`cat_sa`) | 64.6 | 61.2 | 112.2 |
| 2048 | OH-SA (`oh_sa`) | 40.6 | 5.43 | 395.4 |
| 2048 | OH-SQA (`oh_sqa`) | 32.3 | 19.8 | 600.5 |
| 2048 | DW-SA (`dw_sa`) | 0.0 | 4.76 | -- |
| 2048 | DW-SQA (`dw_sqa`) | 0.0 | 16.8 | -- |

Full verified tables for all experiments are in [`paper_assets/summary_numbers.md`](paper_assets/summary_numbers.md).

---

## Repository Structure

```text
Quantum_Annealing_Sem_5/
├── pyproject.toml                  # Package metadata, dependencies, pytest config
├── requirements.txt                # Legacy notebook dependencies (not used by rail_qubo)
├── src/
│   └── rail_qubo/
│       ├── __init__.py             # Public package API
│       ├── types.py                # Dataclasses: Train, Instance, QUBOModel, RunRecord, etc.
│       ├── generator.py            # Horizon-scaling & fixed-N congestion instance generators
│       ├── qubo.py                 # One-hot & domain-wall QUBO builders, diagnostics, normalizer
│       ├── validator.py            # Independent eligibility, cardinality/wall & overlap auditing
│       └── solvers/
│           ├── exact_milp.py       # Sweep-line maximal-clique HiGHS MILP solver
│           ├── exact_cpsat.py      # OR-Tools CP-SAT solver (AddExactlyOne + AddNoOverlap)
│           ├── exact_bb.py         # Exact branch-and-bound helper for small instances
│           ├── greedy.py           # Interval Greedy, MRV Greedy, and optional repair helper
│           ├── cat_sa.py           # Native categorical simulated annealer (Cat-SA)
│           └── annealers.py        # OpenJij SA, SQA, and Reverse-SQA wrappers
├── configs/
│   ├── smoke.yaml                  # Quick end-to-end verification sweep (N in {16, 64})
│   ├── exp1_main_scaling.yaml      # Exp 1: horizon scaling N in {16..2048}, 3 difficulties
│   ├── exp2a_calibration.yaml      # Exp 2a: fixed vs. auto beta-schedule calibration
│   ├── exp2b_oh_penalties.yaml     # Exp 2b: one-hot penalty-scale ablation
│   ├── exp2b_dw_ratios.yaml        # Exp 2b: domain-wall wall-to-conflict ratio ablation
│   ├── exp2c_sweeps.yaml           # Exp 2c: sweep-budget ablation {300, 1000, 3000}
│   └── exp3_congestion_scaling.yaml# Exp 3: fixed N=128 congestion sweep u in [0.40, 0.95]
├── scripts/
│   ├── run_benchmark.py            # YAML-driven CLI runner (--resume, --keep-awake)
│   └── generate_paper_assets.py    # Builds PDF figures, LaTeX tables & summary_numbers.md
├── tests/
│   ├── test_generator_regression.py
│   ├── test_qubo_and_ground_state.py
│   ├── test_validator.py
│   ├── test_solvers.py
│   ├── test_solvers_exact.py
│   ├── test_cat_sa_and_runner.py
│   └── test_phase3_features.py
├── paper/
│   ├── main.tex                    # IEEEtran manuscript source
│   ├── main.pdf                    # Compiled manuscript
│   ├── references.bib              # Verified bibliography
│   ├── figures/                    # Paper vector PDFs (fig1–fig4)
│   └── tables/                     # Generated LaTeX booktabs tables
├── paper_assets/
│   ├── summary_numbers.md          # Generated markdown summary of all experiments
│   └── tables/                     # Raw generated LaTeX table outputs
├── legacy/                         # Archived V1–V11 exploratory notebooks and CSV outputs
└── results/                        # Gitignored output directory created by run_benchmark.py
```

---

## Problem Formulation & Scope

Given $N$ trains $T = \{1, \dots, N\}$ and six platforms $P = \{0, 1, 2, 3, 4, 5\}$:

- **Fixed schedule inputs:** Each train $i$ has nominal platform $p_i^0$, coach count $q_i$, realized arrival $a_i$, and departure $d_i$.
- **Eligibility:** Long trains ($q_i \ge 24$ coaches) are restricted to $P_i = \{0, 1, 2, 3\}$; short trains ($q_i < 24$) may use all six platforms $P_i = P$.
- **Clearance & conflicts:** Each train occupies half-open interval $I_i = [a_i, d_i + 5)$ (5-minute clearance). Two trains conflict iff $\max(a_i, a_j) < \min(d_i + 5, d_j + 5)$; endpoint touches do not conflict.
- **Objective:** Minimize reassigned trains $C(z) = \sum_{i \in T} \mathbb{I}(z_i \neq p_i^0)$ subject to $z_i \in P_i$ and $z_i \neq z_j$ for all conflicting pairs $(i, j) \in C$.
- **Synthetic witness guarantee:** Generators plant a hidden feasible assignment (never given to solvers) around target utilization $u$ and deterministic seed $s_d = s_0 + 1009N + 100003k$.
- **QUBO encodings:**
  - **One-Hot (OH):** $k_i = |P_i|$ bits per train with cardinality penalty $\lambda_A (\sum_p x_{ip} - 1)^2$ and conflict penalty $\lambda_C = U + 1$ ($\lambda_A = \lambda_C$ unless scaled in Exp 2b).
  - **Domain-Wall (DW):** $k_i - 1$ ordered bits per train with indicator mapping $y_{i,r} = b_{i,r-1} - b_{i,r}$ and sufficient wall penalty $\lambda_W = (U+1)(R_{\max}+1)\Delta_{\max} + U + 2$ (or relaxed ratio $\lambda_W/\lambda_C \in \{1.5, 3.0, 5.0\}$ in Exp 2b).
  - **Max-abs normalization:** Before calling OpenJij, every QUBO is divided by $\max |Q|$ so the largest magnitude equals 1.

*Scope exclusions:* No retiming/delay propagation, route/switch interlocking, rolling-stock turnaround, passenger-weighted objectives, real station timetables, or physical QPU execution.

---

## Solvers

| Config Key | Paradigm | Module | Description |
| :--- | :--- | :--- | :--- |
| `exact_milp` | Exact | `rail_qubo.solvers.exact_milp` | Sweep-line maximal-clique HiGHS MILP (single-threaded) |
| `exact_cpsat` | Exact | `rail_qubo.solvers.exact_cpsat` | OR-Tools CP-SAT with `AddExactlyOne` + `AddNoOverlap` |
| `interval_greedy` | Heuristic | `rail_qubo.solvers.greedy` | Arrival-ordered greedy with short-pool `{4,5}` reservation (provides incumbent $U$) |
| `mrv_greedy` | Heuristic | `rail_qubo.solvers.greedy` | Minimum-remaining-values greedy without pool reservation |
| `cat_sa` | Categorical SA | `rail_qubo.solvers.cat_sa` | Pure-Python Metropolis SA directly on categorical domains (no OH/DW bits) |
| `oh_sa` / `oh_sqa` | QUBO | `rail_qubo.solvers.annealers` | OpenJij SA / SQA on max-abs normalized one-hot QUBO |
| `dw_sa` / `dw_sqa` | QUBO | `rail_qubo.solvers.annealers` | OpenJij SA / SQA on max-abs normalized domain-wall QUBO |
| `oh_rev_sqa` | QUBO (experimental) | `rail_qubo.solvers.annealers` | Warm-started reverse SQA supported in `smoke.yaml` / runner |

---

## Installation

Requires **Python ≥ 3.10**. Install `rail-qubo` in editable mode from [`pyproject.toml`](pyproject.toml):

```bash
git clone https://github.com/CODEAbhinav-art/Quantum_Annealing_Sem_5.git
cd Quantum_Annealing_Sem_5

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Core dependencies installed by `pyproject.toml`: `numpy`, `pandas`, `openjij`, `highspy`, `ortools`, `pyyaml`, `matplotlib`, and `pytest` (under `[dev]`).  
*(Note: [`requirements.txt`](requirements.txt) lists dependencies for the archived notebooks in `legacy/` and is not needed for the `rail_qubo` package.)*

---

## Usage

### 1. Quick Smoke Test

Verify the full pipeline (all solvers, including reverse SQA) in seconds:

```bash
python scripts/run_benchmark.py --config configs/smoke.yaml --out-dir results/smoke_test
```

### 2. Run the Publication Experiments

Each invocation writes `runs.csv` and `metadata.json` (git commit, package versions, CPU info, timestamp, config snapshot) into `--out-dir`:

```bash
python scripts/run_benchmark.py --config configs/exp1_main_scaling.yaml       --out-dir results/exp1_main_scaling       --keep-awake
python scripts/run_benchmark.py --config configs/exp2a_calibration.yaml       --out-dir results/exp2a_calibration       --keep-awake
python scripts/run_benchmark.py --config configs/exp2b_oh_penalties.yaml      --out-dir results/exp2b_oh_penalties      --keep-awake
python scripts/run_benchmark.py --config configs/exp2b_dw_ratios.yaml         --out-dir results/exp2b_dw_ratios         --keep-awake
python scripts/run_benchmark.py --config configs/exp2c_sweeps.yaml            --out-dir results/exp2c_sweeps            --keep-awake
python scripts/run_benchmark.py --config configs/exp3_congestion_scaling.yaml --out-dir results/exp3_congestion_scaling --keep-awake
```

**Useful CLI flags:**
- `--resume`: Skips rows whose run keys already exist in `out-dir/runs.csv`, allowing safe continuation of interrupted sweeps.
- `--keep-awake`: On Windows, calls `SetThreadExecutionState` to prevent OS sleep/standby during long sweeps (no-op on other OSes).

### 3. Minimal Python API Example

```python
from rail_qubo import generate_instance, build_one_hot_qubo, build_domain_wall_qubo, validate_assignment
from rail_qubo.solvers import solve_exact_milp, solve_greedy_interval, solve_categorical_sa, run_openjij_sampler

inst = generate_instance(n_trains=16, difficulty="medium", seed=11)

# Exact clique-based HiGHS MILP baseline
milp_res = solve_exact_milp(inst, time_limit_s=15.0, num_threads=1)
assert validate_assignment(milp_res.assignment, inst).is_feasible

# Greedy incumbent U (used to set penalty weights)
greedy_res = solve_greedy_interval(inst, restarts=20)
U = greedy_res.move_cost

# Native categorical SA
cat_rec = solve_categorical_sa(inst, feasible_upper_bound=U, num_reads=16, num_sweeps=300, seed=11)

# One-hot & domain-wall QUBO sampling with OpenJij SQA (CPU)
oh_model = build_one_hot_qubo(inst, feasible_upper_bound=U)
dw_model = build_domain_wall_qubo(inst, feasible_upper_bound=U)
oh_rec = run_openjij_sampler(oh_model, inst, "SQA", num_reads=16, num_sweeps=300, seed=11, beta_mode="auto", run_repair=False)
dw_rec = run_openjij_sampler(dw_model, inst, "SQA", num_reads=16, num_sweeps=300, seed=11, beta_mode="auto", run_repair=False)

print(f"MILP opt={milp_res.move_cost}, Cat-SA feas={cat_rec.raw_feasibility_pct:.1f}%, OH-SQA feas={oh_rec.raw_feasibility_pct:.1f}%, DW-SQA feas={dw_rec.raw_feasibility_pct:.1f}%")
```

---

## Reproducing Paper Figures, Tables & PDF

After populating `results/` with all six experiment directories (`exp1_main_scaling`, `exp2a_calibration`, `exp2b_oh_penalties`, `exp2b_dw_ratios`, `exp2c_sweeps`, `exp3_congestion_scaling`):

```bash
python scripts/generate_paper_assets.py
```

This writes `fig1_main_scaling.pdf`–`fig4_congestion_scaling.pdf`, `tables/tab_exp1_main.tex`–`tab_exp3_congestion.tex`, and `summary_numbers.md` under `paper_assets/`.

To recompile the IEEEtran manuscript after copying updated figures/tables into `paper/figures/` and `paper/tables/`:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Experiment Configs Overview

| Config | Trains ($N$) | Difficulty / Utilization | Seeds | Key Sweep |
| :--- | :--- | :--- | :--- | :--- |
| `exp1_main_scaling.yaml` | 16, 64, 256, 1024, 2048 | `low`, `medium`, `high` | 5 (`N≤256`), 3 (`1024`), 2 (`2048`) | All 9 solvers, `beta_mode=auto`, 300–600 sweeps |
| `exp2a_calibration.yaml` | 64, 256 | `medium` | 5 | `beta_modes: [fixed, auto]` (`beta_max=5.0`) |
| `exp2b_oh_penalties.yaml` | 64, 256 | `medium` | 5 | `penalty_scales: [0.1, 0.25, 0.5, 1.0, 2.0]` |
| `exp2b_dw_ratios.yaml` | 64, 256 | `medium` | 5 | `wall_to_conflict_ratios: [1.5, 3.0, 5.0, theoretical]` |
| `exp2c_sweeps.yaml` | 64, 256 | `medium` | 5 | `num_sweeps_list: [300, 1000, 3000]` |
| `exp3_congestion_scaling.yaml` | 128 | $u \in \{0.40, 0.55, 0.70, 0.85, 0.95\}$ | 10 (×2 repeats) | Fixed-$N$ congestion scaling, 800 sweeps |
| `smoke.yaml` | 16, 64 | `medium` | 2 | All solvers incl. `oh_rev_sqa` |

Each `runs.csv` logs 44 columns including instance metadata (`dataset_id`, `max_interval_concurrency`, `mean_conflict_degree`), solver config (`beta_mode`, `penalty_scale`, `wall_to_conflict_ratio`, `num_sweeps`), feasibility/violation breakdowns (`raw_feasibility_pct`, `mean_card_or_wall_violations`, `mean_eligibility_violations`, `mean_conflict_violations`), optimality gaps (`exact_opt_cost`, `abs_gap`, `rel_gap_pct`), runtime (`runtime_s`), and pre-normalization QUBO metrics (`qubo_n_vars`, `qubo_n_interactions`, `pre_norm_max_abs`, `pre_norm_dynamic_range`, `normalization_scale`).

---

## Testing

Run the full regression and unit test suite with:

```bash
pytest
```

The suite covers:
- Generator determinism & regression against legacy V10/V11 instances (`test_generator_regression.py`)
- Exact QUBO energy identities and exhaustive tiny-instance ground-state verification (`test_qubo_and_ground_state.py`)
- Independent feasibility & violation auditing (`test_validator.py`)
- Greedy heuristics and exact solver correctness (`test_solvers.py`, `test_solvers_exact.py`)
- Cat-SA, YAML runner, resume logic, decoupled DW ratios, congestion generator, and reverse-SQA features (`test_cat_sa_and_runner.py`, `test_phase3_features.py`)

---

## Legacy Notebooks

The [`legacy/`](legacy/) directory archives the iterative exploratory notebooks and CSV outputs (V1 through V11) that preceded the refactored `rail_qubo` package and IEEEtran benchmark.

---

## Reference Execution Environment

Published experiments were run on:
- **OS / CPU:** Windows 11, AMD Ryzen 5 7520U (4 cores / 8 threads), 7.3 GiB usable RAM (`num_threads=1`)
- **Software:** Python 3.12.10, `highspy` 1.16.1, `ortools` 9.15.6755, `openjij` 0.13.0, `numpy` 2.5.5, `pandas` 3.1.2, `pyyaml` 6.0.4

*(In Exp 3, two individual repeat runs experienced OS-sleep pauses prior to adding `--keep-awake`; median runtimes are reported in the paper and summaries to stay invariant to those outliers. Exp 1 was run with `--keep-awake` enabled.)*

---

## Acknowledgments

We thank Dr. Vipul Kumar Mishra for guidance and academic support during this project.

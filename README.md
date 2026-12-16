# Unconventional Crude Production Autoresearch

> [!NOTE]
> **Work in Progress (WIP):** This repository is an active, evolving research testbed exploring how Large Language Models autonomously design, implement, and iterate on tabular machine learning pipelines. Only the initial end-to-end run (`gemini-4-hydrogen`) is documented below; additional model families, tool-equipped agentic harnesses, classical HPO baselines (Optuna + temporal CV), and feature-ablation studies are currently in progress. Methodology, diagnostics, and documentation may be refined as experiments continue.

---

## 1. Overview & Results

### What is this project?

At the start of every calendar month, energy operators and planners need to estimate **how much crude oil (in m³) each existing unconventional well will produce over that month**. Using public well-level filings from Argentina's **Neuquén Basin** (home to Vaca Muerta and tight oil formations), this repository turns that forecasting problem into a controlled **autonomous ML research benchmark**.

Instead of a human data scientist manually engineering features and tuning models, an **LLM acts as an iterative ML researcher**:

1. It receives the problem rules, the column schema, and the code + validation scores of previous attempts (**without** direct access to raw data rows or the held-out 2025–2026 test set).
2. In each round, it states a concrete, falsifiable hypothesis and rewrites up to two Python files: feature extraction (`features.py`) and model pipeline (`modeling.py`).
3. An automated controller commits the proposal to an isolated Git branch, trains the pipeline from scratch on CPU (`2015–2022`), and measures Mean Absolute Error (MAE) on validation (`2023–2024`).
4. **Strict hill-climbing:** If Validation MAE improves, the commit becomes the new champion; if it ties, degrades, crashes, or times out, the controller automatically reverts to the previous champion.

Because official monthly filings arrive with a reporting delay, predictions made at the start of month $t$ cannot see month $t-1$: the model must forecast two months ahead from the latest available filing ($t-2$) and up to 12 months of bounded well history ($t-2$ back to $t-13$).

---

### First Completed Run: `gemini-4-hydrogen` (`20261122T003841897547Z`)

In the first completed experiment, **`gemini-4-hydrogen`** ran inside this single-shot loop starting from a minimal scalar `Ridge` baseline that ignored well history.

- **Headline result:** Across **20 effective trained candidates** (`10 kept`, `9 discarded`, `1 training failure`), the model autonomously reduced **Validation MAE from `432.07` m³ (initial Ridge) and `424.72` m³ (`t-2` persistence) down to `294.88` m³** — a **30.57% error reduction** over persistence.
- **Out-of-time generalization:** After freezing the entire run, all 20 saved models were evaluated post-hoc on the **untouched `2025–2026` Test partition (`39,630` well-months)**. The validation-selected champion (`E64`) achieved **`336.21` m³ vs. `469.85` m³ persistence (+28.44% skill)** and ranked **#1 on Test across all 20 candidates**, confirming that validation gains transferred cleanly to future years rather than overfitting the validation split.
- **Generated code & commit trail:** `main` intentionally preserves the minimal initial `Ridge` baseline so every new research run starts from identical code. All 10 accepted commits produced by `gemini-4-hydrogen` (ending at champion commit `2a35420`) live on branch [`autoresearch/20261122T003841897547Z`](https://github.com/neeech/crude-production-autoresearch/tree/autoresearch/20261122T003841897547Z) ([view full commit-by-commit diff](https://github.com/neeech/crude-production-autoresearch/compare/7edb828...autoresearch/20261122T003841897547Z)).

![Progression of Experiment 20261122T003841897547Z](assets/hydrogen_progression.png)

#### Milestone Progression Across Splits

Because Vaca Muerta well productivity scaled substantially over the decade (longer horizontal laterals and higher frac stage counts pushed persistence MAE from `213.02` m³ in `2015–2022` to `424.72` m³ in `2023–2024` and `469.85` m³ in `2025–2026`), raw m³ errors are shown alongside **Skill % vs. each split's persistence baseline**, $100 \times (1 - \text{MAE} / \text{MAE}_{\text{persistence}})$:

| Trial | Status | Key Change Introduced by the LLM | Train MAE (Skill) | Val MAE (Skill) | Test MAE (Skill) |
|---|---|---|---|---|---|
| **Persistence** | ref | Predict `last_prod_pet` ($t-2$ oil volume) | `213.02` (`0.00%`) | `424.72` (`0.00%`) | `469.85` (`0.00%`) |
| **E0** | `baseline` | Initial `Ridge` on $t-2$ scalar context only | `214.16` (`-0.53%`) | `432.07` (`-1.73%`) | `499.62` (`-6.33%`) |
| **E1** | `keep` | Switch to `LGBMRegressor` (`regression_l1`), scalar $t-2$ only | `165.54` (`+22.29%`) | `419.88` (`+1.14%`) | `574.03` (`-22.17%`) |
| **E2** | `keep` | Extract history (`m3..m13` lags, `tef` daily rates, slopes, GOR, water cut) | `130.39` (`+38.79%`) | `305.17` (`+28.15%`) | `357.82` (`+23.85%`) |
| **E4** | `keep` | Predict residual over persistence (`y - last_prod_pet`), clip at $\ge 0$ | `129.05` (`+39.42%`) | `301.51` (`+29.01%`) | `352.61` (`+24.95%`) |
| **E5** | `keep` | Calendar-day & effective-uptime (`tef`) residual projections + EWMs | `128.83` (`+39.52%`) | `300.52` (`+29.24%`) | `347.00` (`+26.15%`) |
| **E6** | `keep` | Native `NaN` routing + `pandas.Categorical` (`NativeLGBMPreprocessor`) | `126.61` (`+40.56%`) | `297.53` (`+29.95%`) | `343.31` (`+26.93%`) |
| **E16** | `keep` | `tef`-weighted rates (`sum(vol)/sum(tef)`), non-overlapping blocks & hyperbolic slope | `126.76` (`+40.50%`) | `296.99` (`+30.07%`) | `340.32` (`+27.57%`) |
| **E20** | `keep` | LGBM L1 capacity & regularization (`1200` trees, `lr=0.025`, `45` leaves) | `119.27` (`+44.01%`) | `296.59` (`+30.17%`) | `338.28` (`+28.00%`) |
| **E54** | `keep` | 6-month median daily rate & robust uptime dispersion (`tef_ratio_m2_ewm`) | `119.83` (`+43.75%`) | `295.78` (`+30.36%`) | `337.42` (`+28.19%`) |
| **E56** | `keep` | Heterogeneous L1 ensemble (`LGBM` + `HistGradientBoosting` + `XGBoost`) | `121.61` (`+42.91%`) | `295.48` (`+30.43%`) | `337.17` (`+28.24%`) |
| **E64** | `keep` | **Champion:** Add randomized-threshold `LGBM(extra_trees=True)` to 4-model vote | `123.79` (`+41.89%`) | **`294.88` (`+30.57%`)** | **`336.21` (`+28.44%`)** |

#### What We Learned from This Trajectory

1. **~92% of the gain came from domain representation and target framing, not hyperparameter tuning:** Moving from `432.07` to `297.53` happened in the first 6 effective trials by unlocking the historical series (`E2`), reframing the target as a residual change `y - last_prod_pet` (`E4`), normalizing daily rates by effective producing days `tef` (`E5`), and letting LightGBM handle missing history and high-cardinality fields/operators natively (`E6`).
2. **Why `E1` collapsed on Test (`574.03` m³) — and why residual learning solved it:** Tree ensembles predict bounded leaf medians observed during `2015–2022` training. When predicting raw volume directly without decline history (`E1`), high-rate `2025–2026` wells saturated those leaf ceilings and degraded to `-22.17%` worse than persistence. Switching to `y - last_prod_pet` anchored predictions to each well's current production scale.
3. **Greedy validation selection transferred remarkably well, with minor edge friction:** Between `E20` and `E64`, `Train` MAE actually *increased* (`119.27` → `123.79`) due to stronger regularization and ensembling while both `Validation` and `Test` improved together. Still, single-split greedy selection showed small blind spots: standalone `XGBoost` (`E7`) was discarded for losing to `E6` on Validation by `0.69` m³ even though it beat `E6` on Test by `2.13` m³ (later recovered when blended in `E56`), while `E55` was kept for a `-0.04` m³ validation nudge that slipped `+0.27` m³ on Test.
4. **Operational vs. scientific budget:** The full log contains `66` attempts, of which `46` never reached training due to free-tier daily quota limits (`HTTP 429`), transient `503` spikes, and `MAX_TOKENS` JSON truncations once `features.py` grew past 600 lines (resolved mid-run by raising the output token ceiling).

---

## 2. System & Experimental Design

### Data Source & Point-in-Time Forecasting Contract

- **Official source:** Argentina's [Secretaría de Energía — Capítulo IV Unconventional Oil & Gas Production](http://datos.energia.gob.ar/dataset/produccion-de-petroleo-y-gas-por-pozo). Ingestion pins the direct resource URL and records the raw file SHA-256, configuration, and effective partition counts in `data/processed_oil/manifest.json`.
- **Target & universe:** Each row is a `(well, month t)` pair predicting non-negative monthly crude oil (`prod_pet` in m³). To enter the universe at forecast origin (start of month $t$), the well's $t-2$ filing must already be loaded (`fechaingreso <= start of t`), belong to the **Neuquén Basin** (`NEUQUINA`), be classified as an oil well, and report strictly positive oil (`prod_pet > 0`) at $t-2$.
  - Future shut-ins (`target == 0`) are **kept** so models cannot assume unconditional survival.
  - Absent monthly filings are **never zero-filled** (an unreported row is missing data, not zero production).
  - This evaluates **production continuity of active unconventional wells**, not initial IP rates of newly drilled wells or causal intervention effects.
- **Strict availability filter (no $t-1$ leakage):** At the start of month $t$, the estimator receives:
  - Calendar metadata of the target month (`forecast_year`, `forecast_month`),
  - Scalar well/operational attributes from the $t-2$ filing (`last_prod_pet`, `tipoestado`, `tipoextraccion`, `tipopozo`, `empresa`, `formacion`, `sub_tipo_recurso`, `areayacimiento`, `profundidad`, `coordenadax`, `coordenaday`), and
  - A chronological `history` list of filings between $t-2$ and $t-13$ inclusive (`months_ago` $\in [2, 13]$), containing `prod_pet` (m³), `prod_gas` ($10^3$ m³), `prod_agua` (m³), `tef` (effective producing days), `tipoestado`, and `tipoextraccion` — **filtered individually so every historical record satisfies `fechaingreso <= start of t`**.
  - Well identifiers (`idpozo`), raw upload timestamps, and any month-$t$ or month-$(t-1)$ outcomes are stripped before training.
- **Temporal partitions & boundary purging:**
  - **Train:** `2015-01` to `2022-12` (`62,884` rows across `1,269` wells after purging labels loaded after `2023-01-01`).
  - **Validation:** `2023-01` to `2024-12` (`28,654` rows across `1,704` wells after purging labels loaded after `2025-01-01`).
  - **Reserved Test:** `2025-01` onward (`39,630` rows across `2,364` wells through `2026-09` in the current snapshot).
  - Well history rolls forward naturally by forecast origin across validation and test, **without refitting** the estimator outside `train`.
- **Retrospective scope:** Because Capítulo IV distributes a revised snapshot rather than immutable archival releases, `fechaingreso` controls registered upload timing rather than certified public release dates, and static registry fields may reflect updated padrones. Results represent a retrospective point-in-time benchmark, not an operational guarantee.

### Architecture & Isolation Boundaries

```mermaid
flowchart LR
    A["Clean Main Checkout"] -->|"git worktree add"| B["Isolated Worktree<br/>experiments/autoresearch/&lt;run_id&gt;"]
    D["Processed Data"] -->|"Copy train + val only<br/>(Test physically excluded)"| E["Frozen Split Snapshot<br/>+ SHA-256 Protocol"]
    B --> F["LLM Proposer<br/>(Groq / Gemini / Saved JSON)"]
    E --> F
    F -->|"JSON: hypothesis + full files<br/>(features.py, modeling.py)"| G["AST & Allowlist Validator<br/>+ Git Commit"]
    G --> H["Subprocess: train.py<br/>(API keys stripped, CPU cap)"]
    E --> H
    H -->|"Validation MAE < best_mae?"| I{"Keep or Discard"}
    I -->|"Strictly better"| J["Update Champion Commit<br/>& summary.json"]
    I -->|"Worse / Tie / Crash / Timeout"| K["git reset --hard best_commit"]
    J --> F
    K --> F
```

To prevent reward hacking or accidental data leakage, the codebase strictly separates the two files the agent may rewrite from the protected evaluation harness:

| File | Responsibility | Editable by Agent |
|---|---|---|
| `src/crude_production_autoresearch/features.py` | Row-level and bounded-history feature transformations (`build_features(frame)`) | **Yes** |
| `src/crude_production_autoresearch/modeling.py` | Train-fitted preprocessing and sklearn-compatible estimator (`build_model(columns, config)`) | **Yes** |
| `preprocess.py`, `history.py` | Normalization, universe eligibility, target construction, lag gating, and temporal splits | **No** |
| `train.py`, `evaluate.py` | Subprocess training, constant/persistence baselines, non-negative clipping, MAE & RMSE | **No** |
| `research.py` | Prompt assembly, API retries/RPM pacing, Git worktree isolation, SHA-256 checks, resume logic | **No** |
| `program.md`, `configs/`, `tests/` | Agent instructions, contract constraints, and synthetic test suite | **No** |

**Key integrity & operational safeguards:**
- **Physical test-set exclusion:** When a research run starts, `_create_research` copies only `train` and `validation` Parquet files into `experiments/autoresearch/<run_id>/data/`. `test_*.parquet` never exists inside the run directory.
- **Cryptographic protocol checks:** `protocol.json` records SHA-256 hashes for every protected source file and frozen dataset file. Before and after every trial (and upon `--resume`), any modification or untracked file outside `features.py` and `modeling.py` halts the loop immediately. *(Note: integrity checks guard experimental validity; they are not an OS security sandbox against hostile code.)*
- **Clean subprocess execution:** Training runs in a fresh Python process group with `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, all LLM API keys stripped from the environment, and hard process-tree termination on `--timeout`.
- **Atomic state & crash recovery:** `history.jsonl`, `summary.json`, and `pending.json` use write-fsync-replace atomic checkpoints alongside an OS file lock so interrupted sessions (`Ctrl+C`, `429` daily quota exhaustion, power loss) can be cleanly resumed without re-running baselines.

---

## 3. Quickstart & Running Experiments

### Setup & Verification

Requires **Python >= 3.13**, [`uv`](https://docs.astral.sh/uv/), and **Git**:

```powershell
uv sync
uv run python -m crude_production_autoresearch.preprocess --download
uv run pytest
uv run python -m crude_production_autoresearch.train
```

- `uv run pytest` (63 tests) exercises feature contracts, temporal leakage rules, Git worktree commits/rollbacks, and API error handling on synthetic data—no dataset download or API keys required.
- `--download` fetches the official CSV into `data/raw/production_unconventional.csv` only if missing; omit `--download` to reuse an existing local snapshot.

### Running the Autonomous Research Loop

Commit or stash any pending edits first (the controller requires a clean working tree and never mutates your main branch):

```powershell
# Run baseline evaluation only (Experiment 0: Constant, Persistence, and Ridge)
uv run autoresearch --experiments 0

# Run with Gemini (set $env:GEMINI_API_KEY first)
uv run autoresearch --provider gemini --model gemini-4-neon --rpm 5 --experiments 20 --timeout 600

# Run with Groq (default provider; set $env:GROQ_API_KEY first)
uv run autoresearch --provider groq --model openai/gpt-oss-120b --rpm 10 --experiments 20 --timeout 600

# Replay offline proposals without API calls
uv run autoresearch --experiments 2 --proposals proposals.json
```

To resume an existing run after quota exhaustion or interruption (preserving history, artifact numbering, and best commit):

```powershell
uv run autoresearch --resume <run_id> --provider gemini --model gemini-4-neon --rpm 5 --experiments 10 --timeout 600
```

### Observability & Logs

- Orchestration progress (timestamps, RPM waits, retries, 15-second heartbeats during silent HTTP calls or estimator fits, and keep/discard decisions) streams to stdout and appends to `experiments/autoresearch/<run_id>.log`.
- Per-trial subprocess logs, exact code snapshots, and fitted `model.joblib` pipelines are saved under `experiments/autoresearch/<run_id>/run_NNN/`. Tail an active fit on Windows PowerShell with:

```powershell
Get-Content experiments/autoresearch/<run_id>/run_NNN/training.log -Tail 30 -Wait
```

---

## 4. Ongoing Roadmap (WIP)

- [x] End-to-end protocol, point-in-time data pipeline, and 63-test verification suite.
- [x] Baseline 20-trial autonomous run + post-hoc train/validation/test progression analysis with `gemini-4-hydrogen`.
- [ ] **Multi-LLM comparison** under identical 20-trial budgets and full `65,536`-token output capacity (starting with `gemini-4-neon` and open-weight models).
- [ ] **Constrained single-shot loop vs. full agentic harness** (comparing blind schema-only proposals against tool-equipped coding agents that can perform EDA on `train`, inspect residual slices, and apply surgical diffs).
- [ ] **Classical & hybrid baselines:** Optuna hyperparameter/stacking optimization over internal temporal CV in `train` (zero validation peeking), feature-pruning ablations on the ~138 LLM-engineered variables, and recency-weighted training.

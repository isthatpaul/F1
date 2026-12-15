# F1 Predictor Lab — Experiment & Decision Log

> **Rule of the Lab:** Every modeling change starts with a written hypothesis *before* coding,
> is evaluated strictly out-of-time on the same 2021–2026 walk-forward benchmark, and records
> both **wins** and **dead ends** honestly.

---

## Experiment 000 — Day-0 v2.0 Audit & Naive Baselines (Week 1)

- **Branch:** `feat/v3-baselines-and-calibration`
- **Status:** In Progress
- **Goal:** Establish an honest probabilistic & baseline benchmark for v2.0 across all 137 holdout Grands Prix (2021–2026) before changing any features or models.

### 1. Pre-Coding Math Spec (Write in Your Own Words First)

Before implementing `src/evaluation/metrics.py`, write down each formula and *one sentence* on what failure mode it catches:

- **Binary Brier Score:**
  - Formula: `TODO`
  - What it catches: `TODO`
- **Multi-class Winner Log-Loss:**
  - Formula: `TODO`
  - What it catches (vs. Winner Hit %): `TODO`
- **Ranked Probability Score (RPS):**
  - Formula: `TODO`
  - Why RPS matters for F1 finishing orders (vs. Log-Loss): `TODO`
- **Interval Coverage & Mean Width (P10–P90):**
  - Formula: `TODO`
  - Calibration vs. Sharpness trade-off: `TODO`

### 2. Hypotheses (Fill In *Before* Running `run_week1_benchmark.py`)

- **H1 (Post-Qualifying Lift):** How much MAE / Log-Loss improvement do you expect v2.0 Post-Qualifying to achieve over the naive Grid-Order baseline?
  - *Your prediction before running:* `TODO`
- **H2 (Driver Skill Lift):** How much lift do you expect v2.0 Pre-Weekend to achieve over Pure Car Pace?
  - *Your prediction before running:* `TODO`
- **H3 (Calibration):** Do you expect v2.0's current `P10–P90` intervals to be overconfident (`< 80%` coverage) or underconfident (`> 80%` coverage)?
  - *Your prediction before running:* `TODO`

### 3. Day-0 Benchmark Results (137 Holdout GPs, 2021–2026)

> *Note:* In Week 1, baselines share v2.0's Monte Carlo `noise_std` and `car_wknd_std` so we isolate ranking/score quality first. In Week 2, we will calibrate variance parameters empirically for each model.

| Model / Baseline | Mode | Pos MAE ↓ | Spearman ↑ | Winner Hit % ↑ | Winner Log-Loss ↓ | Win Brier ↓ | Podium Brier ↓ | Top-10 Brier ↓ | Finish RPS ↓ | P10–P90 Cov (~80%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: Rolling-5 Finish | Pre | — | — | — | — | — | — | — | — | — |
| Baseline: Pure Car Pace | Pre | — | — | — | — | — | — | — | — | — |
| **v2.0 Model: Pre-Weekend** | Pre | — | — | — | — | — | — | — | — | — |
| Baseline: Grid Order | Post-Q | — | — | — | — | — | — | — | — | — |
| **v2.0 Model: Post-Qualifying** | Post-Q | — | — | — | — | — | — | — | — | — |

**2026 Season Championship Points P10–P90 Coverage (Nominal 80%):**
- Checkpoint R00: `TODO`
- Checkpoint R05: `TODO`
- Checkpoint R12: `TODO`

### 4. Findings, Surprises & Repo Hygiene Decision

- **Biggest surprise from Day-0 numbers:** `TODO`
- **Decision on stale v1 `notebooks/` (`01`–`04` + `notebooks/data/processed/season_2023_raw.csv`):** `TODO (archive / delete / replace)`
- **Top takeaway feeding into Week 2 (Calibration & Feature Ablation):** `TODO`

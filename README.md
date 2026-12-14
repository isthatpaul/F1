# F1 Predictor Lab — Dual-Rating & Monte Carlo Championship Forecasting (v2.0)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pauls-f1-lab.streamlit.app)

A leak-free, race-level Formula 1 forecasting engine and dark-telemetry **Streamlit dashboard** trained on **2018–2026** Grand Prix, Sprint, and Qualifying data — separating **car-independent driver skill** from **constructor pace** and simulating full seasons with **10,000 Monte Carlo runs**.

---

## What Changed in v2.0 (Fixing v1's Forecasting Flaws)

| Limitation in v1 | Upgrade in v2.0 |
| :--- | :--- |
| Same-season leakage (`AvgPoints` leaked `TotalPoints` -> fake 0.975 $R^2$) | Strictly chronological pre-race features (`< Round r`) with expanding **walk-forward validation (2021–2026)** |
| Only 2023–2024 loaded (46 rows), missing 2025 & Sprint points | **2018–2026** full dataset (**3,964 entries**), including **Sprints** and **Qualifying % gap to pole** (exact FIA point totals) |
| Dropped `Team` completely (team transfers & rookies broke predictions) | **Coupled Dual-Rating Engine**: Teammate-adjusted Bayesian Elo for **Driver Skill** + driver-adjusted **Constructor Pace** & lineage tracking |
| Broken DNF detection (`Position.isna()` missed 99% of retirements) | Status-based DNF & reliability tracking + pit-lane start (`Grid = 0`) cleaning |
| Linear regression with negative points & arbitrary softmax probabilities | **Ridge + HistGradientBoostingRegressor** race ensemble + **10,000-run vectorized Monte Carlo simulator** with correlated car shocks, P10–P90 bands, and calibrated odds |
| Static preseason forecast blind to regulation resets | **Dynamic in-season updating** with regulation-reset mean reversion (`2022`, `2026`) and fast early-season adaptation |

---

## 2027 World Championship Forecast (10,000 Monte Carlo Runs)

Simulated over the confirmed **2027 calendar (24 Grands Prix + 10 Sprint weekends)** and **11-team / 22-driver grid**:

### Drivers' Championship — Top 10

| Pos | Driver | 2027 Team | Exp. Points | P10–P90 Range | Title Odds | 2026 Actual |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **Max Verstappen** | Red Bull Racing | **360.7** | 231 – 485 | **39.6%** | 341 |
| 2 | **Kimi Antonelli** | Mercedes | **300.7** | 176 – 427 | **15.5%** | 442 |
| 3 | **Lando Norris** | McLaren | **291.8** | 168 – 417 | **15.4%** | 284 |
| 4 | **George Russell** | Mercedes | **289.6** | 165 – 414 | **12.2%** | 294 |
| 5 | **Oscar Piastri** | McLaren | **247.8** | 130 – 369 | **5.3%** | 200 |
| 6 | **Isack Hadjar** | Red Bull Racing | **232.3** | 116 – 354 | **2.0%** | 130 |
| 7 | **Charles Leclerc** | Ferrari | **228.5** | 114 – 353 | **4.9%** | 262 |
| 8 | **Lewis Hamilton** | Ferrari | **224.7** | 109 – 347 | **4.9%** | 283 |
| 9 | **Franco Colapinto** | Alpine | **75.4** | 18 – 150 | **0.0%** | 35 |
| 10 | **Pierre Gasly** | Alpine | **75.3** | 18 – 149 | **0.1%** | 54 |

*(Note: Verstappen's 2027 edge reflects Red Bull's dominant late-2026 surge — 120 pts in the final 6 rounds vs. Antonelli's 102 — while Mercedes and Red Bull enter 2027 virtually tied for the Constructors' title at **32.9% vs. 33.0%**.)*

### Constructors' Championship — Top 5

| Pos | Constructor | Exp. Points | P10–P90 Range | WCC Odds |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **Red Bull Racing** | **593.1** | 370 – 812 | **33.0%** |
| 2 | **Mercedes** | **590.3** | 365 – 812 | **32.9%** |
| 3 | **McLaren** | **539.6** | 323 – 758 | **22.6%** |
| 4 | **Ferrari** | **453.3** | 246 – 675 | **11.3%** |
| 5 | **Alpine** | **150.7** | 45 – 281 | **0.1%** |

---

## Honest Walk-Forward Validation (2021–2026)

Every holdout year is predicted **strictly out-of-time** (trained only on seasons `< Y`):

| Season | Reg Reset? | Race Pos MAE | Race Spearman | Pre-Season (R0) MAE | After Round 5 MAE | Round-5 Spearman | Round-5 Pick vs. Actual |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 2021 | No | 2.89 | 0.764 | 40.0 pts | **18.5 pts** | 0.973 | Hamilton vs. Verstappen *(last-lap tie)* |
| 2022 | **Yes** | 2.96 | 0.788 | 73.1 pts | **33.3 pts** | 0.916 | **Verstappen** (Correct) |
| 2023 | No | 3.05 | 0.765 | 42.5 pts | **40.0 pts** | 0.931 | **Verstappen** (Correct) |
| 2024 | No | 2.99 | 0.787 | 51.5 pts | **42.2 pts** | 0.867 | **Verstappen** (Correct) |
| 2025 | No | 3.40 | 0.685 | 50.8 pts | **25.1 pts** | 0.854 | Piastri vs. Norris *(2-pt duel)* |
| 2026 | **Yes** | 2.95 | 0.822 | 77.1 pts | **32.9 pts** | 0.945 | **Kimi Antonelli** (Correct) |
| **Mean** | — | **3.04 pos** | **0.769** | **55.8 pts** | **32.0 pts** | **0.914** | **4/6 Champions by R5 (R² = 0.886)** |

---

## Per-Race Grand Prix Predictor (Pre-Weekend & Post-Qualifying)

In addition to full-season championship forecasting, `src/models/race_predictor.py` predicts individual Grand Prix weekends using **Circuit Engineering DNA** (downforce, power sensitivity, Pirelli tyre degradation, overtaking difficulty, historical attrition), **current-regulation car fit** (`2026+` active-aero era), **Sunday strategy conversion**, and **starting-grid overtaking physics**.

### Out-of-Time Per-Race Backtest (All 137 Grands Prix, 2021–2026)

| Mode | GPs Evaluated | Pos MAE | Spearman $\rho$ | Exact Winner % | Winner in Top 3 | Avg Podium Hits | Top-10 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Weekend (Before Qualifying)** | 137 | 3.11 | 0.759 | **45.3%** | **77.4%** | 1.67 / 3 | 76.0% |
| **Post-Qualifying (Grid Locked)** | 137 | **2.65** | **0.824** | **56.9%** *(65.2% in 2026)* | **89.8%** | **2.01 / 3** | **79.2%** |

---

## Telemetry Charts

### 2027 Championship Forecast (with P10–P90 Uncertainty)
![2027 Championship Predictions](docs/images/championship_predictions.png)

### 2026 Dynamic Backtest: Title Odds Across the Regulation Reset
![2026 Title Odds Evolution](docs/images/win_probability.png)

### Strict Walk-Forward Validation: Pre-Season vs. After Round 5
![Walk-Forward Model Performance](docs/images/model_performance.png)

### Leak-Free Permutation Feature Importance (2026 Temporal Holdout)
![Permutation Feature Importance](docs/images/feature_importance.png)

---

## Project Structure

```text
F1/
├── app.py                              # Dark-telemetry Streamlit dashboard (5 interactive views)
├── .streamlit/config.toml              # Dark telemetry theme config
├── design-system/f1-predictor-lab/     # UI/UX Pro Max design system (MASTER.md + tokens.css)
├── data/
│   ├── processed/
│   │   ├── race_results_2018_2026.csv  # 3,964 merged GP + Sprint + Qualifying rows
│   │   ├── race_features.csv           # Strictly pre-race leak-free feature matrix
│   │   ├── driver_features.csv         # Accurate driver-season summaries (lagged rolling stats)
│   │   ├── driver_ratings.csv          # Car-independent driver skill leaderboard
│   │   └── constructor_ratings.csv     # Driver-adjusted constructor pace & reliability ratings
│   └── predictions/
│       ├── 2027_championship_predictions.csv
│       ├── 2027_constructor_predictions.csv
│       ├── 2026_backtest_evolution.csv
│       ├── walk_forward_validation.csv
│       └── prediction_summary.txt
├── models/
│   ├── model_metrics.csv               # Honest walk-forward validation metrics
│   └── feature_importance.csv          # 2026 temporal holdout permutation importance
├── src/
│   ├── utils/config.py                 # Points rules, team lineages, 2027 grid & calendar
│   ├── data/
│   │   ├── fetch_data.py               # Jolpica-F1 multi-season loader (GP + Sprint + Quali)
│   │   └── load_fastf1.py              # FastF1 session loader with Sprint & DNF support
│   ├── features/
│   │   ├── ratings.py                  # Coupled Bayesian Teammate-Elo & Car Pace engine
│   │   └── build_features.py           # Leak-free race & season feature pipeline
│   ├── models/
│   │   ├── simulator.py                # Vectorized 10,000-run Monte Carlo season simulator
│   │   ├── train_model.py              # Ridge + HistGBR ensemble, walk-forward & 2026 backtest
│   │   └── predict.py                  # 2027 championship forecast & What-If engine
│   ├── ui/styles.py                    # UI/UX Pro Max telemetry CSS & SVG icon helpers
│   └── visualization/visualize.py      # Static dark-telemetry chart exporter
├── tests/
│   └── test_pipeline.py                # Leakage, DNF parsing, simulator & UI contract tests
└── requirements.txt
```

---

## Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full end-to-end pipeline
python src/data/fetch_data.py --start-year 2018 --end-year 2026
python src/features/build_features.py
python src/models/train_model.py
python src/models/predict.py
python src/visualization/visualize.py

# 4. Run integrity tests
python -m unittest discover -s tests -v

# 5. Launch the telemetry dashboard
python -m streamlit run app.py
```

---

## Streamlit Dashboard Views

1. **2027 Forecast** — Drivers' & Constructors' projections with P10–P90 Monte Carlo bands and calibrated title / top-3 odds.
2. **Race Predictor** — Single-race Grand Prix simulator for all 24 rounds of 2027 (Pre-Weekend or Custom Post-Qualifying Grid, Weather & Safety Car Chaos) plus strictly out-of-time 2026 Grand Prix replays.
3. **2026 Backtest** — Scrub across 2026 checkpoints (`R0 → R23`) to see how out-of-time odds adapted to Mercedes & Kimi Antonelli.
4. **Driver vs. Car** — Quadrant decomposition separating teammate-adjusted driver skill from constructor car speed.
5. **What-If Lab** — Adjust constructor winter pace shifts and regulation volatility to re-simulate 2,000–10,000 seasons live.
6. **Validation** — Honest out-of-time accuracy across 2021–2026 and leak-free permutation feature importance.

---

_Forecasts are probabilistic Monte Carlo estimates built from historical telemetry and statistical modeling — not a guarantee of future race outcomes._

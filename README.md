# F1 Predictor Lab

[![Live Dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pauls-f1-lab.streamlit.app)

A Formula 1 forecasting engine and interactive **Streamlit** dashboard trained on **2018–2026** Grand Prix, Sprint, and Qualifying data (3,964 entries). It separates **driver skill** from **car pace** using a teammate-adjusted Bayesian Elo model and simulates seasons and individual Grands Prix with Monte Carlo runs.

---

## Dashboard Views

- **2027 Forecast** — Drivers' & Constructors' projections across 24 Grands Prix + 10 Sprints with P10–P90 bands and title odds.
- **Race Predictor** — Single-weekend GP simulator (Pre-Weekend or Post-Qualifying grid, weather, safety-car chaos) plus out-of-time 2026 replays.
- **2026 Backtest** — Round-by-round replay (`R0 → R23`) tracking how odds adapted across the 2026 regulation reset.
- **Driver vs. Car** — Quadrant view separating car-independent driver skill from constructor pace.
- **What-If Lab** — Adjust team winter pace shifts and regulation volatility to re-simulate 2,000–10,000 seasons live.
- **Validation** — Chronological out-of-time accuracy (2021–2026) and permutation feature importance.

---

## 2027 Forecast Snapshot

![2027 Championship Predictions](docs/images/championship_predictions.png)

### Top 5 Drivers (10,000 Runs)

| Pos | Driver | Team | Exp. Pts | P10–P90 | Title Odds |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | **Max Verstappen** | Red Bull Racing | **355.3** | 225–480 | **38.3%** |
| 2 | **Kimi Antonelli** | Mercedes | **322.0** | 196–448 | **22.8%** |
| 3 | **George Russell** | Mercedes | **279.6** | 155–404 | **9.3%** |
| 4 | **Lando Norris** | McLaren | **276.1** | 153–402 | **12.3%** |
| 5 | **Oscar Piastri** | McLaren | **246.5** | 129–368 | **5.9%** |

### Top 4 Constructors

| Pos | Constructor | Exp. Pts | P10–P90 | WCC Odds |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **Mercedes** | **601.6** | 378–823 | **35.9%** |
| 2 | **Red Bull Racing** | **594.8** | 371–814 | **33.8%** |
| 3 | **McLaren** | **522.6** | 307–743 | **20.2%** |
| 4 | **Ferrari** | **435.8** | 231–656 | **9.9%** |

---

## Validation (2021–2026 Out-of-Time)

Every holdout season and Grand Prix is evaluated strictly chronologically (trained only on prior data):

| Benchmark | Accuracy | Key Metric |
| :--- | :--- | :--- |
| **Season Forecast (After Round 5)** | **32.8 pts** MAE (`R² = 0.872`) | `0.909` Spearman · 4/6 champions picked |
| **Per-Race — Pre-Weekend (137 GPs)** | **3.11** pos MAE (`ρ = 0.759`) | **45.3%** exact winner · **77.4%** winner in Top 3 |
| **Per-Race — Post-Qualifying (137 GPs)** | **2.65** pos MAE (`ρ = 0.824`) | **56.9%** exact winner (`65.2%` in 2026) · **89.8%** in Top 3 |

<details>
<summary>More validation charts</summary>

![2026 Title Odds Evolution](docs/images/win_probability.png)
![Walk-Forward Model Performance](docs/images/model_performance.png)
![Permutation Feature Importance](docs/images/feature_importance.png)

</details>

---

## Quick Start

```bash
# Install runtime dependencies and launch the dashboard
pip install -r requirements.txt
python -m streamlit run app.py
```

<details>
<summary>Re-run data pipeline, training, and tests</summary>

```bash
# Install dev extras (FastF1, Matplotlib, notebooks)
pip install -r requirements-dev.txt

# Rebuild dataset, features, models, forecasts, and static charts
python src/data/fetch_data.py --start-year 2018 --end-year 2026
python src/features/build_features.py
python src/models/train_model.py
python src/models/race_predictor.py
python src/models/predict.py
python src/visualization/visualize.py

# Run test suite
python -m unittest discover -s tests -v
```

</details>

---

## Project Layout

```text
F1/
├── app.py                # Streamlit dashboard (6 interactive views)
├── src/
│   ├── data/             # Jolpica-F1 & FastF1 data loaders
│   ├── features/         # Dual-rating Elo engine & leak-free feature pipeline
│   ├── models/           # Season ensemble, per-race predictor & Monte Carlo simulator
│   ├── ui/               # Dark telemetry CSS & SVG helpers
│   ├── utils/            # Calendar, points rules, team lineages & 2027 grid
│   └── visualization/    # Static chart exporter
├── data/                 # Processed race features & generated predictions
├── models/               # Saved validation metrics & feature importance
└── tests/                # Pipeline, leakage & simulator tests
```

---

_Probabilistic estimates from historical F1 data — not a guarantee of future race results._

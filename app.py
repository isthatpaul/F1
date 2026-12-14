"""F1 Predictor Lab — Telemetry Analytics & Championship Forecasting Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import build_2027_rating_state, predict_2027_championship
from src.models.train_model import fit_race_ensemble, load_model
from src.ui.styles import DASHBOARD_CSS, SVGS, render_banner, render_podium_card
from src.utils.config import (
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    TEAM_COLORS,
)

# ---------------------------------------------------------------------------
# Page Config & Design System Injection (ui-ux-pro-max Dark Telemetry)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="F1 Predictor Lab — Telemetry & Monte Carlo Forecast",
    page_icon="F1",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(27,35,54,0.55)",
    font=dict(family="Fira Sans, sans-serif", color="#F8FAFC", size=12),
    margin=dict(l=16, r=24, t=48, b=24),
    hoverlabel=dict(bgcolor="#0F172A", bordercolor="#475569", font_color="#F8FAFC"),
)


def _apply_telemetry_axes(fig: go.Figure, x_title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT_BASE)
    fig.update_xaxes(
        title=x_title,
        gridcolor="rgba(148,163,184,0.14)",
        zerolinecolor="rgba(148,163,184,0.28)",
        tickfont=dict(family="Fira Code, monospace", size=11),
    )
    fig.update_yaxes(
        title=y_title,
        gridcolor="rgba(148,163,184,0.14)",
        zerolinecolor="rgba(148,163,184,0.28)",
        tickfont=dict(family="Fira Sans, sans-serif", size=11),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv_safe(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_resource
def load_forecast_resources():
    raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
    state_2027, prev_pts = build_2027_rating_state(raw_df)
    model_path = MODELS_DIR / "race_ensemble_model.pkl"
    try:
        if model_path.exists():
            model = load_model(model_path)
        else:
            raise FileNotFoundError("Model artifact not bundled; fitting from processed features.")
    except Exception:
        race_feats = pd.read_csv(PROCESSED_DIR / "race_features.csv")
        model = fit_race_ensemble(race_feats[race_feats["Year"] >= 2019].copy())
    return model, state_2027, prev_pts


drv_2027 = load_csv_safe(str(PREDICTIONS_DIR / "2027_championship_predictions.csv"))
cons_2027 = load_csv_safe(str(PREDICTIONS_DIR / "2027_constructor_predictions.csv"))
backtest_2026 = load_csv_safe(str(PREDICTIONS_DIR / "2026_backtest_evolution.csv"))
wf_val = load_csv_safe(str(PREDICTIONS_DIR / "walk_forward_validation.csv"))
drv_ratings = load_csv_safe(str(PROCESSED_DIR / "driver_ratings.csv"))
cons_ratings = load_csv_safe(str(PROCESSED_DIR / "constructor_ratings.csv"))
metrics_df = load_csv_safe(str(MODELS_DIR / "model_metrics.csv"))
feat_imp = load_csv_safe(str(MODELS_DIR / "feature_importance.csv"))

if drv_2027.empty or metrics_df.empty:
    st.error(
        "Forecast artifacts not found. Run the pipeline first:\n"
        "`python src/data/fetch_data.py && python src/features/build_features.py && "
        "python src/models/train_model.py && python src/models/predict.py`"
    )
    st.stop()

metrics = metrics_df.iloc[0]

# ---------------------------------------------------------------------------
# Sidebar Navigation (Clean Typography, Zero Emojis)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:10px;padding:6px 2px 14px 2px;
                border-bottom:1px solid rgba(148,163,184,0.22);margin-bottom:16px;">
      <div class="telemetry-icon-box">{SVGS['gauge']}</div>
      <div>
        <div style="font-family:'Fira Code',monospace;font-weight:700;font-size:1.02rem;color:#F8FAFC;">
          F1 PREDICTOR LAB
        </div>
        <div style="font-size:0.74rem;color:#94A3B8;">v2.0 Dual-Rating + Monte Carlo</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "2027 Championship Forecast",
    "2026 Dynamic Backtest",
    "Driver Skill vs Car Pace",
    "Interactive What-If Lab",
    "Walk-Forward Validation",
]
page = st.sidebar.radio("Telemetry Console", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div style="font-family:'Fira Code',monospace;font-size:0.75rem;color:#94A3B8;line-height:1.7;">
      <div>DATA WINDOW: <span style="color:#F8FAFC;">2018–2026</span></div>
      <div>SESSIONS: <span style="color:#F8FAFC;">GP + Sprint + Quali</span></div>
      <div>SIMULATIONS: <span style="color:#4ADE80;">10,000 / run</span></div>
      <div>WALK-FWD R5 R2: <span style="color:#4ADE80;">{metrics['round5_champ_r2']:.3f}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# PAGE 1: 2027 CHAMPIONSHIP FORECAST
# ===========================================================================
if page == "2027 Championship Forecast":
    st.markdown(
        render_banner(
            "trophy",
            "2027 FIA Formula 1 World Championship Forecast",
            "Race-level Ridge + HistGBR ensemble simulated across 24 Grands Prix and 10 Sprint weekends.",
            [
                ("10,000 MONTE CARLO RUNS", True),
                ("2027 GRID: 11 TEAMS / 22 DRIVERS", False),
                ("ZERO SAME-SEASON LEAKAGE", False),
            ],
        ),
        unsafe_allow_html=True,
    )

    view_mode = st.radio(
        "Championship View",
        ["Drivers' Championship", "Constructors' Championship"],
        horizontal=True,
    )

    if view_mode == "Drivers' Championship":
        top3 = drv_2027.head(3)
        c1, c2, c3 = st.columns(3)
        rank_labels = ["P1 PROJECTED CHAMPION", "P2 CONTENDER", "P3 CONTENDER"]
        for col, label, (_, row) in zip((c1, c2, c3), rank_labels, top3.iterrows()):
            accent = TEAM_COLORS.get(row["Team"], "#22C55E")
            col.markdown(
                render_podium_card(
                    rank_label=label,
                    title=row["Driver"],
                    subtitle=f"{row['Team']} · 2026 Actual: {row['PrevYearPoints']:.0f} pts",
                    points=row["ExpectedPoints"],
                    p10=row["PointsP10"],
                    p90=row["PointsP90"],
                    win_prob=row["WinProbability"],
                    accent_hex=accent,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        top_n = st.slider("Drivers displayed in charts", min_value=8, max_value=len(drv_2027), value=14)
        plot_df = drv_2027.head(top_n).iloc[::-1].copy()

        col_left, col_right = st.columns([3, 2])

        with col_left:
            # Horizontal Bar with P10-P90 uncertainty error bars + direct labels
            fig_pts = go.Figure()
            fig_pts.add_trace(
                go.Bar(
                    y=plot_df["Driver"],
                    x=plot_df["ExpectedPoints"],
                    orientation="h",
                    marker=dict(
                        color=[TEAM_COLORS.get(t, "#64748B") for t in plot_df["Team"]],
                        line=dict(color="rgba(248,250,252,0.45)", width=1),
                    ),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(plot_df["PointsP90"] - plot_df["ExpectedPoints"]).clip(lower=0),
                        arrayminus=(plot_df["ExpectedPoints"] - plot_df["PointsP10"]).clip(lower=0),
                        color="rgba(248,250,252,0.65)",
                        thickness=1.6,
                        width=4,
                    ),
                    text=[
                        f"{pts:.0f} pts ({p10:.0f}–{p90:.0f})"
                        for pts, p10, p90 in zip(
                            plot_df["ExpectedPoints"], plot_df["PointsP10"], plot_df["PointsP90"]
                        )
                    ],
                    textposition="outside",
                    textfont=dict(family="Fira Code, monospace", size=11, color="#E2E8F0"),
                    customdata=np.stack(
                        [plot_df["Team"], plot_df["WinProbability"], plot_df["PrevYearPoints"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{y}</b> (%{customdata[0]})<br>"
                        "Expected: <b>%{x:.1f} pts</b><br>"
                        "Title Odds: %{customdata[1]:.1f}%<br>"
                        "2026 Actual: %{customdata[2]:.0f} pts<extra></extra>"
                    ),
                )
            )
            fig_pts.update_layout(
                title=f"Projected 2027 Points with P10–P90 Uncertainty Band (Top {top_n})",
                height=max(460, top_n * 34),
                showlegend=False,
            )
            _apply_telemetry_axes(fig_pts, x_title="Expected Championship Points (24 GPs + 10 Sprints)")
            fig_pts.update_xaxes(range=[0, max(plot_df["PointsP90"].max() * 1.24, 480)])
            st.plotly_chart(fig_pts, use_container_width=True)

        with col_right:
            prob_df = drv_2027[drv_2027["Top3Probability"] >= 1.0].head(10).iloc[::-1]
            fig_prob = go.Figure()
            fig_prob.add_trace(
                go.Bar(
                    name="Title Win %",
                    y=prob_df["Driver"],
                    x=prob_df["WinProbability"],
                    orientation="h",
                    marker=dict(color="#22C55E", line=dict(color="#F8FAFC", width=0.8)),
                    text=[f"{v:.1f}%" for v in prob_df["WinProbability"]],
                    textposition="outside",
                    textfont=dict(family="Fira Code, monospace", size=11),
                )
            )
            fig_prob.add_trace(
                go.Bar(
                    name="Top-3 Finish %",
                    y=prob_df["Driver"],
                    x=prob_df["Top3Probability"],
                    orientation="h",
                    marker=dict(color="rgba(56,189,248,0.65)", line=dict(color="#38BDF8", width=0.8)),
                    text=[f"{v:.0f}%" for v in prob_df["Top3Probability"]],
                    textposition="outside",
                    textfont=dict(family="Fira Code, monospace", size=10),
                )
            )
            fig_prob.update_layout(
                title="Calibrated Title & Top-3 Probabilities",
                barmode="group",
                height=max(460, top_n * 34),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            )
            _apply_telemetry_axes(fig_prob, x_title="Probability (%)")
            fig_prob.update_xaxes(range=[0, 112])
            st.plotly_chart(fig_prob, use_container_width=True)

        st.subheader("Full 2027 Drivers' Standings Table")
        tbl = drv_2027.copy()
        tbl["YoY Delta"] = (tbl["ExpectedPoints"] - tbl["PrevYearPoints"]).round(1)
        tbl["P10–P90 Range"] = tbl.apply(
            lambda r: f"{r['PointsP10']:.0f} – {r['PointsP90']:.0f}", axis=1
        )
        display_cols = {
            "PredictedPosition": "Pos",
            "Driver": "Driver",
            "Team": "2027 Team",
            "ExpectedPoints": "Exp. Pts",
            "P10–P90 Range": "P10–P90",
            "WinProbability": "Title %",
            "Top3Probability": "Top-3 %",
            "ExpectedWins": "Exp. Wins",
            "ExpectedPodiums": "Exp. Podiums",
            "PrevYearPoints": "2026 Pts",
            "YoY Delta": "YoY Delta",
        }
        out_tbl = tbl[list(display_cols.keys())].rename(columns=display_cols)
        for col_name in ("Exp. Pts", "Title %", "Top-3 %", "Exp. Wins", "Exp. Podiums"):
            out_tbl[col_name] = out_tbl[col_name].round(1)
        st.dataframe(out_tbl, use_container_width=True, hide_index=True)

    else:
        top3_c = cons_2027.head(3)
        c1, c2, c3 = st.columns(3)
        for col, label, (_, row) in zip(
            (c1, c2, c3),
            ["P1 PROJECTED CONSTRUCTOR", "P2 CONSTRUCTOR", "P3 CONSTRUCTOR"],
            top3_c.iterrows(),
        ):
            col.markdown(
                render_podium_card(
                    rank_label=label,
                    title=row["Team"],
                    subtitle=f"Expected Wins: {row['ExpectedWins']:.1f}",
                    points=row["ExpectedPoints"],
                    p10=row["PointsP10"],
                    p90=row["PointsP90"],
                    win_prob=row["WinProbability"],
                    accent_hex=TEAM_COLORS.get(row["Team"], "#22C55E"),
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        c_plot = cons_2027.iloc[::-1].copy()
        fig_c = go.Figure(
            go.Bar(
                y=c_plot["Team"],
                x=c_plot["ExpectedPoints"],
                orientation="h",
                marker=dict(
                    color=[TEAM_COLORS.get(t, "#64748B") for t in c_plot["Team"]],
                    line=dict(color="rgba(248,250,252,0.5)", width=1),
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(c_plot["PointsP90"] - c_plot["ExpectedPoints"]).clip(lower=0),
                    arrayminus=(c_plot["ExpectedPoints"] - c_plot["PointsP10"]).clip(lower=0),
                    color="rgba(248,250,252,0.65)",
                ),
                text=[
                    f"{p:.0f} pts | {w:.1f}% WCC"
                    for p, w in zip(c_plot["ExpectedPoints"], c_plot["WinProbability"])
                ],
                textposition="outside",
                textfont=dict(family="Fira Code, monospace", size=11),
            )
        )
        fig_c.update_layout(title="2027 Constructors' Championship Projection (P10–P90 Band)", height=500)
        _apply_telemetry_axes(fig_c, x_title="Expected Constructor Points")
        fig_c.update_xaxes(range=[0, cons_2027["PointsP90"].max() * 1.25])
        st.plotly_chart(fig_c, use_container_width=True)

        st.dataframe(
            cons_2027.round({"ExpectedPoints": 1, "PointsP10": 0, "PointsP50": 0, "PointsP90": 0, "WinProbability": 1, "ExpectedWins": 1}),
            use_container_width=True,
            hide_index=True,
        )


# ===========================================================================
# PAGE 2: 2026 DYNAMIC BACKTEST
# ===========================================================================
elif page == "2026 Dynamic Backtest":
    st.markdown(
        render_banner(
            "activity",
            "2026 Season Dynamic Backtest — Strictly Out-of-Time (Trained on 2019–2025 Only)",
            "Demonstrates how adaptive regulation-reset ratings track Kimi Antonelli & Mercedes as 2026 unfolds.",
            [
                ("STRICT TEMPORAL HOLDOUT", True),
                ("2026 REG RESET TEST", False),
                ("ACTUAL CHAMPION: KIMI ANTONELLI (442 PTS)", False),
            ],
        ),
        unsafe_allow_html=True,
    )

    if backtest_2026.empty:
        st.warning("2026 backtest evolution file not found.")
    else:
        checkpoints = sorted(backtest_2026["CheckpointRound"].unique().tolist())
        selected_cp = st.select_slider(
            "Inspect Forecast Checkpoint (2026 Round Completed)",
            options=checkpoints,
            value=5 if 5 in checkpoints else checkpoints[len(checkpoints) // 2],
            format_func=lambda r: "Pre-Season (R0)" if r == 0 else (f"Final (R{r})" if r == max(checkpoints) else f"After Round {r}"),
        )

        cp_df = backtest_2026[backtest_2026["CheckpointRound"] == selected_cp].sort_values(
            "ExpectedPoints", ascending=False
        )
        valid_cp = cp_df.dropna(subset=["Actual2026Points"])
        cp_mae = mean_absolute_error(valid_cp["Actual2026Points"], valid_cp["ExpectedPoints"])
        cp_rho = spearmanr(valid_cp["Actual2026Points"], valid_cp["ExpectedPoints"]).statistic
        pred_champ = cp_df.iloc[0]["Driver"]
        ant_row = cp_df[cp_df["Driver"] == "Kimi Antonelli"]
        ant_prob = float(ant_row["WinProbability"].iloc[0]) if not ant_row.empty else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Projected Champion at Checkpoint", pred_champ)
        m2.metric("Antonelli Title Odds", f"{ant_prob:.1f}%")
        m3.metric("Full-Season Points MAE", f"{cp_mae:.1f} pts")
        m4.metric("Standings Spearman Rho", f"{cp_rho:.3f}")

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # Trajectory chart: Title probability across 2026 checkpoints for Top 6 actual contenders
        top6_actual = (
            backtest_2026.dropna(subset=["Actual2026Position"])
            .sort_values("Actual2026Position")["Driver"]
            .drop_duplicates()
            .head(6)
            .tolist()
        )
        traj = backtest_2026[backtest_2026["Driver"].isin(top6_actual)].sort_values("CheckpointRound")

        fig_traj = go.Figure()
        line_styles = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
        for idx, drv in enumerate(top6_actual):
            ddf = traj[traj["Driver"] == drv]
            team = ddf["Team"].iloc[0]
            fig_traj.add_trace(
                go.Scatter(
                    x=ddf["CheckpointRound"],
                    y=ddf["WinProbability"],
                    mode="lines+markers",
                    name=f"{drv} ({team})",
                    line=dict(
                        color=TEAM_COLORS.get(team, "#94A3B8"),
                        width=3 if drv == "Kimi Antonelli" else 2,
                        dash=line_styles[idx % len(line_styles)],
                    ),
                    marker=dict(size=7),
                )
            )
        fig_traj.add_vline(
            x=selected_cp,
            line_dash="dot",
            line_color="#22C55E",
            annotation_text=f"Selected: R{selected_cp}",
            annotation_position="top right",
        )
        fig_traj.update_layout(
            title="2026 Championship Win Probability Evolution (Race-by-Race Updating)",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        )
        _apply_telemetry_axes(fig_traj, x_title="Completed 2026 Rounds", y_title="Title Win Probability (%)")
        st.plotly_chart(fig_traj, use_container_width=True)

        # Forecast vs Actual Comparison at Selected Checkpoint
        comp_df = valid_cp.sort_values("Actual2026Points", ascending=False).head(12)
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                name="Actual 2026 Final Points",
                x=comp_df["Driver"],
                y=comp_df["Actual2026Points"],
                marker=dict(color="#38BDF8", line=dict(color="#F8FAFC", width=0.8)),
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name=f"Predicted at R{selected_cp} (with P10–P90)",
                x=comp_df["Driver"],
                y=comp_df["ExpectedPoints"],
                marker=dict(color="#F59E0B", line=dict(color="#F8FAFC", width=0.8)),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(comp_df["PointsP90"] - comp_df["ExpectedPoints"]).clip(lower=0),
                    arrayminus=(comp_df["ExpectedPoints"] - comp_df["PointsP10"]).clip(lower=0),
                    color="rgba(248,250,252,0.7)",
                ),
            )
        )
        fig_comp.update_layout(
            title=f"2026 Actual vs. Out-of-Time Forecast at Checkpoint R{selected_cp} (Top 12)",
            barmode="group",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        _apply_telemetry_axes(fig_comp, x_title="Driver", y_title="Season Points")
        st.plotly_chart(fig_comp, use_container_width=True)

        st.subheader(f"Checkpoint R{selected_cp} Standings Comparison")
        show_cp = valid_cp[
            [
                "PredictedPosition",
                "Actual2026Position",
                "Driver",
                "Team",
                "ExpectedPoints",
                "Actual2026Points",
                "PointsP10",
                "PointsP90",
                "WinProbability",
            ]
        ].copy()
        show_cp["Error (Pred - Actual)"] = (show_cp["ExpectedPoints"] - show_cp["Actual2026Points"]).round(1)
        st.dataframe(
            show_cp.round({"ExpectedPoints": 1, "PointsP10": 0, "PointsP90": 0, "WinProbability": 1}),
            use_container_width=True,
            hide_index=True,
        )


# ===========================================================================
# PAGE 3: DRIVER SKILL VS CAR PACE
# ===========================================================================
elif page == "Driver Skill vs Car Pace":
    st.markdown(
        render_banner(
            "gauge",
            "Driver Skill vs. Constructor Pace Decomposition",
            "Separates car-independent teammate-adjusted driver skill from constructor qualifying & race speed.",
            [
                ("TEAMMATE-ADJUSTED ELO", True),
                ("CAR VS DRIVER SEPARATION", False),
                ("2027 LINEUP MAPPED", False),
            ],
        ),
        unsafe_allow_html=True,
    )

    col_scatter, col_teams = st.columns([3, 2])

    with col_scatter:
        fig_quad = go.Figure()
        for team, grp in drv_ratings.groupby("Team"):
            fig_quad.add_trace(
                go.Scatter(
                    x=grp["TeamPace"],
                    y=grp["DriverSkill"],
                    mode="markers+text",
                    name=team,
                    text=[d.split()[-1] for d in grp["Driver"]],
                    textposition="top center",
                    textfont=dict(family="Fira Code, monospace", size=10, color="#E2E8F0"),
                    marker=dict(
                        size=13,
                        color=TEAM_COLORS.get(team, "#94A3B8"),
                        line=dict(color="#F8FAFC", width=1.2),
                    ),
                    customdata=np.stack(
                        [grp["Driver"], grp["QualiSkill"], grp["RaceSkill"], grp["CareerStartsTracked"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (" + team + ")<br>"
                        "Car Pace Rating: <b>%{x:+.2f}</b><br>"
                        "Driver Skill: <b>%{y:+.2f}</b><br>"
                        "Quali Skill: %{customdata[1]:+.2f} | Race Skill: %{customdata[2]:+.2f}<br>"
                        "Starts Tracked: %{customdata[3]}<extra></extra>"
                    ),
                )
            )
        fig_quad.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.35)")
        fig_quad.add_vline(x=0, line_dash="dash", line_color="rgba(148,163,184,0.35)")
        fig_quad.update_layout(
            title="Car Pace (X) vs. Teammate-Adjusted Driver Skill (Y)",
            height=540,
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0.0),
        )
        _apply_telemetry_axes(
            fig_quad,
            x_title="Constructor Car Pace Rating (z-score, higher = faster car)",
            y_title="Driver Skill Rating (teammate-adjusted, higher = stronger)",
        )
        st.plotly_chart(fig_quad, use_container_width=True)

    with col_teams:
        cr_plot = cons_ratings.iloc[::-1].copy()
        fig_team_pace = go.Figure()
        fig_team_pace.add_trace(
            go.Bar(
                name="Race Pace",
                y=cr_plot["Team"],
                x=cr_plot["TeamRacePace"],
                orientation="h",
                marker=dict(color="#22C55E"),
            )
        )
        fig_team_pace.add_trace(
            go.Bar(
                name="Quali Pace",
                y=cr_plot["Team"],
                x=cr_plot["TeamQualiPace"],
                orientation="h",
                marker=dict(color="#38BDF8"),
            )
        )
        fig_team_pace.update_layout(
            title="Constructor Race vs. Qualifying Pace Ratings",
            barmode="group",
            height=540,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        )
        _apply_telemetry_axes(fig_team_pace, x_title="Standardized Pace Score (z)")
        st.plotly_chart(fig_team_pace, use_container_width=True)

    st.subheader("Driver & Constructor Rating Telemetry Tables")
    t1, t2 = st.columns(2)
    with t1:
        st.dataframe(drv_ratings, use_container_width=True, hide_index=True)
    with t2:
        cr_disp = cons_ratings.copy()
        cr_disp["TeamDNFRate"] = (cr_disp["TeamDNFRate"] * 100).round(1)
        cr_disp = cr_disp.rename(columns={"TeamDNFRate": "Team DNF %"})
        st.dataframe(cr_disp, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 4: INTERACTIVE WHAT-IF LAB
# ===========================================================================
elif page == "Interactive What-If Lab":
    st.markdown(
        render_banner(
            "sliders",
            "Interactive 2027 What-If Monte Carlo Simulator",
            "Test winter upgrade breakthroughs or reliability slumps and watch 2027 championship odds re-simulate live.",
            [
                ("LIVE MONTE CARLO ENGINE", True),
                ("5,000 SIMS / UPDATE", False),
                ("CORRELATED TEAM SHOCKS", False),
            ],
        ),
        unsafe_allow_html=True,
    )

    model, state_2027, prev_pts = load_forecast_resources()

    st.markdown(
        "Adjust constructor winter development shifts in standardized pace units "
        "(`+0.50` ≈ major title-contending upgrade, `-0.50` ≈ severe development setback):"
    )

    top_teams = ["Mercedes", "Red Bull Racing", "Ferrari", "McLaren", "Aston Martin", "Williams"]
    adjustments: dict[str, float] = {}
    s_cols = st.columns(3)
    for idx, team in enumerate(top_teams):
        with s_cols[idx % 3]:
            adjustments[team] = st.slider(
                f"{team} Car Pace Shift",
                min_value=-1.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key=f"shift_{team}",
            )

    u_col1, u_col2 = st.columns(2)
    with u_col1:
        car_unc = st.slider(
            "Season-Level Car Uncertainty (higher = more regulation volatility)",
            min_value=0.10,
            max_value=0.65,
            value=0.27,
            step=0.03,
        )
    with u_col2:
        n_sims_live = st.select_slider("Monte Carlo Runs", options=[2000, 5000, 10000], value=5000)

    sim_drv, sim_cons = predict_2027_championship(
        model=model,
        base_state=state_2027,
        prev_year_points=prev_pts,
        team_pace_adjustments=adjustments,
        n_sims=n_sims_live,
        car_season_std=car_unc,
        seed=2027,
    )

    # Compare against baseline 2027 forecast
    merged_delta = sim_drv.merge(
        drv_2027[["Driver", "ExpectedPoints", "WinProbability"]].rename(
            columns={"ExpectedPoints": "BaselinePoints", "WinProbability": "BaselineWinProb"}
        ),
        on="Driver",
        how="left",
    )
    merged_delta["PointsDelta"] = merged_delta["ExpectedPoints"] - merged_delta["BaselinePoints"]
    merged_delta["WinProbDelta"] = merged_delta["WinProbability"] - merged_delta["BaselineWinProb"]

    top3_sim = merged_delta.head(3)
    sc1, sc2, sc3 = st.columns(3)
    for col, rank_lbl, (_, row) in zip(
        (sc1, sc2, sc3), ["SIMULATED P1", "SIMULATED P2", "SIMULATED P3"], top3_sim.iterrows()
    ):
        delta_sign = "+" if row["WinProbDelta"] >= 0 else ""
        col.markdown(
            render_podium_card(
                rank_label=rank_lbl,
                title=row["Driver"],
                subtitle=f"{row['Team']} · {delta_sign}{row['WinProbDelta']:.1f}% vs baseline",
                points=row["ExpectedPoints"],
                p10=row["PointsP10"],
                p90=row["PointsP90"],
                win_prob=row["WinProbability"],
                accent_hex=TEAM_COLORS.get(row["Team"], "#22C55E"),
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    sim_plot = merged_delta.head(10).iloc[::-1]
    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Bar(
            name="Baseline Title %",
            y=sim_plot["Driver"],
            x=sim_plot["BaselineWinProb"],
            orientation="h",
            marker=dict(color="rgba(148,163,184,0.45)"),
        )
    )
    fig_sim.add_trace(
        go.Bar(
            name="Scenario Title %",
            y=sim_plot["Driver"],
            x=sim_plot["WinProbability"],
            orientation="h",
            marker=dict(color=[TEAM_COLORS.get(t, "#22C55E") for t in sim_plot["Team"]]),
            text=[f"{v:.1f}%" for v in sim_plot["WinProbability"]],
            textposition="outside",
            textfont=dict(family="Fira Code, monospace", size=11),
        )
    )
    fig_sim.update_layout(
        title="Scenario vs. Baseline Title Probability (Top 10)",
        barmode="group",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    _apply_telemetry_axes(fig_sim, x_title="Championship Win Probability (%)")
    st.plotly_chart(fig_sim, use_container_width=True)

    st.dataframe(
        merged_delta[
            [
                "PredictedPosition",
                "Driver",
                "Team",
                "ExpectedPoints",
                "PointsDelta",
                "WinProbability",
                "WinProbDelta",
            ]
        ].round(1),
        use_container_width=True,
        hide_index=True,
    )


# ===========================================================================
# PAGE 5: WALK-FORWARD VALIDATION
# ===========================================================================
elif page == "Walk-Forward Validation":
    st.markdown(
        render_banner(
            "shield",
            "Strict Walk-Forward Temporal Validation (2021–2026)",
            "Every test season is scored strictly out-of-time using only prior seasons — zero leakage, honest error bounds.",
            [
                ("6 EXPANDING TEMPORAL FOLDS", True),
                ("PERMUTATION IMPORTANCE", False),
                ("REG-RESET SENSITIVITY", False),
            ],
        ),
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Race Position MAE", f"{metrics['race_pos_mae']:.2f} pos")
    k2.metric("Race Spearman Rho", f"{metrics['race_spearman']:.3f}")
    k3.metric("Round-5 Champ MAE", f"{metrics['round5_champ_mae']:.1f} pts")
    k4.metric("Round-5 Champ R2", f"{metrics['round5_champ_r2']:.3f}")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Pre-Season Champ MAE", f"{metrics['preseason_champ_mae']:.1f} pts")
    k6.metric("Stable-Reg Pre-Season R2", f"{metrics['stable_preseason_champ_r2']:.3f}")
    k7.metric("DNF Classifier ROC-AUC", f"{metrics['dnf_auc']:.3f}")
    k8.metric("Round-5 Champion Hit Rate", f"{metrics['champ_hit_rate_r5'] * 100:.0f}%")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    col_wf, col_fi = st.columns(2)

    with col_wf:
        fig_wf = go.Figure()
        fig_wf.add_trace(
            go.Bar(
                name="Pre-Season (R0) Champ MAE",
                x=wf_val["Year"].astype(str),
                y=wf_val["PreseasonChampMAE"],
                marker=dict(color="#F59E0B"),
                text=[f"{v:.0f}" for v in wf_val["PreseasonChampMAE"]],
                textposition="outside",
                textfont=dict(family="Fira Code, monospace", size=11),
            )
        )
        fig_wf.add_trace(
            go.Bar(
                name="Dynamic After Round 5 MAE",
                x=wf_val["Year"].astype(str),
                y=wf_val["Round5ChampMAE"],
                marker=dict(color="#22C55E"),
                text=[f"{v:.0f}" for v in wf_val["Round5ChampMAE"]],
                textposition="outside",
                textfont=dict(family="Fira Code, monospace", size=11),
            )
        )
        fig_wf.update_layout(
            title="Walk-Forward Championship MAE: Pre-Season vs. After Round 5",
            barmode="group",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        _apply_telemetry_axes(fig_wf, x_title="Holdout Season (2022 & 2026 = Major Reg Reset)", y_title="Mean Absolute Error (pts)")
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_fi:
        fi_plot = feat_imp.head(12).iloc[::-1]
        fig_fi = go.Figure(
            go.Bar(
                y=fi_plot["feature"],
                x=fi_plot["importance_mean"],
                orientation="h",
                marker=dict(color="#38BDF8", line=dict(color="#F8FAFC", width=0.8)),
                error_x=dict(type="data", array=fi_plot["importance_std"], color="#E2E8F0"),
                text=[f"{v:.3f}" for v in fi_plot["importance_mean"]],
                textposition="outside",
                textfont=dict(family="Fira Code, monospace", size=10),
            )
        )
        fig_fi.update_layout(
            title="Leak-Free Permutation Feature Importance (2026 Holdout R2 Drop)",
            height=430,
        )
        _apply_telemetry_axes(fig_fi, x_title="Mean R2 Decrease When Shuffled")
        st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("Season-by-Season Walk-Forward Audit Table")
    st.dataframe(wf_val, use_container_width=True, hide_index=True)

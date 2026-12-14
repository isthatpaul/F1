"""F1 Predictor Lab — Impeccable Carbon Timing-Tower Analytics Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import build_2027_rating_state, predict_2027_championship
from src.models.train_model import fit_race_ensemble, load_model
from src.ui.styles import (
    DASHBOARD_CSS,
    render_champion_feature,
    render_kpi_ledger,
    render_masthead,
    render_section_head,
    render_timing_tower,
)
from src.utils.config import (
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    TEAM_COLORS,
)

# ---------------------------------------------------------------------------
# Page Config & Impeccable Carbon Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="F1 Predictor Lab",
    page_icon="F1",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

CHART_BG = "#121418"
GRID_HAIRLINE = "#22262F"
ZERO_LINE = "#343A46"
INK_PRIMARY = "#F3F4F6"
INK_SECONDARY = "#9EA4B0"
INK_MUTED = "#6E7582"

PLOTLY_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=CHART_BG,
    font=dict(family="IBM Plex Sans, sans-serif", color=INK_PRIMARY, size=12),
    margin=dict(l=12, r=24, t=22, b=28),
    hoverlabel=dict(
        bgcolor="#0B0C0E",
        bordercolor="#343A46",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK_PRIMARY, size=12),
    ),
)


def style_figure(fig: go.Figure, x_title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(**PLOTLY_BASE)
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(size=11, color=INK_SECONDARY)),
        gridcolor=GRID_HAIRLINE,
        zerolinecolor=ZERO_LINE,
        linecolor=GRID_HAIRLINE,
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=INK_SECONDARY),
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(size=11, color=INK_SECONDARY)),
        gridcolor=GRID_HAIRLINE,
        zerolinecolor=ZERO_LINE,
        linecolor=GRID_HAIRLINE,
        tickfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=INK_PRIMARY),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_resource
def load_forecast_resources():
    raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
    state_2027, prev_pts = build_2027_rating_state(raw_df)
    model_path = MODELS_DIR / "race_ensemble_model.pkl"
    try:
        if model_path.exists():
            model = load_model(model_path)
        else:
            raise FileNotFoundError("Model bundle missing; fitting on demand.")
    except Exception:
        race_feats = pd.read_csv(PROCESSED_DIR / "race_features.csv")
        model = fit_race_ensemble(race_feats[race_feats["Year"] >= 2019].copy())
    return model, state_2027, prev_pts


drv_2027 = load_csv(str(PREDICTIONS_DIR / "2027_championship_predictions.csv"))
cons_2027 = load_csv(str(PREDICTIONS_DIR / "2027_constructor_predictions.csv"))
backtest_2026 = load_csv(str(PREDICTIONS_DIR / "2026_backtest_evolution.csv"))
wf_val = load_csv(str(PREDICTIONS_DIR / "walk_forward_validation.csv"))
drv_ratings = load_csv(str(PROCESSED_DIR / "driver_ratings.csv"))
cons_ratings = load_csv(str(PROCESSED_DIR / "constructor_ratings.csv"))
metrics_df = load_csv(str(MODELS_DIR / "model_metrics.csv"))
feat_imp = load_csv(str(MODELS_DIR / "feature_importance.csv"))

if drv_2027.empty or metrics_df.empty:
    st.error(
        "Forecast data artifacts are missing. Run the pipeline first:\n\n"
        "```bash\n"
        "python src/data/fetch_data.py && python src/features/build_features.py && "
        "python src/models/train_model.py && python src/models/predict.py\n"
        "```"
    )
    st.stop()

metrics = metrics_df.iloc[0]

# ---------------------------------------------------------------------------
# Sidebar — Flat Architectural Timing Navigation Rail
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="brand-mark">
      <div class="brand-title"><span class="brand-dot"></span>F1 PREDICTOR LAB</div>
      <div class="brand-sub">DUAL-RATING · MONTE CARLO v2.0</div>
    </div>
    """,
    unsafe_allow_html=True,
)

NAV_PAGES = [
    "2027 Forecast",
    "2026 Backtest",
    "Driver vs. Car",
    "What-If Lab",
    "Validation",
]
page = st.sidebar.radio("Navigation", NAV_PAGES, label_visibility="collapsed")

st.sidebar.markdown(
    f"""
    <div class="sidebar-meta">
      <div class="sidebar-meta-row"><span>WINDOW</span><span class="sidebar-meta-val">2018–2026</span></div>
      <div class="sidebar-meta-row"><span>ENTRIES</span><span class="sidebar-meta-val">3,964</span></div>
      <div class="sidebar-meta-row"><span>SIMS / RUN</span><span class="sidebar-meta-val">10,000</span></div>
      <div class="sidebar-meta-row"><span>WALK-FWD R5 R2</span><span class="sidebar-meta-val">{metrics['round5_champ_r2']:.3f}</span></div>
      <div class="sidebar-meta-row"><span>RACE SPEARMAN</span><span class="sidebar-meta-val">{metrics['race_spearman']:.3f}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# VIEW 1: 2027 CHAMPIONSHIP FORECAST
# ===========================================================================
if page == "2027 Forecast":
    st.markdown(
        render_masthead(
            ["2027 SEASON FORECAST", "24 GRANDS PRIX", "10 SPRINTS", "10,000 SIMULATIONS"],
            "2027 World Championship Projection",
            "Race-level Ridge + HistGradientBoosting ensemble decoupled by driver skill and constructor pace, simulated across the confirmed 11-team, 22-driver grid.",
            highlight_first=True,
        ),
        unsafe_allow_html=True,
    )

    ctrl_col1, ctrl_col2 = st.columns([2, 3])
    with ctrl_col1:
        view_mode = st.segmented_control(
            "Championship",
            options=["Drivers", "Constructors"],
            default="Drivers",
            label_visibility="collapsed",
        )
        if view_mode is None:
            view_mode = "Drivers"

    if view_mode == "Drivers":
        leader = drv_2027.iloc[0]
        runner_up = drv_2027.iloc[1]
        gap = leader["ExpectedPoints"] - runner_up["ExpectedPoints"]
        wcc_top = cons_2027.iloc[0]
        wcc_2 = cons_2027.iloc[1]

        hero_left, hero_right = st.columns([1.35, 1.0], gap="medium")
        with hero_left:
            st.markdown(
                render_champion_feature(
                    kicker="PROJECTED 2027 DRIVERS' CHAMPION",
                    entity_name=leader["Driver"],
                    team_name=leader["Team"],
                    swatch_hex=TEAM_COLORS.get(leader["Team"], "#E10600"),
                    expected_pts=leader["ExpectedPoints"],
                    p10=leader["PointsP10"],
                    p90=leader["PointsP90"],
                    win_prob=leader["WinProbability"],
                    secondary_label="Projected Margin",
                    secondary_value=f"+{gap:.1f} pts",
                    secondary_sub=f"ahead of {runner_up['Driver'].split()[-1]}",
                    note=(
                        f"{leader['Driver']} enters 2027 with the grid's highest teammate-adjusted skill rating "
                        f"and strong late-2026 form (120 pts in the final 6 rounds). Defending champion "
                        f"{runner_up['Driver']} trails by {gap:.0f} expected points, while {wcc_top['Team']} "
                        f"({wcc_top['WinProbability']:.1f}%) and {wcc_2['Team']} ({wcc_2['WinProbability']:.1f}%) "
                        f"are virtually deadlocked for the Constructors' title."
                    ),
                ),
                unsafe_allow_html=True,
            )

        with hero_right:
            tower_rows = [
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Driver"],
                    "sub": f"{r['Team']} · 2026: {r['PrevYearPoints']:.0f} pts",
                    "col3": f"{r['ExpectedPoints']:.1f}",
                    "col4": f"{r['WinProbability']:.1f}%",
                    "col4_cls": "pos" if i == 0 else "",
                }
                for i, (_, r) in enumerate(drv_2027.head(6).iterrows())
            ]
            st.markdown(
                render_timing_tower(tower_rows, col3_header="EXP PTS", col4_header="TITLE %"),
                unsafe_allow_html=True,
            )

        st.markdown(
            render_section_head(
                "Projected Championship Points & Uncertainty",
                "HORIZONTAL BARS = MEAN · WHISKERS = P10–P90 MONTE CARLO RANGE",
            ),
            unsafe_allow_html=True,
        )

        top_n = st.slider("Drivers displayed", min_value=8, max_value=len(drv_2027), value=14)
        plot_df = drv_2027.head(top_n).iloc[::-1].copy()

        c_pts, c_odds = st.columns([1.45, 1.0], gap="medium")
        with c_pts:
            fig_pts = go.Figure(
                go.Bar(
                    y=plot_df["Driver"],
                    x=plot_df["ExpectedPoints"],
                    orientation="h",
                    marker=dict(
                        color=[TEAM_COLORS.get(t, "#64748B") for t in plot_df["Team"]],
                        line=dict(color="rgba(243,244,246,0.22)", width=0.8),
                    ),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(plot_df["PointsP90"] - plot_df["ExpectedPoints"]).clip(lower=0),
                        arrayminus=(plot_df["ExpectedPoints"] - plot_df["PointsP10"]).clip(lower=0),
                        color="rgba(243,244,246,0.58)",
                        thickness=1.4,
                        width=3,
                    ),
                    text=[
                        f"{pts:.0f}  ({p10:.0f}–{p90:.0f})"
                        for pts, p10, p90 in zip(
                            plot_df["ExpectedPoints"], plot_df["PointsP10"], plot_df["PointsP90"]
                        )
                    ],
                    textposition="outside",
                    textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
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
            fig_pts.update_layout(height=max(430, top_n * 31), showlegend=False)
            style_figure(fig_pts, x_title="Expected Season Points (24 GPs + 10 Sprints)")
            fig_pts.update_xaxes(range=[0, max(plot_df["PointsP90"].max() * 1.24, 520)])
            st.plotly_chart(fig_pts, width="stretch")

        with c_odds:
            odds_df = drv_2027[drv_2027["Top3Probability"] >= 1.5].head(10).iloc[::-1]
            fig_odds = go.Figure()
            fig_odds.add_trace(
                go.Bar(
                    name="Title Win %",
                    y=odds_df["Driver"],
                    x=odds_df["WinProbability"],
                    orientation="h",
                    marker=dict(color="#E10600"),
                    text=[f"{v:.1f}%" for v in odds_df["WinProbability"]],
                    textposition="outside",
                    textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_PRIMARY),
                )
            )
            fig_odds.add_trace(
                go.Bar(
                    name="Top-3 Finish %",
                    y=odds_df["Driver"],
                    x=odds_df["Top3Probability"],
                    orientation="h",
                    marker=dict(color="#4B5563"),
                    text=[f"{v:.0f}%" for v in odds_df["Top3Probability"]],
                    textposition="outside",
                    textfont=dict(family="IBM Plex Mono, monospace", size=10, color=INK_SECONDARY),
                )
            )
            fig_odds.update_layout(
                barmode="group",
                height=max(430, top_n * 31),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
            )
            style_figure(fig_odds, x_title="Simulated Outcome Probability (%)")
            fig_odds.update_xaxes(range=[0, 114])
            st.plotly_chart(fig_odds, width="stretch")

        st.markdown(
            render_section_head("Full 2027 Drivers' Timing Sheet", "22 DRIVERS · SORTABLE"),
            unsafe_allow_html=True,
        )
        tbl = drv_2027.copy()
        tbl["YoYDelta"] = tbl["ExpectedPoints"] - tbl["PrevYearPoints"]
        tbl["Range"] = tbl.apply(lambda r: f"{r['PointsP10']:.0f} – {r['PointsP90']:.0f}", axis=1)
        st.dataframe(
            tbl[
                [
                    "PredictedPosition",
                    "Driver",
                    "Team",
                    "ExpectedPoints",
                    "Range",
                    "WinProbability",
                    "Top3Probability",
                    "ExpectedWins",
                    "ExpectedPodiums",
                    "PrevYearPoints",
                    "YoYDelta",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pos", format="%02d", width="small"),
                "Driver": st.column_config.TextColumn("Driver"),
                "Team": st.column_config.TextColumn("2027 Team"),
                "ExpectedPoints": st.column_config.NumberColumn("Exp. Pts", format="%.1f"),
                "Range": st.column_config.TextColumn("P10–P90"),
                "WinProbability": st.column_config.ProgressColumn("Title %", format="%.1f%%", min_value=0, max_value=100),
                "Top3Probability": st.column_config.NumberColumn("Top-3 %", format="%.1f%%"),
                "ExpectedWins": st.column_config.NumberColumn("Exp. Wins", format="%.1f"),
                "ExpectedPodiums": st.column_config.NumberColumn("Exp. Pods", format="%.1f"),
                "PrevYearPoints": st.column_config.NumberColumn("2026 Pts", format="%.0f"),
                "YoYDelta": st.column_config.NumberColumn("YoY", format="%+.1f"),
            },
        )

    else:
        c_lead = cons_2027.iloc[0]
        c_second = cons_2027.iloc[1]
        c_gap = c_lead["ExpectedPoints"] - c_second["ExpectedPoints"]

        h_left, h_right = st.columns([1.35, 1.0], gap="medium")
        with h_left:
            st.markdown(
                render_champion_feature(
                    kicker="PROJECTED 2027 CONSTRUCTORS' CHAMPION",
                    entity_name=c_lead["Team"],
                    team_name="2027 WCC FAVORITE",
                    swatch_hex=TEAM_COLORS.get(c_lead["Team"], "#3671C6"),
                    expected_pts=c_lead["ExpectedPoints"],
                    p10=c_lead["PointsP10"],
                    p90=c_lead["PointsP90"],
                    win_prob=c_lead["WinProbability"],
                    secondary_label="Gap to P2",
                    secondary_value=f"+{c_gap:.1f} pts",
                    secondary_sub=f"vs. {c_second['Team']} ({c_second['WinProbability']:.1f}%)",
                    note=(
                        f"{c_lead['Team']} and {c_second['Team']} are separated by just {c_gap:.1f} expected points "
                        f"over 24 Grands Prix and 10 Sprints — effectively a coin flip, with McLaren (22.6%) and "
                        f"Ferrari (11.3%) within striking range if winter development shifts the pecking order."
                    ),
                ),
                unsafe_allow_html=True,
            )
        with h_right:
            c_rows = [
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Team"],
                    "sub": f"Exp. Wins: {r['ExpectedWins']:.1f} · P10–P90: {r['PointsP10']:.0f}–{r['PointsP90']:.0f}",
                    "col3": f"{r['ExpectedPoints']:.1f}",
                    "col4": f"{r['WinProbability']:.1f}%",
                    "col4_cls": "pos" if i == 0 else "",
                }
                for i, (_, r) in enumerate(cons_2027.head(6).iterrows())
            ]
            st.markdown(
                render_timing_tower(c_rows, col3_header="EXP PTS", col4_header="WCC %"),
                unsafe_allow_html=True,
            )

        st.markdown(
            render_section_head("2027 Constructors' Points Projection", "ALL 11 TEAMS · P10–P90 RANGE"),
            unsafe_allow_html=True,
        )
        c_plot = cons_2027.iloc[::-1].copy()
        fig_c = go.Figure(
            go.Bar(
                y=c_plot["Team"],
                x=c_plot["ExpectedPoints"],
                orientation="h",
                marker=dict(
                    color=[TEAM_COLORS.get(t, "#64748B") for t in c_plot["Team"]],
                    line=dict(color="rgba(243,244,246,0.22)", width=0.8),
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(c_plot["PointsP90"] - c_plot["ExpectedPoints"]).clip(lower=0),
                    arrayminus=(c_plot["ExpectedPoints"] - c_plot["PointsP10"]).clip(lower=0),
                    color="rgba(243,244,246,0.58)",
                    thickness=1.4,
                    width=3,
                ),
                text=[f"{p:.0f} pts · {w:.1f}%" for p, w in zip(c_plot["ExpectedPoints"], c_plot["WinProbability"])],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
            )
        )
        fig_c.update_layout(height=460, showlegend=False)
        style_figure(fig_c, x_title="Expected Constructor Points")
        fig_c.update_xaxes(range=[0, cons_2027["PointsP90"].max() * 1.24])
        st.plotly_chart(fig_c, width="stretch")

        st.dataframe(
            cons_2027,
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pos", format="%02d", width="small"),
                "ExpectedPoints": st.column_config.NumberColumn("Exp. Pts", format="%.1f"),
                "PointsP10": st.column_config.NumberColumn("P10", format="%.0f"),
                "PointsP50": st.column_config.NumberColumn("Median", format="%.0f"),
                "PointsP90": st.column_config.NumberColumn("P90", format="%.0f"),
                "WinProbability": st.column_config.ProgressColumn("WCC %", format="%.1f%%", min_value=0, max_value=100),
                "ExpectedWins": st.column_config.NumberColumn("Exp. Wins", format="%.1f"),
            },
        )


# ===========================================================================
# VIEW 2: 2026 DYNAMIC BACKTEST
# ===========================================================================
elif page == "2026 Backtest":
    st.markdown(
        render_masthead(
            ["2026 OUT-OF-TIME BACKTEST", "MODEL TRAINED 2019–2025 ONLY", "REGULATION RESET AUDIT"],
            "Tracking the 2026 Regulation Reset Race by Race",
            "Purely pre-season models cannot foresee which factory nails a brand-new engine and aero ruleset. Scrub across 2026 checkpoints to see how adaptive updating locked onto Kimi Antonelli and Mercedes by Round 5.",
            highlight_first=True,
        ),
        unsafe_allow_html=True,
    )

    if backtest_2026.empty:
        st.warning("2026 backtest data not found. Run `python src/models/train_model.py`.")
    else:
        checkpoints = sorted(backtest_2026["CheckpointRound"].unique().tolist())
        max_cp = max(checkpoints)
        selected_cp = st.select_slider(
            "Completed 2026 Rounds (Out-of-Time Checkpoint)",
            options=checkpoints,
            value=5 if 5 in checkpoints else checkpoints[len(checkpoints) // 2],
            format_func=lambda r: "Pre-Season (R0)" if r == 0 else (f"Final (R{r})" if r == max_cp else f"After R{r}"),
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

        st.markdown(
            render_kpi_ledger(
                [
                    {
                        "label": f"Projected Champion (R{selected_cp})",
                        "value": pred_champ,
                        "note": "Actual 2026: Kimi Antonelli (442 pts)",
                        "cls": "positive" if pred_champ == "Kimi Antonelli" else "",
                    },
                    {
                        "label": "Antonelli Title Odds",
                        "value": f"{ant_prob:.1f}%",
                        "note": "0.6% at R0 → 45.8% by R5",
                    },
                    {
                        "label": "Full-Season Points MAE",
                        "value": f"{cp_mae:.1f} pts",
                        "note": "vs. 77.1 pts pre-season (R0)",
                    },
                    {
                        "label": "Standings Spearman Rho",
                        "value": f"{cp_rho:.3f}",
                        "note": "Rank-order correlation vs. final table",
                    },
                ]
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_section_head(
                "2026 Title Win Probability Evolution",
                "TOP 6 FINAL FINISHERS · VERTICAL RULE = SELECTED CHECKPOINT",
            ),
            unsafe_allow_html=True,
        )

        top6_actual = (
            backtest_2026.dropna(subset=["Actual2026Position"])
            .sort_values("Actual2026Position")["Driver"]
            .drop_duplicates()
            .head(6)
            .tolist()
        )
        traj = backtest_2026[backtest_2026["Driver"].isin(top6_actual)].sort_values("CheckpointRound")

        fig_traj = go.Figure()
        dashes = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
        for idx, drv in enumerate(top6_actual):
            ddf = traj[traj["Driver"] == drv]
            team = ddf["Team"].iloc[0]
            is_champ = drv == "Kimi Antonelli"
            fig_traj.add_trace(
                go.Scatter(
                    x=ddf["CheckpointRound"],
                    y=ddf["WinProbability"],
                    mode="lines+markers",
                    name=f"{drv} ({team})",
                    line=dict(
                        color=TEAM_COLORS.get(team, "#9EA4B0"),
                        width=3.0 if is_champ else 1.8,
                        dash=dashes[idx % len(dashes)],
                    ),
                    marker=dict(size=6 if is_champ else 5),
                )
            )
        fig_traj.add_vline(
            x=selected_cp,
            line_dash="dot",
            line_color="#E10600",
            line_width=1.5,
            annotation_text=f"R{selected_cp}",
            annotation_font=dict(family="IBM Plex Mono, monospace", size=11, color="#F87171"),
            annotation_position="top right",
        )
        fig_traj.update_layout(
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=11)),
        )
        style_figure(fig_traj, x_title="Completed 2026 Rounds", y_title="Title Win Probability (%)")
        fig_traj.update_yaxes(range=[-2, 106])
        st.plotly_chart(fig_traj, width="stretch")

        st.markdown(
            render_section_head(
                f"Actual Final Points vs. Forecast at Checkpoint R{selected_cp}",
                "TOP 12 ACTUAL FINISHERS · WHISKERS = P10–P90 FORECAST BAND",
            ),
            unsafe_allow_html=True,
        )
        comp_df = valid_cp.sort_values("Actual2026Points", ascending=False).head(12)
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                name="Actual 2026 Final",
                x=comp_df["Driver"],
                y=comp_df["Actual2026Points"],
                marker=dict(color="#E5E7EB"),
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name=f"Forecast at R{selected_cp}",
                x=comp_df["Driver"],
                y=comp_df["ExpectedPoints"],
                marker=dict(color="#F59E0B"),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(comp_df["PointsP90"] - comp_df["ExpectedPoints"]).clip(lower=0),
                    arrayminus=(comp_df["ExpectedPoints"] - comp_df["PointsP10"]).clip(lower=0),
                    color="rgba(243,244,246,0.6)",
                    thickness=1.3,
                ),
            )
        )
        fig_comp.update_layout(
            barmode="group",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_comp, x_title="Driver", y_title="Championship Points")
        st.plotly_chart(fig_comp, width="stretch")

        st.markdown(
            render_section_head(f"Checkpoint R{selected_cp} Comparison Table", "PREDICTED VS. ACTUAL FINAL STANDINGS"),
            unsafe_allow_html=True,
        )
        show_cp = valid_cp[
            [
                "PredictedPosition",
                "Actual2026Position",
                "Driver",
                "Team",
                "ExpectedPoints",
                "Actual2026Points",
                "WinProbability",
            ]
        ].copy()
        show_cp["Error"] = show_cp["ExpectedPoints"] - show_cp["Actual2026Points"]
        st.dataframe(
            show_cp,
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pred Pos", format="%02d", width="small"),
                "Actual2026Position": st.column_config.NumberColumn("Actual Pos", format="%02d", width="small"),
                "ExpectedPoints": st.column_config.NumberColumn("Forecast Pts", format="%.1f"),
                "Actual2026Points": st.column_config.NumberColumn("Actual Pts", format="%.0f"),
                "Error": st.column_config.NumberColumn("Error (Pred−Act)", format="%+.1f"),
                "WinProbability": st.column_config.ProgressColumn("Title %", format="%.1f%%", min_value=0, max_value=100),
            },
        )


# ===========================================================================
# VIEW 3: DRIVER SKILL VS. CAR PACE
# ===========================================================================
elif page == "Driver vs. Car":
    st.markdown(
        render_masthead(
            ["RATING DECOMPOSITION", "BAYESIAN TEAMMATE ELO", "DRIVER-ADJUSTED CAR PACE"],
            "Separating Driver Skill from Constructor Speed",
            "In Formula 1, roughly 75–85% of championship scoring comes from the car. Decoupling teammate-adjusted driver skill from constructor pace prevents team-transfer illusions (e.g., Sainz moving Ferrari → Williams).",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        render_section_head(
            "Car Pace vs. Teammate-Adjusted Driver Skill",
            "X = CONSTRUCTOR PACE (Z) · Y = CAR-INDEPENDENT DRIVER SKILL",
        ),
        unsafe_allow_html=True,
    )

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
                textfont=dict(family="IBM Plex Mono, monospace", size=10, color=INK_PRIMARY),
                marker=dict(
                    size=11,
                    color=TEAM_COLORS.get(team, "#9EA4B0"),
                    line=dict(color="#0B0C0E", width=1.4),
                ),
                customdata=np.stack(
                    [grp["Driver"], grp["QualiSkill"], grp["RaceSkill"], grp["CareerStartsTracked"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + team + ")<br>"
                    "Constructor Pace: <b>%{x:+.2f}</b><br>"
                    "Driver Skill: <b>%{y:+.2f}</b><br>"
                    "Quali Skill: %{customdata[1]:+.2f} · Race Skill: %{customdata[2]:+.2f}<br>"
                    "Starts Tracked: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    fig_quad.add_hline(y=0, line_dash="dot", line_color=ZERO_LINE)
    fig_quad.add_vline(x=0, line_dash="dot", line_color=ZERO_LINE)

    # Subtle quadrant labels (high data-ink ratio, low visual noise)
    x_min, x_max = drv_ratings["TeamPace"].min() - 0.15, drv_ratings["TeamPace"].max() + 0.18
    y_min, y_max = drv_ratings["DriverSkill"].min() - 0.12, drv_ratings["DriverSkill"].max() + 0.16
    quad_labels = [
        (x_max - 0.04, y_max - 0.04, "FAST CAR · ELITE DRIVER", "right"),
        (x_min + 0.04, y_max - 0.04, "OUTPERFORMING CAR", "left"),
        (x_max - 0.04, y_min + 0.04, "FAST CAR · DEVELOPING", "right"),
        (x_min + 0.04, y_min + 0.04, "REBUILDING", "left"),
    ]
    for qx, qy, qtxt, qalign in quad_labels:
        fig_quad.add_annotation(
            x=qx,
            y=qy,
            text=qtxt,
            showarrow=False,
            xanchor=qalign,
            font=dict(family="IBM Plex Mono, monospace", size=9.5, color=INK_MUTED),
        )

    fig_quad.update_layout(
        height=500,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    style_figure(
        fig_quad,
        x_title="Constructor Car Pace Rating (z-score, higher = faster car)",
        y_title="Teammate-Adjusted Driver Skill (higher = stronger)",
    )
    fig_quad.update_xaxes(range=[x_min, x_max])
    fig_quad.update_yaxes(range=[y_min, y_max])
    st.plotly_chart(fig_quad, width="stretch")

    c_left, c_right = st.columns([1.1, 1.0], gap="medium")
    with c_left:
        st.markdown(
            render_section_head("Constructor Race vs. Qualifying Pace", "DRIVER-ADJUSTED CAR SPEED"),
            unsafe_allow_html=True,
        )
        cr_plot = cons_ratings.iloc[::-1].copy()
        fig_tp = go.Figure()
        fig_tp.add_trace(
            go.Bar(name="Race Pace", y=cr_plot["Team"], x=cr_plot["TeamRacePace"], orientation="h", marker=dict(color="#E5E7EB"))
        )
        fig_tp.add_trace(
            go.Bar(name="Qualifying Pace", y=cr_plot["Team"], x=cr_plot["TeamQualiPace"], orientation="h", marker=dict(color="#6B7280"))
        )
        fig_tp.update_layout(
            barmode="group",
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_tp, x_title="Standardized Car Pace Score (z)")
        st.plotly_chart(fig_tp, width="stretch")

    with c_right:
        st.markdown(
            render_section_head("Constructor Telemetry & Reliability", "END-OF-2026 CARRYOVER"),
            unsafe_allow_html=True,
        )
        cr_disp = cons_ratings.copy()
        cr_disp["TeamDNFRate"] = cr_disp["TeamDNFRate"] * 100.0
        st.dataframe(
            cr_disp,
            width="stretch",
            hide_index=True,
            height=410,
            column_config={
                "Team": st.column_config.TextColumn("Constructor"),
                "TeamRacePace": st.column_config.NumberColumn("Race Pace", format="%+.2f"),
                "TeamQualiPace": st.column_config.NumberColumn("Quali Pace", format="%+.2f"),
                "TeamPaceTrend": st.column_config.NumberColumn("Trend", format="%+.2f"),
                "RecentPtsPerCar": st.column_config.NumberColumn("Pts / Car", format="%.1f"),
                "TeamDNFRate": st.column_config.ProgressColumn("DNF Rate", format="%.1f%%", min_value=0, max_value=50),
            },
        )

    with st.expander("View Full 22-Driver Rating Ledger"):
        dr_disp = drv_ratings.copy()
        dr_disp["DriverDNFRate"] = dr_disp["DriverDNFRate"] * 100.0
        st.dataframe(
            dr_disp,
            width="stretch",
            hide_index=True,
            column_config={
                "DriverSkill": st.column_config.NumberColumn("Skill", format="%+.3f"),
                "QualiSkill": st.column_config.NumberColumn("Quali Skill", format="%+.3f"),
                "RaceSkill": st.column_config.NumberColumn("Race Skill", format="%+.3f"),
                "Racecraft": st.column_config.NumberColumn("Racecraft", format="%+.2f"),
                "DriverDNFRate": st.column_config.NumberColumn("DNF %", format="%.1f%%"),
                "TeamPace": st.column_config.NumberColumn("Car Pace", format="%+.2f"),
                "CombinedPrior": st.column_config.NumberColumn("Combined", format="%+.3f"),
                "CareerStartsTracked": st.column_config.NumberColumn("Starts", format="%d"),
            },
        )


# ===========================================================================
# VIEW 4: INTERACTIVE WHAT-IF LAB
# ===========================================================================
elif page == "What-If Lab":
    st.markdown(
        render_masthead(
            ["LIVE SCENARIO SIMULATOR", "CORRELATED CONSTRUCTOR SHOCKS", "2027 CALENDAR"],
            "Interactive 2027 What-If Lab",
            "Inject winter car development gains or setbacks and re-simulate the 24-race, 10-sprint 2027 season live.",
            highlight_first=True,
        ),
        unsafe_allow_html=True,
    )

    model, state_2027, prev_pts = load_forecast_resources()
    top_teams = ["Mercedes", "Red Bull Racing", "Ferrari", "McLaren", "Aston Martin", "Williams"]

    for t in top_teams:
        st.session_state.setdefault(f"wi_{t}", 0.0)
    st.session_state.setdefault("wi_unc", 0.27)

    # Preset scenario buttons for one-click exploration
    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Reset Baseline", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.0
        st.session_state["wi_unc"] = 0.27
    if p2.button("Ferrari +0.45 Upgrade", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.45 if t == "Ferrari" else 0.0
        st.session_state["wi_unc"] = 0.27
    if p3.button("McLaren +0.40 Surge", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.40 if t == "McLaren" else 0.0
        st.session_state["wi_unc"] = 0.27
    if p4.button("High Reg Volatility", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.0
        st.session_state["wi_unc"] = 0.54

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    ctrl_col, res_col = st.columns([1.0, 1.55], gap="large")

    with ctrl_col:
        st.markdown('<div class="panel-label">Constructor Pace Adjustments (z-score)</div>', unsafe_allow_html=True)
        adjustments: dict[str, float] = {}
        for team in top_teams:
            adjustments[team] = st.slider(
                team,
                min_value=-1.0,
                max_value=1.0,
                step=0.05,
                key=f"wi_{team}",
            )

        st.markdown('<div class="panel-label" style="margin-top:14px;">Simulation Controls</div>', unsafe_allow_html=True)
        car_unc = st.slider(
            "Season Car Volatility",
            min_value=0.10,
            max_value=0.65,
            step=0.03,
            key="wi_unc",
        )
        n_sims_live = st.segmented_control(
            "Monte Carlo Runs",
            options=[2000, 5000, 10000],
            default=5000,
        )
        if n_sims_live is None:
            n_sims_live = 5000

    sim_drv, sim_cons = predict_2027_championship(
        model=model,
        base_state=state_2027,
        prev_year_points=prev_pts,
        team_pace_adjustments=adjustments,
        n_sims=int(n_sims_live),
        car_season_std=float(car_unc),
        seed=2027,
    )

    merged_delta = sim_drv.merge(
        drv_2027[["Driver", "ExpectedPoints", "WinProbability"]].rename(
            columns={"ExpectedPoints": "BaselinePoints", "WinProbability": "BaselineWinProb"}
        ),
        on="Driver",
        how="left",
    )
    merged_delta["PointsDelta"] = merged_delta["ExpectedPoints"] - merged_delta["BaselinePoints"]
    merged_delta["WinProbDelta"] = merged_delta["WinProbability"] - merged_delta["BaselineWinProb"]

    with res_col:
        st.markdown(
            render_section_head(
                "Live Simulated Standings (Top 8)",
                f"{int(n_sims_live):,} RUNS · DELTA VS. BASELINE TITLE %",
            ),
            unsafe_allow_html=True,
        )
        live_rows = []
        for _, r in merged_delta.head(8).iterrows():
            d_prob = r["WinProbDelta"]
            d_pts = r["PointsDelta"]
            sign_p = "+" if d_prob >= 0 else ""
            cls = "pos" if d_prob > 0.5 else ("neg" if d_prob < -0.5 else "")
            live_rows.append(
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Driver"],
                    "sub": f"{r['Team']} · {r['WinProbability']:.1f}% title ({d_pts:+.0f} pts)",
                    "col3": f"{r['ExpectedPoints']:.1f}",
                    "col4": f"{sign_p}{d_prob:.1f}%",
                    "col4_cls": cls,
                }
            )
        st.markdown(
            render_timing_tower(live_rows, col3_header="SIM PTS", col4_header="ODDS Δ"),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_section_head("Scenario vs. Baseline Title Odds", "TOP 8 CONTENDERS"),
            unsafe_allow_html=True,
        )
        sim_plot = merged_delta.head(8).iloc[::-1]
        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Bar(
                name="Baseline %",
                y=sim_plot["Driver"],
                x=sim_plot["BaselineWinProb"],
                orientation="h",
                marker=dict(color="#374151"),
            )
        )
        fig_sim.add_trace(
            go.Bar(
                name="Scenario %",
                y=sim_plot["Driver"],
                x=sim_plot["WinProbability"],
                orientation="h",
                marker=dict(color=[TEAM_COLORS.get(t, "#E10600") for t in sim_plot["Team"]]),
                text=[f"{v:.1f}%" for v in sim_plot["WinProbability"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_PRIMARY),
            )
        )
        fig_sim.update_layout(
            barmode="group",
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_sim, x_title="Title Win Probability (%)")
        fig_sim.update_xaxes(range=[0, max(sim_plot[["BaselineWinProb", "WinProbability"]].max().max() * 1.22, 45)])
        st.plotly_chart(fig_sim, width="stretch")


# ===========================================================================
# VIEW 5: WALK-FORWARD VALIDATION
# ===========================================================================
elif page == "Validation":
    st.markdown(
        render_masthead(
            ["STRICT TEMPORAL VALIDATION", "2021–2026 EXPANDING FOLDS", "ZERO LEAKAGE"],
            "Walk-Forward Accuracy & Feature Attribution",
            "Every season below is predicted strictly out-of-time using models trained exclusively on prior years — eliminating the v1 same-season target leakage.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        render_kpi_ledger(
            [
                {
                    "label": "Race Finish MAE",
                    "value": f"{metrics['race_pos_mae']:.2f} pos",
                    "note": f"Race Spearman rho: {metrics['race_spearman']:.3f}",
                },
                {
                    "label": "Round-5 Champ MAE",
                    "value": f"{metrics['round5_champ_mae']:.1f} pts",
                    "note": f"vs. {metrics['preseason_champ_mae']:.1f} pts at Pre-Season R0",
                    "cls": "positive",
                },
                {
                    "label": "Round-5 Champ R2",
                    "value": f"{metrics['round5_champ_r2']:.3f}",
                    "note": f"Stable-reg R0 R2: {metrics['stable_preseason_champ_r2']:.3f}",
                    "cls": "positive",
                },
                {
                    "label": "Champion Hit Rate (R5)",
                    "value": f"{metrics['champ_hit_rate_r5'] * 100:.0f}% (4/6)",
                    "note": "Missed only 2021 tie & 2025 2-pt duel",
                },
            ]
        ),
        unsafe_allow_html=True,
    )

    col_wf, col_fi = st.columns(2, gap="medium")
    with col_wf:
        st.markdown(
            render_section_head("Pre-Season vs. Round-5 MAE", "2022 & 2026 = MAJOR REG RESETS"),
            unsafe_allow_html=True,
        )
        fig_wf = go.Figure()
        fig_wf.add_trace(
            go.Bar(
                name="Pre-Season (R0)",
                x=wf_val["Year"].astype(str),
                y=wf_val["PreseasonChampMAE"],
                marker=dict(color="#6B7280"),
                text=[f"{v:.0f}" for v in wf_val["PreseasonChampMAE"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
            )
        )
        fig_wf.add_trace(
            go.Bar(
                name="After Round 5",
                x=wf_val["Year"].astype(str),
                y=wf_val["Round5ChampMAE"],
                marker=dict(color="#34D399"),
                text=[f"{v:.0f}" for v in wf_val["Round5ChampMAE"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_PRIMARY),
            )
        )
        fig_wf.update_layout(
            barmode="group",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_wf, x_title="Holdout Season", y_title="Championship Points MAE")
        fig_wf.update_yaxes(range=[0, wf_val["PreseasonChampMAE"].max() * 1.18])
        st.plotly_chart(fig_wf, width="stretch")

    with col_fi:
        st.markdown(
            render_section_head("Permutation Feature Importance", "2026 HOLDOUT R2 DROP WHEN SHUFFLED"),
            unsafe_allow_html=True,
        )
        fi_plot = feat_imp.head(10).iloc[::-1]
        fig_fi = go.Figure(
            go.Bar(
                y=fi_plot["feature"],
                x=fi_plot["importance_mean"],
                orientation="h",
                marker=dict(color="#E5E7EB"),
                error_x=dict(type="data", array=fi_plot["importance_std"], color=INK_MUTED, thickness=1.3),
                text=[f"{v:.3f}" for v in fi_plot["importance_mean"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10, color=INK_SECONDARY),
            )
        )
        fig_fi.update_layout(height=390, showlegend=False)
        style_figure(fig_fi, x_title="Mean R2 Decrease")
        fig_fi.update_xaxes(range=[-0.008, fi_plot["importance_mean"].max() * 1.28])
        st.plotly_chart(fig_fi, width="stretch")

    st.markdown(
        render_section_head("Season-by-Season Walk-Forward Ledger", "STRICTLY OUT-OF-TIME METRICS"),
        unsafe_allow_html=True,
    )
    st.dataframe(
        wf_val[
            [
                "Year",
                "IsRegReset",
                "RacePosMAE",
                "RaceSpearman",
                "PreseasonChampMAE",
                "Round5ChampMAE",
                "Round5Spearman",
                "Round5PredChamp",
                "ActualChamp",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Year": st.column_config.NumberColumn("Season", format="%d", width="small"),
            "IsRegReset": st.column_config.CheckboxColumn("Reg Reset"),
            "RacePosMAE": st.column_config.NumberColumn("Race MAE", format="%.2f"),
            "RaceSpearman": st.column_config.NumberColumn("Race Rho", format="%.3f"),
            "PreseasonChampMAE": st.column_config.NumberColumn("R0 MAE", format="%.1f"),
            "Round5ChampMAE": st.column_config.NumberColumn("R5 MAE", format="%.1f"),
            "Round5Spearman": st.column_config.NumberColumn("R5 Rho", format="%.3f"),
            "Round5PredChamp": st.column_config.TextColumn("R5 Pick"),
            "ActualChamp": st.column_config.TextColumn("Actual Champion"),
        },
    )

    with st.expander("Audit Note: Why v1's 0.975 R2 Was Replaced"):
        st.markdown(
            """
            The original v1 linear regression achieved a `0.975` test $R^2$ because it predicted `TotalPoints` in year $t$
            using same-season `AvgPoints` from year $t$ (`AvgPoints` coefficient = `23.94`, i.e., $24 \\times \\text{AvgPoints}$),
            omitted 2025 & Sprint results, missed 99% of DNFs (`Position.isna()`), and ignored constructor changes.
            v2.0 removes all same-season leakage, separates driver skill from constructor pace, and validates strictly out-of-time.
            """
        )

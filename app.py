"""F1 Predictor Lab — Impeccable Carbon Timing-Tower Analytics Dashboard."""

from __future__ import annotations

import importlib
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


def _ensure_fresh_internal_modules() -> None:
    """Reload stale cached `src.*` modules after in-place git pulls on Streamlit Cloud."""
    stale_checks = [
        ("src.utils.config", "get_circuit_profile"),
        ("src.features.ratings", "PER_RACE_POST_QUALI_COLS"),
        ("src.ui.styles", "render_masthead"),
    ]
    needs_reload = any(
        (mod in sys.modules) and (not hasattr(sys.modules[mod], attr))
        for mod, attr in stale_checks
    )
    if needs_reload:
        reload_order = [
            "src.utils.config",
            "src.features.ratings",
            "src.models.simulator",
            "src.models.train_model",
            "src.models.predict",
            "src.models.race_predictor",
            "src.ui.styles",
        ]
        for mod_name in reload_order:
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])


_ensure_fresh_internal_modules()

from src.models.predict import build_2027_rating_state, predict_2027_championship
from src.models.race_predictor import (
    fit_per_race_models,
    load_per_race_model,
    predict_single_race,
    replay_state_before_race,
)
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
    CALENDAR_2027,
    FORECAST_YEAR,
    GRID_2027,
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

SHORT_TEAM = {
    "Red Bull Racing": "Red Bull",
    "Aston Martin": "Aston Martin",
    "Racing Bulls": "Racing Bulls",
}

FEATURE_LABELS = {
    "combined_pace_prior": "Car + Driver Prior",
    "driver_form_ewma": "Recent Driver Form",
    "driver_short_form": "3-Race Driver Form",
    "driver_recent_h2h": "Recent Teammate H2H",
    "team_quali_pace": "Car Quali Pace",
    "team_race_pace": "Car Race Pace",
    "team_recent_pts_per_car": "Team Pts / Car",
    "team_dnf_rate": "Team DNF Rate",
    "driver_quali_skill": "Driver Quali Skill",
    "races_with_team": "Team Stint Tenure",
    "driver_dnf_rate": "Driver DNF Rate",
    "driver_circuit_affinity": "Circuit Affinity",
    "driver_skill": "Driver Overall Skill",
    "driver_race_skill": "Driver Race Skill",
    "round_progress": "Season Progress",
    "driver_experience": "Career Experience",
    "driver_racecraft": "Grid-to-Finish Gain",
    "driver_excess_dnf_rate": "Driver Excess DNF",
    "team_circuit_affinity": "Car Circuit Affinity",
    "team_pace_trend": "Car Upgrade Trend",
    "is_reg_reset_year": "Reg Reset Flag",
}

PLOTLY_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=CHART_BG,
    font=dict(family="IBM Plex Sans, sans-serif", color=INK_PRIMARY, size=12),
    margin=dict(l=12, r=28, t=22, b=36),
    hoverlabel=dict(
        bgcolor="#0B0C0E",
        bordercolor="#343A46",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK_PRIMARY, size=12),
    ),
)


def style_figure(fig: go.Figure, x_title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(**PLOTLY_BASE)
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(size=11, color=INK_SECONDARY), standoff=10),
        gridcolor=GRID_HAIRLINE,
        zerolinecolor=ZERO_LINE,
        linecolor=GRID_HAIRLINE,
        automargin=True,
        tickangle=0,
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=INK_SECONDARY),
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(size=11, color=INK_SECONDARY), standoff=8),
        gridcolor=GRID_HAIRLINE,
        zerolinecolor=ZERO_LINE,
        linecolor=GRID_HAIRLINE,
        automargin=True,
        tickfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=INK_PRIMARY),
    )
    return fig


def _compute_scatter_label_positions(df: pd.DataFrame) -> list[str]:
    """Assign non-overlapping text positions to nearby drivers in the 2D quadrant plot."""
    xs = df["TeamPace"].to_numpy(dtype=float)
    ys = df["DriverSkill"].to_numpy(dtype=float)
    x_span = max(float(xs.max() - xs.min()), 1.0)
    y_span = max(float(ys.max() - ys.min()), 0.5)

    # Curated offsets for known close teammate/midfield clusters + distance fallback
    overrides = {
        "Lewis Hamilton": "bottom center",
        "Charles Leclerc": "top center",
        "George Russell": "top right",
        "Kimi Antonelli": "top center",
        "Oscar Piastri": "bottom left",
        "Lando Norris": "top center",
        "Fernando Alonso": "top left",
        "Alexander Albon": "middle left",
        "Carlos Sainz": "top center",
        "Gabriel Bortoleto": "top right",
        "Franco Colapinto": "bottom right",
        "Nico Hulkenberg": "top right",
        "Pierre Gasly": "top left",
        "Isack Hadjar": "top right",
        "Liam Lawson": "top right",
        "Arvid Lindblad": "bottom center",
        "Sergio Perez": "top right",
        "Valtteri Bottas": "bottom right",
        "Lance Stroll": "bottom center",
        "Oliver Bearman": "top right",
        "Rafael Camara": "bottom center",
        "Max Verstappen": "middle left",
    }
    positions = []
    for idx, drv in enumerate(df["Driver"].tolist()):
        if drv in overrides:
            positions.append(overrides[drv])
            continue
        # Fallback: place label away from nearest neighbor
        dx = (xs - xs[idx]) / x_span
        dy = (ys - ys[idx]) / y_span
        dist = np.hypot(dx, dy)
        dist[idx] = 999.0
        nn = int(np.argmin(dist))
        positions.append("bottom center" if dy[nn] > 0 else "top center")
    return positions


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


@st.cache_resource
def load_per_race_resources():
    raw_df = pd.read_csv(PROCESSED_DIR / "race_results_2018_2026.csv")
    state_2027, _ = build_2027_rating_state(raw_df)
    model_path = MODELS_DIR / "per_race_model.pkl"
    try:
        if model_path.exists():
            bundle = load_per_race_model(model_path)
        else:
            raise FileNotFoundError("Per-race model bundle missing; fitting on demand.")
    except Exception:
        race_feats = pd.read_csv(PROCESSED_DIR / "race_features.csv")
        bundle = fit_per_race_models(race_feats[race_feats["Year"] >= 2019].copy())
    return bundle, state_2027, raw_df


@st.cache_resource
def load_pre2026_per_race_bundle():
    """Lazy-loaded strictly out-of-time 2019-2025 model used only for 2026 GP Replays."""
    race_feats = pd.read_csv(PROCESSED_DIR / "race_features.csv")
    return fit_per_race_models(
        race_feats[(race_feats["Year"] >= 2019) & (race_feats["Year"] <= 2025)].copy()
    )


drv_2027 = load_csv(str(PREDICTIONS_DIR / "2027_championship_predictions.csv"))
cons_2027 = load_csv(str(PREDICTIONS_DIR / "2027_constructor_predictions.csv"))
backtest_2026 = load_csv(str(PREDICTIONS_DIR / "2026_backtest_evolution.csv"))
wf_val = load_csv(str(PREDICTIONS_DIR / "walk_forward_validation.csv"))
per_race_summary = load_csv(str(PREDICTIONS_DIR / "per_race_backtest_summary.csv"))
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
    "Race Predictor",
    "2026 Backtest",
    "Driver vs. Car",
    "What-If Lab",
    "Validation",
]
st.session_state.setdefault("nav_page", NAV_PAGES[0])
for nav_label in NAV_PAGES:
    is_active = st.session_state["nav_page"] == nav_label
    if st.sidebar.button(
        nav_label,
        key=f"nav_{nav_label}",
        type="primary" if is_active else "secondary",
        width="stretch",
    ):
        st.session_state["nav_page"] = nav_label
        st.rerun()

page = st.session_state["nav_page"]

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

        hero_left, hero_right = st.columns([1.15, 1.05], gap="medium")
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
                    secondary_label="Margin to P2",
                    secondary_value=f"+{gap:.1f}",
                    secondary_sub=f"pts vs {runner_up['Driver'].split()[-1]}",
                    note=(
                        f"{leader['Driver']} enters 2027 with the grid's top teammate-adjusted skill rating "
                        f"and late-2026 momentum (120 pts in the final 6 rounds). Defending champion "
                        f"{runner_up['Driver']} sits {gap:.0f} pts back, while {wcc_top['Team']} "
                        f"({wcc_top['WinProbability']:.1f}%) and {wcc_2['Team']} ({wcc_2['WinProbability']:.1f}%) "
                        f"are deadlocked for the Constructors' title."
                    ),
                ),
                unsafe_allow_html=True,
            )

        with hero_right:
            tower_rows = [
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Driver"],
                    "sub": SHORT_TEAM.get(r["Team"], r["Team"]),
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
                "BAR = EXPECTED MEAN · WHISKERS = P10–P90 RANGE · LABELS PLACED CLEAR OF P90",
            ),
            unsafe_allow_html=True,
        )

        top_n = st.slider("Drivers displayed", min_value=8, max_value=len(drv_2027), value=12)
        plot_df = drv_2027.head(top_n).iloc[::-1].copy()

        # Full-width bar chart with text labels anchored cleanly PAST the P90 whisker (zero overlap!)
        fig_pts = go.Figure()
        fig_pts.add_trace(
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
                    color="rgba(243,244,246,0.62)",
                    thickness=1.4,
                    width=3.5,
                ),
                customdata=np.stack(
                    [plot_df["Team"], plot_df["PointsP10"], plot_df["PointsP90"], plot_df["WinProbability"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]})<br>"
                    "Expected: <b>%{x:.1f} pts</b><br>"
                    "P10–P90: %{customdata[1]:.0f}–%{customdata[2]:.0f}<br>"
                    "Title Odds: %{customdata[3]:.1f}%<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig_pts.add_trace(
            go.Scatter(
                x=plot_df["PointsP90"] + 12,
                y=plot_df["Driver"],
                mode="text",
                text=[
                    f"{pts:.0f} pts  [{p10:.0f}–{p90:.0f}]"
                    for pts, p10, p90 in zip(
                        plot_df["ExpectedPoints"], plot_df["PointsP10"], plot_df["PointsP90"]
                    )
                ],
                textposition="middle right",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig_pts.update_layout(height=max(390, top_n * 33), showlegend=False)
        style_figure(fig_pts, x_title="Expected Points (24 GPs + 10 Sprints)")
        fig_pts.update_xaxes(range=[0, max(plot_df["PointsP90"].max() * 1.32, 610)])
        st.plotly_chart(fig_pts, width="stretch")

        st.markdown(
            render_section_head("Calibrated Title & Top-3 Probabilities", "CONTENDERS WITH >= 1.5% TOP-3 ODDS"),
            unsafe_allow_html=True,
        )
        odds_df = drv_2027[drv_2027["Top3Probability"] >= 1.5].head(8).iloc[::-1]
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
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_odds, x_title="Probability (%)")
        fig_odds.update_xaxes(range=[0, 112])
        st.plotly_chart(fig_odds, width="stretch")

        st.markdown(
            render_section_head("Full 2027 Drivers' Timing Sheet", "22 DRIVERS · SORTABLE"),
            unsafe_allow_html=True,
        )
        tbl = drv_2027.copy()
        tbl["YoYDelta"] = (tbl["ExpectedPoints"] - tbl["PrevYearPoints"]).round(1)
        tbl["ExpectedPoints"] = tbl["ExpectedPoints"].round(1)
        tbl["WinProbability"] = tbl["WinProbability"].round(1)
        tbl["Top3Probability"] = tbl["Top3Probability"].round(1)
        tbl["ExpectedWins"] = tbl["ExpectedWins"].round(1)
        tbl["Range"] = tbl.apply(lambda r: f"{r['PointsP10']:.0f}–{r['PointsP90']:.0f}", axis=1)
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
                    "PrevYearPoints",
                    "YoYDelta",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pos", format="%02d", width="small"),
                "Driver": st.column_config.TextColumn("Driver"),
                "Team": st.column_config.TextColumn("Team"),
                "ExpectedPoints": st.column_config.NumberColumn("Exp Pts", format="%.1f"),
                "Range": st.column_config.TextColumn("P10–P90"),
                "WinProbability": st.column_config.ProgressColumn("Title %", format="%.1f%%", min_value=0, max_value=100),
                "Top3Probability": st.column_config.NumberColumn("Top-3 %", format="%.1f%%"),
                "ExpectedWins": st.column_config.NumberColumn("Wins", format="%.1f"),
                "PrevYearPoints": st.column_config.NumberColumn("'26 Pts", format="%.0f"),
                "YoYDelta": st.column_config.NumberColumn("YoY", format="%+.1f"),
            },
        )

    else:
        c_lead = cons_2027.iloc[0]
        c_second = cons_2027.iloc[1]
        c_gap = c_lead["ExpectedPoints"] - c_second["ExpectedPoints"]

        h_left, h_right = st.columns([1.15, 1.05], gap="medium")
        with h_left:
            st.markdown(
                render_champion_feature(
                    kicker="PROJECTED 2027 CONSTRUCTORS' CHAMPION",
                    entity_name=c_lead["Team"],
                    team_name="WCC FAVORITE",
                    swatch_hex=TEAM_COLORS.get(c_lead["Team"], "#3671C6"),
                    expected_pts=c_lead["ExpectedPoints"],
                    p10=c_lead["PointsP10"],
                    p90=c_lead["PointsP90"],
                    win_prob=c_lead["WinProbability"],
                    secondary_label="Margin to P2",
                    secondary_value=f"+{c_gap:.1f}",
                    secondary_sub=f"pts vs {c_second['Team']}",
                    note=(
                        f"{c_lead['Team']} and {c_second['Team']} are separated by just {c_gap:.1f} expected points "
                        f"over 24 Grands Prix and 10 Sprints — effectively a coin flip, with McLaren (22.6%) and "
                        f"Ferrari (11.3%) ready to capitalize on winter upgrades."
                    ),
                ),
                unsafe_allow_html=True,
            )
        with h_right:
            c_rows = [
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Team"],
                    "sub": f"{r['ExpectedWins']:.1f} wins · [{r['PointsP10']:.0f}–{r['PointsP90']:.0f}]",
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
            render_section_head("2027 Constructors' Points Projection", "ALL 11 TEAMS · LABELS CLEAR OF P90 WHISKER"),
            unsafe_allow_html=True,
        )
        c_plot = cons_2027.iloc[::-1].copy()
        fig_c = go.Figure()
        fig_c.add_trace(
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
                    color="rgba(243,244,246,0.62)",
                    thickness=1.4,
                    width=3.5,
                ),
                showlegend=False,
            )
        )
        fig_c.add_trace(
            go.Scatter(
                x=c_plot["PointsP90"] + 16,
                y=c_plot["Team"],
                mode="text",
                text=[f"{p:.0f} pts · {w:.1f}%" for p, w in zip(c_plot["ExpectedPoints"], c_plot["WinProbability"])],
                textposition="middle right",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig_c.update_layout(height=440, showlegend=False)
        style_figure(fig_c, x_title="Expected Constructor Points")
        fig_c.update_xaxes(range=[0, cons_2027["PointsP90"].max() * 1.30])
        st.plotly_chart(fig_c, width="stretch")

        c_tbl = cons_2027.copy().round({"ExpectedPoints": 1, "PointsP10": 0, "PointsP50": 0, "PointsP90": 0, "WinProbability": 1, "ExpectedWins": 1})
        st.dataframe(
            c_tbl,
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pos", format="%02d", width="small"),
                "ExpectedPoints": st.column_config.NumberColumn("Exp Pts", format="%.1f"),
                "PointsP10": st.column_config.NumberColumn("P10", format="%.0f"),
                "PointsP50": st.column_config.NumberColumn("Median", format="%.0f"),
                "PointsP90": st.column_config.NumberColumn("P90", format="%.0f"),
                "WinProbability": st.column_config.ProgressColumn("WCC %", format="%.1f%%", min_value=0, max_value=100),
                "ExpectedWins": st.column_config.NumberColumn("Wins", format="%.1f"),
            },
        )


# ===========================================================================
# VIEW 1B: PER-RACE GRAND PRIX PREDICTOR
# ===========================================================================
elif page == "Race Predictor":
    st.markdown(
        render_masthead(
            ["PER-RACE GRAND PRIX PREDICTOR", "CIRCUIT DNA", "CURRENT-REG CAR FIT", "STRATEGY & GRID PHYSICS"],
            "Grand Prix Race Weekend Predictor",
            "Predict any 2027 Grand Prix or audit real 2026 races out-of-time — combining track downforce/power/tyre-deg DNA, current-regulation car fit, Sunday strategy conversion, starting grid overtaking physics, and weather chaos.",
            highlight_first=True,
        ),
        unsafe_allow_html=True,
    )

    bundle_2027, state_2027, raw_df = load_per_race_resources()

    sim_scope = st.segmented_control(
        "Scope",
        options=["2027 Race Simulator", "2026 GP Replay (Out-of-Time)"],
        default="2027 Race Simulator",
        label_visibility="collapsed",
    )
    if sim_scope is None:
        sim_scope = "2027 Race Simulator"

    if sim_scope == "2027 Race Simulator":
        race_options = [
            f"R{r['Round']:02d} · {r['Race']}" + (" · Sprint" if r["HasSprint"] else "")
            for r in CALENDAR_2027
        ]
        r_sel1, r_sel2 = st.columns([1.45, 1.0])
        with r_sel1:
            chosen_idx = st.selectbox(
                "Grand Prix (2027 Calendar)",
                options=range(len(CALENDAR_2027)),
                format_func=lambda i: race_options[i],
            )
        with r_sel2:
            mode_label = st.selectbox(
                "Forecast Stage",
                options=["Pre-Weekend (No Grid)", "Post-Qualifying (Custom Grid)"],
            )
        r_sel3, r_sel4 = st.columns([1.0, 1.0])
        with r_sel3:
            weather = st.selectbox("Weather", options=["Dry", "Mixed", "Wet"])
        with r_sel4:
            strat_chaos = st.selectbox(
                "Strategy / Chaos",
                options=["Standard", "Undercut Battle", "Safety Car Chaos"],
            )

        race_meta = CALENDAR_2027[chosen_idx]
        mode_key = "post_quali" if "Post-Qualifying" in mode_label else "pre_weekend"

        # Base preview to get default predicted qualifying grid for custom grid overrides
        base_pred, _ = predict_single_race(
            bundle=bundle_2027,
            state=state_2027,
            grid_entries=GRID_2027,
            circuit_id=race_meta["CircuitId"],
            year=FORECAST_YEAR,
            round_num=race_meta["Round"],
            mode="pre_weekend",
            n_sims=1000,
            seed=2027 + race_meta["Round"],
        )

        custom_grid_map: dict[str, int] | None = None
        if mode_key == "post_quali":
            with st.expander("Customize Starting Grid (Apply Penalties or Qualifying Upsets)", expanded=True):
                st.caption(
                    "Pre-filled with our predicted Saturday Qualifying order. Adjust any top contender's starting grid slot "
                    "to see how track overtaking physics shifts their race win probability."
                )
                default_q = base_pred.sort_values("PredictedQualiPos")
                top_q_drivers = default_q.head(10)["Driver"].tolist()
                custom_grid_map = dict(zip(default_q["Driver"], default_q["PredictedQualiPos"]))
                gcols = st.columns(5)
                for idx_g, drv in enumerate(top_q_drivers):
                    with gcols[idx_g % 5]:
                        custom_grid_map[drv] = int(
                            st.number_input(
                                drv.split()[-1],
                                min_value=1,
                                max_value=22,
                                value=int(custom_grid_map[drv]),
                                step=1,
                                key=f"grid_{race_meta['CircuitId']}_{drv}",
                            )
                        )

        race_pred, brief = predict_single_race(
            bundle=bundle_2027,
            state=state_2027,
            grid_entries=GRID_2027,
            circuit_id=race_meta["CircuitId"],
            year=FORECAST_YEAR,
            round_num=race_meta["Round"],
            mode=mode_key,
            custom_grid=custom_grid_map,
            weather=weather,
            strategy_chaos=strat_chaos,
            n_sims=8000,
            seed=2027 + race_meta["Round"],
        )

        # 4-Column Circuit Engineering DNA Ledger (concise values -> zero ellipsis)
        stops_short = (
            "1-Stop"
            if brief["typical_stops"] <= 1.25
            else ("1–2 Stop" if brief["typical_stops"] <= 1.75 else "2-Stop")
        )
        st.markdown(
            render_kpi_ledger(
                [
                    {
                        "label": "Circuit DNA",
                        "value": f"DF {brief['downforce']:.0%}",
                        "note": f"{brief['circuit_label']} · PWR {brief['power']:.0%}",
                    },
                    {
                        "label": "Pit Strategy",
                        "value": stops_short,
                        "note": f"Tyre stress {brief['tyre_deg']:.0%} · {weather}",
                    },
                    {
                        "label": "Overtaking",
                        "value": f"{brief['overtaking_diff']:.0%} lock",
                        "note": brief["overtaking_label"],
                    },
                    {
                        "label": "Attrition",
                        "value": f"{brief['hist_dnf_pct']:.1f}% DNF",
                        "note": f"2018–2026 avg · {strat_chaos}",
                    },
                ]
            ),
            unsafe_allow_html=True,
        )

        win_row = race_pred.iloc[0]
        p2_row = race_pred.iloc[1]
        best_fit = race_pred.sort_values("TrackFitEdge", ascending=False).iloc[0]

        h_l, h_r = st.columns([1.15, 1.05], gap="medium")
        with h_l:
            st.markdown(
                render_champion_feature(
                    kicker=f"PROJECTED WINNER · R{race_meta['Round']:02d}",
                    entity_name=win_row["Driver"],
                    team_name=win_row["Team"],
                    swatch_hex=TEAM_COLORS.get(win_row["Team"], "#E10600"),
                    expected_pts=win_row["ExpectedPoints"],
                    p10=win_row["FinishP10"],
                    p90=win_row["FinishP90"],
                    win_prob=win_row["WinProb"],
                    secondary_label="Podium Odds",
                    secondary_value=f"{win_row['PodiumProb']:.1f}%",
                    secondary_sub=f"Grid P{int(win_row['StartGrid'])}",
                    fig1_sub=f"Finish P{win_row['FinishP10']:.0f}–P{win_row['FinishP90']:.0f}",
                    fig2_label="Win Odds",
                    fig2_sub="8k race sims",
                    note=(
                        f"{win_row['Driver']} edges {p2_row['Driver']} ({p2_row['WinProb']:.1f}% win odds) in "
                        f"8,000 {weather.lower()} race simulations. At {race_meta['Race']} ({brief['strategy_label']}), "
                        f"strongest current-reg track-fit edge belongs to {best_fit['Driver']} ({best_fit['Team']})."
                    ),
                ),
                unsafe_allow_html=True,
            )
        with h_r:
            rt_rows = [
                {
                    "swatch": TEAM_COLORS.get(r["Team"], "#6E7582"),
                    "name": r["Driver"],
                    "sub": f"{SHORT_TEAM.get(r['Team'], r['Team'])} · Grid P{int(r['StartGrid'])}",
                    "col3": f"P{r['ExpectedFinish']:.1f}",
                    "col4": f"{r['WinProb']:.1f}%",
                    "col4_cls": "pos" if i == 0 else "",
                }
                for i, (_, r) in enumerate(race_pred.head(6).iterrows())
            ]
            st.markdown(
                render_timing_tower(rt_rows, col3_header="EXP POS", col4_header="WIN %"),
                unsafe_allow_html=True,
            )

        st.markdown(
            render_section_head(
                f"{race_meta['Race']} — Win & Podium Probabilities (Top 10)",
                f"8,000 SIMS · MODE: {mode_key.upper()} · {weather.upper()} · {strat_chaos.upper()}",
            ),
            unsafe_allow_html=True,
        )
        rp_plot = race_pred.head(10).iloc[::-1]
        fig_rp = go.Figure()
        fig_rp.add_trace(
            go.Bar(
                name="Win %",
                y=rp_plot["Driver"],
                x=rp_plot["WinProb"],
                orientation="h",
                marker=dict(color="#E10600"),
                text=[f"{v:.1f}%" for v in rp_plot["WinProb"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_PRIMARY),
            )
        )
        fig_rp.add_trace(
            go.Bar(
                name="Podium %",
                y=rp_plot["Driver"],
                x=rp_plot["PodiumProb"],
                orientation="h",
                marker=dict(color="#4B5563"),
                text=[f"{v:.0f}%" for v in rp_plot["PodiumProb"]],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=10, color=INK_SECONDARY),
            )
        )
        fig_rp.update_layout(
            barmode="group",
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_rp, x_title="Simulated Probability (%)")
        fig_rp.update_xaxes(range=[0, min(115, max(rp_plot["PodiumProb"].max() * 1.24, 55))])
        st.plotly_chart(fig_rp, width="stretch")

        st.markdown(
            render_section_head("Full 22-Driver Race Projection Timing Sheet", "SORTED BY EXPECTED RACE POINTS"),
            unsafe_allow_html=True,
        )
        rp_tbl = race_pred[
            [
                "PredictedFinish",
                "StartGrid",
                "Driver",
                "Team",
                "WinProb",
                "PodiumProb",
                "Top10Prob",
                "DNFProb",
                "ExpectedFinish",
                "ExpectedPoints",
                "TrackFitEdge",
                "StrategyEdge",
            ]
        ].round(
            {
                "WinProb": 1,
                "PodiumProb": 1,
                "Top10Prob": 1,
                "DNFProb": 1,
                "ExpectedFinish": 1,
                "ExpectedPoints": 1,
                "TrackFitEdge": 2,
                "StrategyEdge": 2,
            }
        )
        st.dataframe(
            rp_tbl,
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedFinish": st.column_config.NumberColumn("Pred", format="%02d", width="small"),
                "StartGrid": st.column_config.NumberColumn("Grid", format="P%d", width="small"),
                "WinProb": st.column_config.ProgressColumn("Win %", format="%.1f%%", min_value=0, max_value=60),
                "PodiumProb": st.column_config.NumberColumn("Pod %", format="%.1f%%"),
                "Top10Prob": st.column_config.NumberColumn("Top-10", format="%.0f%%"),
                "DNFProb": st.column_config.NumberColumn("DNF %", format="%.1f%%"),
                "ExpectedFinish": st.column_config.NumberColumn("Exp Pos", format="%.1f"),
                "ExpectedPoints": st.column_config.NumberColumn("Exp Pts", format="%.1f"),
                "TrackFitEdge": st.column_config.NumberColumn("Track Fit", format="%+.2f"),
                "StrategyEdge": st.column_config.NumberColumn("Strat Edge", format="%+.2f"),
            },
        )

    else:
        # 2026 Grand Prix Out-of-Time Replay (strictly trained on 2019-2025!)
        bundle_pre2026 = load_pre2026_per_race_bundle()
        s26 = raw_df[raw_df["Year"] == 2026].copy()
        races_2026 = (
            s26[["Round", "Race", "CircuitId"]]
            .drop_duplicates(subset=["Round"])
            .sort_values("Round")
            .reset_index(drop=True)
        )
        rc1, rc2 = st.columns([2, 1.3])
        with rc1:
            sel_r_idx = st.selectbox(
                "Select 2026 Grand Prix to Replay",
                options=range(len(races_2026)),
                index=min(7, len(races_2026) - 1),
                format_func=lambda i: f"R{int(races_2026.iloc[i]['Round']):02d} · {races_2026.iloc[i]['Race']}",
            )
        with rc2:
            replay_mode = st.selectbox(
                "Information Available",
                options=["Post-Qualifying (Real 2026 Grid)", "Pre-Weekend (No Grid)"],
            )

        rmeta = races_2026.iloc[sel_r_idx]
        rnd_i = int(rmeta["Round"])
        race_actual = s26[s26["Round"] == rnd_i].sort_values("Position").reset_index(drop=True)
        pre_state = replay_state_before_race(raw_df, 2026, rnd_i)

        grid_entries_26 = race_actual[["Driver", "Team"]].to_dict("records")
        actual_grid_map = dict(zip(race_actual["Driver"], race_actual["GridPosition"].astype(int)))
        actual_qgap_map = dict(zip(race_actual["Driver"], race_actual["QualiPctGapToPole"]))
        mode_k = "post_quali" if "Post-Qualifying" in replay_mode else "pre_weekend"

        rep_pred, rep_brief = predict_single_race(
            bundle=bundle_pre2026,
            state=pre_state,
            grid_entries=grid_entries_26,
            circuit_id=str(rmeta["CircuitId"]),
            year=2026,
            round_num=rnd_i,
            total_rounds=int(races_2026["Round"].max()),
            mode=mode_k,
            custom_grid=actual_grid_map if mode_k == "post_quali" else None,
            quali_gaps=actual_qgap_map if mode_k == "post_quali" else None,
            n_sims=5000,
            seed=202600 + rnd_i,
        )

        comp = rep_pred.merge(
            race_actual[["Driver", "Position", "GridPosition", "Points", "Status", "IsDNF"]],
            on="Driver",
            how="left",
        )
        fin_c = comp[~comp["IsDNF"].astype(bool)]
        mae_gp = float(mean_absolute_error(fin_c["Position"], fin_c["PredictedFinish"]))
        actual_winner = race_actual.iloc[0]["Driver"]
        pred_winner = comp.iloc[0]["Driver"]
        pod_hits = len(set(race_actual.head(3)["Driver"]) & set(comp.head(3)["Driver"]))
        top10_hits = len(set(race_actual.head(10)["Driver"]) & set(comp.head(10)["Driver"]))

        st.markdown(
            render_kpi_ledger(
                [
                    {
                        "label": "Predicted Winner",
                        "value": pred_winner.split()[-1],
                        "note": f"Actual: {actual_winner}",
                        "cls": "positive" if pred_winner == actual_winner else "",
                    },
                    {
                        "label": "Podium Overlap",
                        "value": f"{pod_hits} / 3",
                        "note": f"Winner Win%: {float(comp.loc[comp['Driver']==actual_winner, 'WinProb'].iloc[0]):.1f}%",
                        "cls": "positive" if pod_hits >= 2 else "",
                    },
                    {
                        "label": "Top-10 Accuracy",
                        "value": f"{top10_hits} / 10",
                        "note": f"{rep_brief['circuit_label']} · {rep_brief['strategy_label']}",
                    },
                    {
                        "label": "Classified Pos MAE",
                        "value": f"{mae_gp:.2f} pos",
                        "note": f"Strictly pre-R{rnd_i:02d} ratings only",
                    },
                ]
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_section_head(
                f"2026 {rmeta['Race']} — Predicted vs. Actual Result",
                f"STRICTLY OUT-OF-TIME (TRAINED 2019–2025) · {replay_mode.upper()}",
            ),
            unsafe_allow_html=True,
        )
        comp_disp = comp[
            [
                "PredictedFinish",
                "Position",
                "GridPosition",
                "Driver",
                "Team",
                "WinProb",
                "PodiumProb",
                "Points",
                "Status",
            ]
        ].round({"WinProb": 1, "PodiumProb": 1})
        st.dataframe(
            comp_disp,
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedFinish": st.column_config.NumberColumn("Pred", format="%02d", width="small"),
                "Position": st.column_config.NumberColumn("Act", format="%02d", width="small"),
                "GridPosition": st.column_config.NumberColumn("Grid", format="P%d", width="small"),
                "WinProb": st.column_config.ProgressColumn("Win %", format="%.1f%%", min_value=0, max_value=60),
                "PodiumProb": st.column_config.NumberColumn("Pod %", format="%.1f%%"),
                "Points": st.column_config.NumberColumn("Act Pts", format="%.0f"),
            },
        )

        if not per_race_summary.empty:
            st.markdown(
                render_section_head(
                    "Multi-Season Per-Race Benchmark (All 137 Grands Prix, 2021–2026)",
                    "STRICT OUT-OF-TIME WALK-FORWARD ACCURACY",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(
                per_race_summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "RacesEvaluated": st.column_config.NumberColumn("GPs", format="%d", width="small"),
                    "PosMAE": st.column_config.NumberColumn("Pos MAE", format="%.2f"),
                    "SpearmanRho": st.column_config.NumberColumn("Spearman ρ", format="%.3f"),
                    "WinnerHitPct": st.column_config.NumberColumn("Exact Winner %", format="%.1f%%"),
                    "WinnerInTop3Pct": st.column_config.NumberColumn("Winner in Top 3", format="%.1f%%"),
                    "AvgPodiumHits": st.column_config.NumberColumn("Avg Podium (/3)", format="%.2f"),
                    "Top10AccuracyPct": st.column_config.NumberColumn("Top-10 Acc %", format="%.1f%%"),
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

        # Pull exact R0 & R5 Antonelli values dynamically (never drifts from CSV!)
        ant_all = backtest_2026[backtest_2026["Driver"] == "Kimi Antonelli"].set_index("CheckpointRound")["WinProbability"]
        ant_prob = float(ant_all.get(selected_cp, 0.0))
        ant_r0 = float(ant_all.get(0, 0.0))
        ant_r5 = float(ant_all.get(5, ant_prob))

        r0_df = backtest_2026[backtest_2026["CheckpointRound"] == 0].dropna(subset=["Actual2026Points"])
        r0_mae = mean_absolute_error(r0_df["Actual2026Points"], r0_df["ExpectedPoints"])

        short_champ = (
            f"{pred_champ.split()[0][0]}. {pred_champ.split()[-1]}"
            if len(pred_champ) > 12 and " " in pred_champ
            else pred_champ
        )
        st.markdown(
            render_kpi_ledger(
                [
                    {
                        "label": f"Proj. Champ (R{selected_cp})",
                        "value": short_champ,
                        "note": "Actual: K. Antonelli (442)",
                        "cls": "positive" if pred_champ == "Kimi Antonelli" else "",
                    },
                    {
                        "label": "Antonelli Odds",
                        "value": f"{ant_prob:.1f}%",
                        "note": f"{ant_r0:.1f}% R0 → {ant_r5:.1f}% R5",
                    },
                    {
                        "label": "Season MAE",
                        "value": f"{cp_mae:.1f} pts",
                        "note": f"vs. {r0_mae:.1f} pts at R0",
                    },
                    {
                        "label": "Spearman Rho",
                        "value": f"{cp_rho:.3f}",
                        "note": "Rank correlation vs. final",
                    },
                ]
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_section_head(
                "2026 Title Win Probability Evolution",
                "TOP 6 FINAL FINISHERS · RED DOTTED LINE = SELECTED CHECKPOINT",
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
                    name=f"{drv} ({SHORT_TEAM.get(team, team)})",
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
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=11)),
        )
        style_figure(fig_traj, x_title="Completed 2026 Rounds", y_title="Title Win Probability (%)")
        fig_traj.update_yaxes(range=[-2, 106])
        st.plotly_chart(fig_traj, width="stretch")

        st.markdown(
            render_section_head(
                f"Actual Final Points vs. Forecast at Checkpoint R{selected_cp}",
                "TOP 12 ACTUAL FINISHERS · WHISKERS = P10–P90 BAND",
            ),
            unsafe_allow_html=True,
        )
        comp_df = valid_cp.sort_values("Actual2026Points", ascending=False).head(12)
        drv_codes = [d.split()[-1][:3].upper() for d in comp_df["Driver"]]
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                name="Actual 2026 Final",
                x=drv_codes,
                y=comp_df["Actual2026Points"],
                customdata=comp_df["Driver"],
                hovertemplate="<b>%{customdata}</b><br>Actual 2026: %{y:.0f} pts<extra></extra>",
                marker=dict(color="#E5E7EB"),
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name=f"Forecast at R{selected_cp}",
                x=drv_codes,
                y=comp_df["ExpectedPoints"],
                customdata=comp_df["Driver"],
                hovertemplate="<b>%{customdata}</b><br>Forecast R" + str(selected_cp) + ": %{y:.1f} pts<extra></extra>",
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
            height=370,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_comp, x_title="Driver (FIA Code)", y_title="Championship Points")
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
        show_cp["ExpectedPoints"] = show_cp["ExpectedPoints"].round(1)
        show_cp["WinProbability"] = show_cp["WinProbability"].round(1)
        show_cp["Error"] = (show_cp["ExpectedPoints"] - show_cp["Actual2026Points"]).round(1)
        st.dataframe(
            show_cp[
                [
                    "PredictedPosition",
                    "Actual2026Position",
                    "Driver",
                    "Team",
                    "ExpectedPoints",
                    "Actual2026Points",
                    "Error",
                    "WinProbability",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "PredictedPosition": st.column_config.NumberColumn("Pred", format="%02d", width="small"),
                "Actual2026Position": st.column_config.NumberColumn("Act", format="%02d", width="small"),
                "ExpectedPoints": st.column_config.NumberColumn("Forecast", format="%.1f"),
                "Actual2026Points": st.column_config.NumberColumn("Actual", format="%.0f"),
                "Error": st.column_config.NumberColumn("Error", format="%+.1f"),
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

    drv_plot = drv_ratings.copy()
    drv_plot["LabelPos"] = _compute_scatter_label_positions(drv_plot)

    fig_quad = go.Figure()
    for team, grp in drv_plot.groupby("Team"):
        fig_quad.add_trace(
            go.Scatter(
                x=grp["TeamPace"],
                y=grp["DriverSkill"],
                mode="markers+text",
                name=SHORT_TEAM.get(team, team),
                text=[d.split()[-1] for d in grp["Driver"]],
                textposition=grp["LabelPos"].tolist(),
                textfont=dict(family="IBM Plex Mono, monospace", size=10, color=INK_PRIMARY),
                marker=dict(
                    size=10,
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

    x_min, x_max = drv_plot["TeamPace"].min() - 0.20, drv_plot["TeamPace"].max() + 0.24
    y_min, y_max = drv_plot["DriverSkill"].min() - 0.14, drv_plot["DriverSkill"].max() + 0.16
    for qx, qy, qtxt, qalign in [
        (x_max - 0.04, y_max - 0.04, "FAST CAR · ELITE DRIVER", "right"),
        (x_min + 0.04, y_max - 0.04, "OUTPERFORMING CAR", "left"),
        (x_max - 0.04, y_min + 0.04, "FAST CAR · DEVELOPING", "right"),
        (x_min + 0.04, y_min + 0.04, "REBUILDING", "left"),
    ]:
        fig_quad.add_annotation(
            x=qx,
            y=qy,
            text=qtxt,
            showarrow=False,
            xanchor=qalign,
            font=dict(family="IBM Plex Mono, monospace", size=9.5, color=INK_MUTED),
        )

    fig_quad.update_layout(
        height=520,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    style_figure(
        fig_quad,
        x_title="Constructor Car Pace Rating (z-score)",
        y_title="Driver Skill Rating (teammate-adjusted)",
    )
    fig_quad.update_xaxes(range=[x_min, x_max])
    fig_quad.update_yaxes(range=[y_min, y_max])
    st.plotly_chart(fig_quad, width="stretch")

    st.markdown(
        render_section_head("Constructor Race vs. Qualifying Pace", "DRIVER-ADJUSTED CAR SPEED (Z-SCORE)"),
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
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
    )
    style_figure(fig_tp, x_title="Car Pace Score (z)")
    st.plotly_chart(fig_tp, width="stretch")

    st.markdown(
        render_section_head("Constructor Telemetry & Reliability", "END-OF-2026 CARRYOVER"),
        unsafe_allow_html=True,
    )
    cr_disp = cons_ratings.copy()
    cr_disp["TeamDNFRate"] = (cr_disp["TeamDNFRate"] * 100.0).round(1)
    st.dataframe(
        cr_disp,
        width="stretch",
        hide_index=True,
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
        dr_disp["DriverDNFRate"] = (dr_disp["DriverDNFRate"] * 100.0).round(1)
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

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Reset", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.0
        st.session_state["wi_unc"] = 0.27
    if p2.button("Ferrari +0.45", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.45 if t == "Ferrari" else 0.0
        st.session_state["wi_unc"] = 0.27
    if p3.button("McLaren +0.40", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.40 if t == "McLaren" else 0.0
        st.session_state["wi_unc"] = 0.27
    if p4.button("High Volatility", width="stretch"):
        for t in top_teams:
            st.session_state[f"wi_{t}"] = 0.0
        st.session_state["wi_unc"] = 0.54

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    ctrl_col, res_col = st.columns([0.9, 1.55], gap="large")

    with ctrl_col:
        st.markdown('<div class="panel-label">Constructor Pace Shift (z-score)</div>', unsafe_allow_html=True)
        adjustments: dict[str, float] = {}
        for team in top_teams:
            adjustments[team] = st.slider(
                team,
                min_value=-1.0,
                max_value=1.0,
                step=0.05,
                key=f"wi_{team}",
            )

        st.markdown('<div class="panel-label" style="margin-top:12px;">Simulation Controls</div>', unsafe_allow_html=True)
        car_unc = st.slider(
            "Season Car Volatility",
            min_value=0.10,
            max_value=0.65,
            step=0.03,
            key="wi_unc",
        )
        sim_label = st.segmented_control(
            "Monte Carlo Runs",
            options=["2k", "5k", "10k"],
            default="5k",
        )
        n_sims_live = {"2k": 2000, "5k": 5000, "10k": 10000}.get(sim_label or "5k", 5000)

    sim_drv, _ = predict_2027_championship(
        model=model,
        base_state=state_2027,
        prev_year_points=prev_pts,
        team_pace_adjustments=adjustments,
        n_sims=n_sims_live,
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
                f"{n_sims_live:,} RUNS · DELTA VS. BASELINE",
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
                    "sub": f"{SHORT_TEAM.get(r['Team'], r['Team'])} · {r['WinProbability']:.1f}% ({d_pts:+.0f} pts)",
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
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        style_figure(fig_sim, x_title="Title Win Probability (%)")
        fig_sim.update_xaxes(range=[0, max(sim_plot[["BaselineWinProb", "WinProbability"]].max().max() * 1.24, 48)])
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
                    "note": f"Race Spearman: {metrics['race_spearman']:.3f}",
                },
                {
                    "label": "Round-5 MAE",
                    "value": f"{metrics['round5_champ_mae']:.1f} pts",
                    "note": f"vs. {metrics['preseason_champ_mae']:.1f} pts at R0",
                    "cls": "positive",
                },
                {
                    "label": "Round-5 Champ R2",
                    "value": f"{metrics['round5_champ_r2']:.3f}",
                    "note": f"Stable-reg R0 R2: {metrics['stable_preseason_champ_r2']:.3f}",
                    "cls": "positive",
                },
                {
                    "label": "Champion Hit (R5)",
                    "value": f"{metrics['champ_hit_rate_r5'] * 100:.0f}% (4/6)",
                    "note": "Missed only '21 tie & '25 2-pt duel",
                },
            ]
        ),
        unsafe_allow_html=True,
    )

    # Full-width stacked charts so bars, labels, and years always breathe cleanly
    st.markdown(
        render_section_head(
            "Pre-Season (R0) vs. Dynamic Round-5 Championship MAE",
            "LOWER IS BETTER · 2022 & 2026 WERE MAJOR REGULATION RESETS",
        ),
        unsafe_allow_html=True,
    )
    year_labels = [
        f"{int(r['Year'])} (Reset)" if r["IsRegReset"] else str(int(r["Year"]))
        for _, r in wf_val.iterrows()
    ]
    fig_wf = go.Figure()
    fig_wf.add_trace(
        go.Bar(
            name="Pre-Season (R0)",
            x=year_labels,
            y=wf_val["PreseasonChampMAE"],
            marker=dict(color="#6B7280"),
            text=[f"{v:.1f}" for v in wf_val["PreseasonChampMAE"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color=INK_SECONDARY),
        )
    )
    fig_wf.add_trace(
        go.Bar(
            name="After Round 5",
            x=year_labels,
            y=wf_val["Round5ChampMAE"],
            marker=dict(color="#34D399"),
            text=[f"{v:.1f}" for v in wf_val["Round5ChampMAE"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color=INK_PRIMARY),
        )
    )
    fig_wf.update_layout(
        barmode="group",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
    )
    style_figure(fig_wf, x_title="Holdout Season", y_title="Championship MAE (pts)")
    fig_wf.update_yaxes(range=[0, wf_val["PreseasonChampMAE"].max() * 1.18])
    st.plotly_chart(fig_wf, width="stretch")

    st.markdown(
        render_section_head(
            "Leak-Free Permutation Feature Importance",
            "2026 TEMPORAL HOLDOUT R2 DROP WHEN FEATURE IS SHUFFLED (±1 STD)",
        ),
        unsafe_allow_html=True,
    )
    fi_plot = feat_imp.head(10).iloc[::-1].copy()
    fi_plot["label"] = fi_plot["feature"].map(lambda f: FEATURE_LABELS.get(f, f))

    fig_fi = go.Figure()
    fig_fi.add_trace(
        go.Bar(
            y=fi_plot["label"],
            x=fi_plot["importance_mean"],
            orientation="h",
            marker=dict(color="#E5E7EB"),
            error_x=dict(type="data", array=fi_plot["importance_std"], color=INK_MUTED, thickness=1.4),
            showlegend=False,
        )
    )
    fig_fi.add_trace(
        go.Scatter(
            x=fi_plot["importance_mean"] + fi_plot["importance_std"] + 0.004,
            y=fi_plot["label"],
            mode="text",
            text=[f"{v:.3f}" for v in fi_plot["importance_mean"]],
            textposition="middle right",
            textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=INK_SECONDARY),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig_fi.update_layout(height=360, showlegend=False)
    style_figure(fig_fi, x_title="Mean Holdout R2 Decrease")
    fig_fi.update_xaxes(range=[0, (fi_plot["importance_mean"] + fi_plot["importance_std"]).max() * 1.24])
    st.plotly_chart(fig_fi, width="stretch")

    st.markdown(
        render_section_head("Season-by-Season Walk-Forward Ledger", "STRICTLY OUT-OF-TIME METRICS"),
        unsafe_allow_html=True,
    )
    wf_disp = wf_val.copy()
    wf_disp["Round5PredChamp"] = wf_disp["Round5PredChamp"].map(lambda n: n.split()[-1])
    wf_disp["ActualChamp"] = wf_disp["ActualChamp"].map(lambda n: n.split()[-1])
    st.dataframe(
        wf_disp[
            [
                "Year",
                "IsRegReset",
                "RacePosMAE",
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
            "Year": st.column_config.NumberColumn("Yr", format="%d", width="small"),
            "IsRegReset": st.column_config.CheckboxColumn("Reset", width="small"),
            "RacePosMAE": st.column_config.NumberColumn("Pos MAE", format="%.2f", width="small"),
            "PreseasonChampMAE": st.column_config.NumberColumn("R0 MAE", format="%.1f", width="small"),
            "Round5ChampMAE": st.column_config.NumberColumn("R5 MAE", format="%.1f", width="small"),
            "Round5Spearman": st.column_config.NumberColumn("R5 ρ", format="%.3f", width="small"),
            "Round5PredChamp": st.column_config.TextColumn("R5 Pick"),
            "ActualChamp": st.column_config.TextColumn("Actual"),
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

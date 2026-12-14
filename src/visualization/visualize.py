"""Telemetry-styled static chart generators for docs/README and notebook analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import MODELS_DIR, PREDICTIONS_DIR, PROCESSED_DIR, TEAM_COLORS

BG_DARK = "#0B0C0E"
CARD_DARK = "#121418"
TEXT_LIGHT = "#F3F4F6"
TEXT_MUTED = "#9EA4B0"
GRID_COLOR = "#252932"
ACCENT_GREEN = "#34D399"
ACCENT_BLUE = "#E5E7EB"
ACCENT_AMBER = "#6B7280"


def _apply_dark_telemetry_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": CARD_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_LIGHT,
            "text.color": TEXT_LIGHT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_LIGHT,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
        }
    )


def plot_2027_predictions(predictions_df: pd.DataFrame, out_path: Path, top_n: int = 12) -> None:
    """Save horizontal bar chart of 2027 projected points with P10-P90 uncertainty bands."""
    _apply_dark_telemetry_style()
    df = predictions_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = [TEAM_COLORS.get(t, "#64748B") for t in df["Team"]]
    y_pos = np.arange(len(df))

    err_low = (df["ExpectedPoints"] - df["PointsP10"]).clip(lower=0)
    err_high = (df["PointsP90"] - df["ExpectedPoints"]).clip(lower=0)

    ax.barh(y_pos, df["ExpectedPoints"], color=colors, edgecolor="#E2E8F0", linewidth=0.7, alpha=0.92)
    ax.errorbar(
        df["ExpectedPoints"],
        y_pos,
        xerr=[err_low, err_high],
        fmt="none",
        ecolor="#F8FAFC",
        elinewidth=1.4,
        capsize=3.5,
        alpha=0.8,
    )

    for idx, (_, row) in enumerate(df.iterrows()):
        ax.text(
            row["PointsP90"] + 8,
            idx,
            f"{row['ExpectedPoints']:.0f} pts ({row['WinProbability']:.1f}%)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_LIGHT,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['Driver']} ({r['Team']})" for _, r in df.iterrows()], fontsize=9.5)
    ax.set_xlabel("Expected Championship Points (P10–P90 Monte Carlo Range)", fontsize=11, fontweight="bold")
    ax.set_title("2027 F1 Drivers' Championship Forecast — 10,000 Monte Carlo Runs", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, max(df["PointsP90"].max() * 1.28, 520))
    ax.grid(axis="x", linestyle="--")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)


def plot_2026_backtest_trajectory(backtest_df: pd.DataFrame, out_path: Path) -> None:
    """Save 2026 dynamic championship win probability evolution chart."""
    _apply_dark_telemetry_style()
    top6 = (
        backtest_df.dropna(subset=["Actual2026Position"])
        .sort_values("Actual2026Position")["Driver"]
        .drop_duplicates()
        .head(6)
        .tolist()
    )
    styles = ["-", "--", "-.", ":", "-", "--"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, drv in enumerate(top6):
        sub = backtest_df[backtest_df["Driver"] == drv].sort_values("CheckpointRound")
        team = sub["Team"].iloc[0]
        ax.plot(
            sub["CheckpointRound"],
            sub["WinProbability"],
            marker="o",
            linewidth=2.8 if drv == "Kimi Antonelli" else 1.8,
            linestyle=styles[i % len(styles)],
            color=TEAM_COLORS.get(team, "#94A3B8"),
            label=f"{drv} ({team})",
        )

    ax.set_xlabel("Completed 2026 Rounds (Strictly Out-of-Time Model Trained on 2019–2025)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Simulated Title Win Probability (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("2026 Dynamic Backtest: Title Odds Evolution Across the Regulation Reset", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle="--")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)


def plot_walk_forward_performance(wf_df: pd.DataFrame, out_path: Path) -> None:
    """Save Walk-Forward Pre-Season vs. Round-5 MAE comparison chart."""
    _apply_dark_telemetry_style()
    x = np.arange(len(wf_df))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar(x - w / 2, wf_df["PreseasonChampMAE"], w, label="Pre-Season (R0) MAE", color=ACCENT_AMBER, edgecolor="#F8FAFC", linewidth=0.6)
    b2 = ax.bar(x + w / 2, wf_df["Round5ChampMAE"], w, label="Dynamic After Round 5 MAE", color=ACCENT_GREEN, edgecolor="#F8FAFC", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    labels = [
        f"{int(r['Year'])}\n(Reg Reset)" if r["IsRegReset"] else str(int(r["Year"]))
        for _, r in wf_df.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Season Points MAE (lower is better)", fontsize=10.5, fontweight="bold")
    ax.set_title("Strict Walk-Forward Validation (2021–2026): Pre-Season vs. After Round 5", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, wf_df["PreseasonChampMAE"].max() * 1.18)
    ax.grid(axis="y", linestyle="--")
    ax.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)


def plot_permutation_importance(feat_imp_df: pd.DataFrame, out_path: Path, top_n: int = 12) -> None:
    """Save leak-free permutation feature importance chart."""
    _apply_dark_telemetry_style()
    df = feat_imp_df.head(top_n).iloc[::-1]
    y_pos = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(y_pos, df["importance_mean"], xerr=df["importance_std"], color=ACCENT_BLUE, ecolor="#E2E8F0", capsize=3, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["feature"], fontsize=9.5)
    ax.set_xlabel("Mean Holdout R2 Drop When Shuffled (2026 Temporal Holdout)", fontsize=10.5, fontweight="bold")
    ax.set_title("Leak-Free Permutation Feature Importance", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=BG_DARK)
    plt.close(fig)


def generate_all_docs_charts() -> None:
    """Regenerate all static charts in docs/images/ from current v2 pipeline outputs."""
    docs_img = PROJECT_ROOT / "docs" / "images"
    pred_2027 = pd.read_csv(PREDICTIONS_DIR / "2027_championship_predictions.csv")
    bt_2026 = pd.read_csv(PREDICTIONS_DIR / "2026_backtest_evolution.csv")
    wf_df = pd.read_csv(PREDICTIONS_DIR / "walk_forward_validation.csv")
    fi_df = pd.read_csv(MODELS_DIR / "feature_importance.csv")

    plot_2027_predictions(pred_2027, docs_img / "championship_predictions.png")
    plot_2026_backtest_trajectory(bt_2026, docs_img / "win_probability.png")
    plot_walk_forward_performance(wf_df, docs_img / "model_performance.png")
    plot_permutation_importance(fi_df, docs_img / "feature_importance.png")
    print(f"Regenerated 4 telemetry charts in {docs_img}")


if __name__ == "__main__":
    generate_all_docs_charts()

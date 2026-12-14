"""Impeccable Carbon & Asphalt Timing-Tower UI system for F1 Predictor Lab.

Strictly follows `.impeccable.md`:
- Flat matte warm-carbon surfaces (#0B0C0E / #121418 / #181B21) with 1px hairlines
- Zero glassmorphism, zero radial background glows, zero 999px pill clutter
- Zero left-border accent card stripes, zero decorative icon boxes
- Space Grotesk (display) + IBM Plex Sans (UI) + IBM Plex Mono (tabular numerals)
"""

from __future__ import annotations

import html

DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg-canvas: #0B0C0E;
  --bg-surface: #121418;
  --bg-elevated: #181B21;
  --border-hairline: #252932;
  --border-strong: #343A46;
  --ink-primary: #F3F4F6;
  --ink-secondary: #9EA4B0;
  --ink-muted: #6E7582;
  --accent-signal: #E10600;
  --accent-signal-text: #F87171;
  --accent-positive: #34D399;
  --accent-amber: #F59E0B;
  --font-display: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-body: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
}

/* Base canvas — flat matte carbon, zero ambient gradients */
html, body, [class*="css"] {
  font-family: var(--font-body);
  color: var(--ink-primary);
}

.stApp {
  background-color: var(--bg-canvas);
}

/* Remove Streamlit Deploy button & chrome without breaking sidebar toggle */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stAppDeployButton,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"] {
  display: none !important;
}
header[data-testid="stHeader"] {
  background: transparent;
}

/* Maximize main content width cleanly across both 1024px and 1440px+ viewports */
[data-testid="stMainBlockContainer"],
.block-container {
  max-width: 100% !important;
  padding-top: 1.5rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  padding-bottom: 2.5rem !important;
}

/* Slim, fixed-proportion sidebar navigation rail */
[data-testid="stSidebar"] {
  background-color: #0E1014;
  border-right: 1px solid var(--border-hairline);
  min-width: 212px !important;
  max-width: 224px !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1.25rem !important;
}

.brand-mark {
  padding: 0 4px 14px 4px;
  border-bottom: 1px solid var(--border-hairline);
  margin-bottom: 14px;
}

.brand-title {
  font-family: var(--font-display);
  font-size: 0.98rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--ink-primary);
  display: flex;
  align-items: center;
  gap: 8px;
}

.brand-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  background-color: var(--accent-signal);
  flex-shrink: 0;
}

.brand-sub {
  font-family: var(--font-mono);
  font-size: 0.66rem;
  color: var(--ink-muted);
  margin-top: 4px;
  letter-spacing: 0.03em;
}

/* Crisp architectural sidebar navigation buttons (zero fragile radio DOM hacks) */
[data-testid="stSidebar"] .stButton {
  margin-bottom: 2px !important;
}

[data-testid="stSidebar"] .stButton > button {
  width: 100% !important;
  justify-content: flex-start !important;
  text-align: left !important;
  padding: 8px 12px !important;
  border-radius: 4px !important;
  font-family: var(--font-body) !important;
  font-size: 0.86rem !important;
  line-height: 1.3 !important;
  transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease !important;
}

[data-testid="stSidebar"] .stButton > button > div {
  width: 100% !important;
  text-align: left !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
  background-color: transparent !important;
  border: 1px solid transparent !important;
  border-left: 2px solid transparent !important;
  color: var(--ink-secondary) !important;
  font-weight: 500 !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
  background-color: var(--bg-elevated) !important;
  color: var(--ink-primary) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-left: 2px solid var(--accent-signal) !important;
  color: var(--ink-primary) !important;
  font-weight: 600 !important;
}

.sidebar-meta {
  margin-top: 18px;
  padding-top: 12px;
  border-top: 1px solid var(--border-hairline);
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--ink-muted);
  line-height: 1.85;
}

.sidebar-meta-row {
  display: flex;
  justify-content: space-between;
  gap: 8px;
}

.sidebar-meta-val {
  color: var(--ink-secondary);
  font-variant-numeric: tabular-nums;
}

/* Unmistakable high-contrast segmented control active state */
[data-testid="stButtonGroup"] button {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  color: var(--ink-secondary) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.78rem !important;
  white-space: nowrap !important;
  padding-left: 14px !important;
  padding-right: 14px !important;
}

[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
button[data-testid="stBaseButton-segmented_controlActive"] {
  background-color: var(--accent-signal) !important;
  border-color: var(--accent-signal) !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

/* Editorial page masthead — div headings immune to Streamlit .stMarkdown h1/h2 overrides */
.masthead {
  padding-bottom: 14px;
  margin-bottom: 20px;
  border-bottom: 1px solid var(--border-hairline);
}

.masthead-kicker {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  font-weight: 500;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 5px;
}

.masthead-kicker .sep {
  color: var(--border-strong);
  margin: 0 6px;
}

.masthead-kicker .live-flag {
  color: var(--accent-signal-text);
}

.masthead-title {
  font-family: var(--font-display);
  font-size: 1.75rem;
  font-weight: 700;
  letter-spacing: -0.028em;
  line-height: 1.15;
  color: var(--ink-primary);
  margin: 0;
}

.masthead-lead {
  font-family: var(--font-body);
  font-size: 0.9rem;
  line-height: 1.5;
  color: var(--ink-secondary);
  margin: 6px 0 0 0;
  max-width: 82ch;
}

/* Section header with inline right metadata (immune to Streamlit h2 scaling) */
.section-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin: 22px 0 10px 0;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--border-hairline);
}

.section-title {
  font-family: var(--font-display);
  font-size: 1.02rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  line-height: 1.25;
  color: var(--ink-primary);
  margin: 0;
}

.section-meta {
  font-family: var(--font-mono);
  font-size: 0.69rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

/* Asymmetric Hero — Projected Champion editorial feature */
.champion-panel {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 20px 22px;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.kicker-inline {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 0.69rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

.team-tag {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: var(--ink-secondary);
  font-weight: 500;
  white-space: nowrap;
}

.swatch {
  display: inline-block;
  width: 8px;
  height: 8px;
  flex-shrink: 0;
}

.champ-name {
  font-family: var(--font-display);
  font-size: 1.95rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.12;
  color: var(--ink-primary);
  margin: 10px 0 16px 0;
}

.champ-figures {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  padding: 14px 0;
  border-top: 1px solid var(--border-hairline);
  border-bottom: 1px solid var(--border-hairline);
}

.champ-figures > div {
  min-width: 0;
}

.fig-label {
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 4px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.fig-val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.2rem;
  font-weight: 600;
  color: var(--ink-primary);
  line-height: 1.15;
  white-space: nowrap;
}

.fig-val.accent {
  color: var(--accent-positive);
}

.fig-sub {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.66rem;
  color: var(--ink-muted);
  margin-top: 3px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.champ-note {
  font-family: var(--font-body);
  font-size: 0.84rem;
  line-height: 1.5;
  color: var(--ink-secondary);
  margin-top: 14px;
}

/* FIA-style Timing Tower list — guaranteed no horizontal clipping */
.timing-tower {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  overflow: hidden;
  height: 100%;
}

.tower-header {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) 52px 48px;
  gap: 6px;
  align-items: center;
  padding: 9px 12px;
  background-color: var(--bg-elevated);
  border-bottom: 1px solid var(--border-hairline);
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

.tower-row {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) 52px 48px;
  gap: 6px;
  align-items: center;
  padding: 9px 12px;
  border-bottom: 1px solid var(--border-hairline);
  transition: background-color 120ms ease;
}

.tower-row:last-child {
  border-bottom: none;
}

.tower-row:hover {
  background-color: var(--bg-elevated);
}

.tower-pos {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--ink-muted);
}

.tower-row.is-leader .tower-pos {
  color: var(--accent-signal-text);
}

.tower-entity {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.tower-name {
  font-family: var(--font-body);
  font-size: 0.87rem;
  font-weight: 600;
  color: var(--ink-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.tower-sub {
  font-family: var(--font-body);
  font-size: 0.72rem;
  color: var(--ink-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.tower-num {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.85rem;
  font-weight: 500;
  color: var(--ink-primary);
  text-align: right;
  white-space: nowrap;
}

.tower-prob {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.82rem;
  color: var(--ink-secondary);
  text-align: right;
  white-space: nowrap;
}

.tower-prob.pos { color: var(--accent-positive); font-weight: 600; }
.tower-prob.neg { color: var(--accent-signal-text); font-weight: 600; }

/* Horizontal Editorial KPI Ledger (stays 4-up at >= 820px) */
.kpi-ledger {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background-color: var(--bg-surface);
  border-top: 1px solid var(--border-hairline);
  border-bottom: 1px solid var(--border-hairline);
  margin-bottom: 20px;
}

.kpi-cell {
  padding: 14px 16px;
  border-right: 1px solid var(--border-hairline);
  min-width: 0;
}

.kpi-cell:last-child {
  border-right: none;
}

.kpi-label {
  font-family: var(--font-mono);
  font-size: 0.66rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kpi-value {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.2rem;
  font-weight: 600;
  color: var(--ink-primary);
  line-height: 1.15;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kpi-value.positive { color: var(--accent-positive); }

.kpi-note {
  font-family: var(--font-body);
  font-size: 0.74rem;
  color: var(--ink-secondary);
  margin-top: 4px;
  line-height: 1.35;
}

.panel-label {
  font-family: var(--font-mono);
  font-size: 0.69rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 8px;
}

/* Crisp flat preset buttons */
.stButton > button {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--ink-primary) !important;
  border-radius: 4px !important;
  font-family: var(--font-mono) !important;
  font-size: 0.74rem !important;
  padding: 6px 10px !important;
  white-space: nowrap !important;
  transition: background-color 140ms ease, border-color 140ms ease !important;
}

.stButton > button:hover {
  background-color: var(--bg-elevated) !important;
  border-color: var(--ink-secondary) !important;
}

button, [role="button"], [role="radio"], [role="tab"], input, select {
  cursor: pointer;
}

button:focus-visible, [role="radio"]:focus-visible, [role="tab"]:focus-visible {
  outline: 2px solid var(--ink-primary) !important;
  outline-offset: 2px !important;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
}

@media (max-width: 820px) {
  .kpi-ledger {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .champ-figures {
    grid-template-columns: 1fr;
    gap: 10px;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
</style>
"""


def render_masthead(
    kicker_parts: list[str],
    title: str,
    lead: str,
    highlight_first: bool = False,
) -> str:
    """Render a clean editorial typographic masthead using role='heading' (immune to h1 overrides)."""
    formatted = []
    for i, part in enumerate(kicker_parts):
        safe = html.escape(part)
        if i == 0 and highlight_first:
            formatted.append(f'<span class="live-flag">{safe}</span>')
        else:
            formatted.append(safe)
    kicker_html = '<span class="sep">&middot;</span>'.join(formatted)
    return (
        f'<div class="masthead">'
        f'  <div class="masthead-kicker">{kicker_html}</div>'
        f'  <div class="masthead-title" role="heading" aria-level="1">{html.escape(title)}</div>'
        f'  <p class="masthead-lead">{html.escape(lead)}</p>'
        f'</div>'
    )


def render_section_head(title: str, meta: str = "") -> str:
    """Render a hairline-underlined section header immune to Streamlit h2 overrides."""
    meta_html = f'<span class="section-meta">{html.escape(meta)}</span>' if meta else ""
    return (
        f'<div class="section-head">'
        f'  <div class="section-title" role="heading" aria-level="2">{html.escape(title)}</div>'
        f'  {meta_html}'
        f'</div>'
    )


def render_champion_feature(
    kicker: str,
    entity_name: str,
    team_name: str,
    swatch_hex: str,
    expected_pts: float,
    p10: float,
    p90: float,
    win_prob: float,
    secondary_label: str,
    secondary_value: str,
    secondary_sub: str,
    note: str,
    fig1_sub: str | None = None,
    fig2_label: str = "Title Odds",
    fig2_sub: str = "10k sims",
) -> str:
    """Render the asymmetric editorial favorite callout panel (zero left-edge stripes)."""
    sub1 = fig1_sub if fig1_sub is not None else f"Range {p10:.0f}–{p90:.0f}"
    return (
        f'<div class="champion-panel">'
        f'  <div>'
        f'    <div class="kicker-inline">'
        f'      <span>{html.escape(kicker)}</span>'
        f'      <span class="team-tag"><span class="swatch" style="background:{swatch_hex};"></span>{html.escape(team_name)}</span>'
        f'    </div>'
        f'    <div class="champ-name">{html.escape(entity_name)}</div>'
        f'    <div class="champ-figures">'
        f'      <div>'
        f'        <div class="fig-label">Expected Pts</div>'
        f'        <div class="fig-val">{expected_pts:.1f}</div>'
        f'        <div class="fig-sub">{html.escape(sub1)}</div>'
        f'      </div>'
        f'      <div>'
        f'        <div class="fig-label">{html.escape(fig2_label)}</div>'
        f'        <div class="fig-val accent">{win_prob:.1f}%</div>'
        f'        <div class="fig-sub">{html.escape(fig2_sub)}</div>'
        f'      </div>'
        f'      <div>'
        f'        <div class="fig-label">{html.escape(secondary_label)}</div>'
        f'        <div class="fig-val">{html.escape(secondary_value)}</div>'
        f'        <div class="fig-sub">{html.escape(secondary_sub)}</div>'
        f'      </div>'
        f'    </div>'
        f'  </div>'
        f'  <div class="champ-note">{html.escape(note)}</div>'
        f'</div>'
    )


def render_timing_tower(
    rows: list[dict],
    col3_header: str = "EXP PTS",
    col4_header: str = "TITLE %",
) -> str:
    """Render a compact FIA-inspired timing tower table with square team swatches."""
    row_htmls = []
    for idx, r in enumerate(rows, start=1):
        leader_cls = " is-leader" if idx == 1 else ""
        swatch = r.get("swatch", "#6E7582")
        name = html.escape(str(r["name"]))
        sub = html.escape(str(r.get("sub", "")))
        col3 = html.escape(str(r["col3"]))
        col4 = html.escape(str(r["col4"]))
        col4_cls = r.get("col4_cls", "")
        sub_html = f'<div class="tower-sub">{sub}</div>' if sub else ""
        row_htmls.append(
            f'<div class="tower-row{leader_cls}">'
            f'  <div class="tower-pos">{idx:02d}</div>'
            f'  <div class="tower-entity">'
            f'    <span class="swatch" style="background:{swatch};"></span>'
            f'    <div style="min-width:0;flex:1;">'
            f'      <div class="tower-name">{name}</div>'
            f'      {sub_html}'
            f'    </div>'
            f'  </div>'
            f'  <div class="tower-num">{col3}</div>'
            f'  <div class="tower-prob {col4_cls}">{col4}</div>'
            f'</div>'
        )
    return (
        f'<div class="timing-tower">'
        f'  <div class="tower-header">'
        f'    <span>POS</span><span>CONTENDER</span>'
        f'    <span style="text-align:right;">{html.escape(col3_header)}</span>'
        f'    <span style="text-align:right;">{html.escape(col4_header)}</span>'
        f'  </div>'
        f'  {"".join(row_htmls)}'
        f'</div>'
    )


def render_kpi_ledger(items: list[dict]) -> str:
    """Render a flat horizontal hairline-divided KPI ledger strip."""
    cells = []
    for item in items:
        val_cls = f" {item['cls']}" if item.get("cls") else ""
        note_html = (
            f'<div class="kpi-note">{html.escape(str(item["note"]))}</div>'
            if item.get("note")
            else ""
        )
        cells.append(
            f'<div class="kpi-cell">'
            f'  <div class="kpi-label">{html.escape(str(item["label"]))}</div>'
            f'  <div class="kpi-value{val_cls}">{html.escape(str(item["value"]))}</div>'
            f'  {note_html}'
            f'</div>'
        )
    return f'<div class="kpi-ledger">{"".join(cells)}</div>'

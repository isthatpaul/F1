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

/* Trim redundant Streamlit chrome while preserving sidebar toggle & a11y */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  padding-top: 2rem !important;
  padding-bottom: 3rem !important;
  max-width: 1360px;
}

h1, h2, h3 {
  font-family: var(--font-display) !important;
  letter-spacing: -0.025em;
  color: var(--ink-primary) !important;
}

/* Sidebar — flat pit-wall navigation rail */
[data-testid="stSidebar"] {
  background-color: #0E1014;
  border-right: 1px solid var(--border-hairline);
}

[data-testid="stSidebar"] .block-container {
  padding-top: 1.5rem !important;
}

.brand-mark {
  padding: 0 4px 16px 4px;
  border-bottom: 1px solid var(--border-hairline);
  margin-bottom: 16px;
}

.brand-title {
  font-family: var(--font-display);
  font-size: 1.05rem;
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
}

.brand-sub {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: var(--ink-muted);
  margin-top: 4px;
  letter-spacing: 0.03em;
}

/* Transform sidebar radio into crisp architectural nav items */
[data-testid="stSidebar"] [role="radiogroup"] {
  gap: 2px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 9px 12px !important;
  border-radius: 4px !important;
  border-left: 2px solid transparent;
  transition: background-color 140ms ease, color 140ms ease;
  margin-bottom: 0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background-color: var(--bg-elevated);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background-color: var(--bg-surface);
  border-left: 2px solid var(--accent-signal);
}

[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
  display: none !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
  font-family: var(--font-body) !important;
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  color: var(--ink-secondary) !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
  color: var(--ink-primary) !important;
  font-weight: 600 !important;
}

.sidebar-meta {
  margin-top: 20px;
  padding-top: 14px;
  border-top: 1px solid var(--border-hairline);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--ink-muted);
  line-height: 1.8;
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

/* Editorial page masthead — typography + hairline, zero boxed banners or pills */
.masthead {
  padding-bottom: 16px;
  margin-bottom: 24px;
  border-bottom: 1px solid var(--border-hairline);
}

.masthead-kicker {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 6px;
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
  font-size: 1.9rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.15;
  color: var(--ink-primary);
  margin: 0;
}

.masthead-lead {
  font-family: var(--font-body);
  font-size: 0.94rem;
  line-height: 1.5;
  color: var(--ink-secondary);
  margin: 8px 0 0 0;
  max-width: 78ch;
}

/* Section header with inline right metadata */
.section-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin: 24px 0 10px 0;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border-hairline);
}

.section-title {
  font-family: var(--font-display);
  font-size: 1.05rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: var(--ink-primary);
  margin: 0;
}

.section-meta {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

/* Asymmetric Hero — Projected Champion editorial feature */
.champion-panel {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 22px 24px;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.kicker-inline {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

.team-tag {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: var(--ink-secondary);
  font-weight: 500;
}

.swatch {
  display: inline-block;
  width: 8px;
  height: 8px;
  flex-shrink: 0;
}

.champ-name {
  font-family: var(--font-display);
  font-size: 2.15rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.1;
  color: var(--ink-primary);
  margin: 12px 0 18px 0;
}

.champ-figures {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px;
  padding: 16px 0;
  border-top: 1px solid var(--border-hairline);
  border-bottom: 1px solid var(--border-hairline);
}

.fig-label {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 4px;
}

.fig-val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.55rem;
  font-weight: 600;
  color: var(--ink-primary);
  line-height: 1.15;
}

.fig-val.accent {
  color: var(--accent-positive);
}

.fig-sub {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  color: var(--ink-muted);
  margin-top: 3px;
}

.champ-note {
  font-family: var(--font-body);
  font-size: 0.85rem;
  line-height: 1.5;
  color: var(--ink-secondary);
  margin-top: 16px;
}

/* FIA-style Timing Tower list — flat hairline rows, zero nested cards */
.timing-tower {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  overflow: hidden;
  height: 100%;
}

.tower-header {
  display: grid;
  grid-template-columns: 34px 1fr 78px 66px;
  align-items: center;
  padding: 10px 16px;
  background-color: var(--bg-elevated);
  border-bottom: 1px solid var(--border-hairline);
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ink-muted);
}

.tower-row {
  display: grid;
  grid-template-columns: 34px 1fr 78px 66px;
  align-items: center;
  padding: 11px 16px;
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
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--ink-muted);
}

.tower-row.is-leader .tower-pos {
  color: var(--accent-signal-text);
}

.tower-entity {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.tower-name {
  font-family: var(--font-body);
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--ink-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.tower-sub {
  font-family: var(--font-body);
  font-size: 0.74rem;
  color: var(--ink-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.tower-num {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.88rem;
  font-weight: 500;
  color: var(--ink-primary);
  text-align: right;
}

.tower-prob {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.84rem;
  color: var(--ink-secondary);
  text-align: right;
}

.tower-prob.pos { color: var(--accent-positive); font-weight: 600; }
.tower-prob.neg { color: var(--accent-signal-text); font-weight: 600; }

/* Horizontal Editorial KPI Ledger (replaces 4-8 boxed metric tiles) */
.kpi-ledger {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  background-color: var(--bg-surface);
  border-top: 1px solid var(--border-hairline);
  border-bottom: 1px solid var(--border-hairline);
  margin-bottom: 22px;
}

.kpi-cell {
  padding: 16px 20px;
  border-right: 1px solid var(--border-hairline);
}

.kpi-cell:last-child {
  border-right: none;
}

.kpi-label {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 6px;
}

.kpi-value {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.45rem;
  font-weight: 600;
  color: var(--ink-primary);
  line-height: 1.15;
}

.kpi-value.positive { color: var(--accent-positive); }

.kpi-note {
  font-family: var(--font-body);
  font-size: 0.76rem;
  color: var(--ink-secondary);
  margin-top: 4px;
}

/* Clean flat control panel for What-If Lab */
.panel-label {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 8px;
}

/* Subtle polish for Streamlit buttons & inputs */
.stButton > button {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-strong) !important;
  color: var(--ink-primary) !important;
  border-radius: 4px !important;
  font-family: var(--font-mono) !important;
  font-size: 0.76rem !important;
  padding: 6px 12px !important;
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

/* Clean dataframe borders */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
}

@media (max-width: 768px) {
  .champ-figures {
    grid-template-columns: 1fr;
    gap: 10px;
  }
  .kpi-cell {
    border-right: none;
    border-bottom: 1px solid var(--border-hairline);
  }
  .kpi-cell:last-child {
    border-bottom: none;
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
    """Render a clean editorial typographic masthead with zero pills or icon boxes."""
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
        f'  <h1 class="masthead-title">{html.escape(title)}</h1>'
        f'  <p class="masthead-lead">{html.escape(lead)}</p>'
        f'</div>'
    )


def render_section_head(title: str, meta: str = "") -> str:
    """Render a hairline-underlined section header with optional monospace metadata."""
    meta_html = f'<span class="section-meta">{html.escape(meta)}</span>' if meta else ""
    return (
        f'<div class="section-head">'
        f'  <h2 class="section-title">{html.escape(title)}</h2>'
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
) -> str:
    """Render the asymmetric editorial favorite callout panel (zero left-edge stripes)."""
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
        f'        <div class="fig-label">Expected Points</div>'
        f'        <div class="fig-val">{expected_pts:.1f}</div>'
        f'        <div class="fig-sub">P10–P90: {p10:.0f}–{p90:.0f}</div>'
        f'      </div>'
        f'      <div>'
        f'        <div class="fig-label">Title Probability</div>'
        f'        <div class="fig-val accent">{win_prob:.1f}%</div>'
        f'        <div class="fig-sub">10,000 simulations</div>'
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
            f'    <div style="min-width:0;">'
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

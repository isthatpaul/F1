"""UI/UX Pro Max Dark Telemetry Design System CSS & crisp SVG icon helpers for Streamlit."""

from __future__ import annotations

# Crisp Lucide-style inline SVG icons (zero emojis as UI icons)
SVGS = {
    "trophy": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/>'
        '<path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/>'
        '<path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/>'
        '<path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>'
    ),
    "activity": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "sliders": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/></svg>'
    ),
    "gauge": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>'
    ),
    "shield": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1'
        'c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    ),
}

DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@300;400;500;600;700&display=swap');

:root {
  --color-primary: #1E293B;
  --color-secondary: #334155;
  --color-accent: #22C55E;
  --color-on-accent: #0F172A;
  --color-background: #0F172A;
  --color-foreground: #F8FAFC;
  --color-card: rgba(27, 35, 54, 0.82);
  --color-muted: #272F42;
  --color-muted-foreground: #94A3B8;
  --color-border: rgba(148, 163, 184, 0.22);
  --color-destructive: #EF4444;
  --color-ring: #FFFFFF;
  --font-heading: 'Fira Code', monospace;
  --font-body: 'Fira Sans', sans-serif;
}

html, body, [class*="css"] {
  font-family: var(--font-body);
  color: var(--color-foreground);
}

.stApp {
  background: radial-gradient(circle at 12% 0%, rgba(34, 197, 94, 0.08), transparent 36%),
              radial-gradient(circle at 88% 8%, rgba(56, 189, 248, 0.08), transparent 40%),
              var(--color-background);
}

[data-testid="stSidebar"] {
  background: rgba(15, 23, 42, 0.96);
  border-right: 1px solid var(--color-border);
}

h1, h2, h3 {
  font-family: var(--font-heading) !important;
  letter-spacing: -0.02em;
  color: var(--color-foreground) !important;
}

/* Telemetry status bar */
.telemetry-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 14px 18px;
  margin-bottom: 18px;
  background: var(--color-card);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--color-border);
  border-radius: 12px;
}

.telemetry-title-group {
  display: flex;
  align-items: center;
  gap: 12px;
}

.telemetry-icon-box {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: 8px;
  background: rgba(34, 197, 94, 0.14);
  border: 1px solid rgba(34, 197, 94, 0.38);
  color: #22C55E;
}

.telemetry-title {
  font-family: var(--font-heading);
  font-size: 1.15rem;
  font-weight: 700;
  color: #F8FAFC;
  margin: 0;
  line-height: 1.2;
}

.telemetry-subtitle {
  font-size: 0.85rem;
  color: #94A3B8;
  margin: 2px 0 0 0;
}

.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.telemetry-pill {
  font-family: var(--font-heading);
  font-size: 0.72rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
  background: #1E293B;
  border: 1px solid rgba(148, 163, 184, 0.28);
  color: #E2E8F0;
  white-space: nowrap;
}

.telemetry-pill.accent {
  background: rgba(34, 197, 94, 0.14);
  border-color: rgba(34, 197, 94, 0.45);
  color: #4ADE80;
}

/* Glassmorphic podium & metric cards */
.glass-card {
  background: var(--color-card);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--color-border);
  border-radius: 12px;
  padding: 16px 18px;
  transition: border-color 180ms ease, transform 180ms ease;
}

.glass-card:hover {
  border-color: rgba(248, 250, 252, 0.34);
}

.podium-card {
  position: relative;
  overflow: hidden;
}

.podium-stripe {
  position: absolute;
  top: 0;
  left: 0;
  width: 4px;
  height: 100%;
}

.card-kicker {
  font-family: var(--font-heading);
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #94A3B8;
  margin-bottom: 4px;
}

.card-driver {
  font-family: var(--font-heading);
  font-size: 1.25rem;
  font-weight: 700;
  color: #F8FAFC;
  margin: 0;
}

.card-team {
  font-size: 0.84rem;
  color: #CBD5E1;
  margin-bottom: 10px;
}

.card-stats-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid rgba(148, 163, 184, 0.16);
}

.stat-value {
  font-family: var(--font-heading);
  font-variant-numeric: tabular-nums;
  font-size: 1.35rem;
  font-weight: 700;
  color: #F8FAFC;
}

.stat-sub {
  font-family: var(--font-heading);
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  color: #94A3B8;
}

.stat-prob {
  font-family: var(--font-heading);
  font-variant-numeric: tabular-nums;
  font-size: 0.92rem;
  font-weight: 700;
  color: #4ADE80;
}

/* Native Streamlit metrics styled to match telemetry console */
[data-testid="stMetric"] {
  background: var(--color-card);
  border: 1px solid var(--color-border);
  border-radius: 10px;
  padding: 12px 14px;
}

[data-testid="stMetricValue"] {
  font-family: var(--font-heading) !important;
  font-variant-numeric: tabular-nums;
  color: #F8FAFC !important;
}

[data-testid="stMetricLabel"] {
  color: #94A3B8 !important;
  font-size: 0.8rem !important;
}

/* Accessible focus rings & pointer cursors */
button, [role="button"], [role="radio"], [role="tab"], input, select {
  cursor: pointer;
}

button:focus-visible, [role="radio"]:focus-visible, [role="tab"]:focus-visible {
  outline: 2px solid var(--color-ring) !important;
  outline-offset: 2px !important;
}

/* Respect reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
</style>
"""


def render_banner(icon_key: str, title: str, subtitle: str, pills: list[tuple[str, bool]]) -> str:
    """Return HTML for a telemetry section header banner."""
    icon = SVGS.get(icon_key, SVGS["activity"])
    pills_html = "".join(
        f'<span class="telemetry-pill {"accent" if is_accent else ""}">{label}</span>'
        for label, is_accent in pills
    )
    return (
        f'<div class="telemetry-banner">'
        f'  <div class="telemetry-title-group">'
        f'    <div class="telemetry-icon-box">{icon}</div>'
        f'    <div>'
        f'      <div class="telemetry-title">{title}</div>'
        f'      <div class="telemetry-subtitle">{subtitle}</div>'
        f'    </div>'
        f'  </div>'
        f'  <div class="pill-row">{pills_html}</div>'
        f'</div>'
    )


def render_podium_card(
    rank_label: str,
    title: str,
    subtitle: str,
    points: float,
    p10: float,
    p90: float,
    win_prob: float,
    accent_hex: str,
) -> str:
    """Return HTML for a glassmorphic contender card with team color bar and tabular metrics."""
    return (
        f'<div class="glass-card podium-card">'
        f'  <div class="podium-stripe" style="background:{accent_hex};"></div>'
        f'  <div class="card-kicker">{rank_label}</div>'
        f'  <div class="card-driver">{title}</div>'
        f'  <div class="card-team">{subtitle}</div>'
        f'  <div class="card-stats-row">'
        f'    <div>'
        f'      <div class="stat-value">{points:.0f} pts</div>'
        f'      <div class="stat-sub">P10–P90: {p10:.0f}–{p90:.0f}</div>'
        f'    </div>'
        f'    <div class="stat-prob">{win_prob:.1f}% title</div>'
        f'  </div>'
        f'</div>'
    )

# Design System: F1 Predictor Lab

Generated with `ui-ux-pro-max` (`--design-system --density 8 --tokens css`).

## Design Dials
- **Density:** 8/10 — Dense / Telemetry Dashboard
- **Pattern:** Real-Time / Operations Telemetry Console
- **Style:** Dark Glassmorphism with Motorsport Pit-Wall Precision

## Color Tokens

| Role | Hex | CSS Variable |
| :--- | :--- | :--- |
| Primary | `#1E293B` | `--color-primary` |
| On Primary | `#FFFFFF` | `--color-on-primary` |
| Secondary | `#334155` | `--color-secondary` |
| On Secondary | `#FFFFFF` | `--color-on-secondary` |
| Accent / Status Green | `#22C55E` | `--color-accent` |
| On Accent | `#0F172A` | `--color-on-accent` |
| Background Canvas | `#0F172A` | `--color-background` |
| Foreground Text | `#F8FAFC` | `--color-foreground` |
| Glass Card | `#1B2336` | `--color-card` |
| Muted Surface | `#272F42` | `--color-muted` |
| Muted Foreground | `#94A3B8` | `--color-muted-foreground` |
| Border | `#475569` | `--color-border` |
| Destructive / Alert | `#EF4444` | `--color-destructive` |
| Focus Ring | `#FFFFFF` | `--color-ring` |

## Typography
- **Data / Headings:** `Fira Code` (tabular numerals for points, probabilities, lap gaps)
- **Body / Controls:** `Fira Sans` (clean high-legibility UI labels)

## Chart & UX Rules Applied
- Zero emojis as UI icons — crisp inline SVG telemetry icons only.
- Accessible horizontal bar charts with direct labels + P10–P90 Monte Carlo error bars (never relying on color alone).
- Solid actual vs. dashed forecast lines with shaded confidence bands on backtest trajectories.
- Visible sortable data tables paired with every major chart.
- High-contrast dark surfaces (`#F8FAFC` on `#0F172A` / `#1B2336`, >12:1 contrast ratio).
- Visible `:focus-visible` keyboard focus rings and `@media (prefers-reduced-motion: reduce)` support.

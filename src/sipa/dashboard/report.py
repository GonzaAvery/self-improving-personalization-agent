"""Self-contained HTML report. No frontend build, no network fonts required."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def load_metrics(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a study document")
    return payload


def render_html(document: dict[str, Any]) -> str:
    series = [row for row in document.get("primary_series", []) if isinstance(row, dict)]
    changes = [row for row in document.get("changes", []) if isinstance(row, dict)]
    report = document.get("report", {})
    chart = _chart(series)
    rows = _report_rows(report)
    decisions = _decision_rows(changes)
    final_active = html.escape(str(document.get("final_active", "")))
    seed = html.escape(str(document.get("seed", "")))
    cap = html.escape(str(document.get("report_budget_cap", "")))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SIPA study</title>
<style>
  :root {{
    --paper: #f3efe4;
    --ink: #1c1915;
    --muted: #5c564c;
    --line: #d9d1c3;
    --green: #0f6e56;
    --rust: #9a3412;
    --gold: #8a5a12;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Iowan Old Style", Palatino, "Palatino Linotype", Georgia, serif;
    line-height: 1.45;
  }}
  main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }}
  h1 {{ font-weight: 600; font-size: 2rem; letter-spacing: -0.02em; margin-bottom: 0.2rem; }}
  h2 {{ font-size: 1.25rem; margin-top: 2.2rem; }}
  p.lede {{ color: var(--muted); max-width: 62ch; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 8px; }}
  .meta span {{
    border: 1px solid var(--line);
    padding: 4px 10px;
    border-radius: 999px;
    font-family: ui-sans-serif, system-ui, sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.01em;
  }}
  table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 0.95rem; }}
  th, td {{ text-align: left; padding: 8px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  th {{ font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.75rem; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); }}
  td.num, th.num {{ text-align: right; }}
  .accepted {{ color: var(--green); font-weight: 600; }}
  .rejected {{ color: var(--rust); }}
  .rolled_back {{ color: var(--gold); font-weight: 600; }}
  svg {{ width: 100%; height: auto; background: white; border: 1px solid var(--line); }}
  .note {{ color: var(--muted); font-size: 0.9rem; }}
</style>
</head>
<body>
<main>
  <h1>SIPA recovery study</h1>
  <p class="lede">Synthetic population, seeded outcome model, equal token cap on every arm.
  The chart is mean end-of-day recovery on the report split, which the loop never used for decisions.</p>
  <div class="meta">
    <span>seed {seed}</span>
    <span>active {final_active}</span>
    <span>report cap {cap} tokens</span>
  </div>
  <h2>Accepted versions</h2>
  {chart}
  <p class="note">Horizontal position is the promoted version, not the calendar. Rejected candidates are in the table below and are not on this line.</p>
  <h2>Report split</h2>
  <table>
    <thead>
      <tr><th>Arm</th><th class="num">Recovery</th><th class="num">Vs none</th><th class="num">Safety</th><th class="num">Adherence</th><th class="num">Tokens</th></tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
  <h2>Every candidate</h2>
  <table>
    <thead>
      <tr><th>Gen</th><th>Id</th><th>Intent</th><th>Decision</th><th class="num">Primary</th><th>Why</th></tr>
    </thead>
    <tbody>
      {decisions}
    </tbody>
  </table>
</main>
</body>
</html>
"""


def write_report(document: dict[str, Any], path: Path) -> None:
    path.write_text(render_html(document), encoding="utf-8")


def _chart(series: list[dict[str, Any]]) -> str:
    if not series:
        return "<p>No promoted series in this run.</p>"
    width, height = 640, 280
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 36
    scores = [float(row["mean_recovery_score"]) for row in series]
    low = min(scores) - 1.0
    high = max(scores) + 1.0
    if high - low < 1.0:
        high = low + 1.0
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b

    def x_at(index: int) -> float:
        if len(series) == 1:
            return pad_l + inner_w / 2
        return pad_l + inner_w * index / (len(series) - 1)

    def y_at(score: float) -> float:
        return pad_t + inner_h * (1 - (score - low) / (high - low))

    points = " ".join(f"{x_at(i):.1f},{y_at(score):.1f}" for i, score in enumerate(scores))
    dots = []
    labels = []
    for index, row in enumerate(series):
        x = x_at(index)
        y = y_at(float(row["mean_recovery_score"]))
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#0f6e56"/>')
        labels.append(
            f'<text x="{x:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" fill="#5c564c">{html.escape(str(row["version"]))}</text>'
        )
    grid = []
    for tick in range(4):
        value = low + (high - low) * tick / 3
        y = y_at(value)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#d9d1c3"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5c564c">{value:.1f}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Mean recovery by accepted version">'
        + "".join(grid)
        + f'<polyline fill="none" stroke="#0f6e56" stroke-width="2.5" points="{points}"/>'
        + "".join(dots)
        + "".join(labels)
        + "</svg>"
    )


def _report_rows(report: object) -> str:
    if not isinstance(report, dict):
        return ""
    none_metrics = report.get("no_recommendation", {})
    none_score = 0.0
    if isinstance(none_metrics, dict):
        metrics = none_metrics.get("metrics", {})
        if isinstance(metrics, dict):
            none_score = float(metrics.get("mean_recovery_score", 0.0))
    rows: list[str] = []
    for name, payload in report.items():
        if not isinstance(payload, dict):
            continue
        metrics = payload.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        score = float(metrics.get("mean_recovery_score", 0.0))
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(name))}</td>"
            f'<td class="num">{score:.3f}</td>'
            f'<td class="num">{score - none_score:+.3f}</td>'
            f'<td class="num">{float(metrics.get("safety_violation_rate", 0.0)):.3f}</td>'
            f'<td class="num">{float(metrics.get("adherence_rate", 0.0)):.3f}</td>'
            f'<td class="num">{int(payload.get("tokens_charged", 0))}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _decision_rows(changes: list[dict[str, Any]]) -> str:
    if not changes:
        return '<tr><td colspan="6">No candidates in this run.</td></tr>'
    rows: list[str] = []
    for row in changes:
        decision = str(row.get("decision", ""))
        reasons = "; ".join(str(item) for item in row.get("reasons", []))
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('generation', '')))}</td>"
            f"<td>{html.escape(str(row.get('candidate_id', '')))}</td>"
            f"<td>{html.escape(str(row.get('intent', '')))}</td>"
            f'<td class="{html.escape(decision)}">{html.escape(decision)}</td>'
            f'<td class="num">{float(row.get("primary_relative", 0.0)):+.4f}</td>'
            f"<td>{html.escape(reasons)}</td>"
            "</tr>"
        )
    return "\n".join(rows)

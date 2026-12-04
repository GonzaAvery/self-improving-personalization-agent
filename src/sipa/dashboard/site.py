"""Static metrics site. Every figure is read from a study document.

`make dashboard` writes `site/index.html`. GitHub Actions publishes that
folder. The page does not call a model, a network API, or a database.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Owner specification §9. This is the criterion, not a measured result.
OWNER_MIN_ACCEPTED_CYCLES = 5

_REPO = "https://github.com/GonzaAvery/self-improving-personalization-agent"
DECISION_D9 = (
    _REPO + "/blob/main/specs/decisions/2026-11-30.md#d9-success-criterion-of-five-improving-cycles"
)
DECISION_D14 = (
    _REPO + "/blob/main/specs/decisions/2026-12-04.md#d14-a-public-dashboard-of-the-committed-study"
)

_COLOR_NONE = "#5c564c"
_COLOR_COACH = "#1d4e89"
_COLOR_START = "#9a3412"
_COLOR_ACCEPTED = "#0f6e56"

_METRIC_LABEL = {
    "adherence_rate": "adherence",
    "constraint_miss_rate": "time-budget misses",
    "safety_violation_rate": "safety violations",
    "repeat_failure_rate": "repeated failures",
    "parse_success_rate": "parse success",
    "mean_recovery_score": "recovery",
}

_CHANGE_TYPE = {
    "system_prompt": "system prompt",
    "memory_rules": "memory rules",
    "routing": "routing",
}

_LEVEL_ROWS = (
    ("mean_recovery_score", "Recovery", False),
    ("adherence_rate", "Adherence", True),
    ("constraint_miss_rate", "Time-budget misses", True),
)


@dataclass(frozen=True)
class _Bar:
    label: str
    value: float
    color: str


@dataclass(frozen=True)
class _Arm:
    label: str
    role: str
    color: str
    recovery: float
    adherence: float | None
    time_budget: float | None
    delta: float | None


def format_score(value: float) -> str:
    return f"{value:.3f}"


def format_rate(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_relative(value: float) -> str:
    return f"{value * 100:+.2f}%"


def load_study(src: Path) -> dict[str, Any]:
    path = src / "metrics.json" if src.is_dir() else src
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a study document")
    return document


def write_site(document: dict[str, Any], dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "index.html"
    target.write_text(render_site(document), encoding="utf-8")
    return target


def render_site(document: dict[str, Any]) -> str:
    changes = _rows(document.get("changes"))
    accepted = _count(changes, "accepted")
    rolled = _count(changes, "rolled_back")
    generations = _generation_count(changes)
    body = "\n".join(
        [
            _header(document, accepted, rolled, generations),
            _banner(accepted, generations),
            _report_block(document),
            _generations(document, changes),
            _footer(document),
        ]
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8"/>\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        "<title>SIPA study metrics</title>\n"
        f"<style>\n{_CSS}</style>\n"
        "</head>\n"
        "<body>\n<main>\n"
        f"{body}\n"
        "</main>\n</body>\n</html>\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the static metrics site from a study file.")
    parser.add_argument("--in", dest="src", type=Path, default=Path("results/latest"))
    parser.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args(argv)
    try:
        document = load_study(args.src)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"dashboard: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {write_site(document, args.out)}")
    return 0


def _header(document: dict[str, Any], accepted: int, rolled: int, generations: int) -> str:
    chips: list[str] = []
    seed = document.get("seed")
    if isinstance(seed, int):
        chips.append(f"seed {seed}")
    users = document.get("n_users")
    if isinstance(users, int):
        chips.append(f"{users} users")
    days = document.get("n_days")
    if isinstance(days, int):
        chips.append(f"{days} days")
    if generations:
        chips.append(f"{generations} generations")
    chips.append(_cycle_phrase(accepted))
    noun = "rollback" if rolled == 1 else "rollbacks"
    chips.append(f"{rolled} {noun}")
    active = document.get("final_active")
    if isinstance(active, str) and active:
        chips.append(f"active {active}")
    cap = _int(document.get("report_budget_cap"))
    if cap is not None:
        chips.append(f"report cap {cap:,}")
    provider = _mapping(document.get("config")).get("provider")
    if isinstance(provider, str) and provider:
        chips.append(f"provider {provider}")
    chip_html = "".join(f"<span>{html.escape(chip)}</span>" for chip in chips)
    return (
        '<header class="mast">'
        '<p class="kicker">SIPA · committed study</p>'
        "<h1>Metrics</h1>"
        '<p class="lede">Every figure on this page is read from the committed study file. '
        "The report window is scored after the loop finishes, and the loop does not read it."
        "</p>"
        f'<div class="meta">{chip_html}</div>'
        "</header>"
    )


def _banner(accepted: int, generations: int) -> str:
    count = _cycle_phrase(accepted)
    logged = f"{generations} generations, {count}" if generations else count
    floor = OWNER_MIN_ACCEPTED_CYCLES
    if accepted < floor:
        title = "Owner specification §9 is not met."
        detail = (
            "It asks for statistically meaningful improvement on the primary "
            f"across at least {floor} accepted cycles. This change log records {logged}."
        )
    else:
        title = "Owner specification §9's accepted-cycle count is met."
        detail = f"It asks for at least {floor} accepted cycles. This change log records {logged}."
    return (
        '<section class="banner" id="criterion">'
        f'<p class="banner-title">{html.escape(title)}</p>'
        f"<p>{html.escape(detail)} "
        f'<a href="{DECISION_D9}">Decision D9</a> is the record of that criterion. '
        f'<a href="{DECISION_D14}">Decision D14</a> publishes this page from the '
        "committed results and leaves the gate where it is.</p>"
        "</section>"
    )


def _report_block(document: dict[str, Any]) -> str:
    arms = _arms(document)
    if not arms:
        return (
            "<section><h2>Report window</h2>"
            "<p>This document has no report-window scores.</p></section>"
        )
    recovery = _chart(
        [_Bar(arm.label, arm.recovery, arm.color) for arm in arms],
        lo=0.0,
        hi=100.0,
        ticks=(0.0, 50.0, 100.0),
        as_percent=False,
        aria="Mean recovery on the report window",
    )
    adherence_bars = [
        _Bar(arm.label, arm.adherence, arm.color) for arm in arms if arm.adherence is not None
    ]
    miss_bars = [
        _Bar(arm.label, arm.time_budget, arm.color) for arm in arms if arm.time_budget is not None
    ]
    adherence = _chart(
        adherence_bars,
        lo=0.0,
        hi=1.0,
        ticks=(0.0, 0.5, 1.0),
        as_percent=True,
        aria="Adherence on the report window",
    )
    misses = _chart(
        miss_bars,
        lo=0.0,
        hi=1.0,
        ticks=(0.0, 0.5, 1.0),
        as_percent=True,
        aria="Time-budget misses on the report window",
    )
    note = (
        "Mean end-of-day recovery, 0 to 100. The axis starts at 0. "
        "Doing nothing, the hand-written coach, the starting policy, and every "
        "accepted version are the arms on this chart."
    )
    return (
        "<section>"
        "<h2>Report window</h2>"
        f'<p class="note">{html.escape(note)}</p>'
        '<div class="summary">'
        '<div class="panel"><h3>Recovery</h3>'
        f"{recovery}</div>"
        '<div class="panel"><h3>Adherence</h3>'
        '<p class="note">Higher is better. The gate watches this rate.</p>'
        f"{adherence}"
        "<h3>Time-budget misses</h3>"
        '<p class="note">Lower is better. This is the constraint-miss rate the gate checks.</p>'
        f"{misses}</div>"
        "</div>"
        f"{_report_table(arms)}"
        "</section>"
    )


def _generations(document: dict[str, Any], changes: list[dict[str, Any]]) -> str:
    groups = _grouped(changes)
    gate = _gate_sentence(document)
    parts = ["<section>", "<h2>Each generation</h2>"]
    if gate:
        parts.append(f'<p class="note">{html.escape(gate)}</p>')
    if not groups:
        parts.append("<p>No candidates in this document.</p></section>")
        return "\n".join(parts)
    for generation, rows in groups:
        parts.append(f'<h3 class="gen">Generation {generation}</h3>')
        parts.extend(_card(row) for row in rows)
    parts.append("</section>")
    return "\n".join(parts)


def _footer(document: dict[str, Any]) -> str:
    digest = document.get("config_hash")
    hashed = ""
    if isinstance(digest, str) and digest:
        hashed = f" Config hash {html.escape(digest)}."
    return (
        "<footer><p>Synthetic simulator only. These are not production or clinical outcomes."
        f"{hashed} Built by <code>make dashboard</code> from the study document.</p></footer>"
    )


def _card(row: dict[str, Any]) -> str:
    decision = str(row.get("decision", ""))
    css, label = _decision_label(decision)
    candidate = html.escape(str(row.get("candidate_id", "")))
    description = html.escape(str(row.get("description", "")))
    relative = ""
    if _scored(row.get("metrics_candidate")) is not None:
        primary = _float(row.get("primary_relative"))
        if primary is not None:
            relative = f'<p class="rel">Primary relative {format_relative(primary)}</p>'
    accept = _split_block(
        "Accept split",
        row.get("metrics_incumbent"),
        row.get("metrics_candidate"),
        empty="Accept split was not scored.",
    )
    canary = _split_block(
        "Canary",
        row.get("canary_metrics_incumbent"),
        row.get("canary_metrics_candidate"),
        empty="Canary was not scored.",
    )
    return (
        '<article class="card">'
        '<header class="card-h">'
        f'<p class="cid">{candidate}</p>'
        f'<span class="pill {css}">{html.escape(label)}</span>'
        "</header>"
        f'<p class="meta-line">{_card_meta(row)}</p>'
        f"<p>{description}</p>"
        f"{_targets(row)}"
        f"{relative}"
        f"{accept}"
        f"{_tokens_line(row)}"
        f"{canary}"
        f"{_reason_list(row.get('reasons'))}"
        "</article>"
    )


def _card_meta(row: dict[str, Any]) -> str:
    intent = html.escape(str(row.get("intent", "")))
    raw_type = str(row.get("change_type", ""))
    change = html.escape(_CHANGE_TYPE.get(raw_type, raw_type))
    parent = html.escape(str(row.get("parent_version", "")))
    return f"{intent} · {change} · parent {parent}"


def _targets(row: dict[str, Any]) -> str:
    targets = row.get("targets")
    if not isinstance(targets, list) or not targets:
        return ""
    text = ", ".join(str(item) for item in targets)
    return f'<p class="note">Aimed at {html.escape(text)}</p>'


def _split_block(title: str, incumbent: object, candidate: object, *, empty: str) -> str:
    left = _scored(incumbent)
    right = _scored(candidate)
    if left is None or right is None:
        return f'<p class="split">{html.escape(title)}</p><p class="note">{html.escape(empty)}</p>'
    scored = _n_scored(right)
    heading = f"{title} · {scored}" if scored else title
    return f'<p class="split">{html.escape(heading)}</p>{_pair_table(left, right)}'


def _pair_table(incumbent: dict[str, float], candidate: dict[str, float]) -> str:
    rows: list[str] = []
    for key, label, is_rate in _LEVEL_ROWS:
        left = incumbent.get(key)
        right = candidate.get(key)
        if left is None or right is None:
            continue
        show = format_rate if is_rate else format_score
        rows.append(
            "<tr>"
            f"<th>{html.escape(label)}</th>"
            f'<td class="num">{show(left)}</td>'
            f'<td class="num">{show(right)}</td>'
            "</tr>"
        )
    if not rows:
        return ""
    return (
        "<table><thead><tr><th></th>"
        '<th class="num">Incumbent</th><th class="num">Candidate</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _tokens_line(row: dict[str, Any]) -> str:
    if _scored(row.get("metrics_candidate")) is None:
        return ""
    parts: list[str] = []
    incumbent = _int(row.get("tokens_incumbent"))
    candidate = _int(row.get("tokens_candidate"))
    cap = _int(row.get("budget_cap"))
    if incumbent is not None:
        parts.append(f"incumbent {incumbent:,}")
    if candidate is not None:
        parts.append(f"candidate {candidate:,}")
    if cap is not None:
        parts.append(f"cap {cap:,}")
    if not parts:
        return ""
    text = "Tokens charged on the accept split: " + " · ".join(parts)
    return f'<p class="note">{html.escape(text)}</p>'


def _reason_list(reasons: object) -> str:
    if not isinstance(reasons, list) or not reasons:
        return ""
    items: list[str] = []
    for reason in reasons:
        text = str(reason)
        gloss = _gloss(text)
        gloss_html = f"<span>{html.escape(gloss)}</span>" if gloss else ""
        items.append(f"<li><code>{html.escape(text)}</code>{gloss_html}</li>")
    return '<p class="split">Reason</p><ul class="reasons">' + "".join(items) + "</ul>"


def _gloss(reason: str) -> str:
    if reason.startswith("primary_relative:"):
        return "Promoted. The accept split cleared the gate and this candidate gained the most."
    if reason.startswith("primary_below_threshold:"):
        return "The primary did not clear the relative bar on the accept split."
    if reason.startswith("secondary_degraded:"):
        label = _secondary_label(reason)
        return f"The secondary bound failed for {label}."
    if reason.startswith("not_selected_lower_gain_than:"):
        other = reason.split(":", 1)[1]
        return (
            f"The accept split and the canary both passed. {other} gained more "
            "on the primary, and one candidate is promoted per generation."
        )
    if reason == "no_novel_candidate":
        return (
            "Every candidate repeated a policy already judged, "
            "so the accept split was not scored again."
        )
    if reason.startswith("canary_primary_regressed:"):
        return "Rolled back. The canary primary regressed past the bound."
    if reason.startswith("canary_secondary_degraded:"):
        label = _secondary_label(reason)
        return f"Rolled back. The canary recorded a degradation in {label}."
    if reason == "canary_failed":
        return "Rolled back. The canary failed."
    return ""


def _secondary_label(reason: str) -> str:
    parts = reason.split(":")
    name = parts[1] if len(parts) >= 3 else ""
    return _METRIC_LABEL.get(name, name or "a secondary")


def _decision_label(decision: str) -> tuple[str, str]:
    labels = {
        "accepted": "Accepted",
        "rejected": "Rejected",
        "rolled_back": "Rolled back",
    }
    if decision in labels:
        return decision, labels[decision]
    return "other", decision


def _arms(document: dict[str, Any]) -> list[_Arm]:
    report = _mapping(document.get("report"))
    none_score = _arm_metric(report.get("no_recommendation"), "mean_recovery_score")
    specs: list[tuple[str, str, str]] = []
    if "no_recommendation" in report:
        specs.append(("no_recommendation", "none", "do nothing"))
    if "rule_coach" in report:
        specs.append(("rule_coach", "rule coach", "rule coach"))
    seen = {key for key, _, _ in specs}
    for index, row in enumerate(_rows(document.get("primary_series"))):
        version = str(row.get("version", ""))
        if not version or version in seen or version not in report:
            continue
        role = "starting policy" if index == 0 else "accepted"
        specs.append((version, version, role))
        seen.add(version)
    arms: list[_Arm] = []
    for key, label, role in specs:
        metrics = _mapping(_mapping(report.get(key)).get("metrics"))
        recovery = _float(metrics.get("mean_recovery_score"))
        if recovery is None:
            continue
        if key == "rule_coach":
            color = _COLOR_COACH
        elif role == "starting policy":
            color = _COLOR_START
        elif role == "accepted":
            color = _COLOR_ACCEPTED
        else:
            color = _COLOR_NONE
        delta = None if none_score is None else recovery - none_score
        arms.append(
            _Arm(
                label=label,
                role=role,
                color=color,
                recovery=recovery,
                adherence=_float(metrics.get("adherence_rate")),
                time_budget=_float(metrics.get("constraint_miss_rate")),
                delta=delta,
            )
        )
    return arms


def _report_table(arms: list[_Arm]) -> str:
    rows: list[str] = []
    for arm in arms:
        delta = "—" if arm.delta is None else f"{arm.delta:+.3f}"
        adherence = "—" if arm.adherence is None else format_rate(arm.adherence)
        misses = "—" if arm.time_budget is None else format_rate(arm.time_budget)
        rows.append(
            "<tr>"
            f"<td>{html.escape(arm.label)}</td>"
            f"<td>{html.escape(arm.role)}</td>"
            f'<td class="num">{format_score(arm.recovery)}</td>'
            f'<td class="num">{html.escape(delta)}</td>'
            f'<td class="num">{adherence}</td>'
            f'<td class="num">{misses}</td>'
            "</tr>"
        )
    return (
        '<table class="report"><thead><tr>'
        "<th>Arm</th><th>Role</th>"
        '<th class="num">Recovery</th><th class="num">Vs none</th>'
        '<th class="num">Adherence</th><th class="num">Time-budget misses</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _chart(
    bars: list[_Bar],
    *,
    lo: float,
    hi: float,
    ticks: tuple[float, ...],
    as_percent: bool,
    aria: str,
) -> str:
    if not bars:
        return '<p class="note">No values.</p>'
    span = hi - lo if hi > lo else 1.0
    width = 640
    row_h = 34
    pad_top = 8
    pad_bottom = 22
    plot_x = 112.0
    plot_right = 520.0
    plot_w = plot_right - plot_x
    value_x = plot_right + 12
    height = pad_top + row_h * len(bars) + pad_bottom
    axis_bottom = pad_top + row_h * len(bars) - 6

    def x_at(value: float) -> float:
        clamped = min(max(value, lo), hi)
        return plot_x + plot_w * (clamped - lo) / span

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(aria)}">',
        f"<title>{html.escape(aria)}</title>",
    ]
    for tick in ticks:
        x = x_at(tick)
        label = f"{tick * 100:.0f}" if as_percent else f"{tick:.0f}"
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_top}" x2="{x:.1f}" y2="{axis_bottom:.1f}" '
            'stroke="#e0d8cb"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 6}" text-anchor="middle" font-size="11" '
            f'fill="#5c564c">{label}</text>'
        )
    for index, bar in enumerate(bars):
        top = pad_top + index * row_h
        mid = top + 18
        shown = format_rate(bar.value) if as_percent else format_score(bar.value)
        width_px = max(x_at(bar.value) - plot_x, 0.0)
        parts.append(
            f'<text x="8" y="{mid}" font-size="13" fill="#1c1915">{html.escape(bar.label)}</text>'
        )
        parts.append(
            f'<rect x="{plot_x:.1f}" y="{top + 8}" width="{width_px:.1f}" height="14" '
            f'rx="3" fill="{bar.color}"/>'
        )
        parts.append(
            f'<text x="{value_x:.0f}" y="{mid}" font-size="13" fill="#1c1915">{shown}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _gate_sentence(document: dict[str, Any]) -> str:
    acceptance = _mapping(_mapping(document.get("config")).get("acceptance"))
    primary = _float(acceptance.get("primary_min_relative_improvement"))
    secondary = _float(acceptance.get("secondary_max_relative_degradation"))
    if primary is None or secondary is None:
        return ""
    return (
        "A candidate is accepted when the accept-split primary rises by at least "
        f"{_pct_compact(primary)} relative and no secondary degrades by more than "
        f"{_pct_compact(secondary)} relative. One candidate is promoted per generation. "
        "Fail the accept split and the decision is rejected. Pass it, then fail the canary, "
        "and the decision is rolled back."
    )


def _pct_compact(value: float) -> str:
    percent = value * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"{percent:.0f}%"
    return f"{percent:.2f}%"


def _cycle_phrase(accepted: int) -> str:
    noun = "cycle" if accepted == 1 else "cycles"
    return f"{accepted} accepted {noun}"


def _arm_metric(arm: object, name: str) -> float | None:
    return _float(_mapping(_mapping(arm).get("metrics")).get(name))


def _scored(metrics: object) -> dict[str, float] | None:
    data = _mapping(metrics)
    if _float(data.get("mean_recovery_score")) is None:
        return None
    scored: dict[str, float] = {}
    for key, value in data.items():
        number = _float(value)
        if number is not None:
            scored[str(key)] = number
    return scored


def _n_scored(metrics: dict[str, float]) -> str:
    count = metrics.get("n_scored")
    if count is None:
        return ""
    return f"{int(count)} scored"


def _count(changes: list[dict[str, Any]], decision: str) -> int:
    return sum(1 for row in changes if row.get("decision") == decision)


def _generation_count(changes: list[dict[str, Any]]) -> int:
    return len(_grouped(changes))


def _grouped(changes: list[dict[str, Any]]) -> list[tuple[int, list[dict[str, Any]]]]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in changes:
        generation = row.get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int):
            continue
        groups.setdefault(generation, []).append(row)
    return [(generation, groups[generation]) for generation in sorted(groups)]


def _mapping(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _rows(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int(value: object) -> int | None:
    number = _float(value)
    if number is None:
        return None
    return int(number)


_CSS = """
:root {
  --paper: #f3efe6;
  --card: #fffdf8;
  --ink: #1c1915;
  --muted: #5c564c;
  --line: #e0d8cb;
  --green: #0f6e56;
  --rust: #9a3412;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "Iowan Old Style", Palatino, "Palatino Linotype", Georgia, serif;
  line-height: 1.45;
}
main { max-width: 1080px; margin: 0 auto; padding: 36px 22px 72px; }
h1 {
  font-size: 2.4rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  margin: 0;
}
h2 { font-size: 1.35rem; font-weight: 600; margin: 28px 0 8px; }
h3 { font-size: 1.05rem; font-weight: 600; margin: 8px 0 4px; }
.kicker {
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.75rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 6px;
}
.lede, .note { color: var(--muted); }
.lede { max-width: 66ch; }
.note { font-size: 0.92rem; }
.meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
.meta span {
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.78rem;
  border: 1px solid var(--line);
  background: var(--card);
  border-radius: 999px;
  padding: 4px 10px;
}
.banner {
  background: #fff6ee;
  border: 1px solid #f0d2c2;
  border-left: 4px solid #c2410c;
  border-radius: 12px;
  padding: 14px 16px;
  margin: 18px 0 8px;
}
.banner-title { font-weight: 650; color: var(--rust); margin: 0 0 6px; }
.banner p { margin: 0; }
a { color: var(--green); }
.banner a { color: var(--rust); }
.summary {
  display: grid;
  grid-template-columns: 1.25fr 0.9fr;
  gap: 16px;
  align-items: start;
}
.panel {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 8px 16px 12px;
}
svg { width: 100%; height: auto; display: block; }
svg text { font-family: ui-sans-serif, system-ui, sans-serif; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 16px; font-size: 0.95rem; }
th, td {
  text-align: left;
  padding: 7px 8px;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
th {
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.72rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--muted);
  font-weight: 600;
}
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.gen { margin-top: 1.5rem; }
article.card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 14px 18px 6px;
  margin: 12px 0;
}
.card-h { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.cid { font-size: 1.25rem; font-weight: 600; margin: 0; }
.meta-line {
  color: var(--muted);
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.82rem;
  margin-top: 4px;
}
.rel { font-variant-numeric: tabular-nums; font-weight: 600; }
.split {
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.75rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 14px 0 4px;
}
.pill {
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  white-space: nowrap;
}
.pill.accepted { background: #e5f4ef; color: #0f6e56; }
.pill.rejected { background: #f8ebe3; color: #9a3412; }
.pill.rolled_back { background: #f8f1e3; color: #8a5a12; }
.pill.other { background: #eeeae2; color: #5c564c; }
ul.reasons { list-style: none; padding: 0; margin: 0 0 8px; }
ul.reasons li { margin: 0 0 8px; }
ul.reasons code {
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 0.86rem;
  background: #f6f1e7;
  padding: 1px 6px;
  border-radius: 6px;
}
ul.reasons span { display: block; color: var(--muted); font-size: 0.92rem; }
footer { margin-top: 12px; color: var(--muted); font-size: 0.88rem; }
@media (max-width: 800px) {
  .summary { grid-template-columns: 1fr; }
  h1 { font-size: 2rem; }
  main { padding: 24px 14px 48px; }
}
"""


if __name__ == "__main__":
    raise SystemExit(main())

"""Self-contained HTML audit dashboard generator (inline CSS/SVG/JS, zero CDN).

Invariant: Escapes all untrusted transcript text against HTML/script injection while
rendering KPI cards, per-rule and per-agent_version Wilson intervals, CUSUM drift
curves, per-event latency histogram, and expandable flagged-call evidence drill-downs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import html
from pathlib import Path

from voice_audit.drift import DailyRatePoint, DriftAlarm
from voice_audit.estimator import MissRateEstimate, WilsonInterval, wilson_interval
from voice_audit.models import Event, Violation
from voice_audit.policy import Policy


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Summary percentiles and histogram buckets for per-event latencies in microseconds."""

    count: int
    p50_us: float
    p95_us: float
    p99_us: float
    buckets: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class ReportData:
    """All pre-computed metrics and samples rendered into out/report.html."""

    title: str
    total_calls: int
    total_events: int
    flagged_calls: int
    total_violations: int
    escalated_calls: int
    human_review_calls: int
    elapsed_seconds: float
    events_per_sec: float
    miss_rate: MissRateEstimate
    rule_rates: tuple[tuple[str, int, WilsonInterval], ...]
    version_rates: tuple[tuple[str, int, WilsonInterval], ...]
    daily_points: tuple[DailyRatePoint, ...]
    drift_alarms: tuple[DriftAlarm, ...]
    latency: LatencySummary
    flagged_samples: tuple[tuple[Violation, tuple[Event, ...]], ...]


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def compute_latency_summary(latencies_ns: Sequence[int]) -> LatencySummary:
    """Compute p50/p95/p99 and fixed microsecond histogram buckets from nanosecond timings."""
    if not latencies_ns:
        return LatencySummary(count=0, p50_us=0.0, p95_us=0.0, p99_us=0.0, buckets=())
    sorted_us = sorted(ns / 1000.0 for ns in latencies_ns)
    n = len(sorted_us)

    def pct(q: float) -> float:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return sorted_us[idx]

    edges = [
        ("0-25 us", 0.0, 25.0),
        ("25-50 us", 25.0, 50.0),
        ("50-100 us", 50.0, 100.0),
        ("100-250 us", 100.0, 250.0),
        ("250-500 us", 250.0, 500.0),
        ("500-1000 us", 500.0, 1000.0),
        (">1000 us", 1000.0, float("inf")),
    ]
    counts = [0] * len(edges)
    for val in sorted_us:
        for idx, (_lbl, lo, hi) in enumerate(edges):
            if lo <= val < hi:
                counts[idx] += 1
                break
    buckets = tuple((edges[i][0], counts[i]) for i in range(len(edges)))
    return LatencySummary(
        count=n,
        p50_us=pct(0.50),
        p95_us=pct(0.95),
        p99_us=pct(0.99),
        buckets=buckets,
    )


def _svg_bar_chart(
    rows: Sequence[tuple[str, float, float, float]],
    *,
    title: str,
    color: str = "#2563eb",
) -> str:
    """Render an inline SVG horizontal bar chart with 95% Wilson error bars."""
    if not rows:
        return "<p class='muted'>No data available.</p>"
    width = 620
    row_h = 28
    left_pad = 220
    right_pad = 75
    plot_w = width - left_pad - right_pad
    height = 36 + len(rows) * row_h
    max_val = max(max(hi for _, _, _, hi in rows), 0.01)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="{_esc(title)}">',
    ]
    for idx, (label, point, low, high) in enumerate(rows):
        y = 18 + idx * row_h
        bar_w = (point / max_val) * plot_w
        x_lo = left_pad + (low / max_val) * plot_w
        x_hi = left_pad + (high / max_val) * plot_w
        short_lbl = label if len(label) <= 30 else label[:27] + "..."
        parts.append(
            f'<text x="{left_pad - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="#cbd5e1">{_esc(short_lbl)}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 3}" width="{max(1.0, bar_w):.1f}" height="14" rx="3" fill="{color}" opacity="0.85"/>'
        )
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{y + 10}" x2="{x_hi:.1f}" y2="{y + 10}" stroke="#f8fafc" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{left_pad + plot_w + 6}" y="{y + 13}" font-size="11" fill="#94a3b8">{point * 100:.2f}%</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_drift_chart(
    daily_points: Sequence[DailyRatePoint],
    alarms: Sequence[DriftAlarm],
) -> str:
    """Render inline SVG daily violation-rate trend lines per agent_version."""
    if not daily_points:
        return "<p class='muted'>No daily drift points recorded.</p>"

    by_ver: dict[str, list[DailyRatePoint]] = defaultdict(list)
    all_days = sorted({p.day for p in daily_points})
    for pt in daily_points:
        by_ver[pt.agent_version].append(pt)
    day_idx = {d: i for i, d in enumerate(all_days)}

    width = 620
    height = 220
    pad_l, pad_r, pad_t, pad_b = 50, 20, 20, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_rate = max(max(p.violation_rate for p in daily_points), 0.05)

    palette = ["#38bdf8", "#f97316", "#a855f7", "#22c55e"]
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="CUSUM Drift Chart">',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#475569"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569"/>',
    ]

    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 4}" text-anchor="end" font-size="10" fill="#94a3b8">{max_rate * frac * 100:.1f}%</text>'
        )

    n_days = max(1, len(all_days) - 1)
    alarm_keys = {(a.agent_version, a.day) for a in alarms}

    for v_idx, version in enumerate(sorted(by_ver)):
        col = palette[v_idx % len(palette)]
        pts = sorted(by_ver[version], key=lambda p: p.day)
        coords = []
        for p in pts:
            x = pad_l + (day_idx[p.day] / n_days) * plot_w
            y = pad_t + plot_h * (1.0 - p.violation_rate / max_rate)
            coords.append((x, y, p))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
        parts.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{poly}"/>'
        )
        for x, y, p in coords:
            if (p.agent_version, p.day) in alarm_keys:
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.5"/>'
                )
            else:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{col}"/>')
        lx = pad_l + v_idx * 130
        parts.append(
            f'<rect x="{lx}" y="{height - 16}" width="10" height="10" fill="{col}" rx="2"/>'
            f'<text x="{lx + 14}" y="{height - 7}" font-size="11" fill="#cbd5e1">v{_esc(version)}</text>'
        )

    parts.append(
        f'<circle cx="{pad_l + 320}" cy="{height - 11}" r="4" fill="#ef4444"/>'
        f'<text x="{pad_l + 330}" y="{height - 7}" font-size="11" fill="#fca5a5">CUSUM alarm</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_latency_histogram(latency: LatencySummary) -> str:
    if not latency.buckets:
        return "<p class='muted'>No latency samples.</p>"
    width = 620
    height = 200
    pad_l, pad_r, pad_t, pad_b = 45, 20, 18, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_cnt = max(max(c for _, c in latency.buckets), 1)
    bar_slot = plot_w / len(latency.buckets)
    bar_w = bar_slot * 0.68

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" aria-label="Per-Event Latency Histogram">',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#475569"/>',
    ]
    for idx, (lbl, cnt) in enumerate(latency.buckets):
        x = pad_l + idx * bar_slot + (bar_slot - bar_w) / 2
        h = (cnt / max_cnt) * plot_h
        y = pad_t + plot_h - h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(1.0, h):.1f}" fill="#10b981" rx="2"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{max(12.0, y - 4):.1f}" text-anchor="middle" font-size="10" fill="#cbd5e1">{cnt}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" font-size="10" fill="#94a3b8">{_esc(lbl)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def build_report_data(
    *,
    title: str,
    policy: Policy,
    events: Sequence[Event],
    violations: Sequence[Violation],
    escalated_calls: int,
    human_review_calls: int,
    elapsed_seconds: float,
    miss_rate: MissRateEstimate,
    daily_points: Sequence[DailyRatePoint],
    drift_alarms: Sequence[DriftAlarm],
    latencies_ns: Sequence[int],
    max_drilldown: int = 25,
) -> ReportData:
    """Aggregate raw audit outputs into ReportData for HTML rendering."""
    events_by_call: dict[str, list[Event]] = defaultdict(list)
    version_by_call: dict[str, str] = {}
    for ev in events:
        events_by_call[ev.call_id].append(ev)
        if ev.call_id not in version_by_call:
            version_by_call[ev.call_id] = str(ev.meta.get("agent_version", "unknown"))

    total_calls = len(events_by_call)
    flagged_call_ids = {v.call_id for v in violations}

    # Per-rule call violation rate + 95% Wilson CI
    calls_per_rule: dict[str, set[str]] = {r.id: set() for r in policy.rules}
    for v in violations:
        calls_per_rule.setdefault(v.rule_id, set()).add(v.call_id)
    rule_rows = []
    for r in policy.rules:
        cnt = len(calls_per_rule.get(r.id, set()))
        ci = wilson_interval(cnt, total_calls)
        rule_rows.append((r.id, cnt, ci))

    # Per-agent_version call violation rate + 95% Wilson CI
    calls_per_ver: dict[str, int] = defaultdict(int)
    viol_per_ver: dict[str, int] = defaultdict(int)
    for cid, ver in version_by_call.items():
        calls_per_ver[ver] += 1
        if cid in flagged_call_ids:
            viol_per_ver[ver] += 1
    ver_rows = [
        (ver, viol_per_ver[ver], wilson_interval(viol_per_ver[ver], calls_per_ver[ver]))
        for ver in sorted(calls_per_ver)
    ]

    # Sample up to max_drilldown flagged calls covering diverse rule types.
    samples: list[tuple[Violation, tuple[Event, ...]]] = []
    seen_calls_for_rule: set[tuple[str, str]] = set()
    for v in violations:
        key = (v.rule_id, v.call_id)
        if key in seen_calls_for_rule:
            continue
        seen_calls_for_rule.add(key)
        call_evs = tuple(sorted(events_by_call.get(v.call_id, ()), key=lambda e: e.seq))
        samples.append((v, call_evs))
        if len(samples) >= max_drilldown:
            break

    ev_per_sec = (len(events) / elapsed_seconds) if elapsed_seconds > 0 else 0.0
    return ReportData(
        title=title,
        total_calls=total_calls,
        total_events=len(events),
        flagged_calls=len(flagged_call_ids),
        total_violations=len(violations),
        escalated_calls=escalated_calls,
        human_review_calls=human_review_calls,
        elapsed_seconds=elapsed_seconds,
        events_per_sec=ev_per_sec,
        miss_rate=miss_rate,
        rule_rates=tuple(rule_rows),
        version_rates=tuple(ver_rows),
        daily_points=tuple(daily_points),
        drift_alarms=tuple(drift_alarms),
        latency=compute_latency_summary(latencies_ns),
        flagged_samples=tuple(samples),
    )


def render_report_html(data: ReportData) -> str:
    """Render a completely self-contained HTML5 report (no external assets/CDNs)."""
    rule_chart = _svg_bar_chart(
        [(rid, ci.point, ci.low, ci.high) for rid, _c, ci in data.rule_rates],
        title="Violation rate by rule",
        color="#3b82f6",
    )
    ver_chart = _svg_bar_chart(
        [(f"v{ver}", ci.point, ci.low, ci.high) for ver, _c, ci in data.version_rates],
        title="Violation rate by agent_version",
        color="#f59e0b",
    )
    drift_chart = _svg_drift_chart(data.daily_points, data.drift_alarms)
    latency_chart = _svg_latency_histogram(data.latency)

    rule_table_rows = "\n".join(
        f"<tr><td><code>{_esc(rid)}</code></td><td>{cnt}</td>"
        f"<td>{ci.point * 100:.2f}%</td>"
        f"<td>[{ci.low * 100:.2f}%, {ci.high * 100:.2f}%]</td></tr>"
        for rid, cnt, ci in data.rule_rates
    )
    ver_table_rows = "\n".join(
        f"<tr><td><code>v{_esc(ver)}</code></td><td>{cnt}</td><td>{ci.total}</td>"
        f"<td>{ci.point * 100:.2f}%</td>"
        f"<td>[{ci.low * 100:.2f}%, {ci.high * 100:.2f}%]</td></tr>"
        for ver, cnt, ci in data.version_rates
    )

    unique_rules = sorted({v.rule_id for v, _ in data.flagged_samples})
    filter_opts = "\n".join(
        f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in unique_rules
    )

    drilldown_cards: list[str] = []
    for v, evs in data.flagged_samples:
        ver = str(evs[0].meta.get("agent_version", "unknown")) if evs else "unknown"
        span = v.evidence_span
        turn_rows = []
        for ev in evs:
            in_span = span.seq_start <= ev.seq <= span.seq_end
            cls = "turn evidence-turn" if in_span else "turn"
            badge = '<span class="badge">EVIDENCE</span> ' if in_span else ""
            turn_rows.append(
                f'<div class="{cls}">'
                f'<span class="seq">seq={ev.seq}</span> '
                f'<span class="spk">{_esc(ev.speaker)}</span>: '
                f'{badge}<span>{_esc(ev.text)}</span>'
                f"</div>"
            )
        turns_html = "\n".join(turn_rows)
        drilldown_cards.append(
            f'<details class="drill-card" data-rule="{_esc(v.rule_id)}">'
            f"<summary>"
            f'<span class="sev sev-{_esc(v.severity)}">{_esc(v.severity.upper())}</span> '
            f'<code>{_esc(v.call_id)}</code> &middot; '
            f'<code>{_esc(v.rule_id)}</code> &middot; '
            f'v{_esc(ver)} &middot; span=[{span.seq_start}..{span.seq_end}]'
            f"</summary>"
            f'<div class="drill-meta">'
            f'<div><strong>Violation ID:</strong> <code>{_esc(v.violation_id)}</code></div>'
            f'<div><strong>Message:</strong> {_esc(v.message)}</div>'
            f"</div>"
            f'<div class="turns">{turns_html}</div>'
            f"</details>"
        )
    drilldowns_html = "\n".join(drilldown_cards) if drilldown_cards else "<p class='muted'>No flagged calls in sample.</p>"

    mr = data.miss_rate
    mr_ci = mr.unflagged_miss_rate
    alarm_banner = (
        f'<div class="alert">CUSUM Drift Alarms ({len(data.drift_alarms)}): '
        + ", ".join(
            f"v{_esc(a.agent_version)} on {_esc(a.day)} (rate={a.violation_rate*100:.2f}%, S={a.cusum_score:.3f})"
            for a in data.drift_alarms[:4]
        )
        + "</div>"
        if data.drift_alarms
        else '<div class="ok-banner">No CUSUM drift alarms triggered.</div>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(data.title)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; line-height:1.45; }}
  h1,h2 {{ margin:0 0 12px 0; font-weight:600; }}
  h1 {{ font-size:1.5rem; }}
  h2 {{ font-size:1.1rem; color:#e2e8f0; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  .subtitle {{ color:var(--muted); margin-bottom:20px; font-size:0.9rem; }}
  .grid-kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px; }}
  .kpi .lbl {{ font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .kpi .val {{ font-size:1.35rem; font-weight:700; margin-top:4px; color:var(--accent); }}
  .kpi .sub {{ font-size:0.78rem; color:#cbd5e1; margin-top:4px; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:16px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.85rem; margin-top:10px; }}
  th,td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#0b1220; padding:1px 5px; border-radius:4px; font-size:0.82rem; color:#93c5fd; }}
  .alert {{ background:#450a0a; border:1px solid #dc2626; color:#fecaca; padding:10px 14px; border-radius:6px; margin-bottom:16px; font-size:0.88rem; }}
  .ok-banner {{ background:#052e16; border:1px solid #16a34a; color:#bbf7d0; padding:10px 14px; border-radius:6px; margin-bottom:16px; font-size:0.88rem; }}
  .drill-card {{ background:#0b1220; border:1px solid var(--border); border-radius:6px; padding:10px 12px; margin-bottom:8px; }}
  .drill-card summary {{ cursor:pointer; font-size:0.9rem; }}
  .drill-meta {{ margin:8px 0; font-size:0.82rem; color:#cbd5e1; }}
  .turns {{ border-top:1px solid var(--border); padding-top:8px; }}
  .turn {{ padding:4px 8px; font-size:0.84rem; border-radius:4px; margin-bottom:3px; }}
  .evidence-turn {{ background:#3f1d2b; border-left:3px solid #f43f5e; }}
  .seq {{ color:var(--muted); font-family:monospace; }}
  .spk {{ font-weight:600; color:#e2e8f0; }}
  .badge {{ background:#e11d48; color:#fff; font-size:0.7rem; padding:1px 5px; border-radius:3px; font-weight:700; }}
  .sev {{ padding:2px 6px; border-radius:4px; font-size:0.72rem; font-weight:700; }}
  .sev-critical {{ background:#991b1b; color:#fee2e2; }}
  .sev-high {{ background:#9a3412; color:#ffedd5; }}
  .sev-medium {{ background:#854d0e; color:#fef9c3; }}
  .sev-low {{ background:#1e3a8a; color:#dbeafe; }}
  select {{ background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:4px; padding:5px 8px; margin-bottom:10px; }}
  .muted {{ color:var(--muted); }}
</style>
</head>
<body>
  <h1>{_esc(data.title)}</h1>
  <div class="subtitle">Offline deterministic Layer A + Layer B safety &amp; invariant audit summary</div>

  <div class="grid-kpi">
    <div class="kpi"><div class="lbl">Calls Audited</div><div class="val">{data.total_calls:,}</div><div class="sub">{data.total_events:,} events ({data.events_per_sec:,.0f} ev/s)</div></div>
    <div class="kpi"><div class="lbl">Flagged Calls</div><div class="val">{data.flagged_calls:,}</div><div class="sub">{data.total_violations:,} total violations ({data.flagged_calls / max(1, data.total_calls) * 100:.2f}%)</div></div>
    <div class="kpi"><div class="lbl">Escalated to Judge</div><div class="val">{data.escalated_calls:,}</div><div class="sub">{data.human_review_calls} fail-closed human reviews</div></div>
    <div class="kpi"><div class="lbl">Unflagged Miss Rate</div><div class="val">{mr_ci.point * 100:.2f}%</div><div class="sub">95% Wilson [{mr_ci.low * 100:.2f}%, {mr_ci.high * 100:.2f}%] &middot; {mr.implied_missed_per_100k:.0f}/100k</div></div>
    <div class="kpi"><div class="lbl">Per-Event Latency</div><div class="val">{data.latency.p50_us:.1f} &micro;s</div><div class="sub">p95={data.latency.p95_us:.1f} &micro;s &middot; p99={data.latency.p99_us:.1f} &micro;s</div></div>
    <div class="kpi"><div class="lbl">Wall-Clock Runtime</div><div class="val">{data.elapsed_seconds:.2f} s</div><div class="sub">Audited sample={mr.audited_unflagged_calls} unflagged calls</div></div>
  </div>

  {alarm_banner}

  <div class="grid-2">
    <div class="panel">
      <h2>Violation Rates by Rule (95% Wilson CI)</h2>
      {rule_chart}
      <table><thead><tr><th>Rule ID</th><th>Calls</th><th>Rate</th><th>95% Wilson CI</th></tr></thead><tbody>{rule_table_rows}</tbody></table>
    </div>
    <div class="panel">
      <h2>Violation Rates by Agent Version (95% Wilson CI)</h2>
      {ver_chart}
      <table><thead><tr><th>Version</th><th>Flagged</th><th>Total</th><th>Rate</th><th>95% Wilson CI</th></tr></thead><tbody>{ver_table_rows}</tbody></table>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2>Daily Violation Rate &amp; CUSUM Drift</h2>
      {drift_chart}
    </div>
    <div class="panel">
      <h2>Per-Event Monitor Latency Distribution</h2>
      {latency_chart}
    </div>
  </div>

  <div class="panel">
    <h2>Flagged-Call Evidence Drill-Down ({len(data.flagged_samples)} shown)</h2>
    <label for="ruleFilter">Filter by rule: </label>
    <select id="ruleFilter" onchange="filterCalls(this.value)">
      <option value="">All rules</option>
      {filter_opts}
    </select>
    <div id="drilldownList">{drilldowns_html}</div>
  </div>

<script>
function filterCalls(ruleId) {{
  var cards = document.querySelectorAll('#drilldownList .drill-card');
  for (var i = 0; i < cards.length; i++) {{
    var match = !ruleId || cards[i].getAttribute('data-rule') === ruleId;
    cards[i].style.display = match ? 'block' : 'none';
  }}
}}
</script>
</body>
</html>
"""


def write_report_html(data: ReportData, output_path: str | Path) -> Path:
    """Write self-contained HTML report to output_path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report_html(data), encoding="utf-8")
    return path

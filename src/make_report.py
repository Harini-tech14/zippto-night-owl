"""Generate the submission report document (HTML + PDF via headless Edge).

Reads reports/answers.csv, reports/cfo_memo.md, reports/data_quality_report.md
and experiment_summary.json, renders a professional standalone HTML report,
then prints it to PDF using the system browser's headless mode.
"""

import html
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"


def md_to_html(text: str) -> str:
    """Minimal markdown -> HTML (headings, tables, lists, bold, code)."""
    out, in_table, in_list, table_rows = [], False, False, 0

    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    for line in text.splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            if not in_table:
                out.append("<table>"); in_table = True; table_rows = 0
            tag = "th" if table_rows == 0 else "td"
            table_rows += 1
            out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        elif in_table:
            out.append("</table>"); in_table = False
        if line.strip().startswith("#"):
            lvl = len(line) - len(line.lstrip("#"))
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<h{lvl}>{inline(line[lvl:].strip())}</h{lvl}>")
        elif line.strip().startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{inline(line.strip()[2:])}</li>")
        elif line.strip():
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<p>{inline(line)}</p>")
        else:
            if in_list:
                out.append("</ul>"); in_list = False
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; color:#1a1a2e; font-size: 10.5pt; line-height:1.5; }
h1 { color:#0f3460; font-size:20pt; border-bottom:3px solid #7b2cbf; padding-bottom:6px; }
h2 { color:#0f3460; font-size:14pt; margin-top:22px; border-bottom:1px solid #ddd; padding-bottom:4px;}
h3 { color:#533483; font-size:11.5pt; }
table { border-collapse: collapse; width:100%; margin:10px 0; font-size:9pt; }
th { background:#0f3460; color:#fff; padding:6px 8px; text-align:left; }
td { border:1px solid #ccc; padding:5px 8px; vertical-align:top; }
tr:nth-child(even) td { background:#f6f4fb; }
code { background:#eee; padding:1px 4px; border-radius:3px; font-size:8.5pt; }
.hero { background:linear-gradient(135deg,#0f3460,#7b2cbf); color:#fff; padding:22px 26px; border-radius:10px; margin-bottom:20px;}
.hero h1 { color:#fff; border:none; margin:0 0 6px; font-size:24pt;}
.hero p { margin:2px 0; opacity:.9;}
.kpi { display:inline-block; background:#f6f4fb; border-left:4px solid #7b2cbf; padding:8px 14px; margin:4px 8px 4px 0; border-radius:4px;}
.kpi b { font-size:13pt; color:#0f3460; }
ul { margin:6px 0; }
li { margin:3px 0; }
.small { color:#666; font-size:8.5pt; }
.cfo-page { page-break-before: always; page-break-after: always; }
.cfo-page h1 { font-size:17pt; }
.cfo-page h2 { font-size:12pt; margin-top:12px; }
.cfo-page p, .cfo-page li { font-size:9.5pt; line-height:1.4; }
.cfo-page td, .cfo-page th { font-size:9pt; }
"""


def main():
    answers = pd_read_csv(REP / "answers.csv")
    memo = (REP / "cfo_memo.md").read_text(encoding="utf-8")
    dq = (REP / "data_quality_report.md").read_text(encoding="utf-8")
    exp = json.loads((REP / "experiment_summary.json").read_text())
    fc = json.loads((REP / "forecast_summary.json").read_text())
    sc = json.loads((REP / "scenarios_summary.json").read_text())
    scen = pd_read_csv(REP / "scenarios.csv")

    rows = "".join(
        (f"<tr><td>{i}</td><td>{html.escape(str(r.question))}</td>"
         f"<td><b>{html.escape(str(r.answer))}</b></td>"
         f"<td class='small'>{html.escape(str(r.methodology))}</td></tr>")
        for i, r in enumerate(answers, start=1))

    g = exp["groups"]
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Zippto Night Owl — Analysis Report</title><style>{CSS}</style></head><body>
<div class="hero">
<h1>Zippto Night Owl</h1>
<p>Are late-night (00:00–04:00 IST) orders making or losing money?</p>
<p>India AI Open · Round 2 · Data Analyst (Gen AI) · 21 Dec 2026 · 340,249 raw rows → 335,647 cleaned · 316,981 delivered orders</p>
</div>

<h2>Executive summary</h2>
<div>
<span class="kpi"><b>−₹24.4</b><br>night margin / order</span>
<span class="kpi"><b>+₹94.9</b><br>day margin / order</span>
<span class="kpi"><b>16.9%</b><br>night share of orders</span>
<span class="kpi"><b>85.7%</b><br>night repeat rate</span>
<span class="kpi"><b>+14.9%</b><br>free-delivery lift (p≈2e-10)</span>
<span class="kpi"><b>MODIFY</b><br>recommended decision</span>
</div>
<p><b>Decision:</b> night delivery is margin-negative in all 4 cities (−₹7.1L since
launch), driven by the ₹2,300/store-night fixed cost — but night customers are the
most loyal segment (85.7% repeat) and the promo experiment proves demand responds.
Reprice night and fix store-night economics rather than shutting down.</p>

<h2>The 12 business questions — answers &amp; queries</h2>
<p class="small">Full SQL for every question: <code>sql/business_questions.sql</code>.
Executed on cleaned parquet via DuckDB (<code>src/analysis.py</code>).</p>
<table><tr><th>#</th><th>Question</th><th>Answer</th><th>Methodology</th></tr>{rows}</table>

<div class="cfo-page">
<h2>CFO memo</h2>
{md_to_html(memo)}
</div>

<h2>Experiment readout</h2>
<table>
<tr><th>Group</th><th>Assigned users</th><th>Converted</th><th>Night orders/user</th><th>Orders/ordering user</th><th>AOV (₹)</th><th>Margin/order (₹)</th><th>Margin/user (₹)</th></tr>
<tr><td>free_delivery</td><td>{g['free_delivery']['assigned_users']:,}</td><td>{g['free_delivery']['conversion_pct']}%</td><td><b>{g['free_delivery']['night_orders_per_user']}</b></td><td>{g['free_delivery']['orders_per_ordering_user']}</td><td>{g['free_delivery']['aov']:,.0f}</td><td>{g['free_delivery']['margin_per_order']}</td><td>{g['free_delivery']['margin_per_user']}</td></tr>
<tr><td>control</td><td>{g['control']['assigned_users']:,}</td><td>{g['control']['conversion_pct']}%</td><td><b>{g['control']['night_orders_per_user']}</b></td><td>{g['control']['orders_per_ordering_user']}</td><td>{g['control']['aov']:,.0f}</td><td>{g['control']['margin_per_order']}</td><td>{g['control']['margin_per_user']}</td></tr>
</table>
<p>Lift in night orders per user: <b>+14.85%</b>, 95% CI [+10.3%, +19.4%]
(Welch t=6.39, p≈1.7e-10; Poisson rate-ratio CI [1.12, 1.18]).
Conversion is identical (~89.5% both arms) — the waiver shifts <i>when</i> existing
customers order. Margin per user is significantly <b>lower</b> in treatment
(₹302 vs ₹316, p≈4e-6).</p>
<p><b>Randomisation balance:</b> pre-launch orders/user 3.41 (control) vs 3.41
(free_delivery); pre-launch GMV/user ₹1,973 vs ₹1,962 — effectively identical,
confirming randomisation. City mix also balanced (~34/30/18/18% across
Bengaluru/Mumbai/Gurugram/Hyderabad in both arms).</p>
<p><b>Novelty effect — now formally tested:</b> the weekly lift declines by
{exp['novelty_test']['slope_per_week']} orders/user/week
(p={exp['novelty_test']['p_value']:.4f}) — from +{exp['novelty_test']['lift_wk9']}
in week 9 to {exp['novelty_test']['lift_wk16']} by week 16.
{exp['novelty_test']['interpretation'].capitalize()}: the promo's demand effect
is fading, consistent with novelty rather than durable habit formation.</p>

<h2>Four-week night-demand forecast</h2>
<p>Additive damped Holt-Winters exponential smoothing (weekly seasonality,
SSE-minimised) on 56 days of night orders since launch.</p>
<table><tr><th>Metric</th><th>Value</th></tr>
<tr><td>History</td><td>{fc['history_days']} days · {fc['history_total_night_orders']:,} night orders</td></tr>
<tr><td>Forecast (next 28 days)</td><td><b>{fc['forecast_4w_total']:,.0f} night orders</b> (~{fc['forecast_4w_daily_mean']:.0f}/day)</td></tr>
<tr><td>vs last 28 days</td><td>{fc['vs_last28d_pct']:+.1f}%</td></tr>
<tr><td>95% PI (total)</td><td>{fc['pi95_total_lower']:,.0f} – {fc['pi95_total_upper']:,.0f}</td></tr>
</table>
<p class="small">{fc['caveat']}</p>

<h2>Night-fee scenarios</h2>
<p>If every night order paid a flat delivery fee of X (current mean fee ₹{sc['mean_current_delivery_fee']:.2f};
breakeven flat fee ≈ <b>₹{sc['breakeven_flat_fee_inr']:.0f}</b>):</p>
<table><tr><th>Flat night fee (₹)</th><th>Margin / order (₹)</th><th>Total margin (₹)</th><th>vs current (₹)</th></tr>
{''.join(f"<tr><td>{getattr(r,'night_delivery_fee_inr')}</td><td>{getattr(r,'margin_per_order')}</td><td>{float(getattr(r,'total_margin')):,.0f}</td><td>{float(getattr(r,'vs_current_total')):+,.0f}</td></tr>" for r in scen)}
</table>
<p class="small">{sc['note']}</p>

<h2>Data quality summary</h2>
{md_to_html(dq)}

<p class="small">Generated by <code>src/make_report.py</code> · Dashboard:
<code>dashboard/app.py</code> (Streamlit) · All figures reproducible from
<code>data/processed/</code>.</p>
</body></html>"""

    html_path = REP / "night_owl_report.html"
    html_path.write_text(doc, encoding="utf-8")
    print("wrote", html_path)

    pdf_path = REP / "night_owl_report.pdf"
    edge = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not Path(edge).exists():
        edge = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    if Path(edge).exists():
        subprocess.run([edge, "--headless", "--disable-gpu",
                        f"--print-to-pdf={pdf_path}", str(html_path)],
                       check=False, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("wrote", pdf_path if pdf_path.exists() else "(pdf failed)")
    else:
        print("Edge not found - HTML only")


def pd_read_csv(p):
    import csv
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    class R:  # tiny attribute-access wrapper
        pass
    out = []
    for r in rows:
        o = R()
        for k, v in r.items():
            setattr(o, k, v)
        out.append(o)
    return out


if __name__ == "__main__":
    main()

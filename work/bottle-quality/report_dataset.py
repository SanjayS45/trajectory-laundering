"""Summarize the saved full-session wrist-position decisions and task candidates."""
import argparse
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

GROUPS = {
    "kept": "All positions kept", "repair": "Interpolation only",
    "review": "Contains withheld positions", "both": "Interpolation and withheld positions",
    "unusable": "All positions withheld", "pending": "Pending", "error": "Input error",
}


def grade(row):
    if row["filter_status"] != "filtered":
        return GROUPS[row["filter_status"]]
    n, fix, review = (int(row[k]) for k in ("kept", "interpolated", "withheld_for_review"))
    if not (n + fix):
        return GROUPS["unusable"]
    if fix:
        return GROUPS["both" if review else "repair"]
    return GROUPS["review" if review else "kept"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args()
    p = args.cohort
    with (p/"cohort.csv").open() as src:
        rows = list(csv.DictReader(src))
    done = [r for r in rows if r["filter_status"] == "filtered"]
    for r in rows:
        r["session_quality"] = grade(r)
    summary = dict(recordings=len(rows), filtered=len(done),
                   input_errors=sum(r["filter_status"] == "error" for r in rows),
                   hours_between_first_and_last_pose=sum(float(r["duration_s"]) for r in done)/3600,
                   hand_samples={k:sum(int(r[k]) for r in done) for k in ("kept","interpolated","withheld_for_review")},
                   session_quality=dict(Counter(r["session_quality"] for r in rows)),
                   task_candidates=dict(Counter(r["task_hint"] for r in done)),
                   evidence_source=dict(Counter(r["task_evidence"] for r in done)),
                   sessions_with_joined_sensor_timeline=sum(r["timeline_exported"]=="True" for r in done))
    dest = p/"per-recording.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)
    (p/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    tables=[]
    for r in rows:
        name=escape(r["session"])
        raw=f'<a href="{name}/audit.json">{name}</a>' if r["filter_status"]=="filtered" else name
        cells=[raw, escape(r["task_hint"].replace("_"," ")),escape(r["session_quality"]),
               f'{float(r["duration_s"]):.1f}' if r["duration_s"] else "",
               *(f'{int(r[k]):,}' if r[k] else "" for k in ("kept","interpolated","withheld_for_review"))]
        tables.append("<tr>"+"".join(f"<td>{x}</td>" for x in cells)+"</tr>")
    totals=summary["hand_samples"]
    header=["Recording","Spoken task hint","Position decisions","Seconds","Kept","Interpolated","Withheld"]
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>UMI recording filter results</title>
<style>body{{font:16px system-ui,sans-serif;color:#142c38;margin:32px auto;padding:0 18px;max-width:1200px}}h1{{font-size:30px}}p{{max-width:850px;line-height:1.5}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9rem}}th,td{{padding:7px 10px;border-bottom:1px solid #dae1e4;text-align:left}}th{{background:#eaf2f4;position:sticky;top:0}}input{{font:inherit;margin:12px 0;padding:8px;width:min(90%,450px)}}a{{color:#174e72}}.wrap{{overflow:auto;max-height:65vh}}</style>
<h1>UMI recording filter results</h1><p><strong>{len(done):,} of {len(rows):,} recordings filtered.</strong> The completed recordings span {summary["hours_between_first_and_last_pose"]:.2f} hours from first to last pose. Across both hands, {totals["kept"]:,} positions were kept, {totals["interpolated"]:,} were interpolated, and {totals["withheld_for_review"]:,} were withheld.</p>
<p>Task hints come from speech. Unknown tasks still receive the full motion filter. A recording can contain both usable and withheld motion. Each recording links to its event timestamps and reasons.</p>
<p><a href="per-recording.csv">Download per-recording results</a></p>
<label>Find a recording, task hint, or decision<br><input id="q" type="search"></label>
<div class="wrap"><table><thead><tr>{''.join('<th>'+h+'</th>' for h in header)}</tr></thead><tbody>{''.join(tables)}</tbody></table></div>
<script>const rows=document.querySelectorAll('tbody tr');document.querySelector('#q').addEventListener('input',e=>{{const query=e.target.value.toLowerCase().trim();for(const r of rows)r.hidden=!r.textContent.toLowerCase().includes(query)}});</script></html>"""
    tmp=p/"report.partial"
    tmp.write_text(page)
    tmp.replace(p/"report.html")


if __name__=="__main__":
    main()

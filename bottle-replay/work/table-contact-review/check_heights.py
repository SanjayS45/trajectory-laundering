"""Compare full physical replays of one command file at different simulated fixture heights."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
base = root / 'outputs/Recorded cap alignment/late-mid'
folder = root / 'outputs/Table height sensitivity'
reference = (base / 'sim-commands.csv').read_bytes()
digest = hashlib.sha256(reference).hexdigest()
reports = []
for run in [base, *sorted(folder.glob('offset-minus-*'), key=lambda p: int(p.name.rsplit('-',1)[1]))]:
    assert (run/'sim-commands.csv').read_bytes() == reference, f'Commands differ in {run}'
    report = json.loads((run/'feasibility.json').read_text())
    fixture = json.loads((run/'run-fixture.json').read_text())
    assert fixture == json.loads((base/'run-fixture.json').read_text()), f'Different fixture in {run}'
    with (run/'frame-review.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows) == report['frames'] == 1777
    touch = [float(r['recording_time_s']) for r in rows if 'right tool / table' in r['contacts_since_prior_waypoint']]
    at_drop = [t for t in touch if 24<=t<=27.5]
    assert len(touch)==report['contact_sample_counts'].get('right tool / table',0)
    reports.append(dict(lower_than_shown_mm=-report['fixture_height_offset_mm']-5,
        right_tool_table_intervals_at_descent=len(at_drop),
        first_descent_contact_s=min(at_drop,default=None),last_descent_contact_s=max(at_drop,default=None),
        right_tool_table_intervals_entire_recording=len(touch),
        flagged_waypoints=report['frames']-report['frames_passing_motion_screen'],
        cap_released=report['cap_release_recording_s'] is not None,
        bottle_crosses_45_deg_s=report['first_tip_over_45_recording_s'],command_sha256=digest))
with (folder/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=reports[0],lineterminator='\n');w.writeheader();w.writerows(reports)
for r in reports:
    print({k:v for k,v in r.items() if k!='command_sha256'})

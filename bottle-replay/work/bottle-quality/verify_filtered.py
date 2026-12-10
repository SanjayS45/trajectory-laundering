"""Audit action counts and withheld/kept semantics in every completed pose export."""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("cohort", type=Path)
p.add_argument("--out",required=True,type=Path)
args=p.parse_args()
with (args.cohort/"cohort.csv").open() as f:
    rows=list(csv.DictReader(f))
out=[]
for result in rows:
    name=result["session"]
    if result["filter_status"]!="filtered":
        out.append((name,result["filter_status"],0,result.get("error","")))
        continue
    session=args.cohort/name
    counts=Counter()
    try:
        last={"left":-1,"right":-1}
        with (session/"poses.csv").open() as src:
            for r in csv.DictReader(src):
                hand=r["hand"]
                stamp=int(r["log_time_ns"])
                if stamp<=last[hand]:
                    raise ValueError(f"Non-increasing {hand} time {stamp}")
                last[hand]=stamp
                action=r["filter_action"]
                counts[hand,action]+=1
                clean=[r[f"candidate_{a}_m"] for a in "xyz"]
                if action=="withheld_for_review":
                    if any(clean): raise ValueError(f"Retained estimate at withheld sample {stamp}")
                elif action in ("kept","interpolated"):
                    if not all(math.isfinite(float(v)) for v in clean):
                        raise ValueError(f"Nonfinite accepted sample {stamp}")
                    if action=="kept" and clean!=[r[f"raw_{a}_m"] for a in "xyz"]:
                        raise ValueError(f"Changed kept sample {stamp}")
                else:
                    raise ValueError(f"Unrecognized action {action}")
        segments=Counter()
        with (session/"segments.csv").open() as src:
            for r in csv.DictReader(src):
                segments[r["hand"],r["filter_action"]]+=int(r["samples"])
        if segments!=counts: raise ValueError("Segmentation disagrees with pose decisions")
        audit=json.loads((session/"audit.json").read_text())
        if sum(counts.values())!=2*audit["paired_timestamps"]:raise ValueError("Wrong number of poses")
        for label in ("kept","interpolated","withheld_for_review"):
            if sum(counts[h,label] for h in last)!=int(result[label]):
                raise ValueError("Summary count differs for " + label)
        out.append((name,"verified",sum(counts.values()),""))
    except Exception as exc:
        out.append((name,"failed",sum(counts.values()),str(exc)))
args.out.parent.mkdir(parents=True,exist_ok=True)
tmp=args.out.with_suffix(".tmp")
with tmp.open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["session","check","hand_samples","detail"]);w.writerows(out)
tmp.replace(args.out)
print(dict(Counter(r[1] for r in out)),flush=True)
sys.exit(any(r[1]=="failed" for r in out))

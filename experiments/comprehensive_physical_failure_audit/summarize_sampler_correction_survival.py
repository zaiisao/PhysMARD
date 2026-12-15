#!/usr/bin/env python3
"""Source-cluster summaries for the frozen sampler-correction screen."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=("terminal_speed_delta_mps", "terminal_root_travel_delta_m",
         "terminal_swing_speed_delta_mps", "terminal_pose_amplitude_delta_m",
         "terminal_penetration_depth_delta_m", "geometric_near_ground_terminal_delta_mps",
         "geometric_near_ground_left_interval_terminal_delta_mps",
         "geometric_near_ground_right_interval_terminal_delta_mps")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026121620)
    a=ap.parse_args(); rng=np.random.default_rng(a.seed)
    rows=list(csv.DictReader((a.input/"per_case.csv").open()))
    for r in rows:
        for k in (m for m in METRICS+("immediate_speed_reduction_fraction",) if m in r): r[k]=float(r[k])
        r["mar_stage"]=int(r["mar_stage"]);r["accepted"]=r["accepted"]=="True"
    groups={"all":rows}
    for key in ("mar_stage","category"):
        vals=sorted({r[key] for r in rows})
        for v in vals: groups[f"{key}={v}"]=[r for r in rows if r[key]==v]
    summaries=[]
    for name,rr in groups.items():
        ids=sorted({r["motion_id"] for r in rr})
        rec=dict(group=name,cases=len(rr),source_motions=len(ids),accepted=sum(r["accepted"] for r in rr),
                 accepted_fraction=float(np.mean([r["accepted"] for r in rr])))
        # Average repeated seeds/stages within a source before resampling sources.
        for metric in (m for m in METRICS if m in rr[0]):
            byid=np.array([np.nanmean([r[metric] for r in rr if r["motion_id"]==mid]) for mid in ids])
            byid=byid[np.isfinite(byid)]
            if not len(byid):
                rec[metric+"_mean"]=None;rec[metric+"_source_cluster_ci95"]=[None,None]
                rec[metric+"_finite_source_motions"]=0
                continue
            bs=np.empty(a.bootstrap)
            for i in range(a.bootstrap): bs[i]=np.mean(byid[rng.integers(0,len(byid),len(byid))])
            rec[metric+"_mean"]=float(byid.mean())
            rec[metric+"_source_cluster_ci95"]=[float(x) for x in np.quantile(bs,[.025,.975])]
            rec[metric+"_finite_source_motions"]=int(len(byid))
        acc=[r for r in rr if r["accepted"]]
        rec["immediate_reduction_fraction_mean_accepted"]=float(np.mean([r["immediate_speed_reduction_fraction"] for r in acc])) if acc else None
        rec["terminal_speed_delta_mean_accepted_mps"]=float(np.mean([r["terminal_speed_delta_mps"] for r in acc])) if acc else None
        summaries.append(rec)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"summary.json").write_text(json.dumps(dict(status="complete",input=str(a.input),
      bootstrap_replicates=a.bootstrap,bootstrap_unit="motion_id; paired seeds/stages averaged within source",
      interpretation="terminal deltas are paired against native continuation from the same saved sampler state and RNG; fixed-path support speed is the selection/evaluation metric, so accepted-only results are selection-conditioned",
      groups=summaries),indent=2)+"\n")
    fields=list(summaries[0])
    with (a.output/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summaries)
    print(json.dumps(dict(status="complete",groups=len(summaries),output=str(a.output)),indent=2))

if __name__=="__main__":main()

#!/usr/bin/env python3
"""Reproduce the offline teacher-panel reanalysis using existing CSV only.
Usage: python physmard_offline_teacher_audit.py /path/to/per_motion_metrics.csv
No model, GPU, data generation, or dependencies beyond Python stdlib.
"""
import argparse,csv,json,statistics,math
from collections import defaultdict
from pathlib import Path

CAL={38,298,202,266};HOLD={45,312,189,88}
def mean(rows,k):return statistics.mean(float(r[k]) for r in rows) if rows else None
def stats(rows):
    return dict(n=len(rows),n_sources=len({r['motion_id'] for r in rows}),
        nonzero=sum(float(r['alpha'])>0 for r in rows),
        gain_over_5pct=sum(float(r['support_speed_reduction_fraction'])>.05 for r in rows),
        mean_reduction_fraction=mean(rows,'support_speed_reduction_fraction'),
        mean_speed_delta_mps=mean(rows,'support_speed_delta_mps'),mean_alpha=mean(rows,'alpha'),
        mean_root_rmse_m=mean(rows,'root_rmse_m'),mean_noncontact_rmse_m=mean(rows,'noncontact_rmse_m'))
def audit(rows):
    bycat=defaultdict(list);byplan=defaultdict(list)
    for r in rows:bycat[r['category']].append(r);byplan[r['plan']].append(r)
    cal=[r for r in rows if int(r['archive_index']) in CAL];hold=[r for r in rows if int(r['archive_index']) in HOLD]
    assert len(cal)==len(hold)==4,'Expected exact historical calibration/heldout archive indices'
    nz=[r for r in rows if float(r['alpha'])>0];no=[r for r in rows if float(r['alpha'])==0]
    return dict(all=stats(rows),calibration=stats(cal),heldout=stats(hold),nonzero=stats(nz),noop=stats(no),
       calibration_rows=[{k:r[k] for k in ('archive_index','motion_id','category','plan','alpha','support_speed_reduction_fraction')} for r in cal],
       by_category={k:stats(v) for k,v in sorted(bycat.items())},by_plan={k:stats(v) for k,v in sorted(byplan.items())},
       worsening=sum(float(r['support_speed_delta_mps'])>0 for r in rows),
       worsening_nonzero=sum(float(r['support_speed_delta_mps'])>0 for r in nz),
       worsening_over_1mmps=sum(float(r['support_speed_delta_mps'])>.001 for r in rows),
       bone_limit_exceedances=[dict(ix=int(r['archive_index']),delta_m=float(r['max_bone_change_m'])) for r in rows if float(r['max_bone_change_m'])>.01],
       max_bone_change_m=max(float(r['max_bone_change_m']) for r in rows),
       limits='Descriptive saved development outputs; repeated plans/seeds per source. Conditional nonzero subset is selected on improvement; not a generalization estimate. Earlier calibration strength is evaluated with expanded panel rescoring, not actual denoiser predictions.')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    with a.csv.open() as f:r=audit(list(csv.DictReader(f)))
    text=json.dumps(r,indent=2);print(text)
    if a.out:a.out.write_text(text+'\n')
if __name__=='__main__':main()

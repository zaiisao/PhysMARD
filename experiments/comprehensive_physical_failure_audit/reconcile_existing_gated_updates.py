#!/usr/bin/env python3
"""Extract compact P0 reversible-update outcomes from the completed gated audit."""
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/gated_likelihood_diagnostics_20261215')
OUT=ROOT/'experiments/comprehensive_physical_failure_audit/results/gated_update_reconciliation'
OUT.mkdir(parents=True,exist_ok=True)
metrics={'stick_speed','stick_acceleration','cancellation','root_travel','swing_speed',
         'relative_energy_stick','root_energy_stick','penetration_depth_mean',
         'penetration_fraction','airborne_fraction','contact_height_abs'}
rows=[]; runs=[]
for est in ('B','C'):
    folder=BASE/f'P0_{est}_s2_retry'
    data=json.loads((folder/'manifest.json').read_text())
    runs.append({'directory':str(folder),'status':data.get('status'),
                 'device':data.get('device'),'args':data.get('args'),
                 'p0_checkpoint':data.get('checkpoints',{}).get('P0'),
                 'mode':data.get('mode'),'weighting':data.get('weighting'),
                 'calibration_sources':data.get('calibration_sources'),
                 'intervention_holdout_sources':data.get('intervention_holdout_sources')})
    with (folder/'reversible_summary.csv').open() as f:
        for r in csv.DictReader(f):
            if r['evaluation'] not in ('native_mar','allmask_ddpm'): continue
            if r['objective']!='full_eq51' or r['quantity'] not in ('delta_vs_native','delta_vs_initial'): continue
            if r['metric'] not in metrics: continue
            rows.append({'estimator':est,'run_dir':folder.name,**r})
if not rows: raise RuntimeError('No matching completed reversible summaries')
keys=list(rows[0]); out=OUT/'p0_full_eq51_reversible_selected.csv'
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
manifest={'description':'Compact extraction of existing P0 B/C reversible updates; no experiments rerun.',
          'source_root':str(BASE),'source_runs':runs,'selected_rows':len(rows),
          'selection':{'evaluation':['native_mar','allmask_ddpm'],'objective':'full_eq51',
                       'quantity':['delta_vs_native','delta_vs_initial'],'metrics':sorted(metrics)},
          'output':str(out)}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'rows':len(rows),'output':str(out)},indent=2))

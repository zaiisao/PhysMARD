#!/usr/bin/env python3
"""Paired source-bootstrap contrasts for exact P3 state marginalization."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'experiments/comprehensive_physical_failure_audit/results/p3_marginal_landscape'
with (DIR/'per_motion_directional_gradients.csv').open() as f: rows=list(csv.DictReader(f))
metrics=('finite_delta','dL_at_reference_along_corruption_per_norm',
         'negative_gradient_recovery_cosine_at_corruption',
         'negative_gradient_10pct_origin_distance_reduction')
paired=defaultdict(dict)
for r in rows:
    if r['objective'] not in ('p3_measurement_nll','p3_marginal_nll'): continue
    key=(r['route'],r['condition'],r['source_id'])
    paired[key][r['objective']]=r
groups=defaultdict(list)
for (route,condition,source),d in paired.items():
    if set(d)!={'p3_measurement_nll','p3_marginal_nll'}: continue
    for m in metrics:
        a=float(d['p3_marginal_nll'][m]); b=float(d['p3_measurement_nll'][m])
        groups[(route,condition,m)].append((source,a-b))
rng=np.random.default_rng(51902); out=[]
for (route,condition,metric),pairs in sorted(groups.items()):
    x=np.asarray([v for _,v in pairs]); n=len(x)
    boot=x[rng.integers(0,n,(10000,n))].mean(1)
    out.append({'route':route,'condition':condition,'metric':'marginal_minus_fixed_posterior_'+metric,
                'n_sources':n,'mean':float(x.mean()),'median':float(np.median(x)),
                'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975)),
                'positive_fraction':float((x>0).mean()),'negative_fraction':float((x<0).mean())})
with (DIR/'paired_state_marginal_contrasts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(f'{len(out)} paired contrasts written under {DIR}')

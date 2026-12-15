#!/usr/bin/env python3
"""Paired source-bootstrap summary for the fixed-posterior loss landscape."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np

def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results/gt_directional_landscape');ap.add_argument('--sync-root-report',action='store_true');a=ap.parse_args();root=a.root
 rows=read(root/'per_motion_directional_gradients.csv'); metrics=('finite_delta','dL_at_reference_along_corruption_per_norm','negative_gradient_recovery_cosine_at_corruption','negative_gradient_5pct_origin_distance_reduction','negative_gradient_10pct_origin_distance_reduction','negative_gradient_5pct_objective_delta_from_reference','negative_gradient_10pct_objective_delta_from_reference','grad_l2_at_reference','grad_l2_at_corruption','reference_root_heading_grad','reference_root_translation_grad','reference_contact_foot_grad','reference_noncontact_grad')
 vals=defaultdict(dict)
 for r in rows:
  key=(r['route'],r['condition'],r['objective'],r['source_id'])
  vals[key]={m:float(r[m]) for m in metrics if r.get(m,'') not in ('',None)}
 groups=defaultdict(list)
 for (route,condition,obj,source),d in vals.items():
  for m,v in d.items():groups[(route,condition,obj,m)].append((source,v))
 rng=np.random.default_rng(41025);out=[]
 for key,pairs in sorted(groups.items()):
  sources,arr=zip(*pairs);x=np.asarray(arr,dtype=float);n=len(x);boot=x[rng.integers(0,n,(10000,n))].mean(1)
  out.append({'route':key[0],'condition':key[1],'objective':key[2],'metric':key[3],
              'mean':x.mean(),'median':np.median(x),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975),
              'positive_fraction':(x>0).mean(),'negative_fraction':(x<0).mean(),'n_sources':n})
 with (root/'paired_source_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 lookup={(r['route'],r['condition'],r['objective'],r['metric']):r for r in out}
 conditions=('root_drift_006mps','root_drift_015mps','root_jitter_5mm_3hz','heading_drift_020rad','root_raise_30mm')
 objs=('p3_measurement_nll','p3_marginal_nll','b6_measurement_nll','eq51_total','eq51_velocity','eq51_height','eq51_pitch')
 lines=['# GT/corruption fixed-posterior directional loss landscape','',
  'All gradients are with respect to denormalized physical RIC features. Baseline P3 q_mu geometry is fixed for both P3 scores. `p3_measurement_nll` averages emission log densities under baseline soft state marginals; `p3_marginal_nll` instead exactly sums over the seven-state chain under the normalized P3 text/geometry prior, allowing the state posterior to reassign under each perturbed motion. B6 measurement scores use baseline P3 state marginals. One baseline FFBS path and geometry are held fixed for Eq.51. The conditions move the full root/skeleton rigidly, preserving leg geometry. Bootstrap intervals resample 32 source motions after pairing each source condition.',
  '', 'For `d = corrupted - reference`, a positive derivative at the reference means the objective rises locally under corruption. A positive gradient cosine at the corrupted point means gradient descent points toward the reference along this one-dimensional corruption ray. The 5%/10% probes normalize a feature-space negative-gradient step to that fraction of the corruption L2 norm.',
  '', '## Directional and finite-step summary','', '| Route | Condition | Objective | Finite Δ | dL at reference / ||d|| | Recovery cosine at corrupted | 10% step reduces origin distance | dL-positive source fraction | N |','|---|---|---|---:|---:|---:|---:|---:|---:|']
 for route in ('gt','ae'):
  for cond in conditions:
   for obj in objs:
    fd=lookup.get((route,cond,obj,'finite_delta')); dr=lookup.get((route,cond,obj,'dL_at_reference_along_corruption_per_norm')); co=lookup.get((route,cond,obj,'negative_gradient_recovery_cosine_at_corruption')); step=lookup.get((route,cond,obj,'negative_gradient_10pct_origin_distance_reduction'))
    if fd:
     def fmt(r):return '—' if not r else f"{r['mean']:+.4g} [{r['ci_low']:+.4g}, {r['ci_high']:+.4g}]"
     win=f"{dr['positive_fraction']:.2f}" if dr else '—'
     lines.append(f"| {route} | {cond} | {obj} | {fmt(fd)} | {fmt(dr)} | {fmt(co)} | {fmt(step)} | {win} | {fd['n_sources']} |")
 def fmt_metric(route,cond,obj,metric):
  r=lookup.get((route,cond,obj,metric))
  return 'not available' if not r else f"{r['mean']:+.3g} [{r['ci_low']:+.3g}, {r['ci_high']:+.3g}]"
 lines += ['', '## Interim interpretation','',
  f"For the 0.15 m/s rigid root-drift corruption on recorded motions, Eq.51 increases by {fmt_metric('gt','root_drift_015mps','eq51_total','finite_delta')}, and the P3 measurement NLL increases by {fmt_metric('gt','root_drift_015mps','p3_measurement_nll','finite_delta')}. Yet the mean clean-reference directional derivative remains {fmt_metric('gt','root_drift_015mps','eq51_total','dL_at_reference_along_corruption_per_norm')} for Eq.51, with a confidence interval spanning zero. At the corrupted point, the recovery cosine becomes {fmt_metric('gt','root_drift_015mps','eq51_total','negative_gradient_recovery_cosine_at_corruption')}; a 10%-of-corruption-norm step reduces distance to the original motion by {fmt_metric('gt','root_drift_015mps','eq51_total','negative_gradient_10pct_origin_distance_reduction')}. The endpoint corruption is penalized and local descent at the corrupted point points back toward GT, while the first-order signal at GT is not consistently corrective.",
  f"For 5 mm, 3 Hz root jitter, the Eq.51 clean-reference derivative is {fmt_metric('gt','root_jitter_5mm_3hz','eq51_total','dL_at_reference_along_corruption_per_norm')}, and the recovery cosine at the corrupted point is {fmt_metric('gt','root_jitter_5mm_3hz','eq51_total','negative_gradient_recovery_cosine_at_corruption')}. A 10% normalized negative-gradient step reduces origin distance by {fmt_metric('gt','root_jitter_5mm_3hz','eq51_total','negative_gradient_10pct_origin_distance_reduction')}. This is more consistent evidence that these factors reject high-frequency perturbations.",
  f"For the 30 mm rigid vertical corruption, Eq.51's height component has a positive recovery cosine ({fmt_metric('gt','root_raise_30mm','eq51_height','negative_gradient_recovery_cosine_at_corruption')}), while the full Eq.51 gradient is much less aligned ({fmt_metric('gt','root_raise_30mm','eq51_total','negative_gradient_recovery_cosine_at_corruption')}). The normalized 10% full-objective step slightly increases distance to the uncorrupted reference ({fmt_metric('gt','root_raise_30mm','eq51_total','negative_gradient_10pct_origin_distance_reduction')}). This suggests the aggregate gradient contains large directions outside the simple vertical correction, although the present probe does not identify all of those directions.",
  '', 'The AE route preserves the broad root-drift and jitter patterns. Therefore, the non-monotone landscape is already present on recorded GT features and is not introduced by AE reconstruction. This supports an objective/representation interaction while stopping short of claims about parameter updates or native generation.',
  '', '## Reading limits','',
  '- A positive full endpoint difference can coexist with a negative directional derivative at the clean reference. That indicates a non-monotone local landscape, not a contradiction.',
  '- `p3_marginal_nll` permits state reassignment but holds baseline q-mean geometry fixed. It is a measurement-space likelihood over derived foot measurements, not a normalized density over all 67D motions. The fixed-soft-marginal P3 and B6 scores do not permit reassignment.',
  '- P3 and B6 measurement NLLs use fixed baseline P3 geometry; B6 uses fixed baseline P3 state marginals. This isolates motion sensitivity from geometry re-inference. B6 does not use its own re-inferred contact path here.',
  '- P3 geometry is the deterministic q-mean representative, not a full geometry-posterior integral. B6 and P3 scores have different learned calibration and Gaussian constants, so their absolute values are not compared.',
  '- Finite feature-space steps do not test AE-latent feasibility, denoiser parameter updates, or native generation. They only test local direction under these controlled rigid corruptions.',
  '- P3 ancestry includes the historical path-score indexing defect documented in `POSTERIOR_PROVENANCE_AUDIT.md`.']
 report='\n'.join(lines)+'\n'
 (root/'LOSS_LANDSCAPE_REPORT.md').write_text(report)
 if a.sync_root_report: Path(__file__).resolve().parent.joinpath('LOSS_LANDSCAPE_REPORT.md').write_text(report)
 try:
  import matplotlib.pyplot as plt
  show=('root_drift_006mps','root_drift_015mps','root_jitter_5mm_3hz','heading_drift_020rad','root_raise_30mm')
  colors={'eq51_total':'#2166ac','p3_measurement_nll':'#b2182b','b6_measurement_nll':'#4d9221'}
  fig,axs=plt.subplots(1,2,figsize=(14,5))
  for route,style in (('gt','-'),('ae','--')):
   for obj,label in (('eq51_total','Eq.51'),('p3_measurement_nll','P3'),('b6_measurement_nll','B6')):
    for ax,metric in ((axs[0],'negative_gradient_recovery_cosine_at_corruption'),(axs[1],'negative_gradient_10pct_origin_distance_reduction')):
     pts=[lookup.get((route,c,obj,metric)) for c in show]
     ax.errorbar(range(len(show)),[p['mean'] if p else np.nan for p in pts],
       yerr=[[p['mean']-p['ci_low'] if p else np.nan for p in pts],[p['ci_high']-p['mean'] if p else np.nan for p in pts]],
       marker='o',linestyle=style,color=colors[obj],label=f'{label} {route}',capsize=2)
  for ax in axs:
   ax.set_xticks(range(len(show)));ax.set_xticklabels(show,rotation=35,ha='right');ax.axhline(0,color='black',lw=.8);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=2)
  axs[0].set_title('Local descent alignment toward clean reference');axs[0].set_ylabel('Cosine')
  axs[1].set_title('Finite 10% normalized step');axs[1].set_ylabel('Fraction of corruption distance removed')
  fig.tight_layout();fig.savefig(root/'directional_landscape.png',dpi=180);plt.close(fig)
 except ImportError: pass
 print(f'{len(rows)} per-motion records -> {root}/paired_source_summary.csv')
if __name__=='__main__':main()

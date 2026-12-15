#!/usr/bin/env python3
"""Source-cluster paired summaries for posterior_corruption_response.py."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ('p_state_stick', 'p_state_slide', 'p_state_air',
           'p_transition_stick', 'p_transition_slide', 'state_entropy',
           'stick_speed_posterior_weighted', 'geometry_mean_shift_l2',
           'fixed_gt_stick_weighted_speed', 'geometry_trace_cov')


def load_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def boot(x, rng, samples=10000):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    idx = rng.integers(0, n, size=(samples, n))
    draws = x[idx].mean(1)
    return float(x.mean()), float(np.median(x)), float(np.quantile(draws,.025)), float(np.quantile(draws,.975)), int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'results/posterior_corruption')
    args = ap.parse_args(); root=args.root
    rows = load_jsonl(root/'posterior_response.jsonl')
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key=(r['route'],r['condition'],r['source_id'])
        for m in METRICS:
            if m in r and r[m] is not None and np.isfinite(float(r[m])):
                by[key][m].append(float(r[m]))
    # Average two posterior draws and both feet within each source first.
    source={k:{m:float(np.mean(v)) for m,v in vals.items()} for k,vals in by.items()}
    baseline={(route,src):v for (route,cond,src),v in source.items() if cond=='gt'}
    seed=20261215; rng=np.random.default_rng(seed)
    out=[]
    conditions=('gt','root_drift_006mps','root_drift_015mps','root_jitter_5mm_3hz','heading_drift_020rad','root_raise_30mm')
    for route in ('gt','ae'):
        for cond in conditions:
            group=[(src,v) for (r,c,src),v in source.items() if r==route and c==cond]
            for metric in METRICS:
                vals=[v.get(metric,float('nan')) for _,v in group]
                vals=[v for v in vals if np.isfinite(v)]
                if not vals: continue
                mean,median,lo,hi,n=boot(vals,rng)
                out.append({'route':route,'condition':cond,'contrast':'absolute','metric':metric,
                            'mean':mean,'median':median,'ci_low':lo,'ci_high':hi,'n_sources':n})
                if cond!='gt':
                    paired=[]
                    for src,v in group:
                        b=baseline.get((route,src),{}).get(metric,float('nan'))
                        a=v.get(metric,float('nan'))
                        if np.isfinite(a) and np.isfinite(b): paired.append((src,a-b))
                    if paired:
                        pmean,pmed,plo,phi,pn=boot([x[1] for x in paired],rng)
                        out.append({'route':route,'condition':cond,'contrast':'paired_vs_route_gt','metric':metric,
                                    'mean':pmean,'median':pmed,'ci_low':plo,'ci_high':phi,'n_sources':pn})
    # The clean AE-vs-GT comparison directly quantifies the AE contribution.
    for metric in METRICS:
        diffs=[]
        for src in sorted({s for r,s in baseline if r=='gt'} & {s for r,s in baseline if r=='ae'}):
            a=baseline.get(('ae',src),{}).get(metric,float('nan'))
            g=baseline.get(('gt',src),{}).get(metric,float('nan'))
            if np.isfinite(a) and np.isfinite(g): diffs.append(a-g)
        if diffs:
            mean,median,lo,hi,n=boot(diffs,rng)
            out.append({'route':'ae_minus_gt','condition':'gt','contrast':'paired_between_routes','metric':metric,
                        'mean':mean,'median':median,'ci_low':lo,'ci_high':hi,'n_sources':n})
    write_csv(root/'paired_source_summary.csv',out)
    lookup={(r['route'],r['condition'],r['contrast'],r['metric']):r for r in out}
    keys=('p_transition_stick','p_transition_slide','p_state_air','stick_speed_posterior_weighted',
          'fixed_gt_stick_weighted_speed','geometry_mean_shift_l2','state_entropy')
    lines=['# P3 contact posterior response to controlled motion corruption','',
           'Paired source-motion bootstrap intervals, 10,000 resamples. Two geometry draws and both feet are averaged within each source before resampling. GT and AE routes are summarized separately. The clean AE-minus-GT contrast is paired by source. The fixed-reference speed uses GT-inferred geometry and transition marginals applied to the corrupted motion; re-inferred state probabilities are reported separately.',
           '', '## Paired changes from each route’s uncorrupted clip','',
           '| Route | Corruption | Metric | Mean change [95% CI] | N |','|---|---|---|---:|---:|']
    for route in ('gt','ae'):
        for cond in conditions[1:]:
            for metric in keys:
                r=lookup.get((route,cond,'paired_vs_route_gt',metric))
                if r:
                    lines.append(f"| {route} | {cond} | {metric} | {r['mean']:+.5g} [{r['ci_low']:+.5g}, {r['ci_high']:+.5g}] | {r['n_sources']} |")
    lines += ['', '## Interpretation limits', '',
              '- These are posterior responses to observed rigid-motion corruptions, not posterior accuracy against hidden contact intent. A shift from sticking to sliding can be an appropriate reading of the corrupted trajectory.',
              '- Root drift and jitter move both feet and the whole skeleton. They do not test unilateral slip or local ankle/foot perturbations.',
              '- The posterior checkpoint is P3, a provisional adaptation whose source fit used the historical cross-batch path-scoring bug. See `POSTERIOR_PROVENANCE_AUDIT.md`.',
              '- Results describe the inference path and do not demonstrate that a posterior-derived label is a useful corrective training target.',
              '- No training, optimizer update, posterior refit, or test-split access occurred.']
    (root/'POSTERIOR_CORRUPTION_REPORT.md').write_text('\n'.join(lines)+'\n')
    try:
        import matplotlib.pyplot as plt
        show=('gt','root_drift_006mps','root_drift_015mps','root_jitter_5mm_3hz','heading_drift_020rad','root_raise_30mm')
        colors={'p_transition_stick':'#2166ac','p_transition_slide':'#b2182b',
                'p_state_air':'#4d9221'}
        fig,axs=plt.subplots(1,2,figsize=(13,4.6))
        for metric in colors:
            vals=[lookup.get(('gt',c,'absolute',metric)) for c in show]
            if any(vals):
                mean=[v['mean'] if v else np.nan for v in vals]
                lo=[v['mean']-v['ci_low'] if v else np.nan for v in vals]
                hi=[v['ci_high']-v['mean'] if v else np.nan for v in vals]
                axs[0].errorbar(range(len(show)),mean,yerr=[lo,hi],marker='o',capsize=3,
                                label=metric,color=colors[metric])
        for metric,color in [('stick_speed_posterior_weighted','#762a83'),
                             ('fixed_gt_stick_weighted_speed','#e08214')]:
            vals=[lookup.get(('gt',c,'absolute',metric)) for c in show]
            axs[1].errorbar(range(len(show)),[v['mean'] if v else np.nan for v in vals],
                            yerr=[[v['mean']-v['ci_low'] if v else np.nan for v in vals],
                                  [v['ci_high']-v['mean'] if v else np.nan for v in vals]],
                            marker='o',capsize=3,label=metric,color=color)
        for ax in axs:
            ax.set_xticks(range(len(show))); ax.set_xticklabels(show,rotation=35,ha='right')
            ax.grid(True,alpha=.25); ax.legend(fontsize=8)
        axs[0].set_title('Inferred transition probabilities')
        axs[0].set_ylabel('Probability')
        axs[1].set_title('Fixed and re-inferred sticking support speed')
        axs[1].set_ylabel('m/s')
        fig.tight_layout(); fig.savefig(root/'posterior_corruption.png',dpi=180); plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({'summary_rows':len(out),'sources':len({r['source_id'] for r in rows}),
                      'summary':str(root/'paired_source_summary.csv')},indent=2))


if __name__=='__main__': main()

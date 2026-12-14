#!/usr/bin/env python3
"""Score saved H2/H3 hybrids and compare with reused S2-B H0/H1 outputs."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets


def read_csv(path):
    with Path(path).open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    for row in rows:
        for key,value in list(row.items()):
            if key in ('arm','variant','mode','plan','motion_id','category','hybrid'): continue
            try: row[key]=int(value) if key in ('panel_index','seed') else float(value)
            except (ValueError,TypeError): pass
    return rows


def write_csv(path, rows):
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda:2'); ap.add_argument('--output',required=True)
    args=ap.parse_args(); out=Path(args.output)
    archive=np.load(out/'hybrid_generated.npz',allow_pickle=False)
    hybrid_rows=read_csv(out/'hybrid_per_case.csv')
    panel=json.loads(assets.PANEL.read_text())['items']
    items=[panel[int(r['panel_index'])] for r in hybrid_rows]
    em,es=(np.load(assets.EVAL/f'eval_{k}.npy').astype(np.float32) for k in ('mean','std'))
    scores=probe.semantic_scores(archive['generated_physical'],items,archive['lengths'],em,es,
                                  torch.device(args.device),32)
    for row,(clip,distance) in zip(hybrid_rows,scores): row.update(clip_alignment=clip,matching_distance=distance)
    write_csv(out/'hybrid_per_case.csv',hybrid_rows)

    base=read_csv('physmard_attention_generation_probe_results/per_case.csv')
    base=[r for r in base if r['arm']=='S2-B' and r['mode']=='local' and r['plan'] in ('natural','stick','slide','air')]
    combined=[]
    for r in base:
        label='H0_ema_backbone_ema_conditioner' if r['variant']=='ema' else 'H1_raw_backbone_raw_conditioner'
        combined.append(dict(hybrid=label,**r))
    for r in hybrid_rows:
        combined.append(r)
    lookup={(r['hybrid'],r.get('variant','mixed'),r.get('mode','aligned_local'),r['panel_index'],r['seed'],r['plan']):r
             for r in combined}
    pairs=[]
    for r in combined:
        if r['plan'] not in ('slide','air'): continue
        low='stick'; key=(r['hybrid'],r.get('variant','mixed'),r.get('mode','aligned_local'),
                          r['panel_index'],r['seed'],low)
        if key not in lookup: continue
        b=lookup[key]
        outcome='sliding_minus_sticking_speed' if r['plan']=='slide' else 'airborne_minus_sticking_clearance'
        metric='interval_left_ball_speed_mps' if r['plan']=='slide' else 'interval_left_clearance_m'
        pairs.append(dict(hybrid=r['hybrid'],variant=r.get('variant','mixed'),mode=r.get('mode','aligned_local'),
            motion_id=r['motion_id'],panel_index=r['panel_index'],seed=r['seed'],contrast=outcome,
            value=r[metric]-b[metric]))
    write_csv(out/'hybrid_paired_contrasts.csv',pairs)

    result=[]
    labels=sorted({r['hybrid'] for r in combined})
    for label in labels:
        rr=[r for r in combined if r['hybrid']==label]
        cell=dict(hybrid=label)
        for seed in sorted({r['seed'] for r in rr}):
            sr=[r for r in rr if r['seed']==seed]
            stick=[r['fixed_stick_speed_mps'] for r in sr if r['plan']=='natural']
            heights=[r['fixed_contact_height_abs_m'] for r in sr if r['plan']=='natural']
            root=[r['root_path_m'] for r in sr if r['plan']=='natural']
            pose=[r['pose_rms_m'] for r in sr if r['plan']=='natural']
            clip=[r['clip_alignment'] for r in sr if r['plan']=='natural']
            cell[f'seed_{seed}']=dict(sticking_speed_mean=float(np.nanmean(stick)),
                absolute_contact_height_mean_m=float(np.nanmean(heights)),root_travel_mean_m=float(np.nanmean(root)),
                pose_rms_mean_m=float(np.nanmean(pose)),clip_alignment_mean=float(np.nanmean(clip)))
        for contrast in ('sliding_minus_sticking_speed','airborne_minus_sticking_clearance'):
            by_motion={}
            for pair in pairs:
                if pair['hybrid']==label and pair['contrast']==contrast:
                    by_motion.setdefault(pair['motion_id'],[]).append(pair['value'])
            values=[float(np.mean(v)) for v in by_motion.values()]
            cell[contrast]=assets.cluster_ci(values)
            cell[contrast+'_source_motion_win_rate']=float(np.mean(np.asarray(values)>0)) if values else None
        result.append(cell)
    (out/'hybrid_comparison_summary.json').write_text(json.dumps(dict(status='complete',n_motions=8,
        n_seeds=2,attention='aligned local',baseline_reuse='H0/H1 from saved generation arrays',
        hybrids=result),indent=2,allow_nan=False)+'\n')
    print(f'Scored {len(hybrid_rows)} hybrid generations and summarized {len(pairs)} paired contrasts.',flush=True)


if __name__=='__main__': main()

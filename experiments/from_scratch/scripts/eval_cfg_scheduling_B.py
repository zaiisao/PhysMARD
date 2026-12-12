#!/usr/bin/env python3
"""Evaluate matched CFG scheduling generations with the audited 64-panel metrics."""
import gzip, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch

ENDPOINT_ROOT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
ARTIFACTS=Path('/disk4/jaehoon/MARDM/analysis/cfg_scheduling/phaseB64')
PANEL=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
FATCAT='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
TEACHER='/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'


def bootstrap(rows, values, seed=8127, draws=4000):
    clusters={}
    for row,value in zip(rows,values):
        if value is None or not np.isfinite(value): continue
        cid=row['motion_id'].split('_')[-1].lstrip('M')
        clusters.setdefault(cid,[]).append(float(value))
    means=np.asarray([np.mean(v) for _,v in sorted(clusters.items())],dtype=np.float64)
    if not len(means): return {'n_source_clusters':0,'mean':None,'ci95':None}
    rng=np.random.default_rng(seed);samples=rng.choice(means,(draws,len(means)),replace=True).mean(1)
    return {'n_source_clusters':len(means),'mean':float(means.mean()),'ci95':np.percentile(samples,[2.5,97.5]).tolist()}


def main():
    sys.path.insert(0,str(ENDPOINT_ROOT));sys.path.extend((FATCAT,TEACHER))
    import experiments.from_scratch.scripts.run_mar_cfg_ablation as mar
    from original_raw_B6_source.inference import load_model as load_b6_model
    rows=sorted(json.loads(PANEL.read_text()),key=lambda x:int(x['panel_index']))
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');mar.DEVICE=device
    ev,glove=mar.get_evaluator(device)
    reference=np.load(REF,allow_pickle=False)
    panel_indices=np.asarray([int(r['panel_index']) for r in rows])
    ref_eval=reference['normalized_motions'][panel_indices].astype(np.float32)
    ref_emb=mar.embeddings(ref_eval,rows,ev,glove)[1]
    ui_spec=importlib.util.spec_from_file_location('cfg_schedule_ui',UI_PATH)
    ui=importlib.util.module_from_spec(ui_spec);sys.modules[ui_spec.name]=ui;ui_spec.loader.exec_module(ui)
    b6=load_b6_model(str(device),checkpoint=B6_PATH).eval();b6.requires_grad_(False)
    ui_cfg=ui.Config(name='cfg_scheduling_64',arm='unrestricted')
    manifest=json.loads((ARTIFACTS/'generation_manifest.json').read_text())
    cache_path=ARTIFACTS/'metrics_per_motion.json.gz'
    results=json.loads(gzip.decompress(cache_path.read_bytes())) if cache_path.exists() else {}
    for cell in manifest['cells']:
        if cell['model']!='B_VLB': continue
        key=f"{cell['model']}|{cell['label']}|seed{cell['seed']}"
        if key in results: continue
        archive=np.load(cell['file'],allow_pickle=False)
        physical=archive['physical_motions'].astype(np.float32)
        normalized=archive['eval_normalized_motions'].astype(np.float32)
        p=mar.per_motion_physics(physical,rows,b6,ui,ui_cfg)
        s=mar.semantic_metrics(normalized,rows,ref_emb,ev,glove,seed=int(cell['seed']))
        results[key]={'cell':cell,'physical':p,'semantic':s}
        print('evaluated',key,flush=True)
        (ARTIFACTS/'metrics_per_motion.json.gz.tmp').write_bytes(gzip.compress(json.dumps(results,separators=(',',':'),allow_nan=False).encode(),compresslevel=6))
        (ARTIFACTS/'metrics_per_motion.json.gz.tmp').replace(ARTIFACTS/'metrics_per_motion.json.gz')
    schedules=[x for x in manifest.get('schedules',[]) if x!='constant']
    rows_out=[];parity={};metric_names=('phase8d.contact_motion_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','phase8d.coverage_fraction','all_grounded_horizontal_speed_mps','near_plane_penetration_gt5mm_fraction','root_speed_mps','swing_foot_speed_mps','joint_acceleration_mps2','bone_length_sd_over_time_m','airborne_coverage','contact_fragmentation_per_minute','contact_episode_duration_s','contact_episode_net_displacement_cm')
    for label in ['cfg1','cfg4p5','schedule_constant']+[f'schedule_{s}' for s in schedules]+[f'budget_constant_{s}' for s in schedules]:
        cells=[v for k,v in results.items() if k.startswith('B_VLB|'+label+'|')]
        if not cells: continue
        for metric in metric_names:
            vals=np.concatenate([[r[metric] if r.get(metric) is not None else np.nan for r in cell['physical']] for cell in cells])
            repeated=rows*len(cells)
            rows_out.append({'label':label,'metric':metric,**bootstrap(repeated,vals,seed=9200+len(metric)+len(label))})
        sem=[cell['semantic'] for cell in cells]
        rows_out.append({'label':label,'metric':'fid','mean':float(np.mean([x['fid'] for x in sem])),'seed_values':[x['fid'] for x in sem]})
        rows_out.append({'label':label,'metric':'diversity','mean':float(np.mean([x['diversity'] for x in sem])),'seed_values':[x['diversity'] for x in sem]})
        for metric in ('clip_alignment','matching_distance'):
            values=np.concatenate([cell['semantic']['per_motion'][metric] for cell in cells])
            rows_out.append({'label':label,'metric':metric,**bootstrap(rows*len(cells),values,seed=9300+len(metric)+len(label))})
        for rprec in range(3):
            values=np.concatenate([np.asarray(cell['semantic']['per_motion']['r_precision_top1_top2_top3'])[:,rprec] for cell in cells])
            rows_out.append({'label':label,'metric':f'r_precision_top{rprec+1}',**bootstrap(rows*len(cells),values,seed=9400+rprec+len(label))})
    for schedule in schedules:
        for comparator in ('cfg1','cfg4p5',f'budget_constant_{schedule}'):
            ks=[k for k in results if k.startswith('B_VLB|schedule_'+schedule+'|')]
            kc=[k for k in results if k.startswith('B_VLB|'+comparator+'|')]
            common=sorted(set(k.split('seed')[-1] for k in ks)&set(k.split('seed')[-1] for k in kc))
            if not common: continue
            by_id={}
            for seed in common:
                a=next(v for k,v in results.items() if k.startswith('B_VLB|schedule_'+schedule+'|seed'+seed))
                b=next(v for k,v in results.items() if k.startswith('B_VLB|'+comparator+'|seed'+seed))
                for row,ra,rb in zip(rows,a['physical'],b['physical']):
                    cid=row['motion_id'].split('_')[-1].lstrip('M')
                    by_id.setdefault(cid,[]).append((ra,rb))
            for metric in metric_names:
                deltas=[]
                for cid,pairs in sorted(by_id.items()):
                    vals=[(x.get(metric)-y.get(metric)) for x,y in pairs if x.get(metric) is not None and y.get(metric) is not None]
                    deltas.append(float(np.mean(vals)) if vals else np.nan)
                fake_rows=[{'motion_id':cid} for cid in sorted(by_id)]
                parity[f'{schedule}_minus_{comparator}_{metric}']=bootstrap(fake_rows,deltas,seed=9500+len(metric)+len(schedule)+len(comparator))
    # Nominal and realized budget table, grouped by schedule and seed.
    budget_rows=[]
    helper_spec=importlib.util.spec_from_file_location('cfg_schedule_local',Path(__file__).with_name('cfg_schedule.py'))
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    nominal_budget,budget_matched_constant_scale=helper.nominal_budget,helper.budget_matched_constant_scale
    for c in manifest['cells']:
        if c['model']!='B_VLB':continue
        scheduled=c['schedule'] is not None
        budget_rows.append({'label':c['label'],'seed':c['seed'],'scale':c['scale'],
                            'nominal_mean_additional_scale':nominal_budget(c['schedule']) if scheduled else c['scale']-1,
                            'budget_matched_constant_scale':budget_matched_constant_scale(c['schedule']) if scheduled else c['scale'],
                            'realized':c.get('guidance_budget')})
    out={'panel_n':len(rows),'panel_path':str(PANEL),'split':'HumanML3D development/validation only','models':['B_VLB'],'seeds':manifest['seeds'],'bootstrap':{'draws':4000,'cluster':'source motion ID; average repeated seed values within cluster'},'summary':rows_out,'paired_schedule_contrasts':parity,'budgets':budget_rows,'runtime_s':None,'metric_source':'Existing run_mar_cfg_ablation per_motion_physics and semantic_metrics; fixed recorded framewise masks are not applied to free generations.'}
    (ARTIFACTS/'screen_results_B.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('wrote',ARTIFACTS/'screen_results_B.json')

if __name__=='__main__': main()

#!/usr/bin/env python3
"""Evaluation, paired bootstrap, and plots for the causal CFG interventions."""
import gzip, hashlib, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT=Path('/disk4/jaehoon/MARDM/analysis/cfg_causal_intervention')
ART=ROOT/'experiments/from_scratch/diagnostics/cfg_causal_intervention'
ENDPOINT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
PANEL=ENDPOINT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
FATCAT='/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f'
TEACHER='/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance'
UI_PATH='/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py'
B6_PATH='/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt'
PHASES=('b1','b2','b3')
PHYSICAL=('contact_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm',
          'contact_coverage','episode_displacement_cm','geometry_near_ground_speed_mps',
          'near_ground_penetration_fraction','root_speed_mps','root_net_displacement_m',
          'swing_foot_speed_mps','joint_acceleration_mps2','motion_amplitude_m',
          'root_foot_cancellation','airborne_coverage','b6_grounded_probability',
          'b6_sticking_probability','b6_sliding_probability','b6_grounded_penetration_fraction')


def cluster_id(motion_id): return str(motion_id).split('_')[-1].lstrip('M')


def bootstrap(values, seed, draws=4000):
    values=np.asarray([x for x in values if x is not None and np.isfinite(x)],dtype=np.float64)
    if not len(values):return {'n_source_clusters':0,'mean':None,'ci95':None}
    rng=np.random.default_rng(seed); sample=rng.choice(values,(draws,len(values)),replace=True).mean(1)
    return {'n_source_clusters':int(len(values)),'mean':float(values.mean()),
            'ci95':np.percentile(sample,[2.5,97.5]).tolist()}


def source_cluster_average(rows, values):
    by={}
    for row,value in zip(rows,values):
        if value is None or not np.isfinite(value):continue
        by.setdefault(cluster_id(row['motion_id']),[]).append(float(value))
    return [float(np.mean(v)) for _,v in sorted(by.items())]


def cancellation_and_geometry(physical, rows, mar):
    out=[]
    for i,row in enumerate(rows):
        L=int(row['frames']); joints=mar.recover_from_ric(physical[i,:L])
        root=joints[:,0][:,[0,2]]; feet=joints[:,[7,8]][:,:,[0,2]]
        vr=np.diff(root,axis=0)*20
        vf=np.diff(feet,axis=0)*20
        vrel=vf-vr[:,None,:]
        root_norm=np.linalg.norm(vr,axis=-1)[:,None]
        rel_norm=np.linalg.norm(vrel,axis=-1)
        foot_norm=np.linalg.norm(vf,axis=-1)
        # Geometric near-floor mask only; no learned B6 labels are used here.
        h=joints[:-1,[7,8],1]
        active=(h>=-0.06)&(h<=0.06)
        denom=root_norm+rel_norm
        canc=1-foot_norm/np.maximum(denom,1e-8)
        weights=active.astype(np.float64)
        cancel=float((canc*weights).sum()/weights.sum()) if weights.sum() else None
        net=float(np.linalg.norm(root[-1]-root[0]))
        # Pose amplitude removes global root translation to avoid mistaking travel for articulation.
        relative=joints-joints[:,0:1]
        amp=float(np.sqrt(np.mean((relative-relative.mean(axis=0,keepdims=True))**2)))
        out.append({'root_net_displacement_m':net,'motion_amplitude_m':amp,
                    'root_foot_cancellation':cancel,
                    'geometry_near_ground_speed_mps':float(foot_norm[active].mean()) if active.any() else None,
                    'near_ground_penetration_fraction':float(np.mean(h[active]<-.005)) if active.any() else None})
    return out


def get_metric(item, extra, key):
    if key in extra:return extra[key]
    if key.startswith('b6_'):
        field={'b6_grounded_probability':'grounded_probability_mean',
               'b6_sticking_probability':'sticking_probability_mean',
               'b6_sliding_probability':'sliding_probability_mean'}
        if key=='b6_grounded_penetration_fraction':
            return item.get('grounded_geometry',{}).get('grounded_weighted_below_5mm_fraction')
        return item.get('b6',{}).get(field[key])
    if key=='contact_speed_cm_s':return item.get('phase8d',{}).get('contact_motion_speed_cm_s')
    if key=='contact_coverage':return item.get('phase8d',{}).get('coverage_fraction')
    if key=='episode_displacement_cm':return item.get('contact_episode_net_displacement_cm')
    return item.get(key)


def load_modules(device):
    sys.path.insert(0,str(ENDPOINT));sys.path.extend((FATCAT,TEACHER))
    import experiments.from_scratch.scripts.run_mar_cfg_ablation as mar
    mar.DEVICE=device
    from original_raw_B6_source.inference import load_model as load_b6_model
    ev,glove=mar.get_evaluator(device)
    ui_spec=importlib.util.spec_from_file_location('cfg_intervention_ui',UI_PATH)
    ui=importlib.util.module_from_spec(ui_spec);sys.modules[ui_spec.name]=ui;ui_spec.loader.exec_module(ui)
    b6=load_b6_model(str(device),checkpoint=B6_PATH).eval();b6.requires_grad_(False)
    return mar,ev,glove,ui,b6


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: do not silently evaluate on CPU')
    torch.set_num_threads(4);device=torch.device('cuda:0')
    mar,ev,glove,ui,b6=load_modules(device);ui_cfg=ui.Config(name='cfg_causal_intervention',arm='unrestricted')
    rows=sorted(json.loads(PANEL.read_text()),key=lambda r:int(r['panel_index']))
    ref=np.load(REF,allow_pickle=False); indices=np.asarray([int(r['panel_index']) for r in rows])
    ref_norm=ref['normalized_motions'][indices].astype(np.float32)
    ref_emb=mar.embeddings(ref_norm,rows,ev,glove)[1]
    cache_path=OUT/'per_motion_metrics.json.gz'
    metrics=json.loads(gzip.decompress(cache_path.read_bytes())) if cache_path.exists() else {}
    manifests={}
    for phase in PHASES:
        p=OUT/f'{phase}_manifest.json';manifests[phase]=json.loads(p.read_text())
        for cell in manifests[phase]['cells']:
            key=f"{phase}|{cell['model']}|{cell['label']}|seed{cell['seed']}"
            if key in metrics:continue
            archive=np.load(cell['file'],allow_pickle=False)
            physical=archive['physical_motions'].astype(np.float32)
            normalized=archive['eval_normalized_motions'].astype(np.float32)
            physical_rows=mar.per_motion_physics(physical,rows,b6,ui,ui_cfg)
            derived=cancellation_and_geometry(physical,rows,mar)
            for p,d in zip(physical_rows,derived):p.update(d)
            semantic=mar.semantic_metrics(normalized,rows,ref_emb,ev,glove,seed=int(cell['seed']))
            metrics[key]={'phase':phase,'cell':cell,'physical':physical_rows,'derived':derived,'semantic':semantic,
                          'latent_sha256':hashlib.sha256(archive['latents'].tobytes()).hexdigest()}
            tmp=cache_path.with_suffix('.tmp')
            tmp.write_bytes(gzip.compress(json.dumps(metrics,separators=(',',':'),allow_nan=False).encode(),compresslevel=6));tmp.replace(cache_path)
            print('evaluated',key,flush=True)
    comparisons=[]
    # Summary metrics use equal-weight source clusters and average paired seeds within cluster.
    for phase,manifest in manifests.items():
        labels=sorted(set(c['label'] for c in manifest['cells']))
        models=sorted(set(c['model'] for c in manifest['cells']))
        for model in models:
            for label in labels:
                cells=[metrics.get(f'{phase}|{model}|{label}|seed{s}') for s in (712046,712047)]
                cells=[c for c in cells if c]
                if not cells:continue
                per=[]
                for m in PHYSICAL:
                    vals=[]
                    for c in cells:
                        vals.extend(get_metric(r,d,m) for r,d in zip(c['physical'],c['derived']))
                    vals_by_id={}
                    for c in cells:
                        for r,d in zip(c['physical'],c['derived']):
                            v=get_metric(r,d,m)
                            if v is not None and np.isfinite(v):vals_by_id.setdefault(cluster_id(r['motion_id']),[]).append(float(v))
                    cl=[np.mean(v) for v in vals_by_id.values()]
                    per.append({'phase':phase,'model':model,'label':label,'metric':m,**bootstrap(cl,9200+len(m)+len(label))})
                sem=[c['semantic'] for c in cells]
                per.append({'phase':phase,'model':model,'label':label,'metric':'fid','mean':float(np.mean([x['fid'] for x in sem])),'seed_values':[x['fid'] for x in sem]})
                per.append({'phase':phase,'model':model,'label':label,'metric':'diversity','mean':float(np.mean([x['diversity'] for x in sem])),'seed_values':[x['diversity'] for x in sem]})
                for m in ('clip_alignment','matching_distance'):
                    by={}
                    for c in cells:
                        vals=c['semantic']['per_motion'][m]
                        for row,v in zip(rows,vals):by.setdefault(cluster_id(row['motion_id']),[]).append(float(v))
                    per.append({'phase':phase,'model':model,'label':label,'metric':m,**bootstrap([np.mean(v) for v in by.values()],9300+len(m))})
                for k in range(3):
                    by={}
                    for c in cells:
                        values=c['semantic']['per_motion']['r_precision_top1_top2_top3']
                        for row,v in zip(rows,values):by.setdefault(cluster_id(row['motion_id']),[]).append(float(v[k]))
                    per.append({'phase':phase,'model':model,'label':label,'metric':f'r_precision_top{k+1}',
                                **bootstrap([np.mean(v) for v in by.values()],9400+k)})
                for rec in per:comparisons.append(rec)

    # Paired physical and semantic contrasts against the phase-specific CFG1 baseline.
    paired=[]
    contrast_specs=[]
    for label in ('constant_2p75','constant_4p5','constant_equal_nominal',
                  'equal_nominal_early','equal_nominal_middle','equal_nominal_late',
                  'equal_reverse_mean_early','equal_reverse_mean_middle','equal_reverse_mean_late',
                  'equal_reverse_mean_constant'):
        contrast_specs.append(('b1',label,'cfg1'))
    for r in (8,24,41):contrast_specs.append(('b2',f'local_reverse_{r}','cfg1'))
    contrast_specs += [('b3','mar_early_late_ddpm','cfg1'),('b3','mar_late_late_ddpm','cfg1'),
                       ('b3','mar_late_late_ddpm','mar_early_late_ddpm')]
    for stage in ('early','middle','late'):
        contrast_specs.append(('b1',f'equal_nominal_{stage}','constant_equal_nominal'))
        contrast_specs.append(('b1',f'equal_reverse_mean_{stage}','equal_reverse_mean_constant'))
    local_all=[]
    reverse_coefficients=create_beta_coefficients()
    for phase,model in [(p,m) for p in PHASES for m in ('B_VLB','C_VLB_physics')]:
        for phase0,label,control in contrast_specs:
            if phase0!=phase:continue
            deltas={m:{} for m in PHYSICAL}; semd={m:{} for m in ('clip_alignment','matching_distance')}
            local_motion=[]
            for seed in (712046,712047):
                a=metrics.get(f'{phase}|{model}|{label}|seed{seed}')
                b=metrics.get(f'{phase}|{model}|{control}|seed{seed}')
                if a is None or b is None:continue
                for motion_index,(ra,rb,da,db) in enumerate(zip(a['physical'],b['physical'],a['derived'],b['derived'])):
                    cid=cluster_id(ra['motion_id']);motion_entry={'motion_id':ra['motion_id'],'seed':seed}
                    for m in PHYSICAL:
                        va=get_metric(ra,da,m);vb=get_metric(rb,db,m)
                        if va is not None and vb is not None:
                            deltas[m].setdefault(cid,[]).append(float(va-vb));motion_entry[m+'_delta']=float(va-vb)
                    for m in semd:
                        va=a['semantic']['per_motion'][m][motion_index]
                        vb=b['semantic']['per_motion'][m][motion_index]
                        semd[m].setdefault(cid,[]).append(float(va-vb));motion_entry[m+'_delta']=float(va-vb)
                    local_motion.append(motion_entry)
            for m,by in deltas.items():
                paired.append({'phase':phase,'model':model,'contrast':f'{label}_minus_{control}','metric':m,
                               **bootstrap([np.mean(v) for v in by.values()],9500+len(m)+len(label))})
            for m,by in semd.items():
                paired.append({'phase':phase,'model':model,'contrast':f'{label}_minus_{control}','metric':m,
                               **bootstrap([np.mean(v) for v in by.values()],9600+len(m)+len(label))})
            if phase=='b2' and label.startswith('local_reverse_'):
                r=int(label.rsplit('_',1)[1]);a=metrics[f'{phase}|{model}|{label}|seed712046']['cell'];
                b2_details=[]
                for seed in (712046,712047):
                    current=metrics.get(f'{phase}|{model}|{label}|seed{seed}')
                    baseline=metrics.get(f'{phase}|{model}|cfg1|seed{seed}')
                    if not current or not baseline:continue
                    ccell=current['cell'];bcell=baseline['cell']
                    aa=np.load(ccell['file'],allow_pickle=False);bb=np.load(bcell['file'],allow_pickle=False)
                    delta_lat=(aa['latents'].astype(np.float32)-bb['latents'].astype(np.float32))
                    state_a=np.load(ccell['state_file'],allow_pickle=False);state_b=np.load(bcell['state_file'],allow_pickle=False)
                    key=f'0_{r}';mu_a=state_a[key+'_mean'];mu_b=state_b[key+'_mean'];groups=state_a[key+'_token_groups'].astype(int)
                    immediate={i:float(np.linalg.norm((mu_a[groups==i]-mu_b[groups==i]).reshape(-1,512),axis=1).sum()) for i in np.unique(groups)}
                    rec=next(s for s in ccell['guidance_budget']['stages'] if s['mar_index']==0 and s['reverse_index']==r)
                    recorded=rec['per_group_additional_cfg_displacement_sum']
                    for i,row in enumerate(rows):
                        i0=i
                        if i0 not in immediate:continue
                        metric_delta={}
                        for m in ('contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm','contact_speed_cm_s','root_foot_cancellation'):
                            va=get_metric(current['physical'][i0],current['derived'][i0],m)
                            vb=get_metric(baseline['physical'][i0],baseline['derived'][i0],m)
                            metric_delta[m]=None if va is None or vb is None else float(va-vb)
                        final_lat=float(np.linalg.norm(delta_lat[i0])/np.sqrt(delta_lat[i0].size))
                        length=int(row['frames'])
                        joints_a=mar.recover_from_ric(aa['physical_motions'][i0,:length])
                        joints_b=mar.recover_from_ric(bb['physical_motions'][i0,:length])
                        root_a=joints_a[:,0][:,[0,2]];root_b=joints_b[:,0][:,[0,2]]
                        droot_v=np.diff(root_a-root_b,axis=0)*20
                        rel_a=joints_a[:,[7,8]][:,:,[0,2]]-joints_a[:,0:1][:,:,[0,2]]
                        rel_b=joints_b[:,[7,8]][:,:,[0,2]]-joints_b[:,0:1][:,:,[0,2]]
                        drel_v=np.diff(rel_a-rel_b,axis=0)*20
                        heights_a=joints_a[:-1,[7,8],1];heights_b=joints_b[:-1,[7,8],1]
                        active=((heights_a>=-.06)&(heights_a<=.06))|((heights_b>=-.06)&(heights_b<=.06))
                        root_broadcast=np.broadcast_to(droot_v[:,None,:],drel_v.shape)
                        dot=(root_broadcast*drel_v).sum(-1)
                        denom=np.linalg.norm(root_broadcast,axis=-1)*np.linalg.norm(drel_v,axis=-1)
                        valid=active&(denom>1e-9)
                        direction_cos=float(np.mean(dot[valid]/denom[valid])) if valid.any() else None
                        residual=np.linalg.norm(root_broadcast+drel_v,axis=-1)
                        norm_sum=np.linalg.norm(root_broadcast,axis=-1)+np.linalg.norm(drel_v,axis=-1)
                        cancel_ratio=float(residual[active].sum()/max(norm_sum[active].sum(),1e-9)) if active.any() else None
                        joint_rms=float(np.sqrt(np.mean((joints_a-joints_b)**2)))
                        rel_joint_a=joints_a-joints_a[:,0:1]
                        rel_joint_b=joints_b-joints_b[:,0:1]
                        relative_joint_rms=float(np.sqrt(np.mean((rel_joint_a-rel_joint_b)**2)))
                        b2_details.append({'model':model,'seed':seed,'motion_id':row['motion_id'],'reverse_index':r,
                            'a_t':float(reverse_coefficients[r]),
                            'immediate_mean_displacement_l2_sum':immediate[i0],
                            'recorder_reverse_mean_budget':float(reverse_coefficients[r]*recorded.get(str(i0),0.)),
                            'immediate_mean_to_recorder_ratio':immediate[i0]/max(float(reverse_coefficients[r]*recorded.get(str(i0),0.)),1e-9),
                            'final_latent_rms_delta':final_lat,'final_joint_rms_delta_m':joint_rms,
                            'final_root_relative_joint_rms_delta_m':relative_joint_rms,
                            'root_relative_foot_response_direction_cosine':direction_cos,
                            'root_foot_response_cancellation_ratio':cancel_ratio,
                            'physical_metric_delta':metric_delta,
                            'contact_drift_delta_per_immediate_l2':None if metric_delta['contact_low_frequency_drift_cm_s'] is None else metric_delta['contact_low_frequency_drift_cm_s']/max(immediate[i0],1e-9),
                            'contact_jitter_delta_per_immediate_l2':None if metric_delta['contact_high_frequency_jitter_cm'] is None else metric_delta['contact_high_frequency_jitter_cm']/max(immediate[i0],1e-9)})
                local_all.extend(b2_details)
    # Local counterfactual response summaries; averages repeated seeds within source motion.
    local_summary=[]
    for model in ('B_VLB','C_VLB_physics'):
      for r in (8,24,41):
        these=[x for x in local_all if x['model']==model and x['reverse_index']==r]
        for metric in ('immediate_mean_to_recorder_ratio','immediate_mean_displacement_l2_sum',
                       'final_latent_rms_delta','final_joint_rms_delta_m',
                       'final_root_relative_joint_rms_delta_m','root_relative_foot_response_direction_cosine',
                       'root_foot_response_cancellation_ratio','contact_drift_delta_per_immediate_l2',
                       'contact_jitter_delta_per_immediate_l2'):
            by={}
            for x in these:
                v=x.get(metric)
                if v is not None and np.isfinite(v):by.setdefault(cluster_id(x['motion_id']),[]).append(float(v))
            local_summary.append({'model':model,'reverse_index':r,'metric':metric,
                                  **bootstrap([np.mean(v) for v in by.values()],9710+r+len(metric))})
        for metric,denom in (('final_latent_rms_delta','immediate_mean_displacement_l2_sum'),
                             ('final_joint_rms_delta_m','immediate_mean_displacement_l2_sum'),
                             ('final_root_relative_joint_rms_delta_m','immediate_mean_displacement_l2_sum')):
            by={}
            for x in these:
                value=x.get(metric);scale=x.get(denom)
                if value is not None and scale and np.isfinite(value):by.setdefault(cluster_id(x['motion_id']),[]).append(float(value/scale))
            local_summary.append({'model':model,'reverse_index':r,'metric':metric+'_per_immediate_mean_l2',
                                  **bootstrap([np.mean(v) for v in by.values()],9790+r+len(metric))})
    budget_rows=[]
    for phase,manifest in manifests.items():
      for cell in manifest['cells']:
        stages=cell.get('guidance_budget',{}).get('stages',[])
        if not stages:continue
        nominal=sum(float(s['scale']-1) for s in stages)
        token_nominal=sum(float(s['scale']-1)*int(s['selected_tokens']) for s in stages)
        old=sum(float(s['additional_cfg_displacement_sum']) for s in stages)
        corrected=sum(float(s['additional_cfg_displacement_sum'])*reverse_coefficients[int(s['reverse_index'])] for s in stages)
        by_stage={'highest_noise_third':0.,'middle_third':0.,'lowest_noise_third':0.}
        by_mar={}
        for s in stages:
            r=int(s['reverse_index']);name='highest_noise_third' if r<17 else 'middle_third' if r<33 else 'lowest_noise_third'
            value=float(s['additional_cfg_displacement_sum'])*reverse_coefficients[r]
            by_stage[name]+=value;by_mar[int(s['mar_index'])]=by_mar.get(int(s['mar_index']),0.)+value
        budget_rows.append({'phase':phase,'model':cell['model'],'label':cell['label'],'seed':cell['seed'],
            'nominal_grid_budget':nominal,'nominal_selected_token_budget':token_nominal,
            'original_realized_direction_budget':old,'reverse_mean_displacement_budget':corrected,
            'selected_token_events':sum(int(s['selected_tokens']) for s in stages),
            'reverse_mean_budget_by_interval':by_stage,'reverse_mean_budget_by_mar_iteration':by_mar,
            'scale':cell.get('intervention',{}).get('scale')})
    summary={'panel_n':len(rows),'models':['B_VLB','C_VLB_physics'],'seeds':[712046,712047],
             'bootstrap':{'draws':4000,'cluster':'source motion IDs, paired seed deltas averaged within source cluster'},
             'summary':comparisons,'paired_contrasts':paired,'budgets':budget_rows,
             'local_counterfactual_summary':local_summary,
             'metric_caveats':['B6 contact is a learned proxy, not ground truth.','Geometric near-floor speed and root-foot cancellation use a fixed floor threshold and can misclassify low swing poses.','FID and diversity are descriptive at n=64; no cluster interval is asserted.']}
    (ART/'causal_intervention_results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (ART/'local_counterfactual_per_motion.json').write_text(json.dumps(local_all,indent=2,allow_nan=False)+'\n')
    # Compact tradeoff and intervention-response figures.
    make_plots(summary,metrics,manifests,mar)
    print('wrote',ART/'causal_intervention_results.json',flush=True)


def create_beta_coefficients():
    from diffusions.diffusion import create_diffusion
    return np.asarray(create_diffusion('50',noise_schedule='cosine',predict_xstart=True).posterior_mean_coef1,dtype=np.float64)[::-1]


def make_plots(summary,metrics,manifests,mar):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=ART/'figures';figdir.mkdir(parents=True,exist_ok=True)
    # B1 physical/semantic Pareto view.
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for model,marker in [('B_VLB','o'),('C_VLB_physics','s')]:
        for label in ('cfg1','constant_2p75','constant_4p5','constant_equal_nominal',
                      'equal_nominal_early','equal_nominal_middle','equal_nominal_late',
                      'equal_reverse_mean_early','equal_reverse_mean_middle','equal_reverse_mean_late',
                      'equal_reverse_mean_constant'):
            r=next((x for x in summary['summary'] if x['phase']=='b1' and x['model']==model and x['label']==label and x['metric']=='contact_low_frequency_drift_cm_s'),None)
            f=next((x for x in summary['summary'] if x['phase']=='b1' and x['model']==model and x['label']==label and x['metric']=='fid'),None)
            c=next((x for x in summary['summary'] if x['phase']=='b1' and x['model']==model and x['label']==label and x['metric']=='clip_alignment'),None)
            if not r or not f or r['mean'] is None:continue
            axes[0].scatter(f['mean'],r['mean'],marker=marker,label=f'{model}:{label}')
            if c and c.get('mean') is not None:axes[1].scatter(c['mean'],r['mean'],marker=marker,label=f'{model}:{label}')
    axes[0].set(xlabel='FID ↓',ylabel='Contact low-frequency drift (cm/s) ↓',title='MAR=1 physical–semantic tradeoff')
    axes[1].set(xlabel='CLIP alignment ↑',ylabel='Contact low-frequency drift (cm/s) ↓',title='Alignment vs physical proxy')
    for ax in axes:ax.grid(alpha=.25);ax.legend(fontsize=6,loc='best')
    fig.tight_layout();fig.savefig(figdir/'physical_semantic_tradeoffs.png',dpi=180);plt.close(fig)
    # Stage-specific physical response.
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    labels=[('equal_nominal_early','early'),('equal_nominal_middle','middle'),('equal_nominal_late','late')]
    for model,marker in [('B_VLB','o'),('C_VLB_physics','s')]:
        for stage_index,(key,name) in enumerate(labels):
            d=next((x for x in summary['paired_contrasts'] if x['phase']=='b1' and x['model']==model and x['contrast']==key+'_minus_constant_equal_nominal' and x['metric']=='contact_low_frequency_drift_cm_s'),None)
            j=next((x for x in summary['paired_contrasts'] if x['phase']=='b1' and x['model']==model and x['contrast']==key+'_minus_constant_equal_nominal' and x['metric']=='contact_high_frequency_jitter_cm'),None)
            if d and d['mean'] is not None:axes[0].errorbar(stage_index,d['mean'],yerr=[[d['mean']-d['ci95'][0]],[d['ci95'][1]-d['mean']]],marker=marker,capsize=3,label=model if stage_index==0 else None)
            if j and j['mean'] is not None:axes[1].errorbar(stage_index,j['mean'],yerr=[[j['mean']-j['ci95'][0]],[j['ci95'][1]-j['mean']]],marker=marker,capsize=3,label=model if stage_index==0 else None)
    axes[0].axhline(0,color='black',lw=.7);axes[1].axhline(0,color='black',lw=.7)
    axes[0].set(ylabel='Paired drift difference vs equal-nominal constant (cm/s)',title='Guidance location')
    axes[1].set(ylabel='Paired jitter difference vs equal-nominal constant (cm)',title='Guidance location')
    for ax in axes:ax.set_xticks([0,1,2],['early','middle','late'])
    for ax in axes:ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(figdir/'intervention_response_by_stage.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.3))
    for model,marker in [('B_VLB','o'),('C_VLB_physics','s')]:
        for ax,metric,title in zip(axes,
            ('final_latent_rms_delta','final_joint_rms_delta_m','contact_drift_delta_per_immediate_l2'),
            ('Final latent response','Final joint-space response (m)','Drift change per immediate mean displacement')):
            vals=[next((x for x in summary['local_counterfactual_summary'] if x['model']==model and x['reverse_index']==r and x['metric']==metric),None) for r in (8,24,41)]
            for r,v in zip((8,24,41),vals):
                if v and v.get('mean') is not None:
                    ax.errorbar(r,v['mean'],yerr=[[v['mean']-v['ci95'][0]],[v['ci95'][1]-v['mean']]],marker=marker,capsize=3,label=model if r==8 else None)
            ax.set_title(title);ax.set_xlabel('Reverse index (0 high noise → 49 low noise)');ax.grid(alpha=.25)
    axes[0].set_ylabel('RMS response');axes[1].set_ylabel('RMS response');axes[2].set_ylabel('Δ drift / sum ||Δμ||')
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(figdir/'local_counterfactual_propagation.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()

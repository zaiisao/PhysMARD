#!/usr/bin/env python3
"""Native physical/semantic evaluation and paired summaries for completed G2."""
import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
ENDPOINT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
PANEL = ENDPOINT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
REF = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
G2 = Path('/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance')
CAUSAL = Path('/disk4/jaehoon/MARDM/analysis/cfg_causal_intervention')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
EVAL_SCRIPT = Path('/home/sogang/.codex/worktrees/cfg-causal-intervention/MARDM/experiments/from_scratch/scripts/evaluate_cfg_causal_interventions.py')
PHYSICAL = ('contact_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm',
            'contact_coverage','episode_displacement_cm','geometry_near_ground_speed_mps',
            'near_ground_penetration_fraction','root_speed_mps','root_net_displacement_m',
            'swing_foot_speed_mps','joint_acceleration_mps2','motion_amplitude_m',
            'root_foot_cancellation','airborne_coverage','b6_grounded_probability',
            'b6_sticking_probability','b6_sliding_probability','b6_grounded_penetration_fraction')
SEMANTIC = ('clip_alignment','matching_distance','r_precision_top1','r_precision_top2','r_precision_top3')


def cluster_id(row):
    return str(row.get('source_cluster_id', row['motion_id'].split('_')[-1].lstrip('M')))


def bootstrap_cluster(values_by_cluster, seed, draws=4000):
    vals=np.asarray([float(np.mean(v)) for _,v in sorted(values_by_cluster.items()) if v],dtype=np.float64)
    if not len(vals):return {'n_source_clusters':0,'mean':None,'ci95':None}
    rng=np.random.default_rng(seed); sample=rng.choice(vals,(draws,len(vals)),replace=True).mean(1)
    return {'n_source_clusters':int(len(vals)),'mean':float(vals.mean()),'ci95':np.percentile(sample,[2.5,97.5]).tolist()}


def safe_json(obj):
    if isinstance(obj,dict):return {str(k):safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [safe_json(v) for v in obj]
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,(np.integer,)):return int(obj)
    if isinstance(obj,(np.floating,)):return float(obj)
    return obj


def local_immediate_metrics(archive, ae, eval_mean, eval_std, mar, support_point_positions):
    """Decode conditional/native/modified x0 under frozen conditional B6 weights."""
    device=next(ae.parameters()).device
    ctx=torch.as_tensor(archive['transition_full_motion_context'],device=device,dtype=torch.float32)
    native_dir=torch.as_tensor(archive['native_direction'],device=device,dtype=torch.float32)
    actual_dir=torch.as_tensor(archive['actual_direction'],device=device,dtype=torch.float32)
    pos=torch.as_tensor(archive['selected_positions'],device=device,dtype=torch.long)
    native=ctx.clone();native[pos[:,0],pos[:,1]]+=native_dir
    modified=ctx.clone();modified[pos[:,0],pos[:,1]]+=actual_dir
    with torch.no_grad():
        outputs=[]
        for z in (ctx,native,modified):
            feat=ae.decode(z.transpose(1,2))*eval_std+eval_mean
            outputs.append(feat.detach().cpu().float().numpy())
    rows=json.loads(PANEL.read_text()); rows=sorted(rows,key=lambda r:int(r['panel_index']))
    result={}
    for name,features in zip(('conditional','native','modified'),outputs):
        per=[]
        for i,row in enumerate(rows):
            length=int(row['frames']);j=mar.recover_from_ric(features[i,:length])
            L=j.shape[0]
            jt=torch.as_tensor(j,device=device,dtype=torch.float32)[None]
            ankle=jt[:,:,[7,8]].transpose(1,2).reshape(2,L,3)
            toe=jt[:,:,[10,11]].transpose(1,2).reshape(2,L,3)
            geom=torch.as_tensor(archive['fixed_contact_geometry'][i],device=device,dtype=torch.float32)
            pts=support_point_positions(ankle,toe,geom).reshape(1,2,L,3,3)[:,:,:,1:,:]
            u=pts.diff(dim=2)[...,[0,2]]
            root=jt[:,:,0][:,:,[0,2]].diff(dim=1)[:,None,:,None,:].expand_as(u)
            rel=u-root
            w=torch.as_tensor(archive['fixed_contact_sticking_weights'][i,:,:max(L-1,0)],device=device,dtype=torch.float32)[None]
            den=(2*w.sum()).clamp_min(1e-20)
            def rms(v):return float(((v.square()*w[...,None]).sum()/den).sqrt()*1000)
            dot=(root*rel*w[...,None]).sum()
            cos=float(dot/((root.square()*w[...,None]).sum()*(rel.square()*w[...,None]).sum()).clamp_min(1e-30).sqrt())
            per.append({'motion_id':row['motion_id'],'sticking_speed_mm':rms(u),'root_speed_mm':rms(root),
                        'relative_support_speed_mm':rms(rel),'root_relative_speed_cosine':cos})
        result[name]=per
    return result


def load_eval_modules(device):
    spec=importlib.util.spec_from_file_location('cfg_jacobian_causal_eval',EVAL_SCRIPT)
    evmod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=evmod;spec.loader.exec_module(evmod)
    mar,ev,glove,ui,b6=evmod.load_modules(device);mar.DEVICE=device
    ui_cfg=ui.Config(name='cfg_jacobian_guidance',arm='unrestricted')
    from models.AE import AE_models
    ae=AE_models['AE_Model'](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'])
    ae.requires_grad_(False)
    return evmod,mar,ev,glove,ui,ui_cfg,b6,ae


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--resume',action='store_true');ap.add_argument('--max-cells',type=int,default=0);args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; final evaluation must use the verified GPU environment')
    device=torch.device(args.device);torch.set_num_threads(4)
    evmod,mar,ev,glove,ui,ui_cfg,b6,ae=load_eval_modules(device)
    rows=sorted(json.loads(PANEL.read_text()),key=lambda r:int(r['panel_index']))
    panel_ids=[r['motion_id'] for r in rows]
    ref=np.load(REF,allow_pickle=False);ref_norm=ref['normalized_motions'][np.asarray([int(r['panel_index']) for r in rows])].astype(np.float32)
    ref_emb=mar.embeddings(ref_norm,rows,ev,glove)[1]
    eval_mean=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy'),device=device,dtype=torch.float32)
    eval_std=torch.as_tensor(np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy'),device=device,dtype=torch.float32)
    manifest=json.loads((G2/'g2_manifest.json').read_text())
    expected={(m,s) for m in ('B_VLB','C_VLB_physics') for s in (712046,712047)}
    actual={(c['model'],int(c['seed'])) for c in manifest['cells']}
    if not expected.issubset(actual) or len(manifest['cells'])!=64:raise RuntimeError('G2 manifest is incomplete')
    metric_path=G2/'g2_metrics_per_motion.json.gz'
    metrics=json.loads(gzip.decompress(metric_path.read_bytes())) if args.resume and metric_path.exists() else {}
    cell_lookup={}
    evaluated_now=0
    for cell in manifest['cells']:
        model=cell['model'];seed=int(cell['seed']);label=cell['label']
        key=f'{model}|{label}|seed{seed}'
        cell_lookup[key]=cell
        if key in metrics:continue
        a=np.load(cell['file'],allow_pickle=False)
        physical=a['physical_motions'].astype(np.float32)
        normalized=a['eval_normalized_motions'].astype(np.float32)
        per=mar.per_motion_physics(physical,rows,b6,ui,ui_cfg)
        derived=evmod.cancellation_and_geometry(physical,rows,mar)
        for x,y in zip(per,derived):x.update(y)
        sem=mar.semantic_metrics(normalized,rows,ref_emb,ev,glove,seed=seed)
        rec={'key':key,'model':model,'label':label,'seed':seed,'physical':per,'derived':derived,'semantic':sem,
             'file':cell['file'],'seconds':cell.get('seconds'),'noise_hash':cell.get('noise_hash'),
             'token_order_sha256':cell.get('token_order_sha256')}
        if label!='native_prepare':
            rec['immediate_fixed_contact_metrics']=local_immediate_metrics(a,ae,eval_mean,eval_std,mar,
                __import__('models.foot_contact.source.model',fromlist=['support_point_positions']).support_point_positions)
        metrics[key]=rec
        metric_path.write_bytes(gzip.compress(json.dumps(safe_json(metrics),separators=(',',':')).encode()))
        print('evaluated',key,flush=True)
        evaluated_now+=1
        if args.max_cells and evaluated_now>=args.max_cells:
            print('smoke limit reached; cached metrics are resumable',flush=True)
            return

    # Add the paired CFG=1 native reference from the already completed causal experiment.
    for model in ('B_VLB','C_VLB_physics'):
        for seed in (712046,712047):
            key=f'{model}|cfg1_reference|seed{seed}'
            if key in metrics:continue
            base_name='B_VLB' if model=='B_VLB' else 'C_VLB_physics'
            path=CAUSAL/f'generations/{base_name}_cfg1_mar1_seed{seed}.npz'
            if not path.exists():raise FileNotFoundError(path)
            a=np.load(path,allow_pickle=False);physical=a['physical_motions'].astype(np.float32);normalized=a['eval_normalized_motions'].astype(np.float32)
            per=mar.per_motion_physics(physical,rows,b6,ui,ui_cfg);derived=evmod.cancellation_and_geometry(physical,rows,mar)
            for x,y in zip(per,derived):x.update(y)
            sem=mar.semantic_metrics(normalized,rows,ref_emb,ev,glove,seed=seed)
            metrics[key]={'key':key,'model':model,'label':'cfg1_reference','seed':seed,'physical':per,'derived':derived,
                          'semantic':sem,'file':str(path),'noise_hash':manifest['cells'][0]['noise_hash']}
            metric_path.write_bytes(gzip.compress(json.dumps(safe_json(metrics),separators=(',',':')).encode()))
            print('evaluated',key,flush=True)

    contrasts=[];per_motion=[]
    intervention_labels=[f'{method}_reverse_{r}' for r in (8,24,41) for method in
        ('no_additional','native_reduced_gn_norm','first_order_equal','gn_equal','gn_unnormalized')]
    for model in ('B_VLB','C_VLB_physics'):
        labels=[('native_prepare','native_prepare')]+[(x,x) for x in intervention_labels]+[('cfg1_reference','cfg1_reference')]
        for label,_ in labels:
            cells=[metrics.get(f'{model}|{label}|seed{s}') for s in (712046,712047)]
            cells=[x for x in cells if x is not None]
            if len(cells)!=2:continue
            for m in PHYSICAL+SEMANTIC:
                by={};motion_values=[]
                for cell in cells:
                    for i,row in enumerate(rows):
                        if m in PHYSICAL:
                            v=evmod.get_metric(cell['physical'][i],cell['derived'][i],m)
                        else:
                            field={'r_precision_top1':0,'r_precision_top2':1,'r_precision_top3':2}.get(m)
                            v=cell['semantic']['per_motion'][m][i] if field is None else cell['semantic']['per_motion']['r_precision_top1_top2_top3'][i][field]
                        if v is not None and np.isfinite(v):by.setdefault(cluster_id(row),[]).append(float(v))
                contrasts.append({'model':model,'condition':label,'metric':m,**bootstrap_cluster(by,5311+len(label)+len(m))})
            contrasts.append({'model':model,'condition':label,'metric':'fid','mean':float(np.mean([c['semantic']['fid'] for c in cells])),
                               'seed_values':[float(c['semantic']['fid']) for c in cells]})

        refs={s:metrics[f'{model}|native_prepare|seed{s}'] for s in (712046,712047)}
        compare_labels=['cfg1_reference']+intervention_labels
        for label in compare_labels:
            for metric in PHYSICAL+SEMANTIC:
                by={}
                for seed in (712046,712047):
                    cur=metrics[f'{model}|{label}|seed{seed}'];base=refs[seed]
                    for i,row in enumerate(rows):
                        if metric in PHYSICAL:
                            va=evmod.get_metric(cur['physical'][i],cur['derived'][i],metric)
                            vb=evmod.get_metric(base['physical'][i],base['derived'][i],metric)
                        else:
                            fi={'r_precision_top1':0,'r_precision_top2':1,'r_precision_top3':2}.get(metric)
                            if fi is None:
                                va=cur['semantic']['per_motion'][metric][i];vb=base['semantic']['per_motion'][metric][i]
                            else:
                                va=cur['semantic']['per_motion']['r_precision_top1_top2_top3'][i][fi]
                                vb=base['semantic']['per_motion']['r_precision_top1_top2_top3'][i][fi]
                        if va is None or vb is None:continue
                        delta=float(va-vb);by.setdefault(cluster_id(row),[]).append(delta)
                        per_motion.append({'model':model,'condition':label,'metric':metric,'motion_id':row['motion_id'],'seed':seed,'delta_vs_native':delta})
                contrasts.append({'model':model,'contrast':f'{label}_minus_native_prepare','metric':metric,
                                 **bootstrap_cluster(by,7413+len(label)+len(metric))})

    summary={'device':torch.cuda.get_device_name(device),'n_panel':len(rows),'panel_ids':panel_ids,
             'source_cluster_count':len({cluster_id(r) for r in rows}),
             'checkpoint_provenance':manifest['models'],'noise_bank_hashes':{
                 str(s):next(c['noise_hash'] for c in manifest['cells'] if c['seed']==s) for s in (712046,712047)},
             'metrics_per_motion':str(metric_path),'contrasts':contrasts,'paired_per_motion_deltas':per_motion,
             'fid_note':'FID uses a 64-motion development panel and two seeds; descriptive only.'}
    out=G2/'g2_paired_statistics.json';out.write_text(json.dumps(safe_json(summary),indent=2,allow_nan=False)+'\n')
    print('summary',out,flush=True)


if __name__=='__main__':main()

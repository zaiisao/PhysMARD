#!/usr/bin/env python3
"""Package compact paired G1/G2/G3 numerical results and figures."""
import csv, gzip, json, zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
G1=ROOT/'experiments/from_scratch/diagnostics/cfg_jacobian_guidance/G1_mobile_reproduction_summary.json'
G2=Path('/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance')
G3=Path('/disk4/jaehoon/MARDM/analysis/cfg_jacobian_guidance_g3')
OUT=ROOT/'experiments/from_scratch/diagnostics/cfg_jacobian_guidance'
OUT.mkdir(parents=True,exist_ok=True)
PHYS=('contact_speed_cm_s','contact_low_frequency_drift_cm_s','contact_high_frequency_jitter_cm',
      'contact_coverage','episode_displacement_cm','geometry_near_ground_speed_mps',
      'near_ground_penetration_fraction','root_speed_mps','root_net_displacement_m',
      'swing_foot_speed_mps','joint_acceleration_mps2','motion_amplitude_m','root_foot_cancellation',
      'airborne_coverage','b6_grounded_probability','b6_sticking_probability','b6_sliding_probability',
      'b6_grounded_penetration_fraction','clip_alignment','matching_distance','r_precision_top1',
      'r_precision_top2','r_precision_top3')
IMMEDIATE=('sticking_speed_mm','root_speed_mm','relative_support_speed_mm','root_relative_speed_cosine')

def cluster_for(mid):
    return str(mid).split('_')[-1].lstrip('M')

def boot(rows, valkey, seed=712, draws=4000):
    by={}
    for r in rows:
        v=r.get(valkey); c=r.get('source_cluster_id',cluster_for(r['motion_id']))
        if v is not None and np.isfinite(v):by.setdefault(str(c),[]).append(float(v))
    x=np.asarray([np.mean(v) for _,v in sorted(by.items())])
    if not len(x):return {'n_source_clusters':0,'mean':None,'ci95':None}
    q=np.random.default_rng(seed).choice(x,(draws,len(x)),replace=True).mean(1)
    return {'n_source_clusters':len(x),'mean':float(x.mean()),'ci95':np.percentile(q,[2.5,97.5]).tolist()}

def csv_gz(path, fields, rows):
    with gzip.open(path,'wt',newline='',compresslevel=6) as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def load_json(path):return json.loads(Path(path).read_text())

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    g2=load_json(G2/'g2_paired_statistics.json')
    raw=json.loads(gzip.decompress((G2/'g2_metrics_per_motion.json.gz').read_bytes()))
    g2manifest=load_json(G2/'g2_manifest.json')
    g3m=load_json(G3/'g2_manifest.json')
    panel={str(x['motion_id']):x for x in sorted(load_json(Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json')),key=lambda r:int(r['panel_index']))}
    # Preserve every paired terminal per-motion delta for all intervention conditions.
    terminal=[]
    for r in g2['paired_per_motion_deltas']:
        if r['metric'] not in PHYS:continue
        terminal.append({'model':r['model'],'condition':r['condition'],'metric':r['metric'],
            'motion_id':r['motion_id'],'source_cluster_id':cluster_for(r['motion_id']),
            'seed':r['seed'],'delta_vs_native_cm_or_metric':r['delta_vs_native']})
    csv_gz(OUT/'g2_terminal_per_motion.csv.gz',list(terminal[0]),terminal)

    # Frozen-contact immediate clean-prediction changes, paired within each branch.
    immediate=[]
    for rec in raw.values():
        if 'immediate_fixed_contact_metrics' not in rec:continue
        im=rec['immediate_fixed_contact_metrics'];base=im['native'];mod=im['modified'];cond=im['conditional']
        for i,(b,m,c) in enumerate(zip(base,mod,cond)):
            row={'model':rec['model'],'condition':rec['label'],'seed':rec['seed'],
                 'reverse_index':int(rec['label'].rsplit('_',1)[1]),'motion_id':b['motion_id'],
                 'source_cluster_id':cluster_for(b['motion_id'])}
            for metric in IMMEDIATE:
                delta=float(m[metric]-b[metric]);row[metric+'_modified_minus_native']=delta
                row[metric+'_native']=float(b[metric]);row[metric+'_modified']=float(m[metric]);row[metric+'_conditional']=float(c[metric])
            denom=b['sticking_speed_mm']-c['sticking_speed_mm']
            row['local_sticking_degradation_removed_fraction']=float(1-(m['sticking_speed_mm']-c['sticking_speed_mm'])/denom) if abs(denom)>1e-9 else None
            immediate.append(row)
    csv_gz(OUT/'g2_immediate_per_motion.csv.gz',list(immediate[0]),immediate)

    # Recalculate actual one-step DDPM posterior-mean budgets from saved directions.
    budgets=[]
    for cell in g2manifest['cells']:
        if cell['label']=='native_prepare':continue
        a=np.load(cell['file'],allow_pickle=False);coef=float(a['posterior_mean_coef1'])
        pos=a['selected_positions'].astype(int);actual=a['actual_direction'].astype(np.float64)
        native=a['native_direction'].astype(np.float64)
        an=np.linalg.norm(actual,axis=1);nn=np.linalg.norm(native,axis=1)
        bymotion={}
        for i in range(len(panel)):
            ix=pos[:,0]==i
            if not ix.any():continue
            ab=float(coef*an[ix].sum());nb=float(coef*nn[ix].sum())
            bymotion[i]=(int(ix.sum()),ab,nb)
            budgets.append({'model':cell['model'],'condition':cell['label'],'seed':int(cell['seed']),
                'reverse_index':int(a['reverse_index']),'diffusion_timestep':49-int(a['reverse_index']),
                'motion_id':a['motion_ids'][i],'selected_tokens':int(ix.sum()),
                'posterior_mean_budget':ab,'native_posterior_mean_budget':nb,
                'budget_ratio_to_native':ab/max(nb,1e-30)})
        total=float(coef*an.sum());native_total=float(coef*nn.sum())
        cell['_budget']={'posterior_mean_budget':total,'native_posterior_mean_budget':native_total,
                         'budget_ratio_to_native':total/max(native_total,1e-30),'selected_tokens':int(len(pos)),
                         'posterior_mean_coef1':coef,'diffusion_timestep':49-int(a['reverse_index'])}
    csv_gz(OUT/'g2_guidance_budget_per_motion.csv.gz',list(budgets[0]),budgets)

    # Per-motion propagation traces, with decoded/contact data only at sampled trace stages.
    traces=[]
    for cell in g3m['cells']:
        p=cell.get('propagation_file')
        if not p or not Path(p).exists():continue
        method,_,rstr=cell['label'].rpartition('_reverse_');target=int(rstr)
        for step in json.loads(Path(p).read_text()):
            for q in step['latent_differences']:
                row={'model':cell['model'],'condition':method,'seed':int(cell['seed']),
                     'target_reverse_index':target,'reverse_index':int(step['reverse_index']),
                     'motion_id':q['motion_id'],'source_cluster_id':cluster_for(q['motion_id'])}
                for k in ('x_t_rms','posterior_mean_rms','sample_rms','pred_xstart_rms',
                          'sample_over_initial_mean_norm','sample_initial_mean_cosine','decoded_joint_rms_mm'):
                    if k in q:row[k]=q[k]
                for k,v in q.get('fixed_contact_delta_vs_native',{}).items():row[k+'_delta_vs_native']=v
                traces.append(row)
    if traces:csv_gz(OUT/'g3_propagation_per_motion.csv.gz',list(traces[0]),traces)

    # Cluster-bootstrap summaries for local response and sampled propagation stages.
    immediate_summary=[]
    groupkeys=sorted({(r['model'],r['condition'],r['reverse_index']) for r in immediate})
    for model,condition,rev in groupkeys:
        group=[r for r in immediate if (r['model'],r['condition'],r['reverse_index'])==(model,condition,rev)]
        for metric in IMMEDIATE+('local_sticking_degradation_removed_fraction',):
            key=metric+'_modified_minus_native' if metric in IMMEDIATE else metric
            if metric=='local_sticking_degradation_removed_fraction':
                by={}
                for q in group:
                    cid=q['source_cluster_id'];v=by.setdefault(cid,{'benefit':[],'native_degradation':[]})
                    v['benefit'].append(q['sticking_speed_mm_native']-q['sticking_speed_mm_modified'])
                    v['native_degradation'].append(q['sticking_speed_mm_native']-q['sticking_speed_mm_conditional'])
                cluster=sorted(by);rng=np.random.default_rng(301+len(condition)+len(metric));ratios=[]
                def ratio(ids):
                    num=np.mean([np.mean(by[c]['benefit']) for c in ids])
                    den=np.mean([np.mean(by[c]['native_degradation']) for c in ids])
                    return float(num/den) if abs(den)>1e-8 else None
                point=ratio(cluster)
                for ids in rng.choice(cluster,(4000,len(cluster)),replace=True):
                    v=ratio(ids)
                    if v is not None and np.isfinite(v):ratios.append(v)
                immediate_summary.append({'model':model,'condition':condition,'reverse_index':rev,'metric':metric,
                    'n_source_clusters':len(cluster),'mean':point,'ci95':np.percentile(ratios,[2.5,97.5]).tolist() if ratios else None,
                    'aggregation':'ratio of source-cluster means; avoids averaging unstable per-motion ratios'})
            else:
                immediate_summary.append({'model':model,'condition':condition,'reverse_index':rev,'metric':metric,
                    **boot(group,key,seed=301+len(condition)+len(metric))})
    trace_summary=[]
    tracegroups=sorted({(r['model'],r['condition'],r['target_reverse_index'],r['reverse_index']) for r in traces
                        if r.get('decoded_joint_rms_mm') is not None})
    for model,condition,target,rev in tracegroups:
        group=[r for r in traces if (r['model'],r['condition'],r['target_reverse_index'],r['reverse_index'])==(model,condition,target,rev)]
        for metric in ('decoded_joint_rms_mm','sticking_speed_mm_delta_vs_native','root_speed_mm_delta_vs_native',
                       'relative_support_speed_mm_delta_vs_native','root_relative_speed_cosine_delta_vs_native',
                       'posterior_mean_rms','sample_rms','pred_xstart_rms','sample_over_initial_mean_norm'):
            if not any(metric in r for r in group):continue
            trace_summary.append({'model':model,'condition':condition,'target_reverse_index':target,
                'reverse_index':rev,'metric':metric,**boot(group,metric,seed=571+len(condition)+len(metric))})
    g2_native_seconds=[float(c['seconds']) for c in g2manifest['cells'] if c['label']=='native_prepare']
    g2_branch_seconds=[float(c['seconds']) for c in g2manifest['cells'] if c['label']!='native_prepare']
    g3_branch_seconds=[float(c['seconds']) for c in g3m['cells'] if c['label']!='native_prepare' and c.get('seconds') is not None]
    profiled=[c for c in g3m['cells'] if c.get('additional_peak_allocated_bytes') is not None]
    runtime={'device':g2manifest.get('device'),
      'g2_native_prepare_seconds':{'median':float(np.median(g2_native_seconds)),'range':[float(min(g2_native_seconds)),float(max(g2_native_seconds))]},
      'g2_single_transition_branch_seconds':{'median':float(np.median(g2_branch_seconds)),'p95':float(np.percentile(g2_branch_seconds,95))},
      'g3_traced_branch_seconds':{'median':float(np.median(g3_branch_seconds)),'p95':float(np.percentile(g3_branch_seconds,95))},
      'g3_representative_memory_measurement':None}
    if profiled:
      c=profiled[0];runtime['g3_representative_memory_measurement']={
        'cell':c['key'],'allocated_before_bytes':int(c['allocated_before_bytes']),
        'peak_allocated_bytes':int(c['peak_allocated_bytes']),
        'additional_peak_allocated_bytes':int(c['additional_peak_allocated_bytes']),
        'peak_total_gib':float(c['peak_allocated_bytes']/2**30),
        'additional_peak_gib':float(c['additional_peak_allocated_bytes']/2**30),
        'scope':'single B checkpoint, seed 712046, GN equal-norm, reverse index 8; includes model, AE, B6, sampler, and trace callback'}
    native_cells=[c for c in g2manifest['cells'] if c['label']=='native_prepare']
    config={'reference_commit':'44d8b065528637d4952ebc35a5e8f33723a31e71',
      'task_branch':'research/cfg-jacobian-guidance','training_or_finetuning':False,
      'models':g2manifest['models'],'ae_checkpoint_sha256':g2manifest.get('ae_checkpoint_sha256'),
      'b6_checkpoint_sha256':g2manifest.get('b6_checkpoint_sha256'),
      'device':g2manifest.get('device'),'panel_size':len(g2manifest['panel_ids']),
      'panel_ids':g2manifest['panel_ids'],'seeds':[712046,712047],'mar_iterations':1,
      'ddpm_steps':50,'cfg_scale':2.75,'temperature':1.0,
      'reverse_index_order':'0 is highest-noise diffusion timestep 49; reverse index increases toward terminal timestep 0; diffusion_timestep=49-reverse_index',
      'intervention_reverse_indices':[8,24,41],
      'intervention_methods':['no_additional','native_reduced_gn_norm','first_order_equal','gn_equal','gn_unnormalized'],
      'primary_method':'gn_equal','relative_regularization_strength':1.0,'krylov_dimension':7,
      'posterior_mean_budget':'sum over selected tokens of norm(a_t * actual_clean_latent_direction); a_t is saved direct-z0 DDPM posterior_mean_coef1',
      'selected_token_counts_total_per_cell':int(sum(x['selected_tokens'] for x in budgets if x['model']=='B_VLB' and x['seed']==712046 and x['condition']=='gn_equal_reverse_8')),
      'normalization':g2manifest.get('normalization'),
      'noise_bank_sha256':{str(s):next(c['noise_hash'] for c in native_cells if int(c['seed'])==s) for s in (712046,712047)},
      'token_order_sha256':{str(s):next(c['token_order_sha256'] for c in native_cells if int(c['seed'])==s) for s in (712046,712047)}}
    (OUT/'experiment_config.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')

    # Compact aggregate summary, retaining G2 paired tests and response profiles.
    selected=[]
    for x in g2['contrasts']:
        if x.get('contrast','').endswith('_minus_native_prepare') and x['metric'] in PHYS:
            selected.append(x)
    indexed={(r['model'],r['condition'],r['metric'],r['motion_id'],int(r['seed'])):float(r['delta_vs_native'])
             for r in g2['paired_per_motion_deltas'] if r['metric'] in PHYS}
    direct=[]
    controls=('native_reduced_gn_norm','first_order_equal','no_additional','gn_unnormalized')
    for model in ('B_VLB','C_VLB_physics'):
      for rev in (8,24,41):
       primary=f'gn_equal_reverse_{rev}'
       for control in controls:
        c=f'{control}_reverse_{rev}'
        for metric in PHYS:
         vals=[]
         for seed in (712046,712047):
          for mid in g2['panel_ids']:
           a=indexed.get((model,primary,metric,mid,seed));b=indexed.get((model,c,metric,mid,seed))
           if a is not None and b is not None:vals.append({'model':model,'condition':f'{primary}_minus_{c}',
             'metric':metric,'motion_id':mid,'source_cluster_id':cluster_for(mid),'seed':seed,'value':a-b})
         if vals:direct.append({'model':model,'contrast':f'{primary}_minus_{c}','metric':metric,**boot(vals,'value',seed=813+len(primary)+len(c)+len(metric))})
    summary={'n_panel':g2['n_panel'],'source_cluster_count':g2['source_cluster_count'],
       'device':g2['device'],'checkpoint_provenance':g2['checkpoint_provenance'],
       'noise_bank_hashes':g2['noise_bank_hashes'],'fid_note':g2['fid_note'],
       'experiment_configuration':config,
       'fid_descriptive':[x for x in g2['contrasts'] if x['metric']=='fid'],
       'actual_posterior_mean_guidance_budgets':[{'model':c['model'],'condition':c['label'],'seed':c['seed'],
         'reverse_index':int(c['label'].rsplit('_',1)[1]),**c['_budget']}
         for c in g2manifest['cells'] if '_budget' in c],
       'terminal_paired_contrasts':selected,'direct_method_comparisons':direct,
       'immediate_fixed_contact_contrasts':immediate_summary,
       'propagation_trace_contrasts':trace_summary,
       'runtime_and_memory':runtime,
       'g3_cells_complete':sum(bool(c.get('propagation_file') and Path(c['propagation_file']).exists()) for c in g3m['cells']),
       'g3_cells_expected':60}
    (OUT/'paired_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

    # Plot terminal physical/semantic trade-offs by intervention and model.
    fig,ax=plt.subplots(figsize=(10,6))
    colors={'B_VLB':'#2878B5','C_VLB_physics':'#D1495B'}
    for model in colors:
        for rev,marker in zip((8,24,41),('o','s','^')):
            for method,ls in [('gn_equal','GN equal norm'),('native_reduced_gn_norm','Reduced native')]:
                label=f'{model} {method} r{rev}'
                x=next((z for z in selected if z['model']==model and z.get('contrast')==f'{method}_reverse_{rev}_minus_native_prepare' and z['metric']=='contact_speed_cm_s'),None)
                y=next((z for z in selected if z['model']==model and z.get('contrast')==f'{method}_reverse_{rev}_minus_native_prepare' and z['metric']=='clip_alignment'),None)
                if x and y:ax.errorbar(x['mean'],y['mean'],
                    xerr=[[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]],
                    yerr=[[y['mean']-y['ci95'][0]],[y['ci95'][1]-y['mean']]],
                    color=colors[model],marker=marker,alpha=.9,capsize=2,
                    label=label if method=='gn_equal' else None)
    ax.axvline(0,color='0.5',lw=.8);ax.axhline(0,color='0.5',lw=.8)
    ax.set_xlabel('Terminal B6 contact speed change vs native CFG (cm/s; lower is better)')
    ax.set_ylabel('CLIP alignment change vs native CFG (higher is better)')
    ax.set_title('Terminal physical–semantic trade-off (64-motion development panel)')
    ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(OUT/'terminal_physical_semantic_tradeoff.png',dpi=180);plt.close(fig)

    # Local versus final response for equal-norm GN interventions.
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharex=True,sharey=True)
    for ax,rev in zip(axes,(8,24,41)):
        for model in colors:
            a=next((z for z in immediate_summary if z['model']==model and z['condition']==f'gn_equal_reverse_{rev}' and z['metric']=='sticking_speed_mm'),None)
            b=next((z for z in selected if z['model']==model and z.get('contrast')==f'gn_equal_reverse_{rev}_minus_native_prepare' and z['metric']=='contact_speed_cm_s'),None)
            if a and b:ax.errorbar(a['mean'],b['mean'],xerr=[[a['mean']-a['ci95'][0]],[a['ci95'][1]-a['mean']]],
                yerr=[[b['mean']-b['ci95'][0]],[b['ci95'][1]-b['mean']],],fmt='o',color=colors[model],capsize=3,label=model)
        ax.axvline(0,color='0.5',lw=.8);ax.axhline(0,color='0.5',lw=.8);ax.set_title(f'reverse index {rev}',fontsize=11)
        ax.set_xlabel('Immediate sticking-speed change (mm; modified − native)')
    axes[0].set_ylabel('Terminal B6 contact-speed change (cm/s)')
    axes[-1].legend(fontsize=8);fig.suptitle('Immediate local correction versus terminal response',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(OUT/'local_to_terminal_response.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,2,figsize=(11,10),sharex='col')
    for row,rev in enumerate((8,24,41)):
      for col,metric in enumerate(('decoded_joint_rms_mm','sticking_speed_mm_delta_vs_native')):
       ax=axes[row,col]
       for model in colors:
        points=sorted([z for z in trace_summary if z['model']==model and z['condition']=='gn_equal' and
          z['target_reverse_index']==rev and z['metric']==metric],key=lambda z:z['reverse_index'])
        if not points:continue
        xs=[z['reverse_index'] for z in points];ys=[z['mean'] for z in points]
        lo=[y-z['ci95'][0] for y,z in zip(ys,points)];hi=[z['ci95'][1]-y for y,z in zip(ys,points)]
        ax.errorbar(xs,ys,yerr=[lo,hi],marker='o',capsize=3,color=colors[model],label=model)
       ax.axhline(0,color='0.5',lw=.8);ax.set_title(f'target r={rev} | '+('decoded joint RMS (mm)' if col==0 else 'fixed sticking displacement change (mm)'),fontsize=10)
       ax.set_ylabel('RMS (mm)' if col==0 else 'Modified − native (mm)')
       if row==2:ax.set_xlabel('Reverse index (increases toward terminal step)')
       if row==0 and col==1:ax.legend(fontsize=8)
    fig.suptitle('Single-step GN propagation on paired native trajectories',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.97],h_pad=2.2);fig.savefig(OUT/'propagation_response_by_stage.png',dpi=180);plt.close(fig)

    # Save G1 and compact G2/G3 tables plus figures in a portable archive.
    files=[G1,OUT/'experiment_config.json',OUT/'paired_summary.json',OUT/'g2_terminal_per_motion.csv.gz',OUT/'g2_immediate_per_motion.csv.gz',OUT/'g2_guidance_budget_per_motion.csv.gz',
           OUT/'g3_propagation_per_motion.csv.gz',OUT/'terminal_physical_semantic_tradeoff.png',OUT/'local_to_terminal_response.png',
           OUT/'propagation_response_by_stage.png']
    with zipfile.ZipFile(OUT/'cfg_jacobian_guidance_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            if Path(p).exists():z.write(p,Path(p).name)
    print(json.dumps({'out':str(OUT),'terminal_rows':len(terminal),'immediate_rows':len(immediate),
       'trace_rows':len(traces),'g3_complete_cells':summary['g3_cells_complete']},indent=2))

if __name__=='__main__':main()

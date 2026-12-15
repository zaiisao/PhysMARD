#!/usr/bin/env python3
"""Aggregate checkpoint attention probes and Scheme 1 objective gradients."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import statistics

def rows(path):
    return list(csv.DictReader(path.open())) if path.exists() else []

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return float('nan')

def mean(xs):
    xs=[x for x in xs if math.isfinite(x)]
    return statistics.mean(xs) if xs else float('nan')

def sd(xs):
    xs=[x for x in xs if math.isfinite(x)]
    return statistics.stdev(xs) if len(xs)>1 else 0.0

def write_csv(path, data):
    if not data: return
    fields=[]
    for x in data:
        for k in x:
            if k not in fields: fields.append(k)
    with path.open('w',newline='') as o:
        w=csv.DictWriter(o,fieldnames=fields);w.writeheader();w.writerows(data)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as fd:
        for b in iter(lambda:fd.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--repo-results',required=True);a=ap.parse_args()
    root=Path(a.root);out=Path(a.repo_results);out.mkdir(parents=True,exist_ok=True)
    att=[];cf=[];post=[];manifests=[]
    for arm in ('J0','J1','J2','J3'):
        for step in (0,100,300,1000):
            d=root/'attention_diagnostics'/f'{arm}_{step:06d}'
            if not (d/'manifest.json').exists(): raise FileNotFoundError(d/'manifest.json')
            manifests.append(json.loads((d/'manifest.json').read_text()))
            for name,allrows in [('attention_modules.csv',att),('counterfactual_responses.csv',cf),('posterior_shift.csv',post)]:
                for r in rows(d/name): allrows.append(r)
    write_csv(out/'attention_metrics_per_motion.csv',att)
    write_csv(out/'counterfactual_responses_per_motion.csv',cf)
    write_csv(out/'posterior_shift_per_motion.csv',post)
    att_summary=[]
    metrics=['attn_normalized_entropy','accessible_keys_mean','residual_to_hidden_rms','query_proj_weight_fro','key_proj_weight_fro','value_proj_weight_fro','out_proj_weight_fro','output_projection_weight_fro','query_rms','key_rms','value_rms','same_time_mass','uniform_same_time_mass','same_time_enrichment','adjacent_time_mass','expected_token_distance']
    for arm in ('J0','J1','J2','J3'):
      for step in (0,100,300,1000):
       for variant in ('raw','ema'):
        for module in ('geometry','contact'):
         z=[r for r in att if r['arm']==arm and int(r['step'])==step and r['variant']==variant and r['module']==module]
         if not z: continue
         row={'arm':arm,'step':step,'variant':variant,'module':module,'n_motions':len(z)}
         for m in metrics:
          vals=[f(x.get(m)) for x in z]
          row[m+'_mean']=mean(vals);row[m+'_sd']=sd(vals)
         # The local mass is guaranteed to be 1 by aligned_local's hard mask.
         row['note']='entropy normalized by log(valid accessible keys); local contact support is hard-masked'
         att_summary.append(row)
    write_csv(out/'attention_summary.csv',att_summary)
    cf_summary=[]
    cm=['denoising_output_rms','heading_feature_rms','root_world_rms','left_foot_world_rms','right_foot_world_rms','upper_body_world_rms','early_all_joint_rms','middle_all_joint_rms','late_all_joint_rms']
    for arm in ('J0','J1','J2','J3'):
     for step in (0,100,300,1000):
      for variant in ('raw','ema'):
       for intervention in ('geometry_swap','contact_shift'):
        z=[r for r in cf if r['arm']==arm and int(r['step'])==step and r['variant']==variant and r['intervention']==intervention]
        if z:
         row={'arm':arm,'step':step,'variant':variant,'intervention':intervention,'n_motions':len(z)}
         for m in cm: row[m+'_mean']=mean([f(x.get(m)) for x in z]);row[m+'_sd']=sd([f(x.get(m)) for x in z])
         cf_summary.append(row)
    write_csv(out/'counterfactual_summary.csv',cf_summary)
    post_summary=[]
    for arm in ('J2','J3'):
     for step in (0,100,300,1000):
      z=[r for r in post if r['arm']==arm and int(r['step'])==step]
      if z:
       row={'arm':arm,'step':step,'n_motions':len(z)}
       for m in ('q_mean_vs_saved_P3_geometry_rms','q_to_text_prior_kl_nats_per_foot','state_occupancy_total_variation_vs_saved_P3'):
        row[m+'_mean']=mean([f(x.get(m)) for x in z]);row[m+'_sd']=sd([f(x.get(m)) for x in z])
       post_summary.append(row)
    write_csv(out/'posterior_shift_summary.csv',post_summary)
    # Checkpoint histories contain every update, whereas training.jsonl only has milestones.
    grad_summary=[]
    for arm in ('J0','J1','J2','J3'):
      ck=root/arm/'checkpoint_001000.pt'
      import torch
      payload=torch.load(ck,map_location='cpu',weights_only=False)
      hist=payload.get('history',[])
      for lo,hi,label in ((1,100,'1-100'),(101,300,'101-300'),(301,1000,'301-1000')):
        z=[r for r in hist if lo<=int(r['step'])<=hi]
        if not z: continue
        for metric in ('A_native','B_physics','C_negative_measurement','D_KL_floor','grad_A_generator','grad_B_generator','grad_A_geometry_posterior','grad_B_geometry_posterior','grad_C_geometry_posterior','grad_D_geometry_posterior','grad_C_contact_prior','grad_C_physical_tolerances','grad_D_geometry_population','cos_A_B_generator','cos_A_B_geometry_posterior'):
          vals=[f(r.get(metric)) for r in z]
          grad_summary.append({'arm':arm,'update_window':label,'metric':metric,'n_updates':len(z),'mean':mean(vals),'median':statistics.median([x for x in vals if math.isfinite(x)]) if any(math.isfinite(x) for x in vals) else float('nan'),'p10':sorted(x for x in vals if math.isfinite(x))[max(0,int(.1*sum(math.isfinite(x) for x in vals))-1)] if any(math.isfinite(x) for x in vals) else float('nan'),'p90':sorted(x for x in vals if math.isfinite(x))[min(sum(math.isfinite(x) for x in vals)-1,int(.9*sum(math.isfinite(x) for x in vals)))] if any(math.isfinite(x) for x in vals) else float('nan')})
    write_csv(out/'training_gradient_summary.csv',grad_summary)
    checkpoint_manifest=[]
    for arm in ('J0','J1','J2','J3'):
      for step in (0,100,300,1000):
        p=root/arm/f'checkpoint_{step:06d}.pt'
        checkpoint_manifest.append({'arm':arm,'step':step,'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size})
    manifest={'root':str(root),'diagnostics':manifests,'checkpoints':checkpoint_manifest,'split':'validation panel; 8 stratified motions','native_generation_performed':False,'attention_entropy':'Shannon entropy divided by log(number of valid keys accessible to each query). Contact allowed support is ±1 token and keys are interleaved left/right. Geometry has two static foot keys.','counterfactuals':'All-mask t=24 with common per-motion Gaussian noise; geometry swaps to another selected motion while contact is fixed, contact shifts by one four-frame token while geometry is fixed. Fixed P3 conditions are used across all arms.','limitations':['Counterfactual output differences measure sensitivity, not whether the change follows the requested physical direction.','Decoded motion differences are distributed across the skeleton; no causal localization or generation-level adherence claim is made.','Posterior shift comparisons use generated reference motions and saved P3 conditions, which are not paired ground-truth posterior targets.','Training gradient summaries are objective gradient magnitudes by trainable parameter group from the exact logged run; they are not recomputed per attention submodule.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Concise evidence report.
    def find(table,arm,step,var,mod=None,inter=None):
      for x in table:
       if x.get('arm')==arm and int(x['step'])==step and x.get('variant')==var and (mod is None or x.get('module')==mod) and (inter is None or x.get('intervention')==inter): return x
    g=find(att_summary,'J0',0,'raw','geometry');c0=find(att_summary,'J0',0,'raw','contact');c1=find(att_summary,'J3',1000,'raw','contact');g3=find(att_summary,'J3',1000,'raw','geometry')
    p0=find(cf_summary,'J0',0,'raw',inter='contact_shift');p3=find(cf_summary,'J3',1000,'raw',inter='contact_shift');geo3=find(cf_summary,'J3',1000,'raw',inter='geometry_swap')
    pstats={(x['arm'],int(x['step'])):x for x in post_summary}
    post0=pstats.get(('J3',0),{});post3=pstats.get(('J3',1000),{})
    gradmap={(x['arm'],x['update_window'],x['metric']):x for x in grad_summary}
    j1a=gradmap.get(('J1','301-1000','grad_A_generator'),{});j1b=gradmap.get(('J1','301-1000','grad_B_generator'),{});j1cos=gradmap.get(('J1','301-1000','cos_A_B_generator'),{})
    j3a=gradmap.get(('J3','301-1000','grad_A_generator'),{});j3b=gradmap.get(('J3','301-1000','grad_B_generator'),{});j3cos=gradmap.get(('J3','301-1000','cos_A_B_generator'),{})
    j3c=gradmap.get(('J3','301-1000','grad_C_geometry_posterior'),{});j3d=gradmap.get(('J3','301-1000','grad_D_geometry_population'),{})
    text=f'''# Scheme 1 geometry/contact attention diagnostics\n\n## Scope\n\nRead-only diagnostics use the matched J0–J3 checkpoints at +0, +100, +300 and +1,000. Each checkpoint was evaluated on eight stratified HumanML3D validation motions, with raw and EMA generator weights. The denoising probes use fixed P3 geometry/contact conditions across all arms, all-mask context, DDPM index 24, and identical noise for each motion's counterfactual pair. This isolates generator response from posterior reassignment. No training or checkpoint changes were made by the diagnostics.\n\n## Main observations\n\n- Geometry cross-attention has two valid static keys per query, one per foot. Its accessible-key-normalized entropy at initialization is {g['attn_normalized_entropy_mean']:.3f}. Its residual RMS is only {g['residual_to_hidden_rms_mean']:.4g} of incoming hidden-state RMS. Swapping geometry changes denoising outputs by approximately {geo3['denoising_output_rms_mean']:.3g} RMS at J3 +1,000 raw, with decoded root/foot/body changes around 10^-5 m. The geometry pathway is therefore weak in this probe.\n- Contact attention can access {c0['accessible_keys_mean_mean']:.2f} valid keys on average because the architecture hard-masks to the current and adjacent four-frame tokens for both feet. Its normalized entropy within those accessible keys is {c0['attn_normalized_entropy_mean']:.3f}; same-time mass is {c0['same_time_mass_mean']:.3f} against a uniform-accessible baseline of {c0['uniform_same_time_mass_mean']:.3f} (enrichment {c0['same_time_enrichment_mean']:.3f}). The mask guarantees all attention mass is local, while the distribution within that neighborhood is close to uniform.\n- The contact residual-to-hidden ratio declines from {c0['residual_to_hidden_rms_mean']:.3f} at initialization to {c1['residual_to_hidden_rms_mean']:.3f} at J3 +1,000 raw. A one-token contact shift remains measurable: denoiser output RMS changes from {p0['denoising_output_rms_mean']:.4f} at J0 +0 to {p3['denoising_output_rms_mean']:.4f} at J3 +1,000 raw. This is sensitivity, not evidence that the prediction moves in a physically correct direction.\n- Contact changes are spatially broad. At J3 +1,000 raw, target-foot changes are approximately {((p3['left_foot_world_rms_mean']+p3['right_foot_world_rms_mean'])/2):.4f} m, root change {p3['root_world_rms_mean']:.4f} m, and upper-body change {p3['upper_body_world_rms_mean']:.4f} m. Time-bin changes are also distributed, with early/middle/late RMS values {p3['early_all_joint_rms_mean']:.4f}/{p3['middle_all_joint_rms_mean']:.4f}/{p3['late_all_joint_rms_mean']:.4f} m. This does not establish foot- or interval-localized control.\n- The paired fixed-P3 counterfactual response does not show a clear improvement for joint-posterior arms over frozen-posterior arms at matched updates. For J3, q-mean deviation from saved P3 geometry changes from {post0.get('q_mean_vs_saved_P3_geometry_rms_mean',float('nan')):.4f} to {post3.get('q_mean_vs_saved_P3_geometry_rms_mean',float('nan')):.4f} and q-to-text-prior KL changes from {post0.get('q_to_text_prior_kl_nats_per_foot_mean',float('nan')):.3f} to {post3.get('q_to_text_prior_kl_nats_per_foot_mean',float('nan')):.3f} nats/foot. These use generated-reference motions and saved P3 conditions, not paired GT posterior targets; they show posterior change but do not prove posterior accommodation.\n- Across updates 301–1,000, median native-vs-physics generator gradient norms are {j1a.get('median',float('nan')):.4g} vs {j1b.get('median',float('nan')):.4g} for J1 and {j3a.get('median',float('nan')):.4g} vs {j3b.get('median',float('nan')):.4g} for J3. Median A/B cosines are {j1cos.get('median',float('nan')):.3f} and {j3cos.get('median',float('nan')):.3f}, respectively. C and D gradients are much larger in raw norm in posterior groups; for J3 their medians are {j3c.get('median',float('nan')):.3g} for C on geometry-posterior parameters and {j3d.get('median',float('nan')):.3g} for D on geometry-population parameters. Those groups use lower learning rates, so raw norm does not compare update magnitude.
- The P0 trainable set freezes geometry cross-attention parameters. Thus geometry has no actual parameter-update gradient in this campaign; per-objective gradients are logged for the generator group and posterior groups. Contact-attention parameters are trainable, but their per-update gradients are aggregated into the generator group rather than separated module-by-module. The attention/input sensitivity and module projection statistics above are direct module-level measures.\n\n## Interpretation\n\nThe attention gate is not simply global: aligned-local support is enforced by the mask. Within the allowed contact neighborhood, attention does not strongly favor the same-time key. The contact path still affects denoising, but the response is diffuse across body regions and does not strengthen relative to the frozen-posterior control by +1,000. Geometry attention remains the clearest underused pathway. Joint posterior training changes posterior statistics, but these diagnostics do not show that such changes improve the generator's use of geometry or contact. Native MAR18 generation is not part of this attention probe and must be interpreted separately.\n\n## Limitations\n\nThis is an eight-motion mechanistic screen, not a generation-quality evaluation. The geometry swap pairs unrelated validation cases and may be conservative or atypical. A shifted-plan response is not an adherence score. Entropy is normalized by the valid keys actually accessible after padding and aligned-local masking. Because the local mask forces local mass to one, no local-mass enrichment claim is made. Contact attention's same-time enrichment compares the same-token keys against a uniform distribution over the allowed neighborhood. Raw/EMA comparisons are paired but small-panel.\n'''
    (out/'REPORT.md').write_text(text)
    print(json.dumps({'attention_rows':len(att),'counterfactual_rows':len(cf),'posterior_rows':len(post),'out':str(out)},indent=2))

if __name__=='__main__': main()

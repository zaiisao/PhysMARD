#!/usr/bin/env python3
"""Create compact paired summaries from the finite Stage 6b audit outputs."""
from __future__ import annotations
import json
import hashlib
import zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path('/disk4/jaehoon/MARDM/analysis/stage6b_optimizer_diagnostics')
DIAG=ROOT/'experiments/from_scratch/diagnostics/stage6b_optimizer_diagnostics'
METRICS=('trajectory_nll','position_rmse_m','velocity_rmse_m_per_frame',
         'root_relative_acceleration_rmse_m_per_frame2','root_path_length_m',
         'target_root_path_length_m','velocity_nll','acceleration_nll','vlb')

def mean(xs): return float(np.mean(np.asarray(xs,dtype=np.float64)))

def read_stream(path):
    values={}
    for line in Path(path).read_text().splitlines():
        step,value=line.split(); values[int(step)]=value
    return values

def paired_bootstrap(rows, metric, *, seed=36005, nboot=5000):
    # Average the two fixed contexts within each source motion, retaining pairing.
    groups={}
    for r in rows:
        groups.setdefault(r['motion_id'],[]).append(float(r[metric]))
    ids=sorted(groups)
    values=np.asarray([np.mean(groups[i]) for i in ids],dtype=np.float64)
    rng=np.random.default_rng(seed)
    samples=values[rng.integers(0,len(values),size=(nboot,len(values)))].mean(axis=1)
    return {'mean':float(values.mean()),'ci95':[float(np.quantile(samples,.025)),float(np.quantile(samples,.975))],
            'n_source_motions':len(ids),'source_motion_values':{i:float(v) for i,v in zip(ids,values)}}

def main():
    result=json.loads((OUT/'stage6b_replay_results.json').read_text())
    byvariant={}
    for r in result['reversible_steps']:
        byvariant.setdefault(r['variant'],{})[r['scale']]=r
    heldout_summary={}
    source_summary={}
    for variant, scales in byvariant.items():
        base=scales.get(0.0)
        entries={}
        source_entries={}
        for scale,row in scales.items():
            held=[x for x in row['heldout_metrics'] if x.get('is_endpoint_t0',True)]
            entry={'heldout_raw':{},'paired_change_from_zero':{}}
            for metric in METRICS:
                entry['heldout_raw'][metric]=paired_bootstrap(held,metric,seed=36005+int(scale*1000)) if held else None
                if base is not None:
                    base_rows={ (x['motion_id'],x.get('context','')):x for x in base['heldout_metrics'] if x.get('is_endpoint_t0',True)}
                    changes=[]
                    for x in held:
                        b=base_rows[(x['motion_id'],x.get('context',''))]
                        changes.append({**x,metric:float(x[metric])-float(b[metric])})
                    entry['paired_change_from_zero'][metric]=paired_bootstrap(changes,metric,seed=36005+int(scale*1000))
            entry['vlb_mean_per_observation']=mean([x['vlb'] for x in row['heldout_metrics']])
            entry['n_endpoint_contexts']=len(held)
            entries[str(scale)]=entry
            source=[x for x in row['source_metrics'] if x.get('is_endpoint_t0',True)]
            src={'n_endpoint_examples':len(source),'per_motion':source,'raw_means':{},'change_from_zero_means':{}}
            for metric in METRICS:
                if source: src['raw_means'][metric]=mean([x[metric] for x in source])
                if base is not None and source:
                    base_src={x['dataset_index']:x for x in base['source_metrics'] if x.get('is_endpoint_t0',True)}
                    src['change_from_zero_means'][metric]=mean([x[metric]-base_src[x['dataset_index']][metric] for x in source])
            source_entries[str(scale)]=src
        heldout_summary[variant]=entries
        source_summary[variant]=source_entries

    # Match each baseline context to the same held-out motion and mask/noise.
    baseline=byvariant['vlb'][0.0]['heldout_metrics']
    base_map={(x['motion_id'],x.get('context','')):x for x in baseline}
    against_vlb={}
    for variant,scales in byvariant.items():
        row=scales.get(1.0)
        if row is None: continue
        held=[x for x in row['heldout_metrics'] if x.get('is_endpoint_t0',True)]
        deltas=[]
        for x in held:
            b=base_map[(x['motion_id'],x.get('context',''))]
            deltas.append({**x,**{m:float(x[m])-float(b[m]) for m in METRICS}})
        against_vlb[variant]={m:paired_bootstrap(deltas,m,seed=37005) for m in METRICS}

    grad={}
    for key in result['per_batch'][0]['gradient_component_norms']:
        vals=[float(x['gradient_component_norms'][key]['all']['norm']) for x in result['per_batch']]
        grad[key]={'median_parameter_gradient_norm':float(np.median(vals)),
                   'p10':float(np.quantile(vals,.1)),'p90':float(np.quantile(vals,.9)),
                   'batch_values':vals}
    pair_keys=result['per_batch'][0]['gradient_pairwise'].keys()
    alignment={}
    for key in pair_keys:
        vals=[float(x['gradient_pairwise'][key]['cosine']) for x in result['per_batch']]
        alignment[key]={'median_cosine':float(np.median(vals)),'p10':float(np.quantile(vals,.1)),
                        'p90':float(np.quantile(vals,.9)),'batch_values':vals}
    feature_grad={}
    feature_names=['root_angular_feature_norm','root_horizontal_translation_feature_norm','root_height_feature_norm',
                   'local_joint_feature_norm','all_decoded_feature_norm']
    for comp in result['per_batch'][0]['decoded_feature_gradient_norms']:
        feature_grad[comp]={}
        for feat in feature_names:
            vals=[float(x['decoded_feature_gradient_norms'][comp][feat]) for x in result['per_batch']
                  if x['decoded_feature_gradient_norms'][comp] is not None]
            feature_grad[comp][feat]=({'median':float(np.median(vals)),'p10':float(np.quantile(vals,.1)),
                                      'p90':float(np.quantile(vals,.9))} if vals else None)
    update={k:[float(x[k]) for x in result['per_batch']] for k in ('gradient_norm_actual','parameter_update_norm','relative_parameter_update','ema_relative_parameter_update_estimate','effective_update_to_gradient_norm_ratio')}
    optimizer_summary={'median_gradient_norm':float(np.median(update['gradient_norm_actual'])),
        'median_parameter_update_norm':float(np.median(update['parameter_update_norm'])),
        'median_raw_relative_parameter_update':float(np.median(update['relative_parameter_update'])),
        'median_ema_relative_parameter_update_estimate':float(np.median(update['ema_relative_parameter_update_estimate'])),
        'median_effective_update_to_gradient_norm_ratio':float(np.median(update['effective_update_to_gradient_norm_ratio'])),
        'per_batch':[{k:float(v[i]) for k,v in update.items()}|{'step':result['per_batch'][i]['step'],
             'exact_stream_match':result['per_batch'][i]['exact_sample_and_noise_stream_match'],
             'learning_rate_after_scheduler':result['per_batch'][i]['lr_after_scheduler'],
             'optimizer_moments':result['per_batch'][i]['optimizer_moments']}
             for i in range(len(result['per_batch']))]}
    summary={'provenance':{k:result[k] for k in ('source_commit','checkpoint','checkpoint_total_it','sample_stream_exact_first16','reversible_restoration_verified','reversible_devices','reversible_scale_grid','reversible_eval_mode','derivative_variances','actual_vs_reversible_joint_update_equivalence','actual_vs_reversible_gradient_equivalence') if k in result},
        'parameter_gradient_norms_by_objective':grad,'gradient_directional_alignment':alignment,
        'decoded_feature_gradient_partition':feature_grad,'optimizer_update_summary':optimizer_summary,
        'source_endpoint_responses':source_summary,
        'heldout_paired_changes_vs_no_update':heldout_summary,
        'heldout_paired_changes_vs_vlb_update_at_scale_1':against_vlb,
        'raw_replay_batch_summaries':result['per_batch'],
        'calibration':json.loads((ROOT/'experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/derivative_likelihood_calibration.json').read_text())}
    DIAG.mkdir(parents=True,exist_ok=True)
    (DIAG/'e2_numerical_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    archive_manifest=[]
    for item in result.get('tensor_archives',[]):
        path=Path(item['path'])
        archive_manifest.append({'path':str(path),'bytes':int(item['bytes']),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    calibration_data=json.loads((ROOT/'experiments/from_scratch/diagnostics/probabilistic_trajectory_likelihood/calibration_C.json').read_text())
    stage6=Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
    a_sample=read_stream(stage6/'arm_A'/'sample_stream.sha256'); c_sample=read_stream(stage6/'arm_C'/'sample_stream.sha256')
    a_stoch=read_stream(stage6/'arm_A'/'stochastic_stream.sha256'); c_stoch=read_stream(stage6/'arm_C'/'stochastic_stream.sha256')
    matched_A_C={name:all(left[step]==right[step] for step in range(101001,101017))
                 for name,left,right in [('sample',a_sample,c_sample),('stochastic',a_stoch,c_stoch)]}
    first_archive=result.get('tensor_archives',[{}])[0]
    with zipfile.ZipFile(first_archive['path']) as zf:
        first_archive_meta=json.loads(zf.read('manifest.json'))
    manifest={'result_file_external':str(OUT/'stage6b_replay_results.json'),
        'tensor_archive_directory_external':str(OUT/'tensor_archives'),
        'tensor_archive_count':len(archive_manifest),'tensor_archive_total_bytes':sum(x['bytes'] for x in archive_manifest),
        'max_tensor_archive_bytes':max((x['bytes'] for x in archive_manifest),default=0),
        'all_tensor_archives_below_18MB':all(x['bytes']<18_000_000 for x in archive_manifest),
        'tensor_archives':archive_manifest,
        'result_sha256':hashlib.sha256((OUT/'stage6b_replay_results.json').read_bytes()).hexdigest(),
        'source_commit':result['source_commit'],'checkpoint_path':result['checkpoint'],
        'checkpoint_total_it':result['checkpoint_total_it'],
        'arm_A_control_streams_match_C_first16':matched_A_C,
        'replay_sample_and_noise_streams_match_historical_C_first16':result['sample_stream_exact_first16'],
        'objective_configuration':{'parameterization':'direct_z0','joint_trajectory_mode':'existing normalized position plus root-relative acceleration',
            'alpha':129.76040575127476,'beta':92720.4348400563,'batch_size':64,
            'endpoint_samples_per_batch':8,'normalization_scale':10240.0,'replay_batches':16},
        'checkpoint_sha256':first_archive_meta['checkpoint_sha256'],
        'ae_checkpoint_sha256':calibration_data['ae_sha256'],
        'calibration_motion_ids':[calibration_data['panel_ids'][i] for i in calibration_data['calibration_indices']],
        'heldout_motion_ids':[calibration_data['panel_ids'][i] for i in calibration_data['evaluation_indices']],
        'normalization_mean_sha256':result['normalization']['mean_sha256'],
        'normalization_std_sha256':result['normalization']['std_sha256'],
        'derivative_variances':result['derivative_variances'],
        'actual_vs_reversible_joint_update_equivalence':result['actual_vs_reversible_joint_update_equivalence'],
        'actual_vs_reversible_gradient_cosine':result['actual_vs_reversible_gradient_equivalence']['cosine'],
        'summary_file':'e2_numerical_summary.json','contains_full_model_weights':False,
        'tensor_precision':'float16 exports; gradients were computed in float32'}
    (DIAG/'e2_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'summary':str(DIAG/'e2_numerical_summary.json'),'manifest':manifest},indent=2))

if __name__=='__main__': main()

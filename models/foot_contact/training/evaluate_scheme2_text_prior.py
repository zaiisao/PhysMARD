"""Validation-only free-text generation with the fitted Eq. (127) prior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior, ffbs_sample
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.training.evaluate_scheme2_pilot import (
    bootstrap_paired_differences, build_models, motion_quality, natural_generations,
    seed_all, summarize_physical,
)
from models.foot_contact.training.fit_eq129_from_manuscript_posterior import (
    time_varying_logs,
)
from models.foot_contact.training.fit_manuscript_posterior import feature_stats, load_rows
from models.foot_contact.p3_conditioner import sha256_file


@torch.no_grad()
def sample_text_prior_conditions(args, panel, models, posterior, deployment_prior,
                                 train_mean, train_std, device):
    items=panel['items'];n=len(items);max_frames=max(int(row['frames']) for row in items)
    geometry=np.zeros((n,12),dtype=np.float32)
    states=np.zeros((n,2,max_frames),dtype=np.int64)
    lengths=np.asarray([row['frames'] for row in items],dtype=np.int64)
    groups={}
    for i,row in enumerate(items):groups.setdefault(int(row['generation_batch']),[]).append(i)
    for batch_id,indices in groups.items():
        rows=[items[i] for i in indices]
        lens=torch.tensor([r['frames'] for r in rows],dtype=torch.long,device=device)
        captions=[r['caption'] for r in rows]
        text=models['48k_reference'].encode_text(captions)
        b=len(rows);sides=torch.arange(2,device=device)[None].expand(b,-1).reshape(-1)
        side_text=text[:,None,:].expand(-1,2,-1).reshape(b*2,-1)
        seed_all(args.condition_seed+batch_id)
        mu,chol=posterior.geometry_population(side_text,sides)
        noise=torch.randn_like(mu)
        geom=(mu+torch.matmul(chol,noise.unsqueeze(-1)).squeeze(-1)).reshape(b,12)
        init,edge=time_varying_logs(deployment_prior,text,geom,int(lens.max()),device)
        flat_lengths=lens[:,None].expand(-1,2).reshape(-1)
        frame=init.new_zeros((b*2,int(lens.max()),7))
        sample=ffbs_sample(init.reshape(-1,7),frame,
                           edge.reshape(b*2,int(lens.max())-1,7,7),flat_lengths,1)[0]
        path=sample.reshape(b,2,-1)
        geometry[indices]=geom.cpu().numpy()
        states[indices,:,:path.shape[-1]]=path.cpu().numpy()
    return geometry,states,lengths


def main(args):
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing CPU fallback')
    torch.cuda.set_device(device)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    panel_path=Path(args.panel);panel=json.loads(panel_path.read_text())
    if panel.get('split')!='HumanML3D/val.txt' or panel.get('item_count')!=256:
        raise ValueError('expected the immutable HumanML3D validation 256-item panel')
    val_path=Path(args.dataset_dir)/'HumanML3D/val.txt'
    val_ids=set(val_path.read_text().splitlines())
    ids=[row['motion_id'] for row in panel['items']]
    # The panel has 256 caption/segment items but intentionally repeats a
    # motion ID when multiple eligible captions come from the same motion.
    if len(ids)!=256 or not set(ids)<=val_ids:
        raise ValueError('fixed-panel validation provenance check failed')
    if sha256_file(val_path)!=panel['split_sha256']:
        raise ValueError('validation split hash differs from panel manifest')
    archive=np.load(args.references)
    references=archive['normalized_motions'].astype(np.float32)
    eval_mean=np.load(args.eval_mean).astype(np.float32)
    eval_std=np.load(args.eval_std).astype(np.float32)
    train_mean=np.load(Path(args.dataset_dir)/'HumanML3D/Mean.npy').astype(np.float32)
    train_std=np.load(Path(args.dataset_dir)/'HumanML3D/Std.npy').astype(np.float32)
    run_args=argparse.Namespace(**vars(args))
    ae,models,_=build_models(run_args,device)

    source=Path(args.posterior_source_run)
    source_manifest=json.loads((source/'manifest.json').read_text())
    root=Path(source_manifest['data_root'])
    source_rows,_=load_rows(root,source_manifest['train_ids'])
    feature_mean,feature_sd=feature_stats(source_rows)
    anatomy=load_support_geometry()
    anatomical_mean=torch.tensor([anatomy[s]['mean'] for s in ('left','right')])
    anatomical_cov=torch.tensor([anatomy[s]['covariance'] for s in ('left','right')])
    posterior=ManuscriptContactPosterior(feature_mean,feature_sd,anatomical_mean,anatomical_cov).to(device)
    checkpoint=torch.load(args.posterior_checkpoint,map_location='cpu',weights_only=True)
    posterior.load_state_dict(checkpoint['state_dict'],strict=True)
    posterior.eval().requires_grad_(False)
    deployment_prior=torch.load(args.deployment_prior,map_location='cpu',weights_only=False)
    from models.foot_contact.manuscript_posterior import ContactMarkovPrior
    prior_model=ContactMarkovPrior(text_dim=512,hidden=256,heads=8,layers=4).to(device)
    prior_model.load_state_dict(deployment_prior['prior'],strict=True)
    prior_model.eval().requires_grad_(False)

    manifest={'status':'generation_started','mode':'free text with sampled P3 geometry population and fitted time-varying Eq. (127) contact prior',
        'condition_source':'no recorded joints or posterior contact inference are used to sample conditions',
        'panel':str(panel_path),'panel_sha256':sha256_file(panel_path),'split':'HumanML3D validation only',
        'validation_split_sha256':panel['split_sha256'],'test_partition_accessed':False,
        'item_count':256,'unique_motion_count':len(set(ids)),'motion_ids':ids,
        'target_lengths':[int(r['frames']) for r in panel['items']],
        'generation_settings':{'steps':18,'cfg':4.5,'temperature':1.0,'condition_seed_base':args.condition_seed,
                               'paired_generation_seeds':[r['paired_generation_seed'] for r in panel['items']]},
        'posterior_checkpoint_sha256':sha256_file(args.posterior_checkpoint),
        'deployment_prior_checkpoint_sha256':sha256_file(args.deployment_prior),
        'geometry_population':'frozen P3 text-conditioned Gaussian; current P3 adaptation keeps this at anatomical initialization',
        'models':{}}
    for path in (Path(args.initializer),Path(args.run_root)/'t2m/S2-A/model/it003000.tar',
                 Path(args.run_root)/'t2m/S2-B/model/it003000.tar'):
        manifest['models'][str(path)]={'sha256':sha256_file(path)}
    (output/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    seed_all(args.condition_seed)
    geometry,states,lengths=sample_text_prior_conditions(
        args,panel,models,posterior,prior_model,train_mean,train_std,device)
    np.savez_compressed(output/'text_prior_conditions.npz',geometry=geometry,
        contact_states=states,lengths=lengths,motion_ids=np.asarray(ids),
        paired_generation_seeds=np.asarray([r['paired_generation_seed'] for r in panel['items']]))
    ref_physical=references*eval_std[None,None]+eval_mean[None,None]
    generated=natural_generations(args,panel,references,geometry,states,lengths,ae,models,
                                  train_mean,train_std,device,output)
    physical,items=summarize_physical(panel,{'recorded_reference':ref_physical,**generated},
                                      geometry,states,lengths)
    quality=motion_quality(args,panel,ref_physical,generated,lengths,eval_mean,eval_std,device)
    paired=bootstrap_paired_differences(panel,items)
    report={'evaluation_manifest':manifest,'quality':quality,'physical_summary':physical,
        'paired_motion_bootstrap':paired,
        'uncertainty_note':'No generation-seed or training-seed replication; metrics are this paired fixed validation sample.',
        'small_panel_fid_note':'256-item validation FID is a development diagnostic, not a standard benchmark result.',
        'test_partition_accessed':False}
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    manifest['status']='complete';manifest['outputs']={'summary':str(output/'summary.json'),
        'conditions':str(output/'text_prior_conditions.npz')}
    (output/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','output':str(output),'quality':quality},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--deployment-prior',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dataset-dir',default='/disk4/jaehoon')
    p.add_argument('--panel',default='private/experiments/recovery_closeout_20261203/dev_panel_256.json')
    p.add_argument('--references',default='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    p.add_argument('--eval-mean',default='utils/eval_mean_std/t2m/eval_mean.npy')
    p.add_argument('--eval-std',default='utils/eval_mean_std/t2m/eval_std.npy')
    p.add_argument('--initializer',default='/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')
    p.add_argument('--decoder-checkpoint',default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    p.add_argument('--posterior-checkpoint',default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    p.add_argument('--posterior-source-run',default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
    p.add_argument('--run-root',default='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs')
    p.add_argument('--condition-seed',type=int,default=20261210)
    main(p.parse_args())

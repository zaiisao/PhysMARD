"""Distill Eq. (129) geometry-conditioned deployment prior from a frozen P3 posterior.

The source posterior is the explicitly label-free P3 adaptation. Only its selected
HumanML3D train/validation manifest is read; the test split is never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.contact_cvae import GeometryContactPrior, geometry_contact_prior_distillation_loss
from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior, exact_edge_marginals
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.training.fit_manuscript_posterior import (
    batch_rows, feature_stats, init_markov_from_weak, load_rows,
)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


@torch.no_grad()
def cache_targets(model, rows, embeddings, ids, batch_motions, device, seed, max_frames):
    records=[]
    generator=torch.Generator(device=device);generator.manual_seed(seed)
    for start in range(0,len(ids),batch_motions):
        names=ids[start:start+batch_motions]
        indices=[2*i+j for i in range(start,start+len(names)) for j in (0,1)]
        b=batch_rows(rows,indices,embeddings,device)
        q_mu,q_chol=model.geometry_encoder(b['ankle'],b['toe'],b['lengths'],b['sides'])
        noise=torch.randn(4,len(indices),6,device=device,generator=generator)
        geom=q_mu[None]+torch.einsum('bij,nbj->nbi',q_chol,noise)
        text=b['text'][::2]
        lengths=b['lengths'][::2]
        for d in range(4):
            frame,edge_ll=model.compatibility(b['ankle'],b['toe'],geom[d],b['lengths'])
            init,edge=model.contact_prior(b['text'],geom[d],b['sides'],b['ankle'].shape[1])
            gamma,xi=exact_edge_marginals(init,frame,edge+edge_ll,b['lengths'])
            batch=len(names);frames=b['ankle'].shape[1]
            gamma=gamma.reshape(batch,2,frames,7)
            xi=xi.reshape(batch,2,max(0,frames-1),7,7)
            if frames<max_frames:
                gamma=F.pad(gamma,(0,0,0,max_frames-frames))
                xi=F.pad(xi,(0,0,0,0,0,max_frames-1-xi.shape[2]))
            records.append({'motion_ids':names,
                'text':text.cpu(),
                'geometry':geom[d].reshape(batch,2,6).reshape(batch,12).cpu(),
                'gamma':gamma.cpu(),
                'xi':xi.cpu(),
                'lengths':lengths.cpu()})
    # Preserve batched padded tensors as sample-major shards; no array regeneration at fit time.
    return records


def loss_on_records(prior, records, indices, device):
    parts=[]
    for i in indices:
        r=records[i]
        parts.append(geometry_contact_prior_distillation_loss(
            prior,r['text'].to(device),r['geometry'].to(device),r['gamma'].to(device),
            r['xi'].to(device),r['lengths'].to(device)))
    return torch.stack(parts).mean()


@torch.no_grad()
def evaluate(prior, records, device, batch_size):
    prior.eval(); losses=[]; entropy=[]; nframes=0; nsequences=0
    for start in range(0,len(records),batch_size):
        batch=records[start:start+batch_size]
        texts=torch.cat([r['text'] for r in batch]).to(device)
        geoms=torch.cat([r['geometry'] for r in batch]).to(device)
        gamma=torch.cat([r['gamma'] for r in batch]).to(device)
        xi=torch.cat([r['xi'] for r in batch]).to(device)
        lengths=torch.cat([r['lengths'] for r in batch]).to(device)
        loss=geometry_contact_prior_distillation_loss(prior,texts,geoms,gamma,xi,lengths)
        losses.append(float(loss.cpu()))
        # Entropy of the posterior Markov-chain marginals; CE - H = exact KL.
        tiny=torch.finfo(gamma.dtype).tiny
        h=-(gamma[:,:,0]*gamma[:,:,0].clamp_min(tiny).log()).sum(-1)
        for t in range(xi.shape[2]):
            valid=lengths>t+1
            prev=gamma[:,:,t].unsqueeze(-1).clamp_min(tiny)
            entropy_t=-(xi[:,:,t]*((xi[:,:,t]/prev).clamp_min(tiny).log())).sum((-1,-2))
            h=h+entropy_t*valid[:,None]
        entropy.append(float(h.mean().cpu()))
        nframes+=int(lengths.sum().item())*2
        nsequences+=len(lengths)
    ce=float(np.mean(losses));h=float(np.mean(entropy))
    return {'expected_negative_log_prior_per_motion':ce,
            'posterior_chain_entropy_per_motion':h,
            'KL_posterior_to_deployment_prior_per_motion':ce-h,
            'expected_negative_log_prior_per_foot_frame':ce/max(1,nframes/(2*nsequences))}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-run',default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
    ap.add_argument('--p3-checkpoint',default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    ap.add_argument('--out-dir',required=True)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--learning-rate',type=float,default=1e-3)
    ap.add_argument('--seed',type=int,default=3407)
    args=ap.parse_args()
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=False)
    src=Path(args.source_run);man=json.loads((src/'manifest.json').read_text());root=Path(man['data_root'])
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    dev=torch.device(args.device)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.cuda.set_device(dev)
    train_ids,val_ids=man['train_ids'],man['validation_ids']
    train_rows,_=load_rows(root,train_ids);val_rows,_=load_rows(root,val_ids)
    max_frames=max(len(r['ankle']) for r in train_rows+val_rows)
    feature_mean,feature_sd=feature_stats(train_rows)
    cache=torch.load(src/'text_features.pt',map_location='cpu',weights_only=False)
    embeddings={cid:emb for cid,emb in zip(cache['clip_ids'],cache['embeddings'])}
    geo=load_support_geometry();am=torch.tensor([geo[s]['mean'] for s in ('left','right')]);ac=torch.tensor([geo[s]['covariance'] for s in ('left','right')])
    posterior=ManuscriptContactPosterior(feature_mean,feature_sd,am,ac).to(dev)
    init_markov_from_weak(posterior,train_rows,root,am,dev)
    state=torch.load(args.p3_checkpoint,map_location='cpu',weights_only=True)['state_dict']
    posterior.load_state_dict(state,strict=True);posterior.eval().requires_grad_(False)
    train_records=cache_targets(posterior,train_rows,embeddings,train_ids,8,dev,args.seed+100,max_frames)
    val_records=cache_targets(posterior,val_rows,embeddings,val_ids,8,dev,args.seed+200,max_frames)
    torch.save(train_records,out/'frozen_p3_train_marginals.pt')
    torch.save(val_records,out/'frozen_p3_validation_marginals.pt')
    prior=GeometryContactPrior(text_dim=512,geometry_dim=12,hidden_dim=256).to(dev)
    optimizer=torch.optim.AdamW(prior.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(args.seed);history=[];best=float('inf')
    manifest={'method':'Eq. (129) distillation from frozen manuscript-posterior contact marginals',
       'posterior_adaptation':'P3 label-free adaptation (omega_weak=0); geometry population frozen at anatomical initialization; contact prior and physical tolerances fine-tuned during posterior fit',
       'source_manifest_sha256':sha(src/'manifest.json'),'p3_checkpoint_sha256':sha(args.p3_checkpoint),
       'train_ids':train_ids,'validation_ids':val_ids,'validation_only':True,'test_split_opened':False,
       'posterior_geometry_draws':4,'posterior_noise_seed_train':args.seed+100,'posterior_noise_seed_validation':args.seed+200,
       'train_record_count':len(train_records),'validation_record_count':len(val_records),
       'prior':'GeometryContactPrior(text, bilateral 12D sampled geometry) -> initial and transition distributions',
       'optimizer':'AdamW','learning_rate':args.learning_rate,'weight_decay':1e-4,'epochs_requested':args.epochs,'batch_size_records':args.batch_size,
       'device':str(dev),'gpu':torch.cuda.get_device_name(dev),'torch':torch.__version__,'cuda':torch.version.cuda,
       'Eq45':'not applied: one-M-step validation sensitivity lowered airborne occupancy; see separate calibration artifact'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for epoch in range(args.epochs):
        prior.train();order=rng.permutation(len(train_records)).tolist();train_losses=[]
        for start in range(0,len(order),args.batch_size):
            ids=order[start:start+args.batch_size]
            loss=loss_on_records(prior,train_records,ids,dev)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();train_losses.append(float(loss.detach().cpu()))
        val=evaluate(prior,val_records,dev,args.batch_size)
        record={'epoch':epoch+1,'train_expected_NLL':float(np.mean(train_losses)),'validation':val}
        history.append(record);print(json.dumps(record),flush=True)
        if val['KL_posterior_to_deployment_prior_per_motion']<best:
            best=val['KL_posterior_to_deployment_prior_per_motion']
            torch.save({'prior':prior.state_dict(),'epoch':epoch+1,'validation':val,
                        'manifest_sha256':sha(out/'manifest.json')},out/'geometry_contact_prior_best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    print(json.dumps({'status':'complete','out_dir':str(out),'best_validation_KL_per_motion':best}),flush=True)


if __name__=='__main__':main()

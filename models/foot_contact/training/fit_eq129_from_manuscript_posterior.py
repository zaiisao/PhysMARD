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

from models.contact_cvae import GeometryContactPrior
from models.foot_contact.manuscript_posterior import (
    ContactMarkovPrior, ManuscriptContactPosterior, exact_edge_marginals,
)
from models.foot_contact.training.fit_manuscript_posterior import (
    batch_rows, captions_for, encode_captions, feature_stats, load_rows,
)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def load_eligible_rows(root, ids):
    """Load only motions with the official [T,22,3] joint layout and captions."""
    from models.foot_contact.source.geometry import FOOT_JOINTS
    rows, captions, eligible, excluded = [], [], [], []
    for cid in ids:
        path = root / 'new_joints' / f'{cid}.npy'
        if not path.is_file():
            excluded.append({'motion_id': cid, 'reason': 'missing_new_joints'})
            continue
        joints = np.load(path)
        if joints.ndim != 3 or joints.shape[1:] != (22, 3) or len(joints) < 4:
            excluded.append({'motion_id': cid, 'reason': f'invalid_joint_shape:{tuple(joints.shape)}'})
            continue
        try:
            caption = captions_for(root, cid)[0]
        except (FileNotFoundError, IndexError):
            excluded.append({'motion_id': cid, 'reason': 'missing_caption'})
            continue
        joints = joints.astype(np.float32, copy=False)
        eligible.append(cid)
        captions.append(caption)
        for side_id, (side, (ankle, toe)) in enumerate(FOOT_JOINTS.items()):
            rows.append({'clip': cid, 'side': side, 'side_id': side_id,
                         'ankle': joints[:, ankle], 'toe': joints[:, toe], 'caption': caption})
    return rows, captions, eligible, excluded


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
                'captions':[rows[2*i]['caption'] for i in range(start,start+len(names))],
                'text':text.cpu(),
                'geometry':geom[d].reshape(batch,2,6).reshape(batch,12).cpu(),
                'gamma':gamma.cpu(),
                'xi':xi.cpu(),
                'lengths':lengths.cpu()})
    # Preserve batched padded tensors as sample-major shards; no array regeneration at fit time.
    return records


def loss_on_records(prior, records, indices, device):
    batch=records[indices[0]] if len(indices)==1 else None
    if batch is None:
        batch={key:torch.cat([records[i][key] for i in indices],dim=0)
               for key in ('text','geometry','gamma','xi','lengths')}
    else:
        batch={key:batch[key] for key in ('text','geometry','gamma','xi','lengths')}
    text=batch['text'].to(device);geometry=batch['geometry'].to(device)
    gamma=batch['gamma'].to(device);xi=batch['xi'].to(device)
    lengths=batch['lengths'].to(device)
    p_init,p_edge=time_varying_logs(prior,text,geometry,gamma.shape[2],device)
    valid_edge=torch.arange(xi.shape[2],device=device)[None] < (lengths[:,None]-1)
    initial=-(gamma[:,:,0]*p_init).sum(-1)
    transition=-(xi*p_edge).sum((-1,-2))
    return (initial+(transition*valid_edge[:,None]).sum(-1)).mean()


def time_varying_logs(prior,text,geometry,frames,device):
    batch=len(text)
    sides=torch.arange(2,device=device)[None].expand(batch,-1).reshape(-1)
    side_text=text[:,None,:].expand(-1,2,-1).reshape(batch*2,-1)
    side_geometry=geometry.reshape(batch,2,6).reshape(batch*2,6)
    init,edge=prior(side_text,side_geometry,sides,frames)
    return init.reshape(batch,2,7),edge.reshape(batch,2,frames-1,7,7)


@torch.no_grad()
def evaluate(prior, records, device, batch_size, static_control=None):
    prior.eval(); losses={'time_varying_prior':[]}; entropy=[]; nframes=0; nsequences=0
    if static_control is not None:
        static_control.eval();losses['historical_static_control']=[]
    comparisons={}
    for start in range(0,len(records),batch_size):
        batch=records[start:start+batch_size]
        texts=torch.cat([r['text'] for r in batch]).to(device)
        geoms=torch.cat([r['geometry'] for r in batch]).to(device)
        gamma=torch.cat([r['gamma'] for r in batch]).to(device)
        xi=torch.cat([r['xi'] for r in batch]).to(device)
        lengths=torch.cat([r['lengths'] for r in batch]).to(device)
        flat_lengths=lengths[:,None].expand(-1,2).reshape(-1)
        valid_edge=torch.arange(xi.shape[2],device=device)[None] < (lengths[:,None]-1)
        distributions={'time_varying_prior':time_varying_logs(prior,texts,geoms,gamma.shape[2],device)}
        if static_control is not None:
            init,edge=static_control.log_probs(texts,geoms)
            distributions['historical_static_control']=(
                init,edge[:,:,None].expand(-1,-1,gamma.shape[2]-1,-1,-1))
        # Entropy of the posterior Markov-chain marginals; CE - H = exact KL.
        tiny=torch.finfo(gamma.dtype).tiny
        h=-(gamma[:,:,0]*gamma[:,:,0].clamp_min(tiny).log()).sum(-1)
        for t in range(xi.shape[2]):
            valid=lengths>t+1
            prev=gamma[:,:,t].unsqueeze(-1).clamp_min(tiny)
            entropy_t=-(xi[:,:,t]*((xi[:,:,t]/prev).clamp_min(tiny).log())).sum((-1,-2))
            h=h+entropy_t*valid[:,None]
        entropy.append((float(h.mean().cpu()),len(lengths)))
        nframes+=int(lengths.sum().item())*2
        nsequences+=len(lengths)
        captions=[caption for record in batch for caption in record['captions']]
        marginals={'posterior':(gamma,xi)}
        for source,(p_init,p_edge) in distributions.items():
            initial=-(gamma[:,:,0]*p_init).sum(-1)
            transition=-(xi*p_edge).sum((-1,-2))
            losses[source].append((float((initial+(transition*valid_edge[:,None]).sum(-1)).mean().cpu()),len(lengths)))
            p_gamma,p_xi=exact_edge_marginals(
                p_init.reshape(-1,7),
                gamma.new_zeros((len(flat_lengths),gamma.shape[2],7)),
                p_edge.reshape(len(flat_lengths),gamma.shape[2]-1,7,7),flat_lengths)
            marginals[source]=(p_gamma.reshape_as(gamma),p_xi.reshape_as(xi))
        for i,caption in enumerate(captions):
            group=caption_group(caption)
            for source,(g,x) in marginals.items():
                key=(group,source)
                if key not in comparisons:
                    comparisons[key]={'occupancy':np.zeros((10,7),dtype=np.float64),
                                      'transitions':np.zeros((10,7,7),dtype=np.float64),
                                      'state_frames':np.zeros(7,dtype=np.float64),
                                      'state_entries':np.zeros(7,dtype=np.float64),
                                      'state_exits':np.zeros(7,dtype=np.float64),
                                      'caption_count':0}
                item=comparisons[key];length=int(lengths[i]);item['caption_count']+=1
                gi=g[i].detach().cpu().numpy();xi_i=x[i].detach().cpu().numpy()
                for t in range(length):
                    bucket=min(9,int(10*t/length))
                    item['occupancy'][bucket]+=gi[:,t].sum(0)
                for t in range(length-1):
                    bucket=min(9,int(10*t/length))
                    item['transitions'][bucket]+=xi_i[:,t].sum(0)
                item['state_frames']+=gi[:,:length].sum((0,1))
                # A dwell begins/ends only on a state change.  Exclude the
                # diagonal self-transition mass from entry/exit counts.
                valid_xi=xi_i[:,:length-1]
                self_transitions=np.diagonal(valid_xi,axis1=-2,axis2=-1).sum(axis=(0,1))
                transition_in=valid_xi.sum(axis=(0,1,2))-self_transitions
                transition_out=valid_xi.sum(axis=(0,1,3))-self_transitions
                item['state_entries']+=gi[:,0].sum(0)+transition_in
                item['state_exits']+=transition_out
    h=float(np.average([v for v,_ in entropy],weights=[n for _,n in entropy]))
    labels=('air','flat_stick','flat_slide','forefoot_stick','forefoot_slide','toe_tip_stick','toe_tip_slide')
    timing={}
    for (group,source),v in comparisons.items():
        occupancy=v['occupancy']
        transition=v['transitions']
        state_counts=v['state_frames'];entries=v['state_entries'];exits=v['state_exits']
        dwell=np.divide(state_counts,entries,out=np.zeros_like(state_counts),where=entries>0)
        row_sums=transition.sum(-1,keepdims=True)
        timing.setdefault(group,{})[source]={
            'state_order':list(labels),
            'caption_records_including_geometry_draws':int(v['caption_count']),
            'relative_time_state_occupancy_by_decile':{
                str(b):{labels[s]:float(occupancy[b,s]/max(1.0,occupancy[b].sum())) for s in range(7)}
                for b in range(10)},
            'relative_time_transition_probabilities_by_decile':{
                str(b):(transition[b]/np.maximum(row_sums[b],1e-12)).tolist() for b in range(10)},
            'expected_dwell_frames_by_state_occupancy_over_entries':{
                labels[s]:float(dwell[s]) for s in range(7)},
            'expected_exit_counts_by_state':{labels[s]:float(exits[s]) for s in range(7)},
        }
    return {'posterior_chain_entropy_per_motion':h,
            'priors':{name:{'expected_negative_log_prior_per_motion':float(np.average(
                [v for v,_ in values],weights=[n for _,n in values])),
                'KL_posterior_to_deployment_prior_per_motion':float(np.average(
                [v for v,_ in values],weights=[n for _,n in values])-h),
                'expected_negative_log_prior_per_foot_frame':float(np.average(
                [v for v,_ in values],weights=[n for _,n in values])/max(1,nframes/(2*nsequences))),
                'caption_conditioned_timing_and_dwell_comparison':{
                    group:items[name] for group,items in timing.items() if name in items}}
                for name,values in losses.items()}}


def caption_group(caption):
    text=caption.lower()
    if any(word in text for word in ('run','running','jog')): return 'running'
    if any(word in text for word in ('jump','leap','hop')): return 'jumping'
    if any(word in text for word in ('dance','dancing')): return 'dancing'
    if any(word in text for word in ('walk','walking','step','stroll')): return 'walking'
    if any(word in text for word in ('stand','standing','sit','sitting','kneel','lie down','lying','pose')):
        return 'stationary_or_pose'
    return 'other'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-run',default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
    ap.add_argument('--p3-checkpoint',default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
    ap.add_argument('--control-prior-checkpoint',default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt')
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
    # Posterior buffers must retain the feature standardization used by the
    # selected P3 checkpoint.  Deployment-prior fitting itself uses every
    # eligible official train and validation motion, not the small fit subset.
    source_train_rows,_=load_rows(root,man['train_ids'])
    feature_mean,feature_sd=feature_stats(source_train_rows)
    train_ids_raw=[x.strip() for x in (root/'train.txt').read_text().splitlines() if x.strip()]
    val_ids_raw=[x.strip() for x in (root/'val.txt').read_text().splitlines() if x.strip()]
    train_rows,train_captions,train_ids,train_excluded=load_eligible_rows(root,train_ids_raw)
    val_rows,val_captions,val_ids,val_excluded=load_eligible_rows(root,val_ids_raw)
    max_frames=max(len(r['ankle']) for r in train_rows+val_rows)
    all_captions=train_captions+val_captions
    caption_embeddings=encode_captions(all_captions,str(dev))
    embeddings={cid:caption_embeddings[caption] for cid,caption in zip(train_ids+val_ids,all_captions)}
    # The anatomical population is fixed at its original prior fit, then the
    # selected P3 state is loaded strictly below.
    from models.foot_contact.source.geometry import load_support_geometry
    geo=load_support_geometry();am=torch.tensor([geo[s]['mean'] for s in ('left','right')]);ac=torch.tensor([geo[s]['covariance'] for s in ('left','right')])
    posterior=ManuscriptContactPosterior(feature_mean,feature_sd,am,ac).to(dev)
    state=torch.load(args.p3_checkpoint,map_location='cpu',weights_only=True)['state_dict']
    posterior.load_state_dict(state,strict=True);posterior.eval().requires_grad_(False)
    train_records=cache_targets(posterior,train_rows,embeddings,train_ids,32,dev,args.seed+100,max_frames)
    val_records=cache_targets(posterior,val_rows,embeddings,val_ids,32,dev,args.seed+200,max_frames)
    torch.save(train_records,out/'frozen_p3_train_marginals.pt')
    torch.save(val_records,out/'frozen_p3_validation_marginals.pt')
    prior=ContactMarkovPrior(text_dim=512,hidden=256,heads=8,layers=4).to(dev)
    static_control=GeometryContactPrior(text_dim=512,geometry_dim=12,hidden_dim=256).to(dev)
    control_path=Path(args.control_prior_checkpoint)
    control_checkpoint=torch.load(control_path,map_location='cpu',weights_only=False)
    static_control.load_state_dict(control_checkpoint['prior'],strict=True)
    static_control.eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(prior.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(args.seed);history=[];best=float('inf')
    manifest={'method':'Eq. (129) distillation from frozen manuscript-posterior contact marginals',
       'posterior_adaptation':'P3 label-free adaptation (omega_weak=0); geometry population frozen at anatomical initialization; contact prior and physical tolerances fine-tuned during posterior fit',
       'source_manifest_sha256':sha(src/'manifest.json'),'p3_checkpoint_sha256':sha(args.p3_checkpoint),
       'train_ids':train_ids,'validation_ids':val_ids,'validation_only':False,'test_split_opened':False,
       'official_train_manifest_count':len(train_ids_raw),'official_validation_manifest_count':len(val_ids_raw),
       'unique_train_motion_count':len(train_ids),'unique_validation_motion_count':len(val_ids),
       'excluded_ineligible_train_ids':train_excluded,'excluded_ineligible_validation_ids':val_excluded,
       'posterior_geometry_draws':4,'posterior_motions_per_cache_shard':32,
       'posterior_noise_seed_train':args.seed+100,'posterior_noise_seed_validation':args.seed+200,
       'train_record_count':len(train_records),'validation_record_count':len(val_records),
       'train_marginals_sha256':sha(out/'frozen_p3_train_marginals.pt'),
       'validation_marginals_sha256':sha(out/'frozen_p3_validation_marginals.pt'),
       'prior':'time-varying ContactMarkovPrior Eq. (127): positional transformer over every valid frame, text and bilateral sampled geometry',
       'historical_control_prior':str(control_path),
       'historical_control_prior_sha256':sha(control_path),
       'historical_control_training_unique_motion_counts':{'train':512,'validation':128},
       'optimizer':'AdamW','learning_rate':args.learning_rate,'weight_decay':1e-4,'epochs_requested':args.epochs,'batch_size_records':args.batch_size,
       'device':str(dev),'gpu':torch.cuda.get_device_name(dev),'torch':torch.__version__,'cuda':torch.version.cuda,
       'Eq45':'not applied: one-M-step validation sensitivity lowered airborne occupancy; see separate calibration artifact'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'training_config_manifest.json').write_bytes((out/'manifest.json').read_bytes())
    manifest['training_config_manifest_sha256']=sha(out/'training_config_manifest.json')
    for epoch in range(args.epochs):
        prior.train();order=rng.permutation(len(train_records)).tolist();train_losses=[]
        for start in range(0,len(order),args.batch_size):
            ids=order[start:start+args.batch_size]
            loss=loss_on_records(prior,train_records,ids,dev)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();train_losses.append(float(loss.detach().cpu()))
        val=evaluate(prior,val_records,dev,args.batch_size,static_control)
        record={'epoch':epoch+1,'train_expected_NLL':float(np.mean(train_losses)),'validation':val}
        history.append(record);print(json.dumps(record),flush=True)
        candidate=val['priors']['time_varying_prior']['KL_posterior_to_deployment_prior_per_motion']
        if candidate<best:
            best=candidate
            torch.save({'prior':prior.state_dict(),'epoch':epoch+1,'validation':val,
                        'manifest_sha256':sha(out/'manifest.json')},out/'geometry_contact_prior_best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    manifest['status']='complete'
    manifest['best_validation_KL_per_motion']=best
    manifest['best_checkpoint_sha256']=sha(out/'geometry_contact_prior_best.pt')
    manifest['best_epoch']=int(torch.load(out/'geometry_contact_prior_best.pt',map_location='cpu',weights_only=False)['epoch'])
    manifest['history_sha256']=sha(out/'history.json')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','out_dir':str(out),'best_epoch':manifest['best_epoch'],
                      'best_validation_KL_per_motion':best}),flush=True)


if __name__=='__main__':main()

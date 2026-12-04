"""Side-resolved geometry and recovered B6 fixed-floor reference on the saved val panel."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.inference import load_model as load_b6, fixed_floor_posterior_marginals
from models.foot_contact.manuscript_posterior import ManuscriptContactPosterior
from models.foot_contact.training.diagnose_eq86_factorial import geometry_order_mask
from models.foot_contact.source.geometry import load_support_geometry
from models.foot_contact.training.dataset import collate
from models.foot_contact.training.fit_manuscript_posterior import (
    batch_rows, feature_stats, init_markov_from_weak, load_rows,
)


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-run',default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd')
    ap.add_argument('--factorial-root',default='/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204')
    ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda:0')
    args=ap.parse_args()
    src=Path(args.source_run); fac=Path(args.factorial_root); outpath=Path(args.output)
    source=json.loads((src/'manifest.json').read_text())
    root=Path(source['data_root']); train_rows,_=load_rows(root,source['train_ids'])
    val_rows,_=load_rows(root,source['validation_ids'])
    cache=torch.load(src/'text_features.pt',map_location='cpu',weights_only=False)
    emb={cid:e for cid,e in zip(cache['clip_ids'],cache['embeddings'])}
    fm,fs=feature_stats(train_rows)
    support=load_support_geometry()
    am=torch.tensor([support[s]['mean'] for s in ('left','right')])
    ac=torch.tensor([support[s]['covariance'] for s in ('left','right')])
    dev=torch.device(args.device)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    torch.cuda.set_device(dev)
    seed=int(source['seed'])
    base=ManuscriptContactPosterior(fm,fs,am,ac).to(dev)
    init_markov_from_weak(base,train_rows,root,am,dev)
    model_paths={'init':None,
      'P0':fac/'arms_corrected/P0/posterior_update_64.pt',
      'P1':fac/'arms_remaining/P1/posterior_update_64.pt',
      'P2':fac/'arms_remaining/P2/posterior_update_64.pt',
      'P3':fac/'arms_remaining/P3/posterior_update_64.pt'}
    geom_out={}
    for name,path in model_paths.items():
        model=base
        if path is not None:
            state=torch.load(path,map_location='cpu',weights_only=True)['state_dict']
            model.load_state_dict(state,strict=True)
        model.eval(); q_by={0:[],1:[]}; p_by={0:[],1:[]}; qs_by={0:[],1:[]}; ps_by={0:[],1:[]}
        for start in range(0,len(val_rows),16):
            ix=list(range(start,min(start+16,len(val_rows))))
            b=batch_rows(val_rows,ix,emb,dev)
            with torch.no_grad():
                qmu,qchol=model.geometry_encoder(b['ankle'],b['toe'],b['lengths'],b['sides'])
                pmu,pchol=model.geometry_population(b['text'],b['sides'])
            for side in (0,1):
                mask=b['sides']==side
                q_by[side].append(qmu[mask].cpu()); p_by[side].append(pmu[mask].cpu())
                qs_by[side].append(torch.diagonal(qchol[mask]@qchol[mask].transpose(-1,-2),dim1=-2,dim2=-1).sqrt().cpu())
                ps_by[side].append(torch.diagonal(pchol[mask]@pchol[mask].transpose(-1,-2),dim1=-2,dim2=-1).sqrt().cpu())
        result={}
        for side in (0,1):
            q=torch.cat(q_by[side]); p=torch.cat(p_by[side]); qsd=torch.cat(qs_by[side]); psd=torch.cat(ps_by[side])
            result['left' if side==0 else 'right']={
                'posterior_mean':q.mean(0).tolist(),'population_mean':p.mean(0).tolist(),
                'posterior_sd_mean':qsd.mean(0).tolist(),'population_sd_mean':psd.mean(0).tolist(),
                'posterior_mean_order_valid_fraction':float(geometry_order_mask(q.mean(0,keepdim=True)).float().mean()),
                'population_mean_order_valid_fraction':float(geometry_order_mask(p.mean(0,keepdim=True)).float().mean()),
                'posterior_clip_mean_order_valid_fraction':float(geometry_order_mask(q).float().mean()),
                'population_clip_mean_order_valid_fraction':float(geometry_order_mask(p).float().mean()),
                'posterior_rms_shift_from_anatomy_coeff':float(torch.linalg.vector_norm(q-am[side],dim=-1).mean()),
                'population_rms_shift_from_anatomy_coeff':float(torch.linalg.vector_norm(p-am[side],dim=-1).mean()),
            }
        geom_out[name]=result

    teacher_path=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
    assert digest(teacher_path)=='0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f'
    b6=load_b6(dev,checkpoint=teacher_path); b6.eval()
    states=torch.zeros(7,dtype=torch.float64); edges=torch.zeros(7,7,dtype=torch.float64)
    starts=torch.zeros(7,dtype=torch.float64); total_frames=total_edges=0
    b6_geom=[]
    for i,cid in enumerate(source['validation_ids']):
        joints=np.load(root/'new_joints'/f'{cid}.npy').astype(np.float32)
        post=fixed_floor_posterior_marginals(joints,b6,seed=seed+30000+i)
        gamma=post['state_marginal'][0] # [2,T,7]
        xi=post['pair_marginal'][0]     # [2,T-1,7,7]
        t=int(post['lengths'][0])
        states+=gamma[:,:t].sum((0,1)).cpu().double()
        if t>1:
            valid_xi=xi[:,:t-1]
            edges+=valid_xi.sum((0,1)).cpu().double()
            incoming=valid_xi.sum(-2)-valid_xi.diagonal(dim1=-2,dim2=-1)
            starts+=incoming.clamp_min(0).sum((0,1)).cpu().double()
            total_edges+=2*(t-1)
        starts+=gamma[:,0].sum(0).cpu().double()
        total_frames+=2*t
        geom=post['geometry'].reshape(2,6).cpu()
        b6_geom.append(geom)
    b6_g=torch.stack(b6_geom)
    occupancy=(states/states.sum()).tolist()
    durations=(states/starts.clamp_min(1e-12)).tolist()
    b6_record={'teacher_checkpoint':str(teacher_path),'teacher_sha256':digest(teacher_path),
        'support_mode':'fixed_floor','reference_status':'diagnostic model output; not ground truth',
        'validation_ids':source['validation_ids'],'n_motions':len(source['validation_ids']),
        'state_occupancy':occupancy,'expected_state_segment_duration_frames':durations,
        'transition_rate_per_frame':float((edges.sum()-edges.diag().sum())/max(1,total_edges)),
        'sampled_geometry_mean_by_side':{'left':b6_g[:,0].mean(0).tolist(),'right':b6_g[:,1].mean(0).tolist()},
        'sampled_geometry_sd_by_side':{'left':b6_g[:,0].std(0,unbiased=True).tolist(),'right':b6_g[:,1].std(0,unbiased=True).tolist()},
        'frames_per_foot':total_frames}
    result={'validation_only':True,'seed':seed,'support_geometry':support,
            'geometry_by_model_and_side':geom_out,'recovered_B6_fixed_floor_reference':b6_record,
            'gpu':torch.cuda.get_device_name(dev)}
    outpath.parent.mkdir(parents=True,exist_ok=True)
    outpath.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'complete','output':str(outpath),'b6_occupancy':occupancy,
                      'b6_transition_rate':b6_record['transition_rate_per_frame'],'gpu':result['gpu']}),flush=True)


if __name__=='__main__': main()

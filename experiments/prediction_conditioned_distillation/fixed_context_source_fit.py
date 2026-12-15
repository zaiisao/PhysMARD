#!/usr/bin/env python3
"""Bounded fixed-context source-fit gate for prediction-conditioned targets.

Repeats two fixed training-context minibatches for 300 updates, with a matched
native-only control. This diagnoses source target fit versus cross-context
transfer. It is separate from and does not overwrite the 1k full-distribution
campaign checkpoints.
"""
import argparse, copy, csv, hashlib, json, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data._utils.collate import default_collate

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/contact_conditioning_recovery'),str(ROOT/'experiments/comprehensive_physical_failure_audit')]
from campaign import (P0,INIT,AE_PATH,P3,DATA,model_state,make_records,make_details,
                      evaluate,capture_rng,restore_rng,grad_norm,sha,scalar,replicas)

SEED=2026121701
DISTILL_WEIGHT=0.291686683340165
UPDATES=300
BATCH_SIZE=4
MILESTONES=(0,10,50,100,300)

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--source-history',default='/disk4/jaehoon/physmard_prediction_conditioned_distillation_20261216/arm_A/checkpoint_001000.pt')
    ap.add_argument('--source-count',type=int,default=8)
    ap.add_argument('--output',default='/disk4/jaehoon/physmard_prediction_conditioned_source_fit_20261216')
    a=ap.parse_args();dev=torch.device(a.device)
    if dev.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    torch.cuda.set_device(dev);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'output must be new or empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    mn_np=np.load(DATA/'Mean.npy').astype('float32');sd_np=np.load(DATA/'Std.npy').astype('float32')
    mn=torch.tensor(mn_np,device=dev);sd=torch.tensor(sd_np,device=dev)
    train=__import__('utils.datasets',fromlist=['Text2MotionDataset']).Text2MotionDataset(mn_np,sd_np,str(DATA/'train.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    val=__import__('utils.datasets',fromlist=['Text2MotionDataset']).Text2MotionDataset(mn_np,sd_np,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    def canonical(k):
        k=str(k)
        return k[2:] if len(k)>2 and k[1]=='_' and k[0].isalpha() and k[0].isupper() else k
    hist=torch.load(a.source_history,map_location='cpu',weights_only=False)
    source_ids=[];seen_history_sources=set()
    for record in hist['history']:
        for k in record['source_ids']:
            k=str(k)
            if canonical(k) not in seen_history_sources:
                seen_history_sources.add(canonical(k));source_ids.append(k)
    if len(source_ids)<a.source_count:raise RuntimeError('too few unique source IDs in optimizer history')
    # Spread source IDs across the observed training history.
    selected=[source_ids[int(i)] for i in np.linspace(0,len(source_ids)-1,a.source_count,dtype=int)]
    train_index={}
    for i,k in enumerate(train.name_list):train_index.setdefault(canonical(k),[]).append(i)
    history_mapping=[];selected_dataset_keys=[];selected_indices=[]
    for k in selected:
        candidates=train_index.get(canonical(k),[])
        if not candidates:raise KeyError(f'historical train ID has no canonical dataset match: {k}')
        idx=candidates[0];selected_indices.append(idx);selected_dataset_keys.append(str(train.name_list[idx]))
        history_mapping.append(dict(history_source_key=k,canonical_source_id=canonical(k),dataset_key=str(train.name_list[idx]),exact_key_match=str(train.name_list[idx])==k))
    id_to_idx={str(k):i for i,k in enumerate(val.name_list)}
    seen_canonical={canonical(k) for k in selected}
    val_candidates=[str(k) for k in val.name_list if canonical(k) not in seen_canonical]
    val_ids=[val_candidates[int(i)] for i in np.random.default_rng(SEED+11).choice(len(val_candidates),size=a.source_count,replace=False)]
    random.seed(SEED+12);np.random.seed(SEED+12)
    train_items=[train[i] for i in selected_indices]
    val_items=[val[id_to_idx[k]] for k in val_ids]
    p0=torch.load(P0,map_location='cpu',weights_only=False);init=torch.load(INIT,map_location='cpu',weights_only=False)
    model=model_state(p0,init).to(dev);del init
    teacher=copy.deepcopy(model).to(dev).eval().requires_grad_(False)
    from models.AE import AE_models
    from models.foot_contact.p3_conditioner import P3PosteriorConditioner
    ae=AE_models['AE_Model'](input_width=67).to(dev)
    ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True);ae.eval().requires_grad_(False)
    p3=P3PosteriorConditioner(P3,ROOT/'configs/physmard_p3_scheme2_adaptation.json',dev)
    def make_groups(items,ids,seed_base):
        groups=[]
        for j in range(0,len(items),BATCH_SIZE):
            group=items[j:j+BATCH_SIZE];gids=ids[j:j+BATCH_SIZE]
            caps,motions,lens=default_collate(group)
            rec=make_records(motions,caps,lens,gids,teacher,ae,p3,mn,sd,dev,seed_base+j)
            groups.append(rec)
        return groups
    train_groups=make_groups(train_items,selected_dataset_keys,SEED+100)
    val_groups=make_groups(val_items,val_ids,SEED+500)
    # Save exact inputs, fixed teacher target, P3 conditions, selected tokens,
    # and RNG states so each arm and every update uses the same contexts.
    context_path=out/'fixed_contexts.pt'
    torch.save(dict(seed=SEED,train=train_groups,validation=val_groups,train_ids=selected,val_ids=val_ids),context_path)
    context_sha=sha(context_path)
    np.savez_compressed(out/'fixed_contexts.npz',train_ids=np.array(selected_dataset_keys),history_source_keys=np.array(selected),val_ids=np.array(val_ids),
        train_captions=np.array(sum([r['captions'] for r in train_groups],[])),
        val_captions=np.array(sum([r['captions'] for r in val_groups],[])),
        train_items=np.concatenate([r['items'].numpy() for r in train_groups]),
        train_lengths=torch.cat([r['lengths'] for r in train_groups]).numpy(),
        train_latents=np.concatenate([r['z'].numpy() for r in train_groups]),
        train_masks=np.concatenate([r['mask'].numpy() for r in train_groups]),
        train_base=np.concatenate([r['base'].numpy() for r in train_groups]),
        train_target=np.concatenate([r['target'].numpy() for r in train_groups]),
        train_geometry=np.concatenate([r['geometry'].numpy() for r in train_groups]),
        train_states=np.concatenate([r['states'].numpy() for r in train_groups]),
        val_items=np.concatenate([r['items'].numpy() for r in val_groups]),
        val_lengths=torch.cat([r['lengths'] for r in val_groups]).numpy(),
        val_latents=np.concatenate([r['z'].numpy() for r in val_groups]),
        val_masks=np.concatenate([r['mask'].numpy() for r in val_groups]),
        val_base=np.concatenate([r['base'].numpy() for r in val_groups]),
        val_target=np.concatenate([r['target'].numpy() for r in val_groups]),
        val_geometry=np.concatenate([r['geometry'].numpy() for r in val_groups]),
        val_states=np.concatenate([r['states'].numpy() for r in val_groups]))
    trainable=[]
    for n,p in model.named_parameters():
        yes=(__import__('train_contact_arms').is_trainable_contact(n) or __import__('train_contact_arms').is_conditioning_head(n) or n.startswith('DiffMLPs.net.'))
        p.requires_grad_(yes)
        if yes:trainable.append((n,p))
    names=[n for n,p in trainable];params=[p for n,p in trainable]
    initial={n:p.detach().clone() for n,p in trainable}
    rows=[];grads=[];milestones=[];training_rows=[]
    for arm in ('A','C'):
        with torch.no_grad():
            for n,p in trainable:p.copy_(initial[n])
        ema={n:p.detach().clone() for n,p in trainable}
        opt=AdamW([{'params':params,'lr':1e-5}],lr=1e-5,betas=(.9,.99),weight_decay=1e-5)
        model.train();start_time=time.time()
        if arm=='A':
            # Shared starting point and contexts make this the paired native-only reference.
            pass
        def evaluate_split(groups,split,variant,step):
            nonlocal model
            if variant=='ema':
                saved={n:p.detach().clone() for n,p in trainable}
                with torch.no_grad():
                    for n,p in trainable:p.copy_(ema[n])
            result=[]
            for rec in groups:
                result.extend(evaluate(model,rec,ae,mn,sd,dev,f'{arm}_{variant}_{split}'))
            if variant=='ema':
                with torch.no_grad():
                    for n,p in trainable:p.copy_(saved[n])
            for r in result:r.update(step=step,arm=arm,weight_variant=variant,split=split)
            return result
        def milestone(step):
            model.eval()
            for variant in ('raw','ema'):
                rows.extend(evaluate_split(train_groups,'fixed_seen_sources',variant,step))
                rows.extend(evaluate_split(val_groups,'disjoint_validation',variant,step))
            model.train()
            disp=float(sum((p.detach()-initial[n]).float().square().sum() for n,p in trainable).sqrt().cpu())
            recent=[r for r in rows if r['arm']==arm and r['step']==step]
            sm={}
            for split in ('fixed_seen_sources','disjoint_validation'):
                for variant in ('raw','ema'):
                    q=[r for r in recent if r['split']==split and r['weight_variant']==variant]
                    rec=[float(r['prediction_recovery']) for r in q if np.isfinite(float(r['prediction_recovery']))]
                    sm[f'{variant}_{split}_recovery']=float(np.mean(rec)) if rec else float('nan')
            milestones.append(dict(arm=arm,step=step,parameter_displacement_l2=disp,elapsed_seconds=time.time()-start_time,**sm))
            if step>0:
                payload=dict(arm=arm,step=step,raw={n:p.detach().cpu().half() for n,p in trainable},ema={n:v.detach().cpu().half() for n,v in ema.items()},optimizer=opt.state_dict(),trainable_names=names,context_sha256=context_sha,seed=SEED)
                torch.save(payload,out/f'checkpoint_{arm}_{step:06d}.pt')
        if 0 in MILESTONES:milestone(0)
        for step in range(1,UPDATES+1):
            rec=train_groups[(step-1)%len(train_groups)]
            restore_rng(rec['rng'],dev)
            z=rec['z'].to(dev);g=rec['geometry'].to(dev);s=rec['states'].to(dev);lens=rec['lengths'].to(dev);mask=rec['mask'].to(dev)
            detail=make_details(model,z,rec['captions'],lens//4,g,s)
            if not torch.equal(detail['sequence_mask'],mask.to(dev)):raise RuntimeError(f'fixed mask mismatch arm={arm} step={step}')
            native=detail['loss'];aux=native.detach()*0
            if arm=='C':
                target=rec['target'].to(dev)[mask.to(dev)]
                target=target.repeat(replicas(detail),1)
                if target.shape!=detail['predicted_tokens'].shape:raise RuntimeError('fixed target/token shape mismatch')
                aux=(detail['predicted_tokens']-target).square().mean()
                total=native+DISTILL_WEIGHT*aux
            else:total=native
            opt.zero_grad(set_to_none=True)
            if arm=='C' and step in (1,10,50,100,300):
                ng=torch.autograd.grad(native,params,retain_graph=True,allow_unused=True)
                ag=torch.autograd.grad(aux,params,allow_unused=True)
                for p,gn,ga in zip(params,ng,ag):p.grad=(torch.zeros_like(p) if gn is None else gn)+(DISTILL_WEIGHT*(torch.zeros_like(p) if ga is None else ga))
                nnorm=grad_norm(ng,params);anorm=grad_norm(ag,params)
                grads.append(dict(arm=arm,step=step,native_grad_norm=nnorm,aux_grad_norm=anorm,weighted_aux_to_native_ratio=DISTILL_WEIGHT*anorm/max(nnorm,1e-12)))
            else:
                total.backward()
            if not torch.isfinite(total):raise FloatingPointError(f'nonfinite objective {arm} {step}')
            lr=1e-5*min(1.,step/50.)
            for pg in opt.param_groups:pg['lr']=lr
            opt.step()
            with torch.no_grad():
                for n,p in trainable:ema[n].mul_(.99).add_(p,alpha=.01)
            rowsum=dict(arm=arm,step=step,native_loss=scalar(native),aux_loss=scalar(aux),weighted_aux_loss=scalar(aux)*DISTILL_WEIGHT,lr=lr,context_group=(step-1)%len(train_groups),source_ids=rec['ids'],elapsed_seconds=time.time()-start_time)
            # Reproducible stream digest for the fixed batch identity.
            rowsum['batch_sha256']=hashlib.sha256('|'.join(rec['captions']).encode()+rec['items'].numpy().tobytes()).hexdigest()
            if step%10==0:print('UPDATE '+json.dumps({k:v for k,v in rowsum.items() if k!='source_ids'}),flush=True)
            training_rows.append(rowsum)
            if step in MILESTONES:milestone(step)
        write_csv(out/f'training_{arm}.csv',training_rows[-UPDATES:])
        opt.zero_grad(set_to_none=True)
        del opt
    write_csv(out/'per_motion_recovery.csv',rows)
    write_csv(out/'training_curves.csv',milestones)
    write_csv(out/'gradient_budget.csv',grads)
    manifest=dict(status='complete',device=str(dev),gpu=torch.cuda.get_device_name(dev),torch=torch.__version__,seed=SEED,updates=UPDATES,milestones=MILESTONES,training_panel='8 HumanML3D train source IDs sampled from the saved optimizer history, two repeated fixed minibatches of 4',validation_panel='8 distinct HumanML3D validation source IDs, canonical-source-disjoint from training panel',history_source_mapping=history_mapping,source_context='new deterministic captions/crops/P3 draw/mask/timestep/noise generated once from historical source IDs and retained as immutable contexts; not the original historical stochastic training batches',arms={'A':'native-only fixed-context fit control','C':'native objective plus fixed prediction-conditioned smooth support correction target'},initializer=str(P0),initializer_sha256=sha(P0),P3_sha256=p3.checkpoint_sha256,AE_sha256=sha(AE_PATH),history_checkpoint=a.source_history,history_checkpoint_sha256=sha(a.source_history),distill_weight=DISTILL_WEIGHT,lr='AdamW 1e-5; 50-update warmup; betas .9,.99; wd 1e-5',ema_decay=.99,trainable_subset='all DiffMLPs.net.*, existing trainable contact pathway, conditioning head',fixed_context_sha256=context_sha,feasible_train_examples=sum(int(i.get('alpha',0)>0) for r in train_groups for i in r['infos']),noop_train_examples=sum(int(i.get('alpha',0)<=0) for r in train_groups for i in r['infos']),test_partition_accessed=False,interpretation_scope='source-context optimization/parameter-accessibility diagnostic; not a generalization or native-generation test')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='complete',output=str(out),manifest=manifest,milestones=milestones,gradient_budget=grads),indent=2))

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Fixed-input correction-learning diagnostic, NOT a persistent training job.
Copy into experiments/comprehensive_physical_failure_audit/ on isolated branch
at 17236f6 or later. Uses existing P0/AE/checkpoint and smooth oracle helpers.
Replay actual native MAR/CFG states and matched forward-noised archived latents.
All parameter fits are temporary, deterministic eval-mode, norm-constrained.
"""
import argparse, csv, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'experiments/comprehensive_physical_failure_audit'
sys.path[:0]=[str(ROOT),str(AUDIT),str(ROOT/'experiments/contact_conditioning_recovery')]
from reversible_oracle_distillation import P0, INIT, AE_PATH, DATA, ARCHIVE
from train_contact_arms import make_state, is_trainable_contact, is_conditioning_head
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from utils.motion_process import recover_from_ric
from smooth_support_projection import smooth_field, speed_free
from latent_support_projection import world_to_ric, bone_lengths
from latent_trust_region import speed

NON=np.array([i for i in range(22) if i not in (4,5,7,8,10,11)])

def scalar(x): return float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
def rms(x): return float(np.sqrt(np.mean(np.square(x))))
def safe_speed(j,s,g,n): return speed(j,s,g,n)
def outjson(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=True)+'\n')
def csvout(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def norm_list(xs): return math.sqrt(sum(scalar(x.float().square().sum()) for x in xs))

def decode(ae,z,mn,sd):
    # z is [1,L,D]. The current model uses 4 frames/token.
    x=ae.decode(z.transpose(1,2)).float()
    if x.shape[-1]!=67: x=x.transpose(1,2)
    x=x*sd[None,None]+mn[None,None]
    return x,recover_from_ric(x,22)

def measures(a,b,s,g,n):
    a=a[:n];b=b[:n];v0=safe_speed(a,s,g,n);v1=safe_speed(b,s,g,n)
    return dict(speed_before=v0,speed_after=v1,speed_gain=v0-v1,
                root_rmse=rms(b[:,0]-a[:,0]),other_rmse=rms(b[:,NON]-a[:,NON]),
                max_bone_delta=float(np.max(np.abs(bone_lengths(b)-bone_lengths(a)))),
                free_speed_delta=speed_free(b,s,g,n)-speed_free(a,s,g,n),
                root_travel_delta=float(np.linalg.norm(np.diff(b[:,0,[0,2]],axis=0),axis=-1).sum()-np.linalg.norm(np.diff(a[:,0,[0,2]],axis=0),axis=-1).sum()))

@torch.no_grad()
def project(ae,z,mask,s,g,n,mn,sd):
    """Oracle on actual prediction; anchor at z, not at E(D(z)).
    Encode corrected-minus-baseline RIC difference, then mask committed tokens.
    Select greatest improving feasible alpha; reject no improvement.
    """
    phys,world=decode(ae,z,mn,sd);j=world[0].cpu().numpy().copy()
    n=min(n,len(j));s=s[:,:n]
    baseline=measures(j,j,s,g,n)
    if not np.isfinite(baseline['speed_before']): return z.clone(),dict(alpha=0.,reason='no_sticking_transitions',**baseline)
    try:
        target,_,_=smooth_field(j.astype(np.float64),s,g,n,20.)
    except RuntimeError as e:
        if 'Reachability bisection' not in str(e): raise
        return z.clone(),dict(alpha=0.,reason='reachability_failure',**baseline)
    target[n:]=j[n:]
    ric=world_to_ric(torch.as_tensor(target,device=z.device,dtype=torch.float32),phys[0])
    base_norm=(phys-mn[None,None])/sd[None,None]
    target_norm=(ric-mn[None,None])/sd[None,None]
    dz=(ae.encode(target_norm)-ae.encode(base_norm)).transpose(1,2)
    if dz.shape!=z.shape: raise RuntimeError(f'AE shape mismatch {dz.shape} vs {z.shape}')
    dz=dz*mask.unsqueeze(-1)
    for alpha in (1.,.875,.75,.625,.5,.375,.25,.125):
        candidate=z+alpha*dz
        _,jw=decode(ae,candidate,mn,sd);m=measures(j,jw[0].cpu().numpy(),s,g,n)
        if m['root_rmse']<=.005 and m['other_rmse']<=.005 and m['max_bone_delta']<=.01 and m['speed_gain']>1e-5:
            return candidate.detach(),dict(alpha=alpha,reason='accepted',**m)
    return z.clone(),dict(alpha=0.,reason='no_improving_feasible_alpha',**baseline)

def load_model(device):
    ck=torch.load(P0,map_location='cpu',weights_only=False)
    init=torch.load(INIT,map_location='cpu',weights_only=False)
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,
        contact_attention_mode='aligned_local',physics_weighting='uniform',physics_mask='full',physics_ddim_steps=0,c_pidm=1.,use_penetration=False)
    miss=model.load_state_dict(make_state(init,'ema_raw_conditioner'),strict=False)
    bad=[x for x in miss.missing_keys if not x.startswith('clip_model.') and 'ordered_state_projection.' not in x]
    if bad or miss.unexpected_keys: raise RuntimeError(f'initializer mismatch {bad} {miss.unexpected_keys}')
    model.load_state_dict(ck['raw_contact'],strict=False)
    del init
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_PATH,map_location='cpu',weights_only=False)['ae'],strict=True)
    model.to(device).eval().requires_grad_(False);ae.to(device).eval().requires_grad_(False)
    return model,ae,ck

@torch.no_grad()
def capture(model,caps,lens,g,s,seed,passes,times,cfg):
    """Observe native generate without changing values or RNG consumption.
    Store exact outer context and inner x_t, mapped t, guided x0.
    """
    outer=model.forward_with_CFG;inner=model.DiffMLPs.net.forward_with_cfg
    records=[];active=None;pi=-1
    def hooked_inner(x,t,c,cfg_scale):
        result=inner(x,t,c,cfg_scale)
        if active is not None and int(t[0]) in times:
            half=len(x)//2
            active['inner'].append(dict(noisy=x[:half].detach().clone(),t=t[:half].detach().clone(),native_prediction=result[:half,:model.ae_dim].detach().clone()))
        return result
    def hooked_outer(latents,cond_vector,padding_mask,cfg=3,mask=None,force_mask=False,hard_pseudo_reorder=False,contact=None):
        nonlocal active,pi
        pi+=1
        if pi in passes:
            active=dict(mar=pi,context=latents.detach().clone(),cond=cond_vector.detach().clone(),padding=padding_mask.detach().clone(),mask=mask.detach().clone(),inner=[])
        result=outer(latents,cond_vector,padding_mask,cfg=cfg,mask=mask,force_mask=force_mask,hard_pseudo_reorder=hard_pseudo_reorder,contact=contact)
        if active is not None:
            active['completed']=result.detach().clone();records.append(active);active=None
        return result
    model.forward_with_CFG=hooked_outer;model.DiffMLPs.net.forward_with_cfg=hooked_inner
    try:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model.generate(caps,lens,timesteps=18,cond_scale=cfg,temperature=1.,geometry=g,contact_states=s)
    finally:
        model.forward_with_CFG=outer;model.DiffMLPs.net.forward_with_cfg=inner
    if len(records)!=len(passes) or any(len(r['inner'])!=len(times) for r in records):
        raise RuntimeError('native capture incomplete; inspect mapped diffusion timestep values')
    return records

def prediction(model,r):
    # Identical CFG computation, with contact context recomputed so gradients reach adapter.
    contact=model.contact_tokens(r['g'],r['s'],r['padding'])
    hc=model.forward(r['context'],r['cond'],r['padding'],contact=contact)[r['mask']]
    hu=model.forward(r['context'],r['cond'],r['padding'],force_mask=True,contact=contact)[r['mask']]
    n=r['noisy'];t=r['t'];c=torch.cat((hc,hu),0)
    pred=model.DiffMLPs.net.forward_with_cfg(torch.cat((n,n),0),torch.cat((t,t),0),c,r['cfg'])[:len(n),:model.ae_dim]
    return r['context'].clone().masked_scatter(r['mask'].unsqueeze(-1).expand_as(r['context']),pred.reshape(-1))

@torch.no_grad()
def prepare(model,ae,archive,ix,split,args,mn,sd):
    dev=mn.device;n=int(archive['lengths'][ix]);l=n//4;n=l*4
    if l<1: raise RuntimeError('empty motion')
    g=torch.as_tensor(archive['geometry'][ix:ix+1],device=dev,dtype=torch.float32).reshape(1,12)
    s=torch.as_tensor(archive['contact_states'][ix:ix+1,:,:n],device=dev,dtype=torch.long)
    ss=s[0].cpu().numpy();gg=g[0].cpu().numpy().reshape(2,6)
    cap=[str(archive['captions'][ix])];lens=torch.tensor([l],device=dev)
    x=torch.as_tensor(archive['generated_physical'][ix:ix+1,:n],device=dev,dtype=torch.float32)
    zarchive=ae.encode((x-mn[None,None])/sd[None,None]).transpose(1,2)
    assert zarchive.shape[1]==l,(zarchive.shape,l)
    caps=capture(model,cap,lens,g,s,args.seed+ix,args.passes,args.times,args.cfg)
    rows=[]
    for outer in caps:
        mask=outer['mask'];archive_target,arch_info=project(ae,zarchive,mask,ss,gg,n,mn,sd)
        for it in outer['inner']:
            # Native and reference-noised states have the same outer context, mask,
            # guidance, conditions, timestep and clean reference for scoring.
            # The q source is the archive, NOT ground truth or exact P0 training data.
            gen=torch.Generator(device=dev).manual_seed(args.seed+ix*1000+outer['mar']*50+int(it['t'][0]))
            noise=torch.randn(it['noisy'].shape,device=dev,generator=gen,dtype=it['noisy'].dtype)
            q=model.DiffMLPs.train_diffusion.q_sample(zarchive[mask],it['t'].long(),noise=noise)
            for domain,noisy in [('native',it['noisy']),('q_archive',q)]:
                r=dict(ix=ix,id=str(archive['motion_ids'][ix]),plan=str(archive['plan'][ix]),split=split,domain=domain,mar=outer['mar'],time=int(it['t'][0]),context=outer['context'],cond=outer['cond'],padding=outer['padding'],mask=mask,g=g,s=s,ss=ss,gg=gg,n=n,noisy=noisy,t=it['t'],cfg=args.cfg)
                base=prediction(model,r).detach()
                if domain=='native':
                    err=scalar((base[mask]-it['native_prediction']).abs().max())
                    if err>5e-4: raise RuntimeError(f'native replay parity failed {err}')
                else: err=float('nan')
                target,info=project(ae,base,mask,ss,gg,n,mn,sd)
                # Only masked coordinates are trainable targets. For archive absolute
                # teacher, the already-committed context remains identical.
                arch_abs=torch.where(mask.unsqueeze(-1),archive_target,base)
                arch_delta=base+(archive_target-zarchive)*mask.unsqueeze(-1)
                native=torch.where(mask.unsqueeze(-1),zarchive,base)
                _,bw=decode(ae,base,mn,sd)
                r.update(base=base,target=target,archive=arch_abs,archive_delta=arch_delta,reconstruction=native,base_world=bw[0].cpu().numpy(),info=info,archive_info=arch_info,parity=err)
                rows.append(r)
    return rows

def identity(r): return {k:r[k] for k in ('ix','id','plan','split','domain','mar','time')}
def recovery(d,actual):
    denom=scalar(d.square().sum())
    if denom<=1e-12:return float('nan')
    return 1.-scalar((d-actual).square().sum())/denom

@torch.no_grad()
def evaluate(model,ae,records,mn,sd,label):
    rows=[]
    for r in records:
        pred=prediction(model,r);m=r['mask'];d=(r['target']-r['base'])[m];actual=(pred-r['base'])[m]
        dn=scalar(d.norm());an=scalar(actual.norm())
        _,world=decode(ae,pred,mn,sd);out=measures(r['base_world'],world[0].cpu().numpy(),r['ss'],r['gg'],r['n'])
        rows.append(dict(**identity(r),arm=label,oracle_alpha=r['info']['alpha'],oracle_speed_gain=r['info']['speed_gain'],target_norm=dn,actual_norm=an,recovery=recovery(d,actual),alignment=scalar((d*actual).sum())/(dn*an) if dn*an>1e-12 else float('nan'),**out))
    return rows

def trainable(model,subset):
    selected=[]
    for name,p in model.named_parameters():
        yes=is_trainable_contact(name) or is_conditioning_head(name)
        if subset=='expanded': yes=yes or name.startswith('DiffMLPs.net.')
        p.requires_grad_(yes)
        if yes:selected.append((name,p))
    return selected

def reset(ps,base):
    with torch.no_grad():
        for p,b in zip(ps,base):p.copy_(b)

def fit(model,ae,train,ev,mn,sd,args,subset,target,label):
    """Projected steepest descent in actual parameter space (no inherited AdamW).
    Same L2 radius and step length across targets, subset and individual/shared arms.
    Measures attainable response under this algorithm, NOT exact Jacobian rank.
    """
    named=trainable(model,subset);ps=[p for _,p in named];base=[p.detach().clone() for p in ps]
    eligible=[r for r in train if r['info']['alpha']>0]
    hist=[];rows=[]
    if not eligible:
        rows=evaluate(model,ae,ev,mn,sd,label)
        model.requires_grad_(False)
        return rows,[dict(arm=label,status='no_feasible_teacher',n=0)]
    @torch.no_grad()
    def train_error():
        return sum(scalar((prediction(model,r)[r['mask']]-r[target][r['mask']]).square().sum()/((r[target]-r['base'])[r['mask']].square().sum().clamp_min(1e-8))) for r in eligible)/len(eligible)
    try:
        for step in range(args.steps):
            model.zero_grad(set_to_none=True);loss=0.
            # Each example has equal weight after normalizing its target delta.
            # Keep the exact target fixed throughout; no moving-label shortcut.
            for r in eligible:
                pred=prediction(model,r);mask=r['mask'];y=r[target][mask]
                denom=(y-r['base'][mask]).square().sum().detach().clamp_min(1e-8)
                e=(pred[mask]-y).square().sum()/denom/len(eligible)
                loss+=scalar(e);e.backward()
            gs=[torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in ps];gn=norm_list(gs)
            if not np.isfinite(gn) or gn<=1e-15: break
            old=[p.detach().clone() for p in ps]
            accepted=False;newloss=loss
            # Backtrack on SOURCE loss only, never on held-out physical metrics.
            # This avoids declaring a tiny target unlearnable after overshooting it.
            for retry in range(8):
                with torch.no_grad():
                    for p,o,grad in zip(ps,old,gs):p.copy_(o-grad*(args.radius/args.steps*2/gn)*(0.5**retry))
                    dn=norm_list([p-b for p,b in zip(ps,base)])
                    if dn>args.radius:
                        for p,b in zip(ps,base):p.copy_(b+(p-b)*(args.radius/dn))
                newloss=train_error()
                if np.isfinite(newloss) and newloss<loss-1e-8:
                    accepted=True;break
            if not accepted:reset(ps,old);newloss=loss
            hist.append(dict(arm=label,step=step,n=len(eligible),target_loss_before=loss,target_loss_after=newloss,accepted=accepted,backtracks=retry,gradient_norm=gn,parameter_delta=norm_list([p-b for p,b in zip(ps,base)]),parameter_count=sum(p.numel() for p in ps)))
            if not accepted:break
        rows=evaluate(model,ae,ev,mn,sd,label)
    finally:
        reset(ps,base);model.zero_grad(set_to_none=True)
        if not all(torch.equal(p,b) for p,b in zip(ps,base)):raise RuntimeError('restoration failure')
        model.requires_grad_(False)
    return rows,hist

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['arm'],r['split'],r['domain'],r['mar'],r['time'])].append(r)
    result=[]
    for key,rr in groups.items():
        q=[r for r in rr if r['oracle_alpha']>0];entry=dict(zip(('arm','split','domain','mar','time'),key),n=len(rr),n_feasible=len(q))
        for metric in ('recovery','alignment','speed_gain','oracle_speed_gain','root_rmse','other_rmse','max_bone_delta','root_travel_delta','free_speed_delta'):
            vals=[r[metric] for r in q if np.isfinite(r[metric])];entry[metric+'_mean']=float(np.mean(vals)) if vals else float('nan')
        entry['all_speed_gain_mean']=float(np.nanmean([r['speed_gain'] for r in rr]));entry['all_preservation_pass']=sum(r['root_rmse']<=.005 and r['other_rmse']<=.005 and r['max_bone_delta']<=.01 for r in rr)
        result.append(entry)
    return result

def paired_contrasts(rows,seed):
    """Pair identical source IDs and fixed input records across arms. Bootstrap
    source IDs, not tokens/frames. No multiplicity or confirmatory claims."""
    rng=np.random.default_rng(seed);out=[]
    arms={r['arm'] for r in rows}
    pairs=[('restricted_target_q_archive','restricted_archive_q_archive','self_vs_archived_absolute'),
           ('restricted_target_q_archive','restricted_archive_delta_q_archive','self_vs_archived_residual'),
           ('restricted_target_q_archive','restricted_reconstruction_q_archive','self_vs_reconstruction'),
           ('expanded_target_q_archive','restricted_target_q_archive','expanded_vs_restricted_q'),
           ('expanded_target_native','restricted_target_native','expanded_vs_restricted_native'),
           ('restricted_target_native','restricted_target_q_archive','native_fit_vs_q_fit_restricted'),
           ('expanded_target_native','expanded_target_q_archive','native_fit_vs_q_fit_expanded')]
    def key(r):return (r['ix'],r['split'],r['domain'],r['mar'],r['time'])
    for a,b,label in pairs:
        if a not in arms or b not in arms:continue
        aa={key(r):r for r in rows if r['arm']==a};bb={key(r):r for r in rows if r['arm']==b}
        cells=defaultdict(list)
        for k in sorted(aa.keys()&bb.keys()):
            x,y=aa[k],bb[k];cells[k[1:]].append((x,y))
        for cell,rr in cells.items():
            for metric in ('recovery','speed_gain','root_rmse','other_rmse','max_bone_delta','free_speed_delta'):
                vals=np.asarray([x[metric]-y[metric] for x,y in rr if x['oracle_alpha']>0 and np.isfinite(x[metric]) and np.isfinite(y[metric])],dtype=float)
                if not len(vals):continue
                boot=vals[rng.integers(len(vals),size=(4000,len(vals)))].mean(1)
                out.append(dict(contrast=label,arm_a=a,arm_b=b,split=cell[0],domain=cell[1],mar=cell[2],time=cell[3],metric=metric,n=len(vals),mean=float(vals.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    # Individual vs shared, same source and q input; no extrapolation to heldout.
    for r in rows:
        if not r['arm'].startswith('individual_'):continue
        sub=r['arm'].split('_')[1];shared=next((x for x in rows if x['arm']==f'{sub}_target_q_archive' and key(x)==key(r)),None)
        if shared is not None:
            for m in ('recovery','speed_gain','root_rmse','other_rmse','max_bone_delta'):
                out.append(dict(contrast='individual_vs_shared',arm_a=r['arm'],arm_b=shared['arm'],split=r['split'],domain=r['domain'],mar=r['mar'],time=r['time'],metric=m,n=1,mean=r[m]-shared[m],ci_low=float('nan'),ci_high=float('nan')))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=20261219);p.add_argument('--train',type=int,default=8);p.add_argument('--holdout',type=int,default=8);p.add_argument('--steps',type=int,default=8);p.add_argument('--radius',type=float,default=.10);p.add_argument('--cfg',type=float,default=4.5);p.add_argument('--passes',type=int,nargs='+',default=[0,8]);p.add_argument('--times',type=int,nargs='+',default=[24]);p.add_argument('--individual',type=int,default=3);p.add_argument('--out',type=Path,default=AUDIT/'results/prediction_conditioned_transfer_independent');args=p.parse_args()
    if args.cfg==1:raise ValueError('native capture requires paired CFG branches; use 4.5')
    if args.steps<1 or args.radius<=0:raise ValueError('positive fit budget required')
    dev=torch.device(args.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=True);model,ae,ck=load_model(dev)
    mn=torch.tensor(np.load(DATA/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(DATA/'Std.npy').astype('f'),device=dev)
    archive=np.load(ARCHIVE,allow_pickle=True)
    # Balanced category selection, no teacher-effect-based cherry picking. Use natural plan,
    # one archive row per distinct source. Stratify by category from already saved CSV.
    metrics=AUDIT/'results/oracle_support_ik/latent_trust_region_panel320/per_motion_metrics.csv'
    with metrics.open() as f: source=list(csv.DictReader(f))
    rng=np.random.default_rng(args.seed);buckets=defaultdict(list);seen=set()
    for r in sorted(source,key=lambda x:int(x['archive_index'])):
        if r['plan']=='natural' and r['motion_id'] not in seen:
            buckets[r['category']].append(int(r['archive_index']));seen.add(r['motion_id'])
    for q in buckets.values():rng.shuffle(q)
    ids=[]
    while any(buckets.values()):
        for cat in sorted(buckets):
            if buckets[cat]:ids.append(buckets[cat].pop())
    # Alternate membership within each category, then alternate leftovers to
    # hit requested sizes. Source IDs remain disjoint; no effect-size selection.
    cat_by_ix={int(r['archive_index']):r['category'] for r in source}
    train=[];hold=[];cat_counts=defaultdict(lambda:[0,0])
    for ix in ids:
        if len(train)>=args.train and len(hold)>=args.holdout:break
        c=cat_counts[cat_by_ix[ix]]
        prefer_train=c[0]<c[1] or (c[0]==c[1] and len(train)<=len(hold))
        if len(train)<args.train and (prefer_train or len(hold)>=args.holdout):train.append(ix);c[0]+=1
        else:hold.append(ix);c[1]+=1
    if len(train)!=args.train or len(hold)!=args.holdout:raise RuntimeError('insufficient disjoint sources')
    outjson(args.out/'manifest.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},p0=str(P0),archive=str(ARCHIVE),train_indices=train,heldout_indices=hold,category_by_archive_index={str(ix):cat_by_ix[ix] for ix in train+hold},interpretation='deterministic fixed-input fits; q_archive is forward-noised generated archive, not true training distribution; native/forward states share native outer context and CFG; all fits restored; no checkpoint writes'))
    records=[]
    for split,inds in [('train',train),('holdout',hold)]:
        for ix in inds:
            records.extend(prepare(model,ae,archive,ix,split,args,mn,sd));print('captured',split,ix,'records',len(records),flush=True)
    target_rows=[]
    for r in records:
        m=r['mask'];d=(r['target']-r['base'])[m];a=(r['archive']-r['base'])[m];b=(r['archive_delta']-r['base'])[m];dn=scalar(d.norm())
        target_rows.append(dict(**identity(r),parity=r['parity'],**r['info'],archive_alpha=r['archive_info']['alpha'],archive_speed_gain=r['archive_info']['speed_gain'],oracle_norm=dn,absolute_archive_error_norm=scalar(a.norm()),archive_delta_norm=scalar(b.norm()),archive_absolute_to_oracle_cos=scalar((a*d).sum())/(max(scalar(a.norm())*dn,1e-12)),archive_residual_to_oracle_cos=scalar((b*d).sum())/max(scalar(b.norm())*dn,1e-12)))
    csvout(args.out/'target_diagnostics.csv',target_rows)
    rows=[];history=[];primary=(args.passes[0],args.times[0])
    def choose(domain,split='train'):
        return [r for r in records if r['split']==split and r['domain']==domain and (r['mar'],r['time'])==primary]
    forward=choose('q_archive');native=choose('native')
    for subset,target,domain in [('restricted','reconstruction','q_archive'),('restricted','archive','q_archive'),('restricted','archive_delta','q_archive'),('restricted','target','q_archive'),('expanded','target','q_archive'),('restricted','target','native'),('expanded','target','native')]:
        label=f'{subset}_{target}_{domain}';print('fit',label,flush=True)
        rr,hh=fit(model,ae,forward if domain=='q_archive' else native,records,mn,sd,args,subset,target,label);rows+=rr;history+=hh
        csvout(args.out/'fit_per_record.csv',rows);csvout(args.out/'fit_history.csv',history);csvout(args.out/'fit_summary.csv',summarize(rows))
    # Per-example memorization uses identical radius and own source target. Compare
    # recovery against shared fit on exactly that source. Do not select by effect size.
    for r in [r for r in forward if r['info']['alpha']>0][:args.individual]:
        for subset in ('restricted','expanded'):
            label=f'individual_{subset}_{r["ix"]}';print('fit',label,flush=True)
            rr,hh=fit(model,ae,[r],[r],mn,sd,args,subset,'target',label);rows+=rr;history+=hh
    csvout(args.out/'fit_per_record.csv',rows);csvout(args.out/'fit_history.csv',history);csvout(args.out/'fit_summary.csv',summarize(rows));csvout(args.out/'paired_contrasts.csv',paired_contrasts(rows,args.seed))
    print('complete',args.out,flush=True)

if __name__=='__main__':main()

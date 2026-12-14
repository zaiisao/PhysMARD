#!/usr/bin/env python3
"""Frozen contact attention audit. Run in repo containing physmard_dropout_probe.py.
No training or checkpoint writes. Native/ uniform/ local/ displaced-local attention.
"""
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

INDICES=(179,10,222,20,92,238,7,72)
TIMES=(0,24,40)
MODES=("native","uniform","local","displaced")
SEED=2026121501

def rms(x):
    return float(x.double().square().mean().sqrt())

def split_heads(x,h):
    return x.reshape(x.shape[0],x.shape[1],h,-1).transpose(1,2)

def merge_heads(x):
    return x.transpose(1,2).contiguous().flatten(2)

def project(mha,q,k):
    # Reconstruct actual PyTorch packed Q/K/V projections; double precision
    # avoids interpreting cancellation at the float32 roundoff floor.
    wq,wk,wv=mha.in_proj_weight.double().chunk(3)
    bq,bk,bv=(mha.in_proj_bias.double().chunk(3) if mha.in_proj_bias is not None
              else (None,None,None))
    return tuple(split_heads(x,mha.num_heads) for x in
                 (F.linear(q.double(),wq,bq),F.linear(k.double(),wk,bk),
                  F.linear(k.double(),wv,bv)))

def linear64(mod,x,bias=True):
    return F.linear(x.double(),mod.weight.double(),
                    mod.bias.double() if bias and mod.bias is not None else None)

def allowed_mask(l,mode,device):
    # Contact encoder order is [time0-left,time0-right,time1-left,...].
    q=torch.arange(l,device=device)[:,None]
    k=torch.arange(2*l,device=device)[None,:]//2
    if mode=="local":
        return (k-q).abs()<=1
    if mode=="displaced":
        # Circular displacement with same local cardinality per query.
        # Shift the local mask itself, rather than changing edge window widths.
        return torch.roll((k-q).abs()<=1,2*max(1,l//2),dims=-1)
    return torch.ones((l,2*l),dtype=torch.bool,device=device)

def probs(logits,mode):
    l=logits.shape[-2]
    if mode=="uniform":
        return torch.full_like(logits,1/logits.shape[-1])
    mask=allowed_mask(l,mode,logits.device)
    return logits.masked_fill(~mask,float("-inf")).softmax(-1)

def attention_metrics(q,k,v,logits,p):
    l=p.shape[-2]; n=p.shape[-1]
    local=allowed_mask(l,"local",p.device)
    mass=(p*local).sum(-1).mean()
    uniform_mass=local.double().mean()
    # Centered logit variation, not raw mean; uniformity is invariant to row offsets.
    centered=logits-logits.mean(-1,keepdim=True)
    entropy=-(p*p.clamp_min(1e-300).log()).sum(-1)/math.log(n)
    tv=.5*(p-1/n).abs().sum(-1)
    distance=(torch.arange(l,device=p.device)[:,None]-
              torch.arange(n,device=p.device)[None,:]//2).abs()
    return dict(query_rms=rms(q[0]),key_rms=rms(k[0]),value_rms=rms(v[0]),
        key_shift_rms=rms(k[1]-k[0]),value_shift_rms=rms(v[1]-v[0]),
        value_mean_shift_rms=rms(v[1].mean(-2)-v[0].mean(-2)),
        logit_centered_rms=rms(centered[0]),logit_shift_centered_rms=rms(centered[1]-centered[0]),
        normalized_entropy=float(entropy[0].mean()),mean_tv_uniform=float(tv[0].mean()),
        local_mass=float(mass),uniform_local_mass=float(uniform_mass),
        local_mass_enrichment=float(mass/uniform_mass),
        expected_time_distance=float((p[0]*distance).sum(-1).mean()))

def decompose(p,v):
    # Symmetric exact decomposition: no arbitrary choice of old/new ordering.
    a=p@v
    selection=(p[1]-p[0])@((v[0]+v[1])/2)
    retrieval=((p[0]+p[1])/2)@(v[1]-v[0])
    delta=a[1]-a[0]
    return a,selection,retrieval,rms(delta-selection-retrieval)

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(att,rows):
    result={"attention":[],"outcomes":[]}
    for a in sorted({x["arm"] for x in att}):
        for var in ("raw","ema"):
            subset=[x for x in att if x["arm"]==a and x["variant"]==var]
            if not subset:continue
            for mode in MODES:
                cell=[x for x in subset if x["mode"]==mode]
                if not cell:continue
                keys=[k for k in cell[0] if k not in ("arm","variant","motion_id","mode")]
                result["attention"].append(dict(arm=a,variant=var,mode=mode,n=len(cell),
                     **{k:finite_mean([x[k] for x in cell]) for k in keys}))
                for t in TIMES:
                    rr=[x for x in rows if x["arm"]==a and x["variant"]==var and x["mode"]==mode and x["t"]==t]
                    if not rr:continue
                    kk=[k for k in rr[0] if k not in ("arm","variant","motion_id","mode","t")]
                    result["outcomes"].append(dict(arm=a,variant=var,mode=mode,t=t,n=len(rr),
                         **{k:finite_mean([x[k] for x in rr]) for k in kk}))
    return result

def finite_mean(xs):
    x=np.asarray(xs,dtype=float);x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None

@torch.no_grad()
def run(args):
    sys.path.insert(0,str(Path.cwd()))
    import physmard_dropout_probe as d
    from models.AE import AE_models
    from models.PhysMARD import physmard_manuscript
    from models.foot_contact.source.model import support_point_positions
    from utils.motion_process import recover_from_ric
    dev=torch.device(args.device);torch.set_num_threads(4)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    items=json.loads(d.PANEL.read_text())["items"]
    with np.load(d.REF,allow_pickle=False) as r,np.load(d.SRC/"p3_conditions.npz",allow_pickle=False) as s:
        ids=list(map(str,s["motion_ids"].tolist()))
        if ids!=[str(x["motion_id"]) for x in items] or ids!=list(map(str,r["motion_ids"].tolist())):
            raise ValueError("Panel ordering mismatch")
        lens=s["lengths"].astype(int)
        if not np.array_equal(lens,r["lengths"].astype(int)) or not np.array_equal(lens,[x["frames"] for x in items]):
            raise ValueError("Panel length mismatch")
        states=s["contact_states"].copy();geom=s["geometry"].copy()
        refs=r["normalized_motions"].astype(np.float32)
    em,es=(np.load(d.EVAL/f"eval_{k}.npy").astype(np.float32) for k in ("mean","std"))
    tm,ts=(np.load(d.DATA/f"{k}.npy").astype(np.float32) for k in ("Mean","Std"))
    refs=(refs*es+em-tm)/ts
    mean,std=(torch.as_tensor(x,device=dev) for x in (tm,ts))
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(d.AECK,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae=ae.eval().requires_grad_(False).to(dev)
    att,rows=[],[]
    for arm in args.arms:
        ck=torch.load(str(d.ROOT/"runs"/"t2m"/arm/"model"/"it003000.tar"),
                      map_location="cpu",weights_only=False,mmap=True)
        model=physmard_manuscript(ae_dim=512,cond_mode="text",prediction="xstart",use_kl=False,
             contact_conditioning=True,physics_weighting="inverse_variance",physics_mask="full",
             physics_ddim_steps=0,c_pidm=0.,use_penetration=False).eval().to(dev)
        if len(model.MARTransformer)!=1:
            raise ValueError("Probe expects actual one-block XL architecture")
        ca=model.MARTransformer[0].contact_cross_attn
        for variant,key in (("raw","mardm"),("ema","ema_mardm")):
            missing,unexpected=model.load_state_dict(ck[key],strict=False)
            if unexpected or any(not k.startswith("clip_model.") for k in missing):
                raise RuntimeError(f"Checkpoint mismatch: {missing} {unexpected}")
            model.eval().requires_grad_(False)
            diffusion=model.DiffMLPs.train_diffusion
            for i in INDICES:
                n=int(lens[i]);l=n//4
                clean=ae.encode(torch.as_tensor(refs[i:i+1,:n],device=dev)).transpose(1,2).contiguous()
                assert clean.shape==(1,l,512) and n==4*l
                g=torch.as_tensor(geom[i:i+1],device=dev,dtype=torch.float32).reshape(1,12)
                p0=states[i,:,:n].astype(np.int64);p1=d.shifted_path(p0)
                paths=torch.as_tensor(np.stack([p0,p1]),device=dev)
                pad=torch.zeros((2,l),device=dev,dtype=torch.bool)
                tok=model.contact_tokens(g.expand(2,-1).contiguous(),paths,pad)
                if rms(tok[1][1]-tok[1][0])<1e-8:
                    continue
                text=model.encode_text([items[i]["caption"]]).expand(2,-1)
                saved={}
                def hook(mod,inputs):
                    saved["query"],saved["keys"]=inputs[:2]
                h=ca.register_forward_pre_hook(hook)
                try:
                    native=model.forward(model.mask_latent.expand(2,l,-1),text,pad,contact=tok)
                finally:
                    h.remove()
                query,keys=saved["query"],saved["keys"]
                assert query.shape[:2]==(2,l) and keys.shape[:2]==(2,2*l)
                q,k,v=project(ca.attention,ca.norm(query),keys)
                logits=q@k.transpose(-2,-1)/math.sqrt(q.shape[-1])
                refj,refp=d.decode_world(ae,clean,mean,std,recover_from_ric,support_point_positions,g)
                target=torch.ones(l,device=dev,dtype=torch.bool)
                state=torch.as_tensor(p0,device=dev)
                gen=torch.Generator(device=dev).manual_seed(SEED+i)
                noise=torch.randn((l,512),generator=gen,device=dev)
                meta=dict(arm=arm,variant=variant,motion_id=ids[i])
                for mode in MODES:
                    prob=probs(logits,mode)
                    av,select,retrieve,err=decompose(prob,v)
                    attended=linear64(ca.attention.out_proj,merge_heads(av))
                    resid=linear64(ca.output,attended)
                    reconstructed=(query.double()+resid).to(query.dtype)
                    # Native uses actual model path. Local/displaced use actual MHA
                    # with boolean time mask, uniform uses explicit uniform weights.
                    if mode=="native":
                        hidden=native
                    elif mode=="uniform":
                        hidden=reconstructed
                    else:
                        mask=~allowed_mask(l,mode,dev)
                        aa=ca.attention(ca.norm(query),keys,keys,attn_mask=mask,need_weights=False)[0]
                        hidden=query+ca.output(aa)
                    # One-block XL means the contact residual is the final MAR output.
                    if mode=="native" and not torch.allclose(reconstructed,native,atol=2e-6,rtol=2e-5):
                        raise RuntimeError(f"MHA reconstruction mismatch: {rms(reconstructed-native)}")
                    delta=av[1]-av[0]
                    att.append(dict(**meta,mode=mode,**attention_metrics(q,k,v,logits,prob),
                         contact_token_shift_rms=rms(keys[1]-keys[0]),
                         query_shift_rms=rms(query[1]-query[0]),
                         selection_shift_rms=rms(select),retrieval_shift_rms=rms(retrieve),
                         head_output_shift_rms=rms(delta),decomposition_error_rms=err,
                         mha_output_shift_rms=rms(attended[1]-attended[0]),
                         outer_residual_shift_rms=rms(resid[1]-resid[0]),
                         hidden_shift_rms=rms(hidden[1]-hidden[0]),
                         reconstruction_parity_rms=rms(reconstructed-hidden),
                         selection_retrieval_cos=float(F.cosine_similarity(select.flatten(),retrieve.flatten(),dim=0))))
                    for t in TIMES:
                        tt=torch.full((l,),t,device=dev,dtype=torch.long)
                        xt=diffusion.q_sample(clean[0],tt,noise=noise)
                        pred=model.DiffMLPs.net(xt.repeat(2,1),tt.repeat(2),c=hidden.reshape(2*l,-1)).reshape(2,l,512)
                        jj,pp=d.decode_world(ae,pred,mean,std,recover_from_ric,support_point_positions,g)
                        scores,nstick=d.score_world(jj,pp,refj,refp,state,target)
                        scores["latent_mse"]=(pred-clean).square().mean((1,2))
                        row=dict(**meta,mode=mode,t=t,n_stick_transitions=nstick,
                                 latent_shift_rms=rms(pred[1]-pred[0]))
                        for metric,val in scores.items():
                            row["correct_"+metric]=float(val[0])
                            row["shifted_"+metric]=float(val[1])
                            row["gap_"+metric]=float(val[1]-val[0])
                        rows.append(row)
                print(arm,variant,ids[i],"done",flush=True)
            write_csv(out/"attention.csv",att);write_csv(out/"per_case.csv",rows)
        del ck,model,ca
        if dev.type=="cuda":torch.cuda.empty_cache()
    s=summarize(att,rows)
    s["manifest"]=dict(indices=INDICES,timesteps=TIMES,seed=SEED,arms=args.arms,
        variants=["raw","ema"],modes=MODES,context="all-mask, text present",
        local_window="same motion token +/-1, both feet; displaced control circularly shifts same mask",
        note="One-step q-noised conditional completions; not generation or training. Correct = saved P3 path, not ground-truth contact labels. Physical scores use fixed original path and AE-decoded reference.")
    s["counts"]=dict(attention=len(att),outcomes=len(rows))
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print("Done",s["counts"],flush=True)

def self_test():
    torch.manual_seed(3)
    mha=torch.nn.MultiheadAttention(12,3,batch_first=True,dropout=0.).double().eval()
    q=torch.randn(1,5,12,dtype=torch.double).expand(2,-1,-1)
    k0=torch.randn(1,10,12,dtype=torch.double)
    k=torch.cat([k0,k0.roll(4,dims=1)])
    qq,kk,v=project(mha,q,k)
    logits=qq@kk.transpose(-2,-1)/math.sqrt(4)
    p=probs(logits,"native")
    a,s,r,err=decompose(p,v)
    assert err<1e-12
    assert torch.allclose(linear64(mha.out_proj,merge_heads(a)),mha(q,k,k,need_weights=False)[0],atol=1e-12)
    u=probs(logits,"uniform")
    ua,_,_,err=decompose(u,v)
    assert rms(ua[1]-ua[0])<1e-12
    for mode in ("local","displaced"):
        p=probs(logits,mode)
        assert torch.allclose(p.sum(-1),torch.ones_like(p[...,0]))
        y=linear64(mha.out_proj,merge_heads(p@v))
        expected=mha(q,k,k,attn_mask=~allowed_mask(5,mode,q.device),need_weights=False)[0]
        assert torch.allclose(y,expected,atol=1e-12)
    assert torch.equal(allowed_mask(5,"local",q.device).sum(-1),allowed_mask(5,"displaced",q.device).sum(-1))
    assert rms(probs(logits,"local")@v-(probs(logits,"local")@v).flip(0))>1e-3
    print("CPU checks passed: actual MHA parity, exact decomposition, uniform cancellation, local/displaced masks.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",default="/tmp/physmard_attention_probe")
    ap.add_argument("--arms",nargs="+",choices=["S2-A","S2-B"],default=["S2-A","S2-B"])
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    self_test() if args.self_test else run(args)

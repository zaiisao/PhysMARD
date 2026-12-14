#!/usr/bin/env python3
"""Frozen raw/EMA contact-path audit for the Scheme 2 pilot.
Run from research/manuscript-reconciliation-offline (after dropout probe commit).
No optimizer steps, training, sampling sweeps, or weight writes.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204")
SRC = ROOT / "evaluation_teacher_conditioned_dev256_v3"
REF = Path("/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz")
PANEL = Path("private/experiments/recovery_closeout_20261203/dev_panel_256.json")
AECK = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
DATA = Path("/disk4/jaehoon/HumanML3D")
EVAL = Path("utils/eval_mean_std/t2m")
CONFIG = Path("configs/physmard_p3_scheme2_adaptation.json")
# Fixed subset of the preceding dropout probe, excluding its indistinguishable case.
INDICES = (179, 10, 222, 20)
MILESTONES = (500, 1500, 3000)
TIMES = (0, 24, 40)
GRAD_TIMES = (0, 24)
CPIDM = 9.906140756756081e-11
EMA_DECAY = .9999

def group(name):
    if name.startswith("contact_adapter."):
        part = name.split(".")[1]
        return "adapter." + part
    for path in ("contact_cross_attn", "geometry_cross_attn"):
        if "."+path+"." in name:
            tail = name.split("."+path+".",1)[1]
            return path+"."+tail.split(".")[0]
    if name == "DiffMLPs.net.final_layer.linear.weight":
        return "reference.diffusion_final_weight"
    if name.endswith(".attn.proj.weight") and name.startswith("MARTransformer."):
        return "reference.mar_self_attention_projection"
    return None

def rms(x):
    import torch
    return float(torch.linalg.vector_norm(x.detach().float()) / math.sqrt(x.numel()))

def norm(x):
    import torch
    return float(torch.linalg.vector_norm(x.detach().float()))

def stats(x):
    import torch
    a = x.detach().float()
    return dict(rms=rms(a), l2=norm(a), max_abs=float(a.abs().max()),
                nonzero_fraction=float(torch.count_nonzero(a))/a.numel())

def weight_rows(raw, ema, arm, step):
    out=[]
    for k in raw:
        g=group(k)
        if g is None or k not in ema:
            continue
        a,b=raw[k],ema[k]
        sa,sb=stats(a),stats(b)
        row=dict(arm=arm,step=step,name=k,group=g,numel=a.numel(),
                 raw_ema_delta_rms=rms(a-b),
                 ema_raw_rms_ratio=sb["rms"]/sa["rms"] if sa["rms"] else None)
        row.update({"raw_"+key:v for key,v in sa.items()})
        row.update({"ema_"+key:v for key,v in sb.items()})
        out.append(row)
    return out

def optimizer_rows(ck, model, arm):
    """The historical trainer uses AdamW(model.parameters()) in registration order."""
    opt=ck.get("opt_mardm")
    if opt is None:
        return [],"optimizer state absent"
    ids=[v for g in opt["param_groups"] for v in g["params"]]
    named=list(model.named_parameters())
    if len(ids)!=len(named) or len(set(ids))!=len(ids):
        return [],f"optimizer/name count mismatch: {len(ids)} vs {len(named)}"
    states=opt["state"]
    # Validate every available moment tensor against the corresponding parameter.
    for (name,p),pid in zip(named,ids):
        st=states.get(pid,{})
        for key in ("exp_avg","exp_avg_sq"):
            if key in st and st[key].shape!=p.shape:
                return [],f"optimizer shape mismatch: {name} {key}"
    out=[]
    for (name,p),pid in zip(named,ids):
        g=group(name)
        if g is None:
            continue
        st=states.get(pid,{})
        step=st.get("step",0)
        out.append(dict(arm=arm,name=name,group=g,numel=p.numel(),
                        state_present=bool(st),step=float(step),
                        exp_avg_rms=rms(st["exp_avg"]) if "exp_avg" in st else None,
                        exp_avg_sq_mean=float(st["exp_avg_sq"].float().mean()) if "exp_avg_sq" in st else None))
    return out,"mapped by historical parameter registration order; moment shapes verified"

def shift(path):
    l=path.shape[-1]//4
    return np.roll(path,4*max(1,l//2),axis=-1)

def differences(x):
    """Batch rows: correct, shifted, identical correct (repeat floor)."""
    assert x.shape[0]==3
    return dict(base_rms=rms(x[0]), shift_rms=rms(x[0]-x[1]),
                repeat_rms=rms(x[0]-x[2]))

def record_hook(cache, label):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            output=output[0]
        cache[label]=output.detach()
    return hook

def attach_hooks(model, cache):
    handles=[]
    for name,mod in model.named_modules():
        if name.endswith((".contact_cross_attn",".geometry_cross_attn")):
            for suffix,sub in (("attended",mod.attention),("residual",mod.output),("added",mod)):
                handles.append(sub.register_forward_hook(record_hook(cache,name+"."+suffix)))
    return handles

def grad_rows(named, grads, meta, objective, loss, factor=1.):
    """Aggregate and retain per-tensor norms; missing gradients are explicit."""
    out=[]
    for (name,p),v in zip(named,grads):
        nv=norm(v) if v is not None else 0.
        rv=rms(v) if v is not None else 0.
        out.append(dict(**meta,objective=objective,loss=float(loss),name=name,group=group(name),
                        numel=p.numel(),grad_present=v is not None,
                        grad_l2=nv,grad_rms=rv,weighted_grad_l2=nv*abs(factor),
                        weighted_grad_rms=rv*abs(factor),factor=factor))
    return out

def load_checkpoint(path):
    import torch
    return torch.load(str(path),map_location="cpu",weights_only=False,mmap=True)

def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def aggregate(weights, acts, grads, opt, manifest):
    from collections import defaultdict
    a=defaultdict(list)
    for r in acts:
        a[(r["arm"],r["variant"],r["stage"],r["t"])].append(r)
    act_summary=[]
    for (arm,var,stage,t),rr in sorted(a.items()):
        act_summary.append(dict(arm=arm,variant=var,stage=stage,t=t,n=len(rr),
            **{k:float(np.mean([x[k] for x in rr])) for k in ("base_rms","shift_rms","repeat_rms")}))
    gg=defaultdict(list)
    for r in grads:
        gg[(r["arm"],r["variant"],r["motion_id"],r["t"],r["objective"],r["group"])].append(r)
    gr=[]
    for (arm,var,mid,t,obj,g),rr in sorted(gg.items()):
        n=sum(x["numel"] for x in rr)
        l2=math.sqrt(sum(x["grad_l2"]**2 for x in rr))
        wl2=math.sqrt(sum(x["weighted_grad_l2"]**2 for x in rr))
        gr.append(dict(arm=arm,variant=var,motion_id=mid,t=t,objective=obj,group=g,
                       grad_l2=l2,grad_rms=l2/math.sqrt(n),
                       weighted_grad_l2=wl2,weighted_grad_rms=wl2/math.sqrt(n),
                       present_tensors=sum(x["grad_present"] for x in rr),tensors=len(rr)))
    ww=defaultdict(list)
    for r in weights:
        ww[(r["arm"],r["step"],r["group"])].append(r)
    ws=[]
    for (arm,step,g),rr in sorted(ww.items()):
        n=sum(r["numel"] for r in rr)
        raw=math.sqrt(sum(r["raw_l2"]**2 for r in rr))
        ema=math.sqrt(sum(r["ema_l2"]**2 for r in rr))
        ws.append(dict(arm=arm,step=step,group=g,raw_rms=raw/math.sqrt(n),
                       ema_rms=ema/math.sqrt(n),ema_raw_ratio=ema/raw if raw else None))
    return dict(manifest=manifest,counts=dict(weights=len(weights),activations=len(acts),
            gradients=len(grads),optimizer=len(opt)),weights=ws,activations=act_summary,
            gradients=gr,optimizer=opt)

def run(args):
    import sys
    import torch
    sys.path.insert(0,str(Path.cwd()))
    from models.AE import AE_models
    from models.PhysMARD import physmard_manuscript, PhysMARD
    from utils.motion_process import recover_from_ric
    dev=torch.device(args.device)
    torch.set_num_threads(4)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError(out/"summary.json")
    items=json.loads(PANEL.read_text())["items"]
    with np.load(REF,allow_pickle=False) as r, np.load(SRC/"p3_conditions.npz",allow_pickle=False) as s:
        ids=list(map(str,s["motion_ids"].tolist()))
        if ids!=[str(x["motion_id"]) for x in items] or ids!=list(map(str,r["motion_ids"].tolist())):
            raise ValueError("Panel/reference/P3 ordering mismatch")
        lens=s["lengths"].astype(int)
        if not np.array_equal(lens,r["lengths"].astype(int)) or not np.array_equal(lens,[x["frames"] for x in items]):
            raise ValueError("Panel lengths mismatch")
        paths=s["contact_states"].copy()
        geometry=s["geometry"].copy()
        refs=r["normalized_motions"].astype(np.float32)
    em,es=(np.load(EVAL/f"eval_{k}.npy").astype(np.float32) for k in ("mean","std"))
    tm,ts=(np.load(DATA/f"{k}.npy").astype(np.float32) for k in ("Mean","Std"))
    refs=(refs*es+em-tm)/ts
    mean,std=(torch.as_tensor(x,device=dev) for x in (tm,ts))
    calibration=json.loads(CONFIG.read_text())["physical_calibration"]
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(AECK,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae=ae.eval().requires_grad_(False).to(dev)
    cases=[]
    with torch.no_grad():
        for i in INDICES:
            n=int(lens[i]); l=n//4
            clean=ae.encode(torch.as_tensor(refs[i:i+1,:n],device=dev)).transpose(1,2).contiguous()
            assert clean.shape==(1,l,512) and n==4*l
            g=torch.as_tensor(geometry[i:i+1],device=dev,dtype=torch.float32).reshape(1,12)
            p0=paths[i,:,:n].astype(np.int64); p1=shift(p0)
            if np.array_equal(p0,p1):
                raise ValueError(f"Fixed probe motion {ids[i]} has indistinguishable path")
            p=torch.as_tensor(np.stack([p0,p1,p0]),device=dev)
            target=torch.zeros(l,device=dev,dtype=torch.bool)
            target[torch.as_tensor(np.random.default_rng(8000+i).permutation(l)[:max(1,l//2)],device=dev)]=True
            gen=torch.Generator(device=dev).manual_seed(2026121501+i)
            noise=torch.randn((l,512),device=dev,generator=gen)
            cases.append(dict(i=i,mid=ids[i],caption=items[i]["caption"],n=n,l=l,
                              clean=clean,g=g,p=p,target=target,noise=noise))
    weights,acts,grads,opt=[],[],[],[]
    manifest=dict(arms=args.arms,milestones=MILESTONES,motion_ids=[c["mid"] for c in cases],
                  activation_t=TIMES,gradient_t=GRAD_TIMES,ema_decay=EMA_DECAY,
                  ema_initial_weight_fraction_after_3000=EMA_DECAY**3000,
                  c_pidm_counterfactual=CPIDM,optimizer_mapping={},checkpoint_paths={},
                  gradient_note="Endpoint eval-mode fixed-draw gradients, no optimizer updates. Native xstart MSE uses 50% partial mask; full-mask physics uses actual two-call DDIM and exact P3 residual. Weighted physics gradient uses historical S2-B coefficient in BOTH arms as a diagnostic; S2-A actual coefficient was zero. Only added modules and reference projections are differentiated.",
                  activation_note="Correct vs shifted vs duplicated correct in same batch; all-mask, text present. RMS magnitudes across different feature spaces are not transfer coefficients. Repeat is a same-batch numerical floor, not a population test.")
    for arm in args.arms:
        d=ROOT/"runs"/"t2m"/arm/"model"
        for step in MILESTONES:
            path=d/f"it{step:06d}.tar"
            if not path.exists():
                manifest.setdefault("missing_milestones",[]).append(str(path))
                if step==3000: raise FileNotFoundError(path)
                continue
            ck=load_checkpoint(path)
            weights.extend(weight_rows(ck["mardm"],ck["ema_mardm"],arm,step))
            if step!=3000: del ck
        manifest["checkpoint_paths"][arm]=str(path)
        model=physmard_manuscript(ae_dim=512,cond_mode="text",prediction="xstart",use_kl=False,
            contact_conditioning=True,physics_weighting="inverse_variance",physics_mask="full",
            physics_ddim_steps=0,c_pidm=0.,use_penetration=False)
        orows,status=optimizer_rows(ck,model,arm)
        opt.extend(orows);manifest["optimizer_mapping"][arm]=status
        model=model.eval().to(dev)
        for variant,key in (("raw","mardm"),("ema","ema_mardm")):
            missing,unexpected=model.load_state_dict(ck[key],strict=False)
            if unexpected or any(not k.startswith("clip_model.") for k in missing):
                raise RuntimeError(f"{arm} {variant} checkpoint mismatch: {missing}, {unexpected}")
            model.eval().requires_grad_(False)
            diffusion=model.DiffMLPs.train_diffusion
            for c in cases:
                l,n=c["l"],c["n"];g,p,clean=c["g"],c["p"],c["clean"]
                pad=torch.zeros((3,l),device=dev,dtype=torch.bool)
                with torch.no_grad():
                    text=model.encode_text([c["caption"]])
                    tokens=model.contact_tokens(g.expand(3,-1).contiguous(),p,pad)
                    cache={}; handles=attach_hooks(model,cache)
                    try:
                        hidden=model.forward(model.mask_latent.expand(3,l,-1),text.expand(3,-1),
                                             pad,contact=tokens)
                    finally:
                        for h in handles:h.remove()
                    meta=dict(arm=arm,variant=variant,motion_id=c["mid"])
                    for stage,x in [("contact_tokens",tokens[1]),("mar_hidden",hidden),*cache.items()]:
                        acts.append(dict(**meta,stage=stage,t=-1,**differences(x)))
                    # This tests how the contact signal changes the predicted x0.
                    for t in TIMES:
                        tt=torch.full((l,),t,device=dev,dtype=torch.long)
                        xt=diffusion.q_sample(clean[0],tt,noise=c["noise"])
                        pred=model.DiffMLPs.net(xt.repeat(3,1),tt.repeat(3),
                                                c=hidden.reshape(3*l,-1)).reshape(3,l,512)
                        acts.append(dict(**meta,stage="predicted_clean",t=t,**differences(pred)))
                # Endpoint gradients: do NOT update parameters or optimizer state.
                named=[(k,v) for k,v in model.named_parameters() if group(k) is not None]
                for _,v in named:v.requires_grad_(True)
                params=[v for _,v in named]
                onepad=pad[:1]
                for t in GRAD_TIMES:
                    tt=torch.full((l,),t,device=dev,dtype=torch.long)
                    xt=diffusion.q_sample(clean[0],tt,noise=c["noise"])
                    meta=dict(arm=arm,variant=variant,motion_id=c["mid"],t=t)
                    # Native fixed-draw xstart MSE on same partial target mask.
                    con=model.contact_tokens(g,p[:1],onepad)
                    x=clean.clone(); x[:,c["target"]]=model.mask_latent[0,0]
                    h=model.forward(x,text,onepad,contact=con)[0]
                    z=model.DiffMLPs.net(xt,tt,c=h)
                    loss=(z[c["target"]]-clean[0,c["target"]]).square().mean()
                    vals=torch.autograd.grad(loss,params,allow_unused=True)
                    grads.extend(grad_rows(named,vals,meta,"native_xstart",loss.detach()))
                    del vals,loss,z,h,con
                    # Independent full-mask physics path, matching actual helper.
                    con=model.contact_tokens(g,p[:1],onepad)
                    h=model.forward(model.mask_latent.expand(1,l,-1),text,onepad,contact=con)[0]
                    z=model.DiffMLPs.ddim_x0(xt,tt,h,reduced_steps=0)
                    xhat=PhysMARD.decoder_time_major(ae.decode(z[None].transpose(1,2).contiguous()))
                    joints=recover_from_ric(xhat.float()*std+mean,22)
                    residual=PhysMARD.contact_sticking_residual(joints,g.reshape(1,2,6),p[:1],
                         torch.tensor([n],device=dev),contact_calibration=calibration).mean()
                    vals=torch.autograd.grad(residual,params,allow_unused=True)
                    factor=CPIDM/(2*float(diffusion.posterior_variance[max(t,1)]))
                    grads.extend(grad_rows(named,vals,meta,"physics_R",residual.detach(),factor))
                    del vals,residual,joints,xhat,z,h,con
                for _,v in named:v.requires_grad_(False)
                print(f"{arm} {variant} {c['mid']} done",flush=True)
            write_csv(out/"weights.csv",weights)
            write_csv(out/"activations.csv",acts)
            write_csv(out/"gradients.csv",grads)
            write_csv(out/"optimizer.csv",opt)
        del ck,model
        if dev.type=="cuda":torch.cuda.empty_cache()
    result=aggregate(weights,acts,grads,opt,manifest)
    # Permit a nonfinite measured gradient to be recorded explicitly as null.
    def safe(x):
        if isinstance(x,float) and not math.isfinite(x):return None
        if isinstance(x,list):return [safe(v) for v in x]
        if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
        return x
    (out/"summary.json").write_text(json.dumps(safe(result),indent=2,allow_nan=False)+"\n")
    print("Done:",result["counts"],flush=True)

def self_test():
    import torch
    from torch import nn
    x=torch.tensor([[1.,2.],[3.,2.],[1.,2.]])
    d=differences(x)
    assert abs(d["shift_rms"]-math.sqrt(2))<1e-6 and d["repeat_rms"]==0
    a={"MARTransformer.0.contact_cross_attn.output.weight":torch.ones(2,2)}
    b={k:v*.25 for k,v in a.items()}
    rows=weight_rows(a,b,"test",500)
    assert rows[0]["ema_raw_rms_ratio"]==.25
    class Mock(nn.Module):
        def __init__(self):
            super().__init__()
            self.contact_adapter=nn.Module()
            self.contact_adapter.state_projection=nn.Linear(2,2,bias=False)
    m=Mock()
    named=list(m.named_parameters())
    loss=m.contact_adapter.state_projection(x).sum()
    gs=torch.autograd.grad(loss,[v for _,v in named])
    rr=grad_rows(named,gs,dict(arm="test",variant="raw",motion_id="m",t=0),
                 "native_xstart",loss.detach(),.5)
    assert abs(rr[0]["weighted_grad_l2"]-.5*rr[0]["grad_l2"])<1e-8
    fake={"opt_mardm":{"param_groups":[{"params":[0]}],
                      "state":{0:{"step":torch.tensor(7.),"exp_avg":torch.ones(2,2),
                                  "exp_avg_sq":torch.ones(2,2)}}}}
    oo,status=optimizer_rows(fake,m,"test")
    assert len(oo)==1 and oo[0]["step"]==7 and oo[0]["exp_avg_rms"]==1
    fake["opt_mardm"]["state"][0]["exp_avg"]=torch.ones(3,2)
    assert not optimizer_rows(fake,m,"test")[0]
    cache={}; h=m.contact_adapter.state_projection.register_forward_hook(record_hook(cache,"test"))
    m.contact_adapter.state_projection(x);h.remove()
    assert cache["test"].shape==(3,2)
    z=aggregate(rows,[],rr,oo,{})
    assert z["weights"][0]["ema_raw_ratio"]==.25
    assert z["gradients"][0]["present_tensors"]==1
    print("CPU checks passed: RMS, raw/EMA ratio, optimizer mapping, hooks, gradients and aggregation.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",default="/tmp/physmard_contact_path_probe")
    ap.add_argument("--arms",nargs="+",choices=["S2-A","S2-B"],default=["S2-A","S2-B"])
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    self_test() if args.self_test else run(args)

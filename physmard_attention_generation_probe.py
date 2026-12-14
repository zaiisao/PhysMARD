#!/usr/bin/env python3
"""Full-generation continuation of physmard_attention_probe.py.
Frozen S2-A/B raw/EMA; native vs local vs displaced attention.
Run from repo root. No training, checkpoint writes, posterior refitting or new sampler.
"""
import argparse, csv, json, math, random, sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
import numpy as np
import torch

INDICES=(179,10,222,20,92,238,7,72)
MODES=("native","local","displaced")
PLANS=("natural","shifted","stick","slide","air")
SEEDS=(2026121501,2026121502)
OUTER=18
CFG=4.5
FPS=20.

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def make_plans(natural):
    """Same time and left-foot landmark for stick/slide/air. Right foot unchanged.
    Edits aligned to AE token boundaries; all contrasts use one common interior.
    """
    n=natural.shape[-1];l=n//4
    assert n==4*l and l>=4
    width=max(1,min(6,l//4))
    start=4*((l-width)//2);end=start+4*width
    shift=np.roll(natural,4*max(1,l//2),axis=-1)
    plans=[natural.copy(),shift.copy()]
    for state in (1,2,0):
        x=natural.copy();x[0,start:end]=state;plans.append(x)
    trim=2 if end-start>=8 else 1
    return np.stack(plans), (start,end), (start+trim,end-trim)

def masks_for_batch(key_padding,l,heads,mode,allowed_mask):
    """[B*heads,L,2L] PyTorch boolean mask, True = forbidden.
    Displace each valid sequence by its own half-length, NOT padded length.
    Padded queries can attend first valid pair so no all-masked softmax rows.
    """
    b=key_padding.shape[0];device=key_padding.device
    assert key_padding.shape==(b,2*l)
    lens=(~key_padding).sum(1)//2
    result=torch.ones((b,l,2*l),dtype=torch.bool,device=device)
    for i,n0 in enumerate(lens.tolist()):
        n=int(n0)
        if n<1:raise ValueError("Empty contact sequence")
        expected=torch.arange(2*l,device=device)>=2*n
        if not torch.equal(key_padding[i],expected):
            raise ValueError("Expected contiguous time-interleaved contact padding")
        result[i,:n,:2*n]=~allowed_mask(n,mode,device)
        result[i,n:,:2]=False
    return result.repeat_interleave(heads,dim=0)

@contextmanager
def attention_mode(model,mode,allowed_mask):
    """Only the contact cross-attention receives a mask; geometry stays native."""
    if mode=="native":
        yield
        return
    modules=[b.contact_cross_attn for b in model.MARTransformer]
    originals=[]
    def forward(self,query,keys,key_padding_mask=None):
        b,l,_=query.shape
        if key_padding_mask is None:
            key_padding_mask=torch.zeros((b,2*l),dtype=torch.bool,device=query.device)
        mask=masks_for_batch(key_padding_mask,l,self.attention.num_heads,mode,allowed_mask)
        q=self.norm(query)
        attended=self.attention(q,keys,keys,key_padding_mask=key_padding_mask,
                                attn_mask=mask,need_weights=False)[0]
        return query+self.output(attended)
    try:
        for mod in modules:
            originals.append((mod,mod.forward))
            mod.forward=MethodType(forward,mod)
        yield
    finally:
        for mod,old in originals:mod.forward=old

def mean(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")

def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))

def metrics(joints,points,natural,interval,interior):
    """World joints [T,22,3], support points [2,T,3,3].
    All generated plans scored against FIXED natural masks and FIXED
    intervention interval, not endogenous contact labels.
    """
    n=len(joints);a,b=interior;start,end=interval
    root=joints[:,0];rv=np.diff(root[:,[0,2]],axis=0)
    # Fixed natural-path support landmark, same state on persistent transitions.
    idx=np.where(natural>=5,2,1)
    selected=points[np.arange(2)[:,None],np.arange(n)[None,:],idx]
    v=np.linalg.norm(np.diff(selected[...,[0,2]],axis=1),axis=-1)*FPS
    persistent=np.isin(natural[:,1:],(1,3,5))&(natural[:,1:]==natural[:,:-1])
    contact=natural!=0
    # Intervention is always scored on the left ball, even in the air condition.
    ball=points[0,:,1,:]
    speed=np.linalg.norm(np.diff(ball[:,[0,2]],axis=0),axis=-1)*FPS
    ft=joints[:,[7,10,8,11],1]
    near=(np.abs(points[:,:,1,1])<=.01)
    ball_v=np.linalg.norm(np.diff(points[:,:,1,:][...,[0,2]],axis=1),axis=-1)*FPS
    swing=(natural[:,:-1]==0)&(natural[:,1:]==0)
    pose=joints[:,1:]-root[:,None]
    outside=np.ones(n,dtype=bool);outside[start:end]=False
    return dict(
        fixed_stick_speed_mps=mean(v[persistent]),
        fixed_contact_height_abs_m=mean(np.abs(selected[...,1][contact])),
        fixed_air_height_m=mean(selected[...,1][natural==0]),
        fixed_air_speed_mps=mean(ball_v[swing]),
        interval_left_ball_speed_mps=mean(speed[a:b-1]),
        interval_left_ball_height_m=mean(ball[a:b,1]),
        interval_left_ball_abs_height_m=mean(np.abs(ball[a:b,1])),
        interval_left_ball_displacement_m=float(np.linalg.norm(ball[b-1,[0,2]]-ball[a,[0,2]])),
        interval_left_clearance_m=mean(np.minimum(joints[a:b,7,1],joints[a:b,10,1])),
        outside_left_ball_speed_mps=mean(speed[outside[:-1]&outside[1:]]),
        root_path_m=float(np.linalg.norm(rv,axis=-1).sum()),
        root_vertical_range_m=float(np.ptp(root[:,1])),
        pose_rms_m=rms(pose),
        pose_temporal_rms_m=rms(pose-pose.mean(0,keepdims=True)),
        near_floor_speed_mps=mean(ball_v[near[:,:-1]&near[:,1:]]),
        near_floor_fraction=float(near.mean()),
        joint_penetration_gt1mm=float(np.mean(ft<-.001)),
        joint_penetration_max_m=float(np.maximum(-ft,0).max()),
        airborne_fraction=float(np.mean(np.stack([np.minimum(ft[:,0],ft[:,1]),
                        np.minimum(ft[:,2],ft[:,3])],axis=1)>=.05)),
        n_fixed_stick=int(persistent.sum()))

def response(j0,j1,p0,p1,interval,interior):
    a,b=interior;start,end=interval
    outside=np.ones(len(j0),dtype=bool);outside[start:end]=False
    # Root-relative differences avoid mistaking accumulated root drift for
    # local contact response. World support differences are reported separately.
    r0=j0[:,0];r1=j1[:,0]
    rel0=p0-r0[None,:,None,:];rel1=p1-r1[None,:,None,:]
    return dict(world_joint_response_rms_m=rms(j1-j0),
        root_response_rms_m=rms(r1-r0),
        left_ball_inside_world_response_rms_m=rms((p1-p0)[0,a:b,1]),
        left_ball_inside_relative_response_rms_m=rms((rel1-rel0)[0,a:b,1]),
        left_ball_outside_relative_response_rms_m=rms((rel1-rel0)[0,outside,1]),
        right_ball_inside_relative_response_rms_m=rms((rel1-rel0)[1,a:b,1]))

def write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(rows,contrasts,cluster_ci):
    """Paired differences across modes/plans; equal motion weighting, seed averaged."""
    result={"cells":[],"plan_contrasts":[],"mode_contrasts":[]}
    meta=("arm","variant","mode","plan","motion_id","panel_index","seed","category")
    keys=[k for k in rows[0] if k not in meta]
    def stats(rr,ks):
        by=defaultdict(list)
        for r in rr:by[r["motion_id"]].append(r)
        return {k:cluster_ci([mean([r[k] for r in grp]) for grp in by.values()]) for k in ks}
    arms=sorted({r["arm"] for r in rows})
    for arm in arms:
        for var in ("raw","ema"):
            for mode in MODES:
                for plan in PLANS:
                    rr=[r for r in rows if (r["arm"],r["variant"],r["mode"],r["plan"])==(arm,var,mode,plan)]
                    if rr:result["cells"].append(dict(arm=arm,variant=var,mode=mode,plan=plan,
                                                       metrics=stats(rr,keys)))
                for name in ("shifted_minus_natural","slide_minus_stick","air_minus_stick"):
                    rr=[r for r in contrasts if (r["arm"],r["variant"],r["mode"],r["contrast"])==(arm,var,mode,name)]
                    if rr:
                        ks=[k for k in rr[0] if k.startswith(("delta_","response_"))]
                        result["plan_contrasts"].append(dict(arm=arm,variant=var,mode=mode,contrast=name,
                                                             metrics=stats(rr,ks)))
            # Pair natural (and each other supplied plan) across modes.
            for high,low in (("local","native"),("local","displaced")):
                for plan in PLANS:
                    rr=[r for r in rows if r["arm"]==arm and r["variant"]==var and r["plan"]==plan]
                    lo={(r["motion_id"],r["seed"]):r for r in rr if r["mode"]==low}
                    dif=[dict(motion_id=r["motion_id"],**{k:r[k]-lo[(r["motion_id"],r["seed"])][k] for k in keys})
                         for r in rr if r["mode"]==high and (r["motion_id"],r["seed"]) in lo]
                    if dif:result["mode_contrasts"].append(dict(arm=arm,variant=var,contrast=high+"_minus_"+low,
                                                                  plan=plan,metrics=stats(dif,keys)))
                # Crucial difference-in-differences: does aligned attention improve
                # the directional effect of changing contact state, over controls?
                for name in ("shifted_minus_natural","slide_minus_stick","air_minus_stick"):
                    rr=[r for r in contrasts if r["arm"]==arm and r["variant"]==var and r["contrast"]==name]
                    if not rr:continue
                    ks=[k for k in rr[0] if k.startswith(("delta_","response_"))]
                    lo={(r["motion_id"],r["seed"]):r for r in rr if r["mode"]==low}
                    dif=[dict(motion_id=r["motion_id"],**{k:r[k]-lo[(r["motion_id"],r["seed"])][k] for k in ks})
                         for r in rr if r["mode"]==high and (r["motion_id"],r["seed"]) in lo]
                    if dif:result["mode_contrasts"].append(dict(arm=arm,variant=var,contrast=high+"_minus_"+low,
                                                  plan_contrast=name,metrics=stats(dif,ks)))
    return result

@torch.no_grad()
def semantic_scores(arrays,items,lengths,eval_mean,eval_std,dev,batch_size):
    """Use exact historical evaluator, only paired CLIP/distance (no tiny-panel FID)."""
    from models.foot_contact.training.evaluate_scheme2_pilot import get_eval_tokens
    from utils.glove import GloVe
    from utils.evaluators import Evaluators
    wrapper=Evaluators("t2m",dev);vectorizer=GloVe("./glove","our_vab")
    output=[]
    for start in range(0,len(arrays),batch_size):
        ix=list(range(start,min(start+batch_size,len(arrays))))
        words,poss,lens=zip(*(get_eval_tokens(items[i],vectorizer) for i in ix))
        order=np.argsort(-np.asarray(lens),kind="stable");inverse=np.argsort(order)
        data=np.stack([arrays[i] for i in ix])
        data=(data-eval_mean[None,None])/eval_std[None,None]
        (et,em),(ct,cm)=wrapper.get_co_embeddings(
            torch.as_tensor(np.stack(words)[order],device=dev),
            torch.as_tensor(np.stack(poss)[order],device=dev),
            torch.tensor(np.asarray(lens)[order],dtype=torch.long),
            [items[ix[i]]["caption"] for i in order],
            torch.as_tensor(data[order],dtype=torch.float32,device=dev),
            torch.as_tensor(np.asarray(lengths)[ix][order],dtype=torch.long,device=dev))
        clip=(ct*cm).sum(-1)[inverse].cpu().numpy()
        dist=(et-em).norm(dim=-1)[inverse].cpu().numpy()
        output.extend(zip(clip.tolist(),dist.tolist()))
    return output

@torch.no_grad()
def run(args):
    sys.path.insert(0,str(Path.cwd()))
    import physmard_dropout_probe as d
    from physmard_attention_probe import allowed_mask
    from models.AE import AE_models
    from models.PhysMARD import physmard_manuscript,PhysMARD
    from models.foot_contact.source.model import support_point_positions
    from utils.motion_process import recover_from_ric
    dev=torch.device(args.device)
    if dev.type=="cuda":torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():raise FileExistsError(out/"summary.json")
    panel=json.loads(d.PANEL.read_text())["items"]
    with np.load(d.SRC/"p3_conditions.npz",allow_pickle=False) as s:
        ids=list(map(str,s["motion_ids"].tolist()));lens=s["lengths"].astype(int)
        if ids!=[str(x["motion_id"]) for x in panel] or not np.array_equal(lens,[x["frames"] for x in panel]):
            raise ValueError("Panel/P3 ordering mismatch")
        states=s["contact_states"].copy();geom=s["geometry"].astype(np.float32)
    cases=[]
    for i in INDICES:
        n=int(lens[i]);plans,interval,interior=make_plans(states[i,:,:n].astype(np.int64))
        cases.append(dict(i=i,mid=ids[i],n=n,plans=plans,g=geom[i].reshape(12),
                          interval=interval,interior=interior,item=panel[i]))
    maxn=max(c["n"] for c in cases)
    tm,ts=(np.load(d.DATA/f"{k}.npy").astype(np.float32) for k in ("Mean","Std"))
    em,es=(np.load(d.EVAL/f"eval_{k}.npy").astype(np.float32) for k in ("mean","std"))
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(d.AECK,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae=ae.eval().requires_grad_(False).to(dev)
    rows=[];motions=[];worlds=[];supports=[];samplers={}
    for arm in args.arms:
        path=d.ROOT/"runs"/"t2m"/arm/"model"/"it003000.tar"
        ck=torch.load(str(path),map_location="cpu",weights_only=False,mmap=True)
        model=physmard_manuscript(ae_dim=512,cond_mode="text",prediction="xstart",use_kl=False,
            contact_conditioning=True,physics_weighting="inverse_variance",physics_mask="full",
            physics_ddim_steps=0,c_pidm=0.,use_penetration=False).eval().to(dev)
        samplers[arm]=dict(checkpoint=str(path),inner_steps=int(model.DiffMLPs.gen_diffusion.num_timesteps),
                           inner="native p_sample_loop (DDPM)",outer=OUTER,cfg=CFG)
        for variant,key in (("raw","mardm"),("ema","ema_mardm")):
            missing,unexpected=model.load_state_dict(ck[key],strict=False)
            if unexpected or any(not k.startswith("clip_model.") for k in missing):
                raise RuntimeError(f"Checkpoint mismatch: {missing} {unexpected}")
            model.eval().requires_grad_(False)
            for mode in MODES:
                with attention_mode(model,mode,allowed_mask):
                    for seed in SEEDS[:args.seeds]:
                        for start in range(0,len(cases),args.batch_size):
                            group=cases[start:start+args.batch_size]
                            nmax=max(c["n"] for c in group)
                            lengths=torch.tensor([c["n"]//4 for c in group],device=dev)
                            g=torch.as_tensor(np.stack([c["g"] for c in group]),device=dev)
                            captions=[c["item"]["caption"] for c in group]
                            for pi,plan in enumerate(PLANS):
                                paths=np.zeros((len(group),2,nmax),dtype=np.int64)
                                for k,c in enumerate(group):paths[k,:,:c["n"]]=c["plans"][pi]
                                # Reset CPU and CUDA RNG before every paired generation.
                                # Same batch composition and shape across all plans/modes.
                                seed_all(seed+start)
                                z=model.generate(captions,lengths,timesteps=OUTER,cond_scale=CFG,
                                      temperature=1.,hard_pseudo_reorder=False,geometry=g,
                                      contact_states=torch.as_tensor(paths,device=dev))
                                x=PhysMARD.decoder_time_major(ae.decode(z)).float().cpu().numpy()
                                for k,c in enumerate(group):
                                    n=c["n"]
                                    physical=x[k,:n]*ts+tm
                                    j=recover_from_ric(torch.as_tensor(physical,device=dev)[None],22)[0]
                                    pp=support_point_positions(j[:,[7,8]].transpose(0,1),
                                            j[:,[10,11]].transpose(0,1),g[k].reshape(2,6))
                                    j=j.cpu().numpy();pp=pp.cpu().numpy()
                                    if not np.isfinite(j).all() or not np.isfinite(pp).all():
                                        raise FloatingPointError(f"Nonfinite generation: {arm} {variant} {mode} {c['mid']}")
                                    row=dict(arm=arm,variant=variant,mode=mode,plan=plan,
                                             motion_id=c["mid"],panel_index=c["i"],seed=seed,
                                             category=c["item"]["category"])
                                    row.update(metrics(j,pp,c["plans"][0],c["interval"],c["interior"]))
                                    rows.append(row)
                                    # Preserve actual generated physical arrays for independent analysis.
                                    motions.append(np.pad(physical,((0,maxn-n),(0,0))).astype(np.float32))
                                    worlds.append(j.astype(np.float32));supports.append(pp.astype(np.float32))
                    print(arm,variant,mode,"complete",flush=True)
            # Intermediate CSV contains physical results even if semantic scoring fails.
            write_csv(out/"per_case.csv",rows)
        del model,ck
        if dev.type=="cuda":torch.cuda.empty_cache()
    del ae
    if dev.type=="cuda":torch.cuda.empty_cache()
    # Preserve arrays BEFORE evaluator construction, allowing recovery if evaluator fails.
    packed=np.stack(motions)
    np.savez_compressed(out/"generated_motions.npz",generated_physical=packed,
        arm=np.asarray([r["arm"] for r in rows]),variant=np.asarray([r["variant"] for r in rows]),
        mode=np.asarray([r["mode"] for r in rows]),plan=np.asarray([r["plan"] for r in rows]),
        panel_index=np.asarray([r["panel_index"] for r in rows]),
        seed=np.asarray([r["seed"] for r in rows]),lengths=np.asarray([lens[r["panel_index"]] for r in rows]),
        motion_ids=np.asarray([r["motion_id"] for r in rows]),case_indices=np.asarray(INDICES),
        case_geometry=np.stack([c["g"] for c in cases]),
        case_plans=np.stack([np.pad(c["plans"],((0,0),(0,0),(0,maxn-c["n"]))) for c in cases]),
        case_intervals=np.asarray([c["interval"] for c in cases]),
        case_interiors=np.asarray([c["interior"] for c in cases]),plan_names=np.asarray(PLANS))
    scores=semantic_scores(packed,[panel[r["panel_index"]] for r in rows],
                           [lens[r["panel_index"]] for r in rows],em,es,dev,32)
    for r,(clip,dist) in zip(rows,scores):r.update(clip_alignment=clip,matching_distance=dist)
    lookup={(r["arm"],r["variant"],r["mode"],r["panel_index"],r["seed"],r["plan"]):i
            for i,r in enumerate(rows)}
    casemap={c["i"]:c for c in cases}
    fields=[k for k in rows[0] if k not in ("arm","variant","mode","plan","motion_id","panel_index","seed","category")]
    contrasts=[]
    for k,hi in lookup.items():
        arm,var,mode,i,seed,plan=k
        for high,low in (("shifted","natural"),("slide","stick"),("air","stick")):
            if plan!=high:continue
            lo=lookup[(arm,var,mode,i,seed,low)]
            c=casemap[i]
            r=dict(arm=arm,variant=var,mode=mode,motion_id=ids[i],panel_index=i,seed=seed,
                   contrast=high+"_minus_"+low)
            r.update({"delta_"+f:rows[hi][f]-rows[lo][f] for f in fields})
            r.update({"response_"+f:v for f,v in response(worlds[lo],worlds[hi],supports[lo],supports[hi],
                                                            c["interval"],c["interior"]).items()})
            contrasts.append(r)
    write_csv(out/"per_case.csv",rows);write_csv(out/"paired_contrasts.csv",contrasts)
    s=summarize(rows,contrasts,d.cluster_ci)
    s["manifest"]=dict(indices=INDICES,plans=PLANS,modes=MODES,seeds=SEEDS[:args.seeds],
        samplers=samplers,batch_size=args.batch_size,n_generated=len(rows),n_plan_contrasts=len(contrasts),
        local_window="same latent position +/-1, both feet; displaced window circularly shifted per valid length",
        reference="saved P3 plans and anatomy; no recorded motion fed to generator",
        direction="slide_minus_stick interval speed >0 and air_minus_stick interval clearance >0 are desired; compare aligned minus native/displaced. All plan-conditioned measures are proxies; independent movement/semantic guardrails retained.",
        intervals={str(c["i"]):dict(edit=c["interval"],score=c["interior"]) for c in cases})
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print("Done:",len(rows),"generations,",len(contrasts),"paired contrasts.",flush=True)

def self_test():
    # Same mask formula as the previously executed attention probe.
    def allowed(l,mode,device):
        q=torch.arange(l,device=device)[:,None];k=torch.arange(2*l,device=device)[None,:]//2
        a=(q-k).abs()<=1
        return torch.roll(a,2*max(1,l//2),dims=-1) if mode=="displaced" else a
    torch.manual_seed(10)
    mha=torch.nn.MultiheadAttention(12,3,batch_first=True,dropout=0.).eval()
    q=torch.randn(2,5,12);k=torch.randn(2,10,12)
    pad=torch.tensor([[False]*10,[False]*6+[True]*4])
    for mode in ("local","displaced"):
        mask=masks_for_batch(pad,5,3,mode,allowed)
        y=mha(q,k,k,key_padding_mask=pad,attn_mask=mask,need_weights=False)[0]
        assert torch.isfinite(y).all()
        for i,n in enumerate((5,3)):
            z=mha(q[i:i+1,:n],k[i:i+1,:2*n],k[i:i+1,:2*n],
                  attn_mask=~allowed(n,mode,q.device),need_weights=False)[0]
            assert torch.allclose(y[i,:n],z[0],atol=1e-6)
    class Cross(torch.nn.Module):
        def __init__(self):
            super().__init__();self.norm=torch.nn.LayerNorm(12);self.attention=mha
            self.output=torch.nn.Linear(12,12)
        def forward(self,q,k,pad=None):
            x=self.norm(q)
            return q+self.output(self.attention(x,k,k,key_padding_mask=pad,need_weights=False)[0])
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__();self.contact_cross_attn=Cross()
    class Mock(torch.nn.Module):
        def __init__(self):
            super().__init__();self.MARTransformer=torch.nn.ModuleList([Block()])
    model=Mock().eval();ca=model.MARTransformer[0].contact_cross_attn
    base=ca(q,k,pad)
    with attention_mode(model,"local",allowed):
        assert not torch.allclose(ca(q,k,pad),base)
    assert torch.equal(ca(q,k,pad),base)
    natural=np.tile(np.arange(32)%7,(2,1))
    plans,interval,interior=make_plans(natural)
    a,b=interval
    assert np.array_equal(plans[2:,1],np.tile(natural[1],(3,1)))
    assert np.all(plans[2,0,a:b]==1) and np.all(plans[3,0,a:b]==2) and np.all(plans[4,0,a:b]==0)
    assert np.array_equal(np.sort(plans[0],axis=-1),np.sort(plans[1],axis=-1))
    j=np.zeros((32,22,3));pp=np.zeros((2,32,3,3));fixed=np.ones((2,32),dtype=int)
    assert metrics(j,pp,fixed,interval,interior)["fixed_stick_speed_mps"]==0
    p2=pp.copy();p2[0,a:b,1,1]=.1
    assert abs(metrics(j,p2,fixed,interval,interior)["interval_left_ball_height_m"]-.1)<1e-12
    assert response(j,j,pp,p2,interval,interior)["left_ball_inside_world_response_rms_m"]>0
    assert response(j,j,pp,p2,interval,interior)["left_ball_outside_relative_response_rms_m"]==0
    print("CPU checks passed: padded local/displaced masks vs sliced MHA, patch restoration, matched plans, physical metrics and locality.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",default="/tmp/physmard_attention_generation_probe")
    ap.add_argument("--arms",nargs="+",choices=["S2-A","S2-B"],default=["S2-A","S2-B"])
    ap.add_argument("--seeds",type=int,choices=[1,2],default=2)
    ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    self_test() if args.self_test else run(args)

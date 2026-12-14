#!/usr/bin/env python3
"""Frozen Scheme 2 contact-utilization probe. Run from the reconciliation repo.
No training, optimizer, regeneration, contact-posterior inference or weight writes.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204")
SRC = ROOT / "evaluation_teacher_conditioned_dev256_v3"
REF = Path("/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz")
PANEL = Path("private/experiments/recovery_closeout_20261203/dev_panel_256.json")
AECK = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
DATA = Path("/disk4/jaehoon/HumanML3D")
EVAL = Path("utils/eval_mean_std/t2m")
CONTEXTS = ("A_text_partial", "B_null_partial", "C_text_all", "D_null_all")
TIMES = (0, 9, 24, 40)
SEEDS = (2026121501, 2026121502)
METRICS = ("latent_mse", "joint_mse", "root_vel_mse", "relative_vel_mse",
           "support_vel_mse", "stick_speed", "support_height_mse")

def shifted_path(path):
    """Whole-token circular shift; preserves state counts, not temporal alignment."""
    path = np.asarray(path)
    l = path.shape[-1] // 4
    return np.roll(path, 4 * max(1, l // 2), axis=-1)

def choose_indices(items, lengths, n=16):
    rng = np.random.default_rng(20261215)
    groups = {}
    for i, item in enumerate(items):
        if lengths[i] >= 16 and lengths[i] % 4 == 0:
            groups.setdefault(item["category"], []).append(i)
    for group in groups.values():
        rng.shuffle(group)
    chosen, seen = [], set()
    while len(chosen) < n and any(groups.values()):
        for cat in sorted(groups):
            while groups[cat]:
                i = groups[cat].pop()
                mid = items[i]["motion_id"]
                if mid not in seen:
                    seen.add(mid)
                    chosen.append(i)
                    break
            if len(chosen) == n:
                break
    if len(chosen) < n:
        raise ValueError("Insufficient unique validation motions")
    return chosen

def cluster_ci(values, draws=5000):
    """Input: one scalar per unique source motion, already averaged over seeds."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(91426)
    boot = v[rng.integers(len(v), size=(draws, len(v)))].mean(axis=1)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "ci95": np.quantile(boot, [.025, .975]).tolist()}

def finite_mean(xs):
    xs = np.asarray(xs, dtype=float)
    xs = xs[np.isfinite(xs)]
    return float(xs.mean()) if len(xs) else float("nan")

def summarize(rows):
    # All outcomes are paired: wrong-minus-correct within same checkpoint,
    # motion, seed, mask, t, and actual noisy latent. Positive error gap is good.
    keys = ("latent_response_rms", "hidden_response_rms", "text_response_rms", "contact_to_text_response_ratio") + tuple("gap_"+m for m in METRICS)
    out = {"cells": [], "interactions": []}
    for model in sorted({r["model"] for r in rows}):
        for t in TIMES:
            rr = [r for r in rows if r["model"] == model and r["t"] == t and r["plan_distinct"]]
            for c in CONTEXTS:
                cell = [r for r in rr if r["context"] == c]
                ids = sorted({r["motion_id"] for r in cell})
                stats = {k: cluster_ci([finite_mean([r[k] for r in cell if r["motion_id"] == m]) for m in ids])
                         for k in keys}
                out["cells"].append({"model":model, "t":t, "context":c, "metrics":stats})
            # Direct paired differences in the *benefit* of correct contact.
            # B-A and D-C isolate text removal; C-A and D-B isolate MAR masking.
            lookup = {(r["motion_id"],r["seed"],r["context"]):r for r in rr}
            pairs = [(CONTEXTS[1],CONTEXTS[0]),(CONTEXTS[3],CONTEXTS[2]),
                     (CONTEXTS[2],CONTEXTS[0]),(CONTEXTS[3],CONTEXTS[1]),
                     (CONTEXTS[3],CONTEXTS[0])]
            for high,low in pairs:
                diffs = {}
                for m,s,c in lookup:
                    if c != high or (m,s,low) not in lookup:
                        continue
                    a,b = lookup[m,s,high],lookup[m,s,low]
                    diffs.setdefault(m,[]).append({k:a[k]-b[k] for k in keys})
                stats = {k:cluster_ci([finite_mean([d[k] for d in ds]) for ds in diffs.values()])
                         for k in keys}
                out["interactions"].append({"model":model,"t":t,"contrast":high+" minus "+low,"metrics":stats})
    return out

def decode_world(ae, z, mean, std, recover, support, geometry):
    """z: [B,L,512]; returns joints [B,T,22,3], points [B,2,T,3,3]."""
    import torch
    x = ae.decode(z.transpose(1,2).contiguous())
    if x.shape[-1] != 67:
        x = x.transpose(1,2)
    joints = recover(x.float()*std+mean, 22)
    b,t = joints.shape[:2]
    ankle = joints[:,:,[7,8],:].permute(0,2,1,3).reshape(2*b,t,3)
    toe = joints[:,:,[10,11],:].permute(0,2,1,3).reshape(2*b,t,3)
    pts = support(ankle,toe,geometry.expand(b,-1).reshape(2*b,6)).reshape(b,2,t,3,3)
    return joints, pts

def score_world(joints, pts, ref_joints, ref_pts, states, target):
    """All conditions scored on the SAME selected frames/transitions and original path.
    World velocity = root velocity + heading-aligned relative velocity.
    """
    import torch
    b,_,t,_,_ = pts.shape
    frame = target.repeat_interleave(4)
    trans = frame[1:] & frame[:-1]
    lm = torch.where(states >= 5, 2, 1).long()
    idx = lm[None,:,:,None,None].expand(b,2,t,1,3)
    p = pts.gather(3,idx).squeeze(3)
    rp = ref_pts.gather(3,idx[:1]).squeeze(3)
    stick = ((states==1)|(states==3)|(states==5))
    valid = stick[:,1:] & (states[:,1:]==states[:,:-1]) & trans[None,:]
    heights = stick & frame[None,:]
    root = joints[:,:,0][:,:,[0,2]]
    rroot = ref_joints[:,:,0][:,:,[0,2]]
    rv = torch.diff(root,dim=1)*20
    rrv = torch.diff(rroot,dim=1)*20
    v = torch.diff(p[...,[0,2]],dim=2)*20
    refv = torch.diff(rp[...,[0,2]],dim=2)*20
    u = v-rv[:,None]
    refu = refv-rrv[:,None]
    def masked_mean(x,mask):
        if not mask.any():
            return torch.full((b,),float("nan"),device=x.device)
        return x[:,mask].mean(dim=1)
    return {
        "joint_mse":(joints[:,frame]-ref_joints[:,frame]).square().sum(-1).mean((1,2)),
        "root_vel_mse":masked_mean((rv-rrv).square().sum(-1),trans),
        "relative_vel_mse":masked_mean((u-refu).square().sum(-1),valid),
        "support_vel_mse":masked_mean((v-refv).square().sum(-1),valid),
        "stick_speed":masked_mean(v.norm(dim=-1),valid),
        "support_height_mse":masked_mean((p[...,1]-rp[...,1]).square(),heights),
    }, int(valid.sum())

def run(args):
    import sys
    import torch
    sys.path.insert(0,str(Path.cwd()))
    from models.AE import AE_models
    from models.PhysMARD import physmard_manuscript
    from models.foot_contact.source.model import support_point_positions
    from utils.motion_process import recover_from_ric

    dev = torch.device(args.device)
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    items = json.loads(Path(args.panel).read_text())["items"]
    with np.load(args.references,allow_pickle=False) as r, np.load(args.conditions,allow_pickle=False) as s:
        ids = list(map(str,s["motion_ids"].tolist()))
        ref_ids = list(map(str,r["motion_ids"].tolist()))
        expected = [str(x["motion_id"]) for x in items]
        if ids != expected or ref_ids != expected:
            raise ValueError("Reference/condition/panel ordering differs; do not join on repeated motion IDs.")
        lengths = s["lengths"].astype(int)
        if not np.array_equal(lengths,[int(x["frames"]) for x in items]):
            raise ValueError("Condition lengths differ from original panel")
        if not np.array_equal(lengths,r["lengths"].astype(int)):
            raise ValueError("Reference lengths differ from original panel")
        states = s["contact_states"].copy()
        geom = s["geometry"].copy()
        refs = r["normalized_motions"].astype(np.float32)
    em,es = (np.load(EVAL/f"eval_{k}.npy").astype(np.float32) for k in ("mean","std"))
    tm,ts = (np.load(DATA/f"{k}.npy").astype(np.float32) for k in ("Mean","Std"))
    refs = (refs*es+em-tm)/ts
    mean,std = (torch.as_tensor(x,device=dev) for x in (tm,ts))
    indices = choose_indices(items,lengths,args.motions)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(AECK,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae = ae.eval().requires_grad_(False).to(dev)
    rows = []
    output_csv = out/"per_case.csv"
    if output_csv.exists():
        raise FileExistsError(f"Output already exists: {output_csv}")
    manifest = {"models":args.models,"indices":indices,"motion_ids":[ids[i] for i in indices],
        "seeds":SEEDS,"timesteps":TIMES,"panel":str(args.panel),"references":str(args.references),
        "conditions":str(args.conditions),"checkpoint_paths":{},"primary":"correct-vs-token-shifted P3 plan",
        "decode":"same common target tokens replaced; all other tokens are reference clean in all contexts",
        "mask":"fixed 50% MAR partial or full; force_mask=True null text; fixed geometry",
        "notes":"No training; q-noised conditional completions, not free MAR generation."}
    for name in args.models:
        ckpath = ROOT/"runs"/"t2m"/name/"model"/"it003000.tar"
        manifest["checkpoint_paths"][name] = str(ckpath)
        ck = torch.load(str(ckpath),map_location="cpu",weights_only=False,mmap=True)
        model = physmard_manuscript(ae_dim=512,cond_mode="text",prediction="xstart",use_kl=False,
             contact_conditioning=True,physics_weighting="inverse_variance",physics_mask="full",
             physics_ddim_steps=0,c_pidm=0.0,use_penetration=False)
        missing,unexpected = model.load_state_dict(ck["ema_mardm"],strict=False)
        if unexpected or any(not k.startswith("clip_model.") for k in missing):
            raise RuntimeError(f"Checkpoint mismatch: {missing}, {unexpected}")
        del ck
        model = model.eval().requires_grad_(False).to(dev)
        diffusion = model.DiffMLPs.train_diffusion
        if diffusion.num_timesteps <= max(TIMES):
            raise ValueError("Unexpected diffusion schedule")
        with torch.inference_mode():
            text = model.encode_text([items[i]["caption"] for i in indices])
            for j,i in enumerate(indices):
                n = int(lengths[i]); l=n//4
                clean=ae.encode(torch.as_tensor(refs[i:i+1,:n],device=dev)).transpose(1,2).contiguous()
                if clean.shape!=(1,l,512):
                    raise ValueError(f"AE layout mismatch {clean.shape}")
                g=torch.as_tensor(geom[i:i+1],device=dev,dtype=torch.float32).reshape(1,12)
                p0=states[i,:,:n].astype(np.int64)
                p1=shifted_path(p0)
                s0=torch.as_tensor(p0,device=dev)
                paths=torch.as_tensor(np.stack([p0,p1]),device=dev)
                pad=torch.zeros((2,l),device=dev,dtype=torch.bool)
                tokens=model.contact_tokens(g.expand(2,-1).contiguous(),paths,pad)
                token_rms=float((tokens[1][0]-tokens[1][1]).square().mean().sqrt())
                distinct=bool(token_rms>1e-8)
                # Use the identical reference and common selected tokens in both
                # partial and full MAR contexts. Full context has no visible tokens.
                rng=np.random.default_rng(8000+i)
                target=torch.zeros(l,device=dev,dtype=torch.bool)
                target[torch.as_tensor(rng.permutation(l)[:max(1,l//2)],device=dev)]=True
                inputs=clean.expand(2,-1,-1).clone()
                inputs[:,target]=model.mask_latent[0,0]
                full=model.mask_latent.expand(2,l,-1)
                h=[]
                for c in CONTEXTS:
                    x=full if c in CONTEXTS[2:] else inputs
                    h.append(model.forward(x,text[j:j+1].expand(2,-1),pad,
                                           force_mask=c in (CONTEXTS[1],CONTEXTS[3]),
                                           contact=tokens))
                hidden=torch.cat(h,dim=0) # [8,L,H], order: context, then correct/shifted
                if hidden.shape[:2]!=(8,l):
                    raise ValueError(f"MAR layout mismatch {hidden.shape}")
                ref_j,ref_p=decode_world(ae,clean,mean,std,recover_from_ric,support_point_positions,g)
                for seed in SEEDS:
                    gen=torch.Generator(device=dev).manual_seed(seed+i)
                    noise=torch.randn((l,512),device=dev,generator=gen)
                    for t in TIMES:
                        tt=torch.full((l,),t,device=dev,dtype=torch.long)
                        xt=diffusion.q_sample(clean[0],tt,noise=noise)
                        pred=model.DiffMLPs.net(xt.repeat(8,1),tt.repeat(8),
                                                c=hidden.reshape(8*l,-1)).reshape(8,l,512)
                        latent_mse=(pred[:,target]-clean[:,target]).square().mean((1,2))
                        # Common hybrid decode avoids changing the scored subset
                        # or diluting all-mask responses with more edited tokens.
                        hybrid=clean.expand(8,-1,-1).clone()
                        hybrid[:,target]=pred[:,target]
                        jj,pp=decode_world(ae,hybrid,mean,std,recover_from_ric,support_point_positions,g)
                        scores,nstick=score_world(jj,pp,ref_j,ref_p,s0,target)
                        scores["latent_mse"]=latent_mse
                        for ci,c in enumerate(CONTEXTS):
                            a,b=2*ci,2*ci+1
                            text_base=0 if ci<2 else 4
                            text_rms=float((pred[text_base,target]-pred[text_base+2,target]).square().mean().sqrt())
                            contact_rms=float((pred[a,target]-pred[b,target]).square().mean().sqrt())
                            row={"model":name,"motion_id":ids[i],"panel_index":i,
                                 "category":items[i]["category"],"seed":seed,"t":t,"context":c,
                                 "length":n,"n_target_tokens":int(target.sum()),
                                 "n_stick_transitions":nstick,"plan_distinct":distinct,
                                 "contact_token_rms":token_rms,
                                 "hidden_response_rms":float((hidden[a,target]-hidden[b,target]).square().mean().sqrt()),
                                 "latent_response_rms":contact_rms,
                                 "text_response_rms":text_rms,
                                 "contact_to_text_response_ratio":contact_rms/text_rms if text_rms>1e-8 else float("nan")}
                            for k,v in scores.items():
                                row["correct_"+k]=float(v[a])
                                row["shifted_"+k]=float(v[b])
                                row["gap_"+k]=float(v[b]-v[a])
                            rows.append(row)
                print(f"{name}: {j+1}/{len(indices)} {ids[i]}",flush=True)
                # Save after each source motion, so an interruption loses no prior cases.
                with output_csv.open("w",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        del model
        if dev.type=="cuda":
            torch.cuda.empty_cache()
    summary=summarize(rows)
    summary["manifest"]=manifest
    summary["n_rows"]=len(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"Done: {len(rows)} paired rows in {output_csv}",flush=True)

def self_test():
    # These are numerical/analysis checks only; no claim of server model validation.
    s=np.array([[1,1,2,2,3,3,4,4],[5,5,6,6,0,0,1,1]])
    assert np.array_equal(shifted_path(s),np.roll(s,4,axis=-1))
    assert np.array_equal(np.sort(shifted_path(s),axis=1),np.sort(s,axis=1))
    items=[{"motion_id":str(i//2),"category":str(i%3)} for i in range(12)]
    chosen=choose_indices(items,np.full(12,32),5)
    assert len({items[i]["motion_id"] for i in chosen})==5
    assert cluster_ci([2,2,2])=={"n":3,"mean":2.0,"ci95":[2.0,2.0]}
    rows=[]
    for m in ["a","b"]:
        for seed in SEEDS:
            for ci,c in enumerate(CONTEXTS):
                r={"model":"S2-B","t":9,"context":c,"motion_id":m,"seed":seed,"plan_distinct":True,
                   "latent_response_rms":ci+1.,"hidden_response_rms":ci+1., "text_response_rms":10., "contact_to_text_response_ratio":(ci+1.)/10}
                r.update({"gap_"+k:float(ci) for k in METRICS})
                rows.append(r)
    s=summarize(rows)
    v=[x for x in s["interactions"] if x["t"]==9 and x["contrast"]==CONTEXTS[3]+" minus "+CONTEXTS[0]][0]
    assert v["metrics"]["gap_latent_mse"]["mean"]==3
    assert v["metrics"]["gap_latent_mse"]["n"]==2
    print("CPU analysis self-test passed.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",default="/tmp/physmard_dropout_probe")
    ap.add_argument("--models",nargs="+",choices=["S2-A","S2-B"],default=["S2-A","S2-B"])
    ap.add_argument("--motions",type=int,default=16)
    ap.add_argument("--panel",default=str(PANEL))
    ap.add_argument("--references",default=str(REF))
    ap.add_argument("--conditions",default=str(SRC/"p3_conditions.npz"))
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    self_test() if args.self_test else run(args)

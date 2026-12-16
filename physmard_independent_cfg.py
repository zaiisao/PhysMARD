#!/usr/bin/env python3
"""PhysMARD: separate text CFG and contact-path residual guidance, inference only.

Run from repository root on research/scheme1-joint-training (inspected
81f79751c82727d753ac532c9cec7a2c4c0ce9f9). No checkpoint or training edits.
At fixed current x_t and geometry g, F=f(m,g,s), U=f(null,g,s),
S0=f(m,g,contact-attention-bypassed). Guide native xstart by
U + w_text*(F-U) + (w_contact-1)*(F-S0).
Ablated contact is NOT a learned unconditional score. The experiment tests
whether the existing learned contact response is useful when amplified.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import sys
from types import MethodType

import numpy as np

SCALES = ((4.5, 1.), (1., 1.), (2., 1.), (4.5, 2.), (4.5, 3.),
          (2., 2.), (1., 2.), (1., 0.))
PLANS = ("natural", "stick", "slide", "air")
JOINT_ROOT = Path("/disk4/jaehoon/physmard_scheme1_joint_training_20261216")
PROBE_OUTER = (0, 8, 17)
BASELINE = (4.5, 1.)


def mix(f, u, s0, wt, ws):
    # Preserve native CFG arithmetic for parity. Exact conditional / bypass
    # endpoints avoid roundoff from subtracting and adding the same tensor.
    base = f if wt == 1. else u + wt * (f - u)
    if ws == 1.:
        return base
    if wt == 1. and ws == 0.:
        return s0
    return base + (ws - 1.) * (f - s0)


def cell_name(wt, ws):
    return f"text{wt:g}_contact{ws:g}"


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def clean_json(x):
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def cluster_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, ci95=[None, None])
    rng = np.random.default_rng(91426)
    boot = values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
    return dict(n=len(values), mean=float(values.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist())


def clustered(rows, field):
    by_motion = defaultdict(list)
    for r in rows:
        by_motion[r["motion_id"]].append(r.get(field, float("nan")))
    return cluster_ci([finite_mean(vals) for vals in by_motion.values()])


@contextmanager
def independent_cfg(model, wt, ws, *, trace=None, trace_metadata=None):
    """Replace only the outer-step prediction method, not generate/remasking/DDPM.

    Keep native doubled diffusion state at ALL scales, including text=1.
    The original MARDM.forward_with_CFG implementation at this ref assumes
    b=2B when applying a mask and is invalid at cfg=1. This wrapper uses
    the actual batch B and a two-copy inner DDPM for common random numbers.
    No RNG is consumed by the extra deterministic eval-mode net forwards.
    """
    import torch
    old = model.forward_with_CFG
    outer = 0
    net = model.DiffMLPs.net
    diffusion = model.DiffMLPs.gen_diffusion
    channels = model.DiffMLPs.in_channels

    def forward(self, latents, cond_vector, padding_mask, cfg=3, mask=None,
                force_mask=False, hard_pseudo_reorder=False, contact=None):
        nonlocal outer
        oi = outer
        outer += 1
        if force_mask or hard_pseudo_reorder or contact is None:
            raise ValueError("This diagnostic requires fixed geometry/contact, text and native no-reorder.")
        if self.training:
            raise RuntimeError("Guidance diagnostic must run in eval mode.")
        if mask is None:
            mask = ~padding_mask
        if torch.any(mask & padding_mask):
            raise ValueError("Mask includes padding")
        b, l, _ = latents.shape
        # Same full and text-null forward paths as native CFG; geometry held fixed.
        hf = self.forward(latents, cond_vector, padding_mask, contact=contact)
        hu = self.forward(latents, cond_vector, padding_mask, force_mask=True, contact=contact)
        c_pair = torch.cat([hf, hu], 0)[torch.cat([mask, mask], 0)]
        n = int(mask.sum())
        if c_pair.shape[0] != 2*n or n == 0:
            raise RuntimeError("Unexpected selection layout")
        probe_outer = trace is not None and oi in PROBE_OUTER
        g_only = (contact[0], None, None)
        h0 = h00 = None
        if ws != 1. or probe_outer:
            h0 = self.forward(latents, cond_vector, padding_mask, contact=g_only)[mask]
        if probe_outer:
            h00 = self.forward(latents, cond_vector, padding_mask, force_mask=True,
                               contact=g_only)[mask]
            owners = torch.where(mask)[0].cpu().numpy()
        inner = 0
        trace_steps = {0, diffusion.num_timesteps//2, diffusion.num_timesteps-1}

        def sample_fn(x, t, c):
            nonlocal inner
            k = inner
            inner += 1
            # The same x_t and t are used by every prediction branch. Native
            # forward_with_cfg discards the independently diffused second half.
            h = x[:n]
            paired_x = torch.cat([h, h], dim=0)
            preds = net(paired_x, t, c=c)
            if preds.shape[1] != channels:
                raise RuntimeError("Expected current fixed-variance xstart head, not learned variance.")
            f, u = preds.chunk(2, dim=0)
            probing = probe_outer and k in trace_steps
            s0 = u0 = None
            if probing:
                zero_outputs = net(paired_x, t, c=torch.cat([h0, h00], dim=0))
                s0, u0 = zero_outputs.chunk(2, dim=0)
            elif ws != 1.:
                s0 = net(h, t[:n], c=h0)
            guided = mix(f, u, s0, wt, ws)
            if probing:
                # Factorial contrast is diagnostic only, not part of sampler.
                # All four predictions use precisely the same x_t.
                dt, ds = f-u, f-s0
                inter = f-u-s0+u0
                vals = [v.detach().float().cpu().numpy() for v in (f, dt, ds, inter)]
                mapped_t = int(t[0].item())
                for bi, meta in enumerate(trace_metadata):
                    select = owners == bi
                    if not select.any():
                        continue
                    base, a, d, cross = [v[select].reshape(-1).astype(np.float64) for v in vals]
                    na, nd = np.linalg.norm(a), np.linalg.norm(d)
                    rms = lambda v: float(np.sqrt(np.mean(v*v)))
                    trace.append(dict(**meta, outer_step=oi, inner_step=k,
                        mapped_network_t=mapped_t, selected_tokens=int(select.sum()),
                        f_rms=rms(base), text_delta_rms=rms(a), contact_delta_rms=rms(d),
                        contact_over_text=float(nd/max(na, 1e-30)),
                        text_contact_cosine=float(np.dot(a,d)/max(na*nd, 1e-30)),
                        interaction_rms=rms(cross),
                        interaction_over_contact=float(np.linalg.norm(cross)/max(nd,1e-30))))
            return torch.cat([guided, guided], dim=0)

        # EXACT native CPU initial draw then duplicate onto device. Preserve
        # doubled shape for every subsequent torch.randn_like in p_sample.
        noise = torch.randn(n, channels).to(latents.device)
        noise = torch.cat([noise, noise], dim=0)
        sampled = diffusion.p_sample_loop(sample_fn, noise.shape, noise,
                    clip_denoised=False, model_kwargs=dict(c=c_pair),
                    progress=False, temperature=1.)
        if inner != diffusion.num_timesteps:
            raise RuntimeError(f"Unexpected DDPM steps: {inner}")
        # Mirror native masked update, without the cfg=1 batch-size bug.
        updated = latents.reshape(b*l, channels)
        updated[mask.reshape(-1)] = sampled[:n]
        return updated.reshape(b, l, channels)

    model.forward_with_CFG = MethodType(forward, model)
    try:
        yield
    finally:
        model.forward_with_CFG = old


def paired_stats(rows):
    """Motion-cluster bootstrap (one unit per source clip, not per frame or seed)."""
    meta = {"model", "cell", "text_scale", "contact_scale", "plan",
            "motion_id", "panel_index", "seed", "category", "caption", "length"}
    keys = sorted(set().union(*(r.keys() for r in rows)) - meta)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["cell"], r["plan"])].append(r)
    lookup = {(r["model"],r["cell"],r["plan"],r["motion_id"],r["seed"]):r for r in rows}
    cells, effects, plan_contrasts, dids = [], [], [], []
    for (model,cell,plan), rr in groups.items():
        cells.append(dict(model=model,cell=cell,plan=plan,
                          metrics={k:clustered(rr,k) for k in keys}))
        # Compare both historical default and text-matched contact=1.
        for baseline in dict.fromkeys([cell_name(*BASELINE),cell_name(rr[0]["text_scale"],1.)]):
            if cell == baseline:
                continue
            diffs = []
            for r in rr:
                ref = lookup.get((model,baseline,plan,r["motion_id"],r["seed"]))
                if ref is not None:
                    diffs.append({"motion_id":r["motion_id"], **{
                        k:r.get(k,np.nan)-ref.get(k,np.nan) for k in keys}})
            if diffs:
                effects.append(dict(model=model,cell=cell,baseline=baseline,plan=plan,
                                    metrics={k:clustered(diffs,k) for k in keys}))
        if plan not in ("slide","air"):
            continue
        delta=[]
        for r in rr:
            stick=lookup.get((model,cell,"stick",r["motion_id"],r["seed"]))
            if stick is not None:
                delta.append(dict(motion_id=r["motion_id"],seed=r["seed"],
                                  **{k:r.get(k,np.nan)-stick.get(k,np.nan) for k in keys}))
        if not delta:
            continue
        plan_contrasts.append(dict(model=model,cell=cell,contrast=plan+"_minus_stick",
                                   metrics={k:clustered(delta,k) for k in keys}))
        # Difference in differences: does contact amplification improve the
        # selective response to a supplied plan vs the same text scale?
        baseline=cell_name(rr[0]["text_scale"],1.)
        if cell==baseline:
            continue
        diff=[]
        for r in delta:
            suffix=(r["motion_id"],r["seed"])
            hi=lookup.get((model,baseline,plan,*suffix))
            lo=lookup.get((model,baseline,"stick",*suffix))
            if hi is not None and lo is not None:
                diff.append(dict(motion_id=r["motion_id"],**{
                    k:r[k]-(hi.get(k,np.nan)-lo.get(k,np.nan)) for k in keys}))
        if diff:
            dids.append(dict(model=model,cell=cell,baseline=baseline,contrast=plan+"_minus_stick",
                             metrics={k:clustered(diff,k) for k in keys}))
    return dict(cells=cells,paired_effects=effects,plan_contrasts=plan_contrasts,
                plan_difference_in_differences=dids)


def extra_metrics(j, points, natural):
    """Guardrails for apparent improvement by immobilization or jitter."""
    p = j[:, 1:] - j[:, :1]
    acc = np.diff(p, n=2, axis=0) * 20.**2
    ball = points[:, :, 1, :][:,:,[0,2]]
    ba = np.linalg.norm(np.diff(ball,n=2,axis=1),axis=-1)*20.**2
    mask = np.isin(natural[:,1:-1], (1,3,5))
    mask &= (natural[:,:-2]==natural[:,1:-1]) & (natural[:,2:]==natural[:,1:-1])
    return dict(root_relative_joint_accel_rms_mps2=float(np.sqrt(np.mean(acc**2))),
                fixed_stick_accel_mps2=finite_mean(ba[mask]))


def report_table(summary):
    cells = {(r["model"],r["cell"],r["plan"]):r["metrics"] for r in summary["cells"]}
    cons = {(r["model"],r["cell"],r["contrast"]):r["metrics"] for r in summary["plan_contrasts"]}
    def fmt(m, k):
        v=m.get(k,{}).get("mean")
        return "NA" if v is None else f"{v:.4f}"
    lines=["# Independent text/contact guidance screen","",
           "All results are frozen-model inference on fixed P3 validation plans.",
           "The contact-off branch is an attention bypass, not a trained null score.",
           "No best cell is selected automatically; inspect paired CIs and quality guardrails.",
           "", "| Model | Scales | Natural stick speed (m/s) ↓ | Slide−stick speed (m/s) ↑ | Air−stick clearance (m) ↑ | Root travel (m) | Pose temporal RMS (m) | Matching distance ↓ |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (model,cell,plan), m in cells.items():
        if plan!="natural":
            continue
        sd=cons.get((model,cell,"slide_minus_stick"),{})
        ad=cons.get((model,cell,"air_minus_stick"),{})
        lines.append("| "+" | ".join([model,cell,fmt(m,"fixed_stick_speed_mps"),
            fmt(sd,"interval_left_ball_speed_mps"),fmt(ad,"interval_left_clearance_m"),
            fmt(m,"root_path_m"),fmt(m,"pose_temporal_rms_m"),
            fmt(m,"matching_distance")])+" |")
    lines += ["","See summary.json for paired motion-cluster bootstrap 95% intervals,",
              "text-matched contact effects, penetration, near-floor velocity, swing,",
              "jitter, and plan difference-in-differences. Tiny-panel FID is not reported.",
              "The diagnostic cannot establish that amplification will help beyond these checkpoints."]
    return "\n".join(lines)+"\n"


def self_test():
    # Runs with NumPy alone, independent of GPU / checkpoints.
    rng=np.random.default_rng(19)
    f,u,s0,u0=rng.normal(size=(4,12,8))
    assert np.array_equal(mix(f,u,s0,1.,1.),f)
    assert np.array_equal(mix(f,u,s0,1.,0.),s0)
    assert np.array_equal(mix(f,u,s0,4.5,1.),u+4.5*(f-u))
    for wt,ws in SCALES:
        np.testing.assert_allclose(mix(f,u,s0,wt,ws),
                                  f+(wt-1)*(f-u)+(ws-1)*(f-s0),atol=1e-12)
    # Check factorial identity, and that zero contact response cannot be amplified.
    np.testing.assert_allclose(f-u-s0+u0,(f-s0)-(u-u0),atol=1e-12)
    np.testing.assert_allclose(mix(f,u,f,2.,3.),mix(f,u,f,2.,1.))
    # Synthetic paired screen: seed replication must not inflate clip count.
    rows=[]
    for cell,wt,ws,gap in [(cell_name(4.5,1),4.5,1,1),(cell_name(4.5,2),4.5,2,2)]:
        for motion in ["a","b"]:
            for seed in [1,2]:
                for plan,value in [("stick",1),("slide",1+gap),("natural",3)]:
                    rows.append(dict(model="mock",cell=cell,text_scale=wt,contact_scale=ws,
                                     motion_id=motion,seed=seed,plan=plan,metric=value))
    test=paired_stats(rows)["plan_difference_in_differences"][0]["metrics"]["metric"]
    assert test["n"]==2 and test["mean"]==1 and test["ci95"]==[1.,1.]
    print("NumPy guidance / paired statistics self-test passed.",flush=True)


def run(args):
    import torch
    ROOT=Path.cwd()
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/"experiments/scheme1_joint_training"))
    import train_scheme1 as train
    import physmard_attention_generation_probe as probe
    import physmard_dropout_probe as assets
    from models.AE import AE_models
    from models.PhysMARD import PhysMARD, physmard_manuscript
    from models.foot_contact.source.model import support_point_positions
    from utils.motion_process import recover_from_ric
    dev=torch.device(args.device)
    if dev.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("Real checkpoint experiment requires CUDA.")
    torch.cuda.set_device(dev)
    torch.set_num_threads(4)
    # Match historical generation evaluator (no training-time TF32 changes).
    out=Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists():
        raise FileExistsError("Use a new output directory; no overwrite of results.")
    panel=json.loads(assets.PANEL.read_text())["items"]
    cond_path=Path(args.condition_archive) if args.condition_archive else assets.SRC/"p3_conditions.npz"
    with np.load(cond_path,allow_pickle=False) as z:
        ids=list(map(str,z["motion_ids"].tolist()))
        lengths=z["lengths"].astype(int)
        if ids!=[str(p["motion_id"]) for p in panel] or not np.array_equal(lengths,[p["frames"] for p in panel]):
            raise ValueError("Panel/condition archive ordering mismatch.")
        geom=z["geometry"].astype(np.float32)
        states=z["contact_states"].astype(np.int64)
    indices=list(probe.INDICES) if args.motions==8 else assets.choose_indices(panel,lengths,args.motions)
    if len({ids[i] for i in indices})!=len(indices):
        raise ValueError("Panel contains repeated source motions.")
    cases={}
    for i in indices:
        n=int(lengths[i])
        plans,interval,interior=probe.make_plans(states[i,:,:n])
        cases[i]=dict(n=n,plans=dict(zip(probe.PLANS,plans)),
                      interval=interval,interior=interior)
    scales=tuple(tuple(map(float,s.split(":"))) for s in args.scales) if args.scales else SCALES
    if BASELINE not in scales or len(set(scales))!=len(scales) or any(len(s)!=2 or not all(np.isfinite(s)) for s in scales):
        raise ValueError("Include 4.5:1 and specify unique finite text:contact pairs.")
    seeds=tuple(probe.SEEDS[:args.seeds])
    mean,std=(np.load(assets.DATA/f"{k}.npy").astype(np.float32) for k in ("Mean","Std"))
    ae=AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(train.AE,map_location="cpu",weights_only=False)["ae"],strict=True)
    ae=ae.eval().requires_grad_(False).to(dev)
    manifest=dict(repo_ref_inspected="81f79751c82727d753ac532c9cec7a2c4c0ce9f9",
        models=args.models,scales=scales,plans=PLANS,indices=indices,seeds=seeds,
        batch_size=args.batch_size,outer_steps=18,temperature=1.,inner="native stochastic DDPM",
        data_split="validation",condition_source=str(cond_path),condition_sha256=train.sha256_file(cond_path),
        base_sha256=train.sha256_file(train.BASE),p0_sha256=train.sha256_file(train.P0),
        ae_sha256=train.sha256_file(train.AE),formula="U+w_text*(F-U)+(w_contact-1)*(F-S0)",
        note="S0 bypasses contact attention only; geometry held fixed. Not contact-null-trained. All cells use two-copy native DDPM noise layout; native masked cfg=1 shape bug avoided.",
        checkpoint_info={},status="running")
    def save_manifest():
        (out/"manifest.json").write_text(json.dumps(clean_json(manifest),indent=2)+"\n")
    save_manifest()
    rows, traces, parity, packed=[],[],[],[]
    for label in args.models:
        arm,variant=label.split(":")
        if arm=="P0" and variant!="ema":
            raise ValueError("P0 is the exact EMA warm start; only P0:ema available here.")
        model=physmard_manuscript(ae_dim=512,cond_mode="text",prediction="xstart",use_kl=False,
            contact_conditioning=True,contact_attention_mode="aligned_local",
            physics_weighting="inverse_variance",physics_mask="full",physics_ddim_steps=0,
            c_pidm=0.,use_penetration=False).eval().to(dev)
        p0=train.model_state_from_p0(model)
        if arm=="P0":
            ckpt=Path(train.P0)
            step=int(p0["step"])
        else:
            ckpt=Path(args.joint_root)/arm/f"checkpoint_{args.joint_step:06d}.pt"
            ck=torch.load(ckpt,map_location="cpu",weights_only=False)
            current=model.state_dict()
            delta=ck[f"{variant}_contact"]
            if set(delta)-set(current):
                raise ValueError("Unexpected joint checkpoint keys")
            current.update(delta)
            model.load_state_dict(current,strict=True)
            step=int(ck["step"]); del ck,current,delta
        del p0
        model.eval().requires_grad_(False)
        if model.DiffMLPs.prediction!="xstart":
            raise ValueError("Expected direct-xstart model")
        manifest["checkpoint_info"][label]=dict(path=str(ckpt),sha256=train.sha256_file(ckpt),
                                                step=step,inner_steps=model.DiffMLPs.gen_diffusion.num_timesteps)
        save_manifest()
        def inputs(group,plan):
            nmax=max(cases[i]["n"] for i in group)
            paths=np.stack([np.pad(cases[i]["plans"][plan],((0,0),(0,nmax-cases[i]["n"]))) for i in group])
            return dict(conds=[panel[i]["caption"] for i in group],
                m_lens=torch.tensor([cases[i]["n"]//4 for i in group],device=dev),
                timesteps=18,cond_scale=4.5,temperature=1.,hard_pseudo_reorder=False,
                geometry=torch.as_tensor(geom[group].reshape(len(group),12),device=dev),
                contact_states=torch.as_tensor(paths,device=dev,dtype=torch.long))
        # Exact full-native trajectory parity at text=4.5, contact=1; same seeds,
        # same MAR18/DDPM50 and same layout (not merely per-step vector parity).
        group=indices[:args.batch_size]
        kwargs=inputs(group,"natural")
        with torch.no_grad():
            probe.seed_all(seeds[0]); native=model.generate(**kwargs)
            probe.seed_all(seeds[0])
            with independent_cfg(model,*BASELINE):
                patched=model.generate(**kwargs)
            err=(native-patched).float()
            parity.append(dict(model=label,native_cfg=4.5,contact_scale=1.,
                               max_abs=float(err.abs().max()),rms=float(err.square().mean().sqrt()),
                               allclose=bool(torch.allclose(native,patched,atol=1e-5,rtol=1e-5))))
            write_csv(out/"parity.csv",parity)
            if not parity[-1]["allclose"]:
                raise RuntimeError(f"Full native parity failed: {parity[-1]}")
        print(label,"native full trajectory parity PASS",flush=True)
        del native,patched,err
        # Baseline first, with fixed-x branch probes on its actual natural
        # denoising trajectory. Other cells use exact same random seeds.
        ordered=[BASELINE]+[s for s in scales if s!=BASELINE]
        for wt,ws in ordered:
            cell=cell_name(wt,ws); local_rows=[]; motions=[]; worlds=[]; points_all=[]; paths_all=[]
            for seed in seeds:
                for start in range(0,len(indices),args.batch_size):
                    group=indices[start:start+args.batch_size]
                    for plan in PLANS:
                        kwargs=inputs(group,plan)
                        log_trace=(wt,ws)==BASELINE and plan=="natural"
                        meta=[dict(model=label,motion_id=ids[i],panel_index=i,seed=seed) for i in group]
                        probe.seed_all(seed+start)
                        with torch.no_grad(), independent_cfg(model,wt,ws,
                                trace=traces if log_trace else None,trace_metadata=meta):
                            latents=model.generate(**kwargs)
                            decoded=PhysMARD.decoder_time_major(ae.decode(latents)).float().cpu().numpy()
                        for bi,i in enumerate(group):
                            c=cases[i]; n=c["n"]; physical=decoded[bi,:n]*std+mean
                            world=recover_from_ric(torch.as_tensor(physical,device=dev)[None],22)[0]
                            sp=support_point_positions(world[:,[7,8]].transpose(0,1),
                                world[:,[10,11]].transpose(0,1),
                                torch.as_tensor(geom[i].reshape(2,6),device=dev))
                            j=world.cpu().numpy(); pp=sp.cpu().numpy()
                            if not (np.isfinite(j).all() and np.isfinite(pp).all()):
                                raise FloatingPointError(f"Nonfinite generation {label} {cell} {i} {plan}")
                            row=dict(model=label,cell=cell,text_scale=wt,contact_scale=ws,
                                plan=plan,motion_id=ids[i],panel_index=i,seed=seed,
                                category=panel[i]["category"],caption=panel[i]["caption"],length=n)
                            row.update(probe.metrics(j,pp,c["plans"]["natural"],c["interval"],c["interior"]))
                            row.update(extra_metrics(j,pp,c["plans"]["natural"]))
                            local_rows.append(row)
                            motions.append(np.pad(physical,((0,196-n),(0,0))).astype(np.float32))
                            worlds.append(np.pad(j,((0,196-n),(0,0),(0,0))).astype(np.float32))
                            points_all.append(np.pad(pp,((0,0),(0,196-n),(0,0),(0,0))).astype(np.float32))
                            paths_all.append(np.pad(c["plans"][plan],((0,0),(0,196-n))).astype(np.int16))
            # Preserve data per cell BEFORE expensive evaluator / later failures.
            cell_dir=out/label.replace(":","_")/cell; cell_dir.mkdir(parents=True,exist_ok=True)
            write_csv(cell_dir/"per_case.csv",local_rows)
            packed_cell=np.stack(motions)
            np.savez_compressed(cell_dir/"generated.npz",generated_physical=packed_cell,
                world_joints=np.stack(worlds),support_points=np.stack(points_all),
                contact_states=np.stack(paths_all),geometry=np.stack([geom[r["panel_index"]] for r in local_rows]),
                panel_index=np.array([r["panel_index"] for r in local_rows]),seed=np.array([r["seed"] for r in local_rows]),
                lengths=np.array([r["length"] for r in local_rows]),plan=np.array([r["plan"] for r in local_rows]),
                motion_ids=np.array([r["motion_id"] for r in local_rows]),captions=np.array([r["caption"] for r in local_rows]))
            rows.extend(local_rows); packed.extend(packed_cell)
            write_csv(out/"per_case_physics.csv",rows)
            write_csv(out/"fixed_xt_diagnostics.csv",traces)
            print(label,cell,len(local_rows),"complete",flush=True)
        del model
        torch.cuda.empty_cache()
    del ae
    torch.cuda.empty_cache()
    # Use historical text-motion semantic scorer; not CLIP text-only embeddings.
    # If evaluator assets are absent, preserve physical results and flag that
    # the quality evidence remains incomplete.
    try:
        if not args.skip_semantics:
            em,es=(np.load(assets.EVAL/f"eval_{k}.npy").astype(np.float32) for k in ("mean","std"))
            scores=probe.semantic_scores(np.stack(packed),[panel[r["panel_index"]] for r in rows],
                [r["length"] for r in rows],em,es,dev,32)
            if len(scores)!=len(rows):
                raise RuntimeError("Semantic scores count mismatch")
            for r,(clip,dist) in zip(rows,scores):
                r.update(clip_alignment=float(clip),matching_distance=float(dist))
            manifest["semantic_scoring"]="complete"
        else:
            manifest["semantic_scoring"]="explicitly skipped; quality incomplete"
    except Exception as e:
        manifest["semantic_scoring"]="FAILED; quality incomplete: "+repr(e)
        print(manifest["semantic_scoring"],flush=True)
    write_csv(out/"per_case.csv",rows)
    summary=paired_stats(rows)
    (out/"summary.json").write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False)+"\n")
    (out/"REPORT.md").write_text(report_table(summary))
    manifest.update(status="complete",n_cases=len(rows),n_fixed_xt_probes=len(traces),full_parity=parity)
    save_manifest()
    print("Done:",len(rows),"generation cases; report at",out/"REPORT.md",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output")
    p.add_argument("--models",nargs="+",choices=["P0:ema","J0:raw","J0:ema","J1:raw","J1:ema","J2:raw","J2:ema","J3:raw","J3:ema"],default=["P0:ema","J3:ema"])
    p.add_argument("--joint-root",default=str(JOINT_ROOT))
    p.add_argument("--joint-step",type=int,default=1000)
    p.add_argument("--condition-archive")
    p.add_argument("--motions",type=int,default=8)
    p.add_argument("--seeds",type=int,choices=[1,2],default=2)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--scales",nargs="+",help="text:contact pairs, e.g. 4.5:1 4.5:2 1:1 1:0; requires 4.5:1")
    p.add_argument("--skip-semantics",action="store_true")
    args=p.parse_args()
    self_test()
    if args.self_test:
        return
    if not args.output:
        p.error("--output required")
    if args.batch_size<1 or args.motions<1:
        p.error("positive batch size and motions required")
    run(args)

if __name__=="__main__":
    main()

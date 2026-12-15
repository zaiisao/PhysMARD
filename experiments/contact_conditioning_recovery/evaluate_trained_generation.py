#!/usr/bin/env python3
"""Small paired native MAR18 generation screen for trained contact arms."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets
from models.AE import AE_models
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import sha256_file
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric

BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204')
AE_PATH=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def base_h2():
    ckpt=torch.load(BASE/'runs/t2m/S2-B/model/it003000.tar',map_location='cpu',weights_only=False)
    state={k:v.clone() for k,v in ckpt['ema_mardm'].items()}
    for k,v in ckpt['mardm'].items():
        if k.startswith('contact_adapter.state_') or k.startswith('contact_adapter.ordered_state_') or '.contact_cross_attn.' in k:
            state[k]=v.clone()
    return state

def stratified_indices(panel,n):
    if n==8:
        saved=np.load('physmard_attention_generation_probe_results/generated_motions.npz',allow_pickle=False)
        return [int(i) for i in saved['case_indices']]
    cats=sorted({str(x['category']) for x in panel})
    groups={c:[i for i,x in enumerate(panel) if str(x['category'])==c] for c in cats}
    quota={c:int(np.floor(n*len(groups[c])/len(panel))) for c in cats}
    for c in sorted(cats,key=lambda x:(-(n*len(groups[x])/len(panel)-quota[x]),x))[:n-sum(quota.values())]:quota[c]+=1
    chosen=[]
    for c in cats:
        if quota[c]:chosen.extend(groups[c][j] for j in np.linspace(0,len(groups[c])-1,quota[c],dtype=int))
    return sorted(chosen)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--arm',choices=('A','B','C','L','S','P0','P1','H2'),required=True)
    ap.add_argument('--checkpoint'); ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--output',required=True); ap.add_argument('--variant',choices=('raw','ema','h2'),default='ema')
    ap.add_argument('--n-motions',type=int,default=8)
    ap.add_argument('--mar',type=int,default=18); ap.add_argument('--cfg',type=float,default=4.5)
    ap.add_argument('--condition-archive',default=None)
    ap.add_argument('--baseline-h2',action='store_true')
    args=ap.parse_args(); device=torch.device(args.device); torch.cuda.set_device(device); torch.set_num_threads(4)
    seed_all(20261216)
    if args.baseline_h2:
        if args.arm!='H2': raise ValueError('--baseline-h2 requires --arm H2')
        checkpoint=BASE/'runs/t2m/S2-B/model/it003000.tar'
        delta={'step':0}; state=base_h2()
    else:
        if args.checkpoint is None: raise ValueError('--checkpoint is required for trained arms')
        checkpoint=Path(args.checkpoint); delta=torch.load(checkpoint,map_location='cpu',weights_only=False)
        state=base_h2(); state.update(delta[f'{args.variant}_contact'])
    panel=json.loads(assets.PANEL.read_text())['items']
    condition_path=Path(args.condition_archive) if args.condition_archive else BASE/'evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz'
    inp=np.load(condition_path,allow_pickle=False)
    indices=stratified_indices(panel,args.n_motions)
    case_data={}
    for mi in indices:
        n=int(inp['lengths'][mi]); natural=inp['contact_states'][mi,:,:n].astype(np.int64)
        plans,interval,interior=probe.make_plans(natural)
        case_data[mi]=dict(plans=plans,interval=interval,interior=interior)
    means=np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype(np.float32)
    stds=np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype(np.float32)
    mean=torch.as_tensor(means,device=device); std=torch.as_tensor(stds,device=device)
    ae=AE_models['AE_Model'](input_width=67)
    ae_ckpt=torch.load(AE_PATH,map_location='cpu',weights_only=False); ae.load_state_dict(ae_ckpt['ae'],strict=True)
    ae.eval().requires_grad_(False).to(device)
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local',physics_weighting='inverse_variance',
        physics_mask='full',physics_ddim_steps=0,c_pidm=0.,use_penetration=False).to(device).eval()
    missing,unexpected=model.load_state_dict(state,strict=False)
    invalid=[k for k in missing if not k.startswith('clip_model.') and 'ordered_state_projection.' not in k]
    if invalid or unexpected: raise RuntimeError(f'checkpoint mismatch: {invalid} {unexpected}')
    names=['natural','shifted','stick','slide','air']; plan_ids=[0,1,2,3,4]
    rows=[]; motions=[]; joints_all=[]; supports=[]; meta=[]
    for seed in probe.SEEDS:
        for start in range(0,len(indices),4):
            group=list(range(start,min(start+4,len(indices)))); case_ids=[int(indices[k]) for k in group]
            maxframes=max(int(inp['lengths'][i]) for i in case_ids)
            latent_lengths=torch.tensor([int(inp['lengths'][i])//4 for i in case_ids],device=device)
            captions=[panel[i]['caption'] for i in case_ids]
            geometry=torch.as_tensor(np.stack([inp['geometry'][mi] for mi in case_ids]),device=device,dtype=torch.float32)
            for pidx in plan_ids:
                paths=np.stack([np.pad(case_data[mi]['plans'][pidx],
                    ((0,0),(0,maxframes-int(inp['lengths'][mi])))) for mi in case_ids]).astype(np.int64)
                seed_all(seed+start)
                with torch.no_grad():
                    z=model.generate(captions,latent_lengths,timesteps=args.mar,cond_scale=args.cfg,temperature=1.,
                        hard_pseudo_reorder=False,geometry=geometry,
                        contact_states=torch.as_tensor(paths,device=device,dtype=torch.long))
                    decoded=PhysMARD.decoder_time_major(ae.decode(z)).float()
                for bi,k in enumerate(group):
                    mi=int(indices[k]); n=int(inp['lengths'][mi]); physical=(decoded[bi,:n]*std+mean).cpu().numpy()
                    world=recover_from_ric(torch.as_tensor(physical,device=device)[None],22)[0]
                    geom=torch.as_tensor(inp['geometry'][mi].reshape(2,6),device=device,dtype=torch.float32)
                    pts=support_point_positions(world[:,[7,8]].transpose(0,1),world[:,[10,11]].transpose(0,1),geom)
                    j=world.cpu().numpy(); sp=pts.cpu().numpy()
                    row=dict(arm=args.arm,variant=args.variant,step=int(delta['step']),motion_id=str(inp['motion_ids'][mi]),
                        panel_index=mi,seed=seed,plan=names[pidx],category=panel[mi]['category'],caption=captions[bi])
                    row.update(probe.metrics(j,sp,case_data[mi]['plans'][0,:,:n],tuple(case_data[mi]['interval']),tuple(case_data[mi]['interior'])))
                    rows.append(row); motions.append(np.pad(physical,((0,196-n),(0,0))).astype(np.float32))
                    joints_all.append(np.pad(j,((0,196-n),(0,0),(0,0))).astype(np.float32))
                    supports.append(np.pad(sp,((0,0),(0,196-n),(0,0),(0,0))).astype(np.float32))
                    meta.append((mi,seed,n,names[pidx],captions[bi],inp['geometry'][mi],paths[bi]))
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); stem=f'{args.arm}_{args.variant}_step{delta["step"]}'
    probe.write_csv(out/f'{stem}_per_case.csv',rows)
    np.savez_compressed(out/f'{stem}_generated.npz',generated_physical=np.stack(motions),
        world_joints=np.stack(joints_all),support_points=np.stack(supports),panel_index=np.asarray([x[0] for x in meta]),
        seed=np.asarray([x[1] for x in meta]),lengths=np.asarray([x[2] for x in meta]),plan=np.asarray([x[3] for x in meta]),
        captions=np.asarray([x[4] for x in meta]),geometry=np.asarray([x[5] for x in meta],dtype=np.float32),
        contact_states=np.stack([np.pad(x[6][:,:x[2]],((0,0),(0,196-x[2]))) for x in meta]).astype(np.int16),
        motion_ids=np.asarray([str(inp['motion_ids'][x[0]]) for x in meta]),
        categories=np.asarray([panel[x[0]]['category'] for x in meta]),
        frame_mask=np.arange(196)[None,:]<np.asarray([x[2] for x in meta])[:,None])
    manifest=dict(arm=args.arm,variant=args.variant,step=int(delta['step']),checkpoint=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),base='S2-B EMA backbone + raw contact conditioner (H2)',
        base_sha256=sha256_file(BASE/'runs/t2m/S2-B/model/it003000.tar'),ae_sha256=sha256_file(AE_PATH),
        condition_source=('text-only fitted deployment prior archive' if args.condition_archive else 'frozen P3 posterior conditions'),
        condition_archive=str(condition_path),condition_archive_sha256=sha256_file(condition_path),
        panel_indices=indices,seeds=list(probe.SEEDS),plans=['natural','shifted','stick','slide','air'],
        MAR=args.mar,CFG=args.cfg,temperature=1.0,sampler='native p_sample_loop',fps=20,
        coordinate_units='world joints/support points in meters; canonical 67D features use mixed HumanML3D units (root angular velocity radians/frame; root/local displacements and heights meters)',
        contact_state_definitions={'0':'airborne','1':'flat_sticking','2':'flat_sliding','3':'forefoot_sticking','4':'forefoot_sliding','5':'toe_tip_sticking','6':'toe_tip_sliding'},
        arrays=dict(generated_physical='[N,196,67] float32, denormalized HumanML3D features',
            world_joints='[N,196,22,3] float32, meters; canonical HumanML3D recover_from_ric joint order',
            support_points='[N,2,196,3,3] float32, meters; [foot,frame,landmark,xyz]',
            contact_states='[N,2,196] int16; [left/right,frame], P3 state IDs',
            geometry='[N,12] float32 P3 geometry features',frame_mask='[N,196] bool',
            captions='[N] strings',motion_ids='[N] strings'))
    (out/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Generated {len(rows)} paired {args.arm} {args.variant} cases at update {delta["step"]}.',flush=True)

if __name__=='__main__': main()

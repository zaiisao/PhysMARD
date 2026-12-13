#!/usr/bin/env python3
"""Small held-out frozen-AE latent feasibility screen for Arm-E-style targets."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from experiments.root_detached_physical_supervision.objective import recover_from_ric_torch,recover_from_ric_root_detached,sticking_velocity_nll

def speed(j,sup,n):
    # Same support selection and fixed geometry as the training likelihood.
    from models.foot_contact.source.model import support_point_positions
    geom=torch.as_tensor(sup['geometry'],device=j.device,dtype=j.dtype).reshape(2,6)
    ankle=j[:n,[7,8]].permute(1,0,2);toe=j[:n,[10,11]].permute(1,0,2)
    p=support_point_positions(ankle,toe,geom)
    vals=[];states=sup['contact_states'];levels=sup['support_heights']
    for side in range(2):
        for t in range(n-1):
            s=int(states[side,t]);s1=int(states[side,t+1]);l=float(levels[side,t]);l1=float(levels[side,t+1])
            idx={1:1,3:1,5:2}.get(s,-1)
            if idx>=0 and idx=={1:1,3:1,5:2}.get(s1,-2) and abs(l-l1)<1e-5:
                vals.append((p[side,t+1,idx,(0,2)]-p[side,t,idx,(0,2)])*20.)
    if not vals:return j.new_tensor(float('nan'))
    return torch.stack(vals).square().sum(-1).mean().sqrt()

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk4/jaehoon/MARDM/arm_e_correction_transfer/coordinate_transfer/coordinate_transfer_arrays.npz'));p.add_argument('--ae',type=Path,default=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'));p.add_argument('--mean',type=Path,default=Path('/disk4/jaehoon/HumanML3D/Mean.npy'));p.add_argument('--std',type=Path,default=Path('/disk4/jaehoon/HumanML3D/Std.npy'));p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:2');p.add_argument('--steps',type=int,default=200);p.add_argument('--lr',type=float,default=.01);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
    device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    arr=np.load(a.source,allow_pickle=False);mu=np.load(a.mean).astype('float32');sd=np.load(a.std).astype('float32')
    aeck=torch.load(a.ae,map_location='cpu',weights_only=False);ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(aeck['ae'],strict=True);ae.to(device).eval().requires_grad_(False)
    rows=[];saved={}
    for i in np.flatnonzero(arr['split']=='heldout'):
        n=int(arr['lengths'][i]);base=torch.as_tensor(arr['B0_features'][i,:n],device=device);target=torch.as_tensor(arr['B1_coord25_features'][i,:n],device=device);jref=torch.as_tensor(arr['B0_joints'][i,:n],device=device)
        x0=((base-torch.as_tensor(mu,device=device))/torch.as_tensor(sd,device=device))[None]
        with torch.no_grad():
            z0=ae.encode(x0).detach()
            base_dec=ae.decode(z0)[0,:n]*torch.as_tensor(sd,device=device)+torch.as_tensor(mu,device=device)
            jbase=recover_from_ric_torch(base_dec)
        sup={'geometry':arr['geometry'][i].reshape(12),'contact_states':arr['contact_states'][i,:,:n],'support_heights':arr['support_heights'][i,:,:n]}
        # Use exact decoded B0 as common baseline; optimize only its valid latent length.
        z0=z0.detach();methods={}
        targetx=((target-torch.as_tensor(mu,device=device))/torch.as_tensor(sd,device=device))[None]
        target_joints=torch.as_tensor(arr['B1_coord25_joints'][i,:n],device=device)
        base_speed=float(speed(jbase,sup,n))
        # Target loss uses the complete direct-corrected decoded joint sequence;
        # the preservation variant explicitly weights root/non-contact outputs.
        feat0=base[None]
        feet=torch.tensor([7,8,10,11],device=device);body=torch.tensor([0,3,6,9,12,13,14,15,16,17,18,19,20,21],device=device)
        for name,mode in [('C1_unrestricted','nll'),('C2_root_detached','nll_detached'),('C3_armE_target','target'),('C3_ae_projected_target','encoded'),('C4_preserve','preserve')]:
            if mode=='encoded':
                with torch.no_grad(): init=ae.encode(targetx).detach()
            else: init=z0.clone()
            z=torch.nn.Parameter(init);opt=torch.optim.Adam([z],lr=a.lr)
            for step in range(0 if mode=='encoded' else a.steps):
                opt.zero_grad(set_to_none=True);dec=ae.decode(z)[0,:n]*torch.as_tensor(sd,device=device)+torch.as_tensor(mu,device=device);j=recover_from_ric_torch(dec)
                if mode.startswith('nll') and np.isfinite(base_speed) and float(speed(j,sup,n))<=.75*base_speed: break
                if mode.startswith('nll'):
                    jloss=recover_from_ric_root_detached(dec) if mode=='nll_detached' else j
                    loss,_=sticking_velocity_nll(jloss,sup,n)
                else:
                    loss=(j-target_joints).square().mean()
                    if mode=='preserve':
                        loss=(j[:,feet]-target_joints[:,feet]).square().mean()+25.*(j[:,0]-jbase[:,0]).square().mean()+25.*(j[:,body]-jbase[:,body]).square().mean()+.02*(z-z0).square().mean()
                if not loss.requires_grad: break
                loss.backward();opt.step()
            with torch.no_grad():
                dec=ae.decode(z)[0,:n]*torch.as_tensor(sd,device=device)+torch.as_tensor(mu,device=device);j=recover_from_ric_torch(dec)
                sp=float(speed(j,sup,n));nll,_=sticking_velocity_nll(j,sup,n);root=float((j[:,0]-jbase[:,0]).square().sum(-1).mean().sqrt());other=float((j[:,body]-jbase[:,body]).square().mean().sqrt());fd=float((j[:,feet]-target_joints[:,feet]).square().mean().sqrt());bone=float((torch.linalg.vector_norm(j[:,torch.tensor([0,0,1,4,7],device=device)]-j[:,torch.tensor([1,2,4,7,10],device=device)],dim=-1)-torch.linalg.vector_norm(jbase[:,torch.tensor([0,0,1,4,7],device=device)]-jbase[:,torch.tensor([1,2,4,7,10],device=device)],dim=-1)).abs().max())
                rows.append({'panel_index':int(arr['panel_indices'][i]),'motion_id':str(arr['motion_ids'][i]),'category':str(arr['categories'][i]),'method':name,'steps':a.steps,'baseline_contact_speed':float(speed(jbase,sup,n)),'optimized_contact_speed':sp,'fixed_b6_nll':float(nll),'foot_target_rmse_m':fd,'root_displacement_rmse_m':root,'noncontact_displacement_rmse_m':other,'bone_length_max_change_m':bone,'latent_delta_rms':float((z-z0).square().mean().sqrt())})
                saved.setdefault(name,[]).append({'latent':z[0].detach().transpose(0,1).cpu().numpy(),'features':dec.detach().cpu().numpy()})
        print(f"done heldout {i}: {arr['motion_ids'][i]}",flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'latent_feasibility_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    padseq=lambda seqs,tail: np.stack([np.pad(x,((0,tail-len(x)),)+((0,0),)*(x.ndim-1)) for x in seqs])
    ids=np.flatnonzero(arr['split']=='heldout');lengths=arr['lengths'][ids].astype(int);z0s=[];bases=[]
    with torch.no_grad():
        for i,n in zip(ids,lengths):
            b=torch.as_tensor(arr['B0_features'][i,:n],device=device);zz=ae.encode(((b-torch.as_tensor(mu,device=device))/torch.as_tensor(sd,device=device))[None]);bases.append((ae.decode(zz)[0,:n]*torch.as_tensor(sd,device=device)+torch.as_tensor(mu,device=device)).cpu().numpy());z0s.append(zz[0].transpose(0,1).cpu().numpy())
    ztail=max(x.shape[0] for x in z0s);ftail=int(max(lengths));packed={'motion_ids':arr['motion_ids'][ids],'lengths':lengths,'z0':padseq(z0s,ztail),'features0':padseq(bases,ftail)}
    for name,recs in saved.items():
        packed[f'{name}_z']=padseq([r['latent'] for r in recs],ztail);packed[f'{name}_features']=padseq([r['features'] for r in recs],ftail)
    np.savez_compressed(a.out/'latent_feasibility_arrays.npz',**packed)
    (a.out/'manifest.json').write_text(json.dumps({'method':'offline frozen AE latent optimization, heldout-only screen','steps':a.steps,'lr':a.lr,'gpu':str(device),'inputs':str(a.source),'metrics':'fixed B6 paths/geometries; no weights trained'},indent=2)+'\n')
if __name__=='__main__':main()

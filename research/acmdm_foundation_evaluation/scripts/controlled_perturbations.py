#!/usr/bin/env python3
"""Output-coordinate physical objective response to controlled perturbations."""
import json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/acmdm_foundation_evaluation';DATA=Path('/disk4/jaehoon/HumanML3D')
PANEL=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items'];FEET=[7,8,10,11];VVAR=6.498516929237361e-6;AVAR=1.0124493196252296e-5
REG={'root':[0],'legs':list(range(1,12)),'upper':list(range(12,22))}
def objective(x,gt,contact,name):
    err=x-gt
    if name=='position':return err.square().mean()
    if name=='velocity':return .5*((torch.diff(err,dim=0).square()/VVAR)+np.log(2*np.pi*VVAR)).mean()
    if name=='acceleration':
        rel=err[:,1:]-err[:,:1];d2=rel[2:]-2*rel[1:-1]+rel[:-2]
        return .5*(d2.square()/AVAR+np.log(2*np.pi*AVAR)).mean()
    if name=='sticking_velocity':
        de=torch.diff(err[:,FEET],dim=0);m=torch.as_tensor(contact[1:]|contact[:-1]);return .5*(de[m].square()/VVAR+np.log(2*np.pi*VVAR)).mean()
    if name=='penetration':return torch.relu(-x[:,FEET,1]).square().mean()
    raise KeyError(name)
def main():
    panel=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items'];counts={};selected=[]
    for i,r in enumerate(panel):
        if counts.get(r['category'],0)<(2 if r['category'] in ('walking','running') else 1):selected.append(i);counts[r['category']]=counts.get(r['category'],0)+1
    records=[]
    for idx in selected:
        r=panel[idx];L=int(r['frames']);mid=r['motion_id'];seg=0
        for line in (DATA/'texts'/f'{mid}.txt').read_text().splitlines():
            f=line.strip().split('#')
            if f[0]==r['caption']:
                q=float(f[2]);seg=0 if not np.isfinite(q) else int(round(q*20));break
        st=seg+int(r.get('reference_crop_start',0));raw=np.load(DATA/'new_joints'/f'{mid}.npy',mmap_mode='r')[st:st+L].astype(np.float32)
        flags=np.load(DATA/'new_joint_vecs'/f'{mid}.npy',mmap_mode='r')[st:st+L,259:263]>.5;contact=flags[:,[0,2,1,3]]
        gt=torch.from_numpy(raw);T=len(gt);t=torch.linspace(0,1,T)[:,None,None]
        perturbations={}
        # Slipping: horizontal linear drift of both left support joints; loss remains a reconstruction likelihood on GT-contact frames.
        p=torch.zeros_like(gt);p[:,[7,10],0]=0.08*t[:,0,0,None];perturbations['planted_foot_slip']=(p,'sticking_velocity')
        # Penetration: lower the four foot joint centres by 3 cm.
        p=torch.zeros_like(gt);p[:,FEET,1]=-0.03;perturbations['foot_penetration']=(p,'penetration')
        # Root trajectory error: translate the whole body by a smooth 6 cm excursion.
        p=torch.zeros_like(gt);p[:,:,0]=0.06*torch.sin(2*np.pi*t[:,0,0])[:,None];perturbations['root_trajectory']=(p,'position')
        # Local limb error: displace one foot while leaving root and trunk unchanged.
        p=torch.zeros_like(gt);p[:,[7,10],0]=0.03;perturbations['local_limb']=(p,'position')
        # Framewise temporal jitter: alternating 1 cm displacement of every joint.
        p=torch.zeros_like(gt);p[:,:,2]=0.01*((torch.arange(T)%2)*2-1).float()[:,None];perturbations['temporal_jitter']=(p,'acceleration')
        for pname,(delta,obj) in perturbations.items():
            x=(gt+delta).detach().requires_grad_(True);loss=objective(x,gt,contact,obj);g=torch.autograd.grad(loss,x)[0]
            correction=gt-x.detach();cos=float(torch.nn.functional.cosine_similarity((-g).reshape(1,-1),correction.reshape(1,-1)))
            rms_delta=float(delta.square().mean().sqrt());scale=.01*rms_delta/(float(g.square().mean().sqrt())+1e-12)
            with torch.no_grad():post=x.detach()-scale*g
            regional={k:float(g[:,v].norm()) for k,v in REG.items()}
            if pname=='planted_foot_slip':
                before=float(torch.diff(x[:,[7,10]],dim=0)[torch.as_tensor(contact[1:,:2]|contact[:-1,:2])].square().mean().sqrt())
                after=float(torch.diff(post[:,[7,10]],dim=0)[torch.as_tensor(contact[1:,:2]|contact[:-1,:2])].square().mean().sqrt())
            elif pname=='foot_penetration':
                before=float(torch.relu(-x[:,FEET,1]).mean());after=float(torch.relu(-post[:,FEET,1]).mean())
            else:before=None;after=None
            records.append({'panel_index':idx,'motion_id':mid,'category':r['category'],'perturbation':pname,'objective':obj,'perturbation_rms_m':rms_delta,'objective_value':float(loss),'gradient_l2':float(g.norm()),'gradient_rms':float(g.square().mean().sqrt()),'gradient_descent_vs_exact_restoration_cosine':cos,'region_gradient_l2':regional,'relative_step_fraction_of_perturbation_rms':.01,'target_metric_before':before,'target_metric_after':after})
    metrics={}
    for key in sorted({r['perturbation'] for r in records}):
        a=[r for r in records if r['perturbation']==key]
        metrics[key]={'n':len(a),'median_gradient_restoration_cosine':float(np.median([r['gradient_descent_vs_exact_restoration_cosine'] for r in a])),'median_gradient_rms':float(np.median([r['gradient_rms'] for r in a])),'median_target_metric_before':float(np.median([r['target_metric_before'] for r in a if r['target_metric_before'] is not None])) if any(r['target_metric_before'] is not None for r in a) else None,'median_target_metric_after':float(np.median([r['target_metric_after'] for r in a if r['target_metric_after'] is not None])) if any(r['target_metric_after'] is not None for r in a) else None}
    out={'scope':'world-space output-coordinate gradient sign/locality verification on nine representative real motions; not decoder latent gradient','units':'XYZ metres, 20fps; derivative residuals per-frame and per-frame^2','contact_semantics':'HumanML3D preprocessing flags, used only as a fixed transition mask; not probabilistic B6 posterior','objectives':'Existing E2 calibrated normalized velocity and root-relative acceleration Gaussian reconstruction likelihoods; position reconstruction likelihood and geometric penetration energy. The latter is not claimed to be the B6 calibrated penetration likelihood.','step_rule':'Each output perturbation is corrected by gradient descent with output RMS displacement equal to 1% of initial perturbation RMS.','summary':metrics,'per_motion':records,'limitations':['No fitted B6 likelihood constants or posterior transitions are used in this output-coordinate perturbation screen.','Controlled perturbations are synthetic probes; corrections are not evidence of generation improvement.']}
    p=OUT/'results/controlled_perturbation_gradients.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()

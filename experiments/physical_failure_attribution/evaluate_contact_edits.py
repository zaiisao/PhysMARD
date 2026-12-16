#!/usr/bin/env python3
"""Matched noise contact edits in the training estimator and direct predictor."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from evaluate_training_matched import *
from evaluate_reverse_decoder import decode

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    out=ROOT/'experiments/physical_failure_attribution/results/contact_edits';out.mkdir(parents=True,exist_ok=True)
    mn=torch.tensor(np.load(Path(DATA)/'Mean.npy').astype('f'),device=dev);sd=torch.tensor(np.load(Path(DATA)/'Std.npy').astype('f'),device=dev)
    _,val=panels(mn.cpu().numpy(),sd.cpu().numpy())
    ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae']);ae.to(dev).eval()
    rows=[]
    with torch.no_grad():
      for arm in ('J0','J1','J2','J3'):
        m,_,_=model_for(arm,1000,'ema',dev);m.eval()
        for r in val:
          n=r['n'];x=torch.tensor(r['x'][None],device=dev);z=ae.encode(x);seq=z.transpose(1,2)
          g=torch.tensor(r['g'][None],device=dev);tl=torch.tensor([n//4],device=dev)
          lo=n//3;hi=2*n//3;pred={}
          for state,label in [(1,'stick'),(2,'slide'),(0,'air')]:
            st=np.zeros((1,2,196),np.int64);st[0,:,:n]=r['s'];st[0,0,lo:hi]=state
            torch.manual_seed(SEED+sum(map(ord,r['id'])));torch.cuda.manual_seed_all(SEED+sum(map(ord,r['id'])))
            ix,xt,t,c=m.full_mask_probe(seq,[r['caption']],tl,torch.tensor([25],device=dev),g,torch.tensor(st,device=dev))
            for est,zz in [('direct',m.DiffMLPs.net(xt,t,c=c)),('scheme1',m.DiffMLPs.ddim_x0(xt,t,c,reduced_steps=0))]:
              full=seq.clone().reshape(-1,512);full[ix]=zz
              j=decode(ae,full.reshape(1,49,512).transpose(1,2),mn,sd)[0].cpu().numpy()[:n]
              ankle=torch.tensor(j[:,[7,8]].transpose(1,0,2));toe=torch.tensor(j[:,[10,11]].transpose(1,0,2))
              pad=support_point_positions(ankle,toe,g.cpu().reshape(2,6)).numpy()[:,:,1]
              pred[est,label]=(j,pad)
          for est in ('direct','scheme1'):
            js,ps=pred[est,'stick']
            for label in ('slide','air'):
              j,p=pred[est,label];inside=slice(lo+1,hi-1);outside=np.r_[0:lo-1,hi+1:n]
              def speed(q):return np.linalg.norm(np.diff(q[lo+1:hi-1][:,[0,2]],axis=0)*20,axis=-1).mean()
              def rms(q):return float(np.sqrt(np.mean(q*q)))
              rows.append(dict(arm=arm,id=r['id'],estimator=est,edit=label+'_minus_stick',
                left_pad_speed_delta=float(speed(p[0])-speed(ps[0])),left_pad_height_delta=float((p[0,inside,1]-ps[0,inside,1]).mean()),
                left_pad_inside_rms=rms(p[0,inside]-ps[0,inside]),left_pad_outside_rms=rms(p[0,outside]-ps[0,outside]),
                right_pad_inside_rms=rms(p[1,inside]-ps[1,inside]),root_inside_rms=rms(j[inside,0]-js[inside,0]),
                upper_body_inside_rms=rms(j[inside,12:]-js[inside,12:])))
        writecsv(out/'per_case.csv',rows);print(arm,len(rows),flush=True)
        del m;torch.cuda.empty_cache()
    (out/'manifest.json').write_text(json.dumps(dict(panel='8 shared validation motions',weights='EMA +1000',timestep=25,edit='left foot middle third, flat sticking vs flat sliding or airborne; same noisy latent and geometry',units='meters and m/s',device=torch.cuda.get_device_name(dev)),indent=2)+'\n')
if __name__=='__main__':main()

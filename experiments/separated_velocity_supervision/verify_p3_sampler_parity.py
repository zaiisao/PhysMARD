#!/usr/bin/env python3
"""Verify local CFG sampler path against repository MARDM.generate where CFG>1 works."""
import json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.MARDM import MARDM_models
from experiments.separated_velocity_supervision.run_p1_decoder_corrections import BASE_CKPT,PANEL,sha256
from experiments.separated_velocity_supervision.run_p3_generation_screen import generate_native_selected

def main():
 device=torch.device('cuda:2');torch.cuda.set_device(device);torch.set_num_threads(2)
 d=np.load(PANEL,allow_pickle=False);caps=d['captions'].astype(str)[:1].tolist();lengths=torch.as_tensor(d['lengths'][:1]//4,device=device,dtype=torch.long)
 c=torch.load(BASE_CKPT,map_location='cpu',weights_only=False);m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=False,contact_conditioning=False).to(device).eval();m.load_state_dict(c['ema_mardm'],strict=False);del c
 rows=[]
 for mar in (1,18):
  torch.manual_seed(82003+mar);torch.cuda.manual_seed_all(82003+mar);native=m.generate(caps,lengths,timesteps=mar,cond_scale=4.5,temperature=1.,force_mask=False)
  torch.manual_seed(82003+mar);torch.cuda.manual_seed_all(82003+mar);local=generate_native_selected(m,caps,lengths,mar,4.5,temperature=1.)
  diff=(native-local).abs();rows.append({'mar':mar,'cfg':4.5,'rmse':float(diff.square().mean().sqrt()),'max_abs':float(diff.max())})
  assert float(diff.max())<1e-5
 out={'checkpoint_sha256':sha256(BASE_CKPT),'rows':rows,'tolerance_max_abs':1e-5,'device':torch.cuda.get_device_name(device)}
 p=ROOT/'experiments/separated_velocity_supervision/results/p3/sampler_parity.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

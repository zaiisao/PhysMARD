#!/usr/bin/env python3
"""Run the established 256-motion native MAR18/CFG1 pipeline for E3 final checkpoints."""
import argparse, importlib.util, json, sys
from pathlib import Path
from types import MethodType
import torch

ROOT=Path(__file__).resolve().parents[3]

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['direct_z0','original_pretrained'],default='direct_z0')
    p.add_argument('--device',type=int,default=2);p.add_argument('--run-root',type=Path,required=True);a=p.parse_args()
    src=ROOT/'experiments/from_scratch/scripts/eval_phase7_256.py'
    spec=importlib.util.spec_from_file_location('e3_native256_base',src);ev=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ev;spec.loader.exec_module(ev)
    ev.DEVICE_ID=a.device
    run=a.run_root/f'{a.mode}_seed{a.seed}'
    ev.ROOT=ROOT;ev.OUT_DIR=run;ev.GEN_DIR=run/'generations'
    ev.PANEL_PATH=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
    ev.SUBSET64_PATH=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
    ev.REF_NPZ=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    checkpoint_root=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/restart_from_B')
    if a.mode=='direct_z0':
      ev.MODELS_TO_EVAL={'shared_initializer_101000':Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar'),
        **{f'{arm}_plus10000':checkpoint_root/arm/'update010000.tar' for arm in 'ABC'}}
      predict_xstart=True
    else:
      ev.MODELS_TO_EVAL={'original_pretrained':Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')}
      predict_xstart=False
    factory=ev.MARDM_models['MARDM-DDPM-XL']
    def wrapped_factory(*args,**kwargs):
      kwargs['diffmlps_predict_xstart']=predict_xstart
      m=factory(*args,**kwargs);native=m.generate
      def configured(self,*gargs,**gkwargs):
        gkwargs.update(timesteps=18,cond_scale=1.0,temperature=1.0,hard_pseudo_reorder=False)
        return native(*gargs,**gkwargs)
      m.generate=MethodType(configured,m);return m
    ev.MARDM_models['MARDM-DDPM-XL']=wrapped_factory
    # Keep pairing while changing the base seed used by the original evaluator
    # for each 64-motion batch (its default is 3407 + batch_start).
    delta=a.seed-3407; orig_torch_seed=torch.manual_seed;orig_cuda_seed=torch.cuda.manual_seed_all
    torch.manual_seed=lambda s:orig_torch_seed(int(s)+delta)
    torch.cuda.manual_seed_all=lambda s:orig_cuda_seed(int(s)+delta)
    try:ev.main()
    finally:
      torch.manual_seed=orig_torch_seed;torch.cuda.manual_seed_all=orig_cuda_seed
      ev.MARDM_models['MARDM-DDPM-XL']=factory
    meta={'seed_base':a.seed,'mode':a.mode,'outer_MAR_iterations':18,'inner_DDPM_steps':50,'CFG':1.0,
      'temperature':1.0,'device':torch.cuda.get_device_name(a.device),'panel':'established stratified 256-motion development panel',
      'checkpoint_tags':{k:str(v) for k,v in ev.MODELS_TO_EVAL.items()},
      'small_panel_fid_note':'FID is descriptive on this development panel; paired source-cluster statistics are primary.'}
    (run/'e3_generation_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
if __name__=='__main__':main()

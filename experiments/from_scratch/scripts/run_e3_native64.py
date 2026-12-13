#!/usr/bin/env python3
"""Run the established 64-motion native MAR=18/CFG=1 evaluation for one E3 milestone."""
import argparse, importlib.util, json, sys
from pathlib import Path
from types import MethodType
import torch

ROOT=Path(__file__).resolve().parents[3]
BASE=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')

def main():
    p=argparse.ArgumentParser();p.add_argument('--relative-update',type=int,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--device',type=int,default=3)
    p.add_argument('--run-root',type=Path,required=True);a=p.parse_args()
    src=ROOT/'experiments/from_scratch/scripts/eval_phase6_64.py'
    spec=importlib.util.spec_from_file_location('e3_native64_base',src);ev=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ev;spec.loader.exec_module(ev)
    run=a.run_root/f'u{a.relative_update:05d}'/f'seed{a.seed}'
    ev.ROOT=ROOT;ev.DEVICE_INDEX=a.device;ev.EVAL_SEED=a.seed;ev.OUT_DIR=run;ev.GEN_DIR=run/'generations'
    ev.SUBSET_PATH=ROOT/'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
    ev.REF_NPZ=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    ckbase=Path('/disk2/janine/endpoint_recon_preflight/arm_B_96500/latest.tar')
    ckroot=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/restart_from_B')
    # eval_phase6_64.py uses this exact tag to build paired contrasts against
    # the common initializer in its per-motion bootstrap code.
    ev.MODELS_TO_EVAL={'baseline_101000':ckbase,**{f'{arm}_plus{a.relative_update}':ckroot/arm/f'update{a.relative_update:06d}.tar' for arm in 'ABC'}}
    factory=ev.MARDM_models['MARDM-DDPM-XL']
    def wrapped(*args,**kwargs):
        m=factory(*args,**kwargs); native=m.generate
        def configured(self,*gargs,**gkwargs):
            gkwargs.update(timesteps=18,cond_scale=1.0,temperature=1.0,hard_pseudo_reorder=False)
            return native(*gargs,**gkwargs)
        m.generate=MethodType(configured,m);return m
    ev.MARDM_models['MARDM-DDPM-XL']=wrapped
    try: ev.main()
    finally: ev.MARDM_models['MARDM-DDPM-XL']=factory
    meta={'relative_update':a.relative_update,'seed':a.seed,'outer_MAR_iterations':18,'inner_DDPM_steps':50,
      'CFG':1.0,'temperature':1.0,'device':torch.cuda.get_device_name(a.device),
      'source_panel':'established stratified 64-motion panel','checkpoints':{k:str(v) for k,v in ev.MODELS_TO_EVAL.items()},
      'original_pretrained_reference':'reuse paired two-seed MAR18 CFG1 artifacts and metrics from diagnostics/cfg_origin'}
    (run/'e3_screen_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
if __name__=='__main__':main()

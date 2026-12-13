#!/usr/bin/env python3
"""Native generation screen for Stage 6 checkpoints.

Reuses the established 64-item evaluator, overriding only the checkpoint list
and requested native MARDM (outer iterations, CFG) arguments. Saves each latent
sequence before AE decoding so the outputs can be re-scored independently.
"""
import argparse
import importlib.util
import json
import sys
from types import MethodType
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PILOT = Path('/disk2/janine/endpoint_recon_preflight/probabilistic_trajectory_stage6')
BASELINE = Path('/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outer-iterations', type=int, choices=[1, 18], required=True)
    p.add_argument('--cfg', type=float, choices=[1.0, 4.5], required=True)
    p.add_argument('--device', type=int, choices=[0, 2], required=True)
    p.add_argument('--seed', type=int, default=3407)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT))
    src = ROOT / 'experiments/from_scratch/scripts/eval_phase6_64.py'
    spec = importlib.util.spec_from_file_location('stage6_existing_eval64', src)
    ev = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ev
    spec.loader.exec_module(ev)

    tag = f'mar{a.outer_iterations}_cfg{a.cfg:g}'
    out = PILOT / 'generation_eval' / tag
    ev.ROOT = ROOT
    ev.DEVICE_INDEX = a.device
    ev.EVAL_SEED = a.seed
    ev.SUBSET_PATH = ROOT / 'experiments/from_scratch/diagnostics/representation_diagnostic/subset_64_manifest.json'
    ev.REF_NPZ = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
    ev.OUT_DIR = out
    ev.GEN_DIR = out / 'generations'
    ev.MODELS_TO_EVAL = {
        'baseline_101000': BASELINE,
        **{f'{arm}_101300': PILOT / f'arm_{arm}/latest.tar' for arm in 'ABCD'},
    }

    # eval_phase6_64 fixes the default sampler settings. Interpose on its public
    # generate call to select the requested settings while keeping the native
    # implementation, token order, noise, temperature, and batching untouched.
    factory = ev.MARDM_models['MARDM-DDPM-XL']
    call_tags = [f'{model}_{weights}' for model in ev.MODELS_TO_EVAL for weights in ('mardm', 'ema_mardm')]
    call_index = {'n': 0}
    def patched_factory(*args, **kwargs):
        model = factory(*args, **kwargs)
        native_generate = model.generate
        def configured_native_generate(self, *gargs, **gkwargs):
            gkwargs['timesteps'] = a.outer_iterations
            gkwargs['cond_scale'] = a.cfg
            gkwargs['temperature'] = 1.0
            gkwargs['hard_pseudo_reorder'] = False
            z = native_generate(*gargs, **gkwargs)
            gen_tag = call_tags[call_index['n']]
            call_index['n'] += 1
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f'{gen_tag}_latents.npz', latents=z.detach().cpu().numpy().astype(np.float32))
            return z
        model.generate = MethodType(configured_native_generate, model)
        return model
    ev.MARDM_models['MARDM-DDPM-XL'] = patched_factory
    try:
        # The established evaluator resets Torch CPU/CUDA seeds identically for
        # each checkpoint, so prompt and seed pairing is preserved across arms.
        ev.main()
    finally:
        ev.MARDM_models['MARDM-DDPM-XL'] = factory

    metadata = {
        'configuration': tag,
        'outer_mar_iterations': a.outer_iterations,
        'cfg': a.cfg,
        'inner_ddpm_steps': 50,
        'device': torch.cuda.get_device_name(a.device),
        'device_index': a.device,
        'python_version': sys.version.split()[0],
        'torch_version': torch.__version__,
        'torch_cuda_version': torch.version.cuda,
        'seed': a.seed,
        'effective_existing_evaluator_seed': a.seed,
        'temperature': 1.0,
        'hard_pseudo_reorder': False,
        'checkpoint_tags': call_tags,
        'primary_outputs': 'native MARDM generation; no guidance or geometry correction beyond requested CFG and MAR settings',
        'evaluation_panel': 'established stratified 64-motion development subset',
        'physical_evaluator_note': 'existing Phase 6 B6 probability and motion metric implementation; corrected coherent FFBS trajectory scoring is run separately',
    }
    (out / 'generation_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()

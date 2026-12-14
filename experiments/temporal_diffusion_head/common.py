"""Shared constructors and provenance helpers for temporal-head study."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/home/sogang/jaehoon/MARDM/temporal_diffusion_head_workspace')
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models


OFFICIAL_MARDM = Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
AE_CHECKPOINT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA_ROOT = Path('/disk4/jaehoon/HumanML3D')
PANEL_SOURCE = Path('/home/sogang/jaehoon/MARDM/physical_gradient_workspace/experiments/from_scratch/manifests/dev_panel_256.json')
ARTIFACT_ROOT = Path('/disk4/jaehoon/MARDM/temporal_diffusion_head')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_models(device, adapters=True):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing silent CPU fallback')
    ae_state = torch.load(AE_CHECKPOINT, map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_state['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)

    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=ae.output_emb_width, cond_mode='text', use_kl=False,
        contact_conditioning=False,
    )
    if adapters:
        model.DiffMLPs.net.add_temporal_adapter('T0', receptive_field=1)
        model.DiffMLPs.net.add_temporal_adapter('T1', receptive_field=5)
    checkpoint = torch.load(OFFICIAL_MARDM, map_location='cpu', weights_only=False)
    state = checkpoint['mardm'] if 'mardm' in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {k for k in missing if k.startswith('DiffMLPs.net.temporal_adapters.') or k.startswith('clip_model.')}
    if set(missing) != allowed_missing or unexpected:
        raise RuntimeError(f'Unexpected checkpoint mismatch: missing={missing[:12]}, unexpected={unexpected[:12]}')
    model.to(device)
    del checkpoint, state
    return ae, model, None


def capture_rng():
    return {
        'python': __import__('random').getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    __import__('random').setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def write_provenance(path):
    panel = json.loads(PANEL_SOURCE.read_text())['items'][:64]
    (ROOT / 'experiments/temporal_diffusion_head/manifests').mkdir(parents=True, exist_ok=True)
    (ROOT / 'experiments/temporal_diffusion_head/manifests/dev_panel64.json').write_text(
        json.dumps({'source': str(PANEL_SOURCE), 'source_sha256': sha256(PANEL_SOURCE),
                    'items': panel}, indent=2) + '\n')
    data = {
        'branch': 'research/temporal-diffusion-head',
        'official_mardm_checkpoint': str(OFFICIAL_MARDM),
        'official_mardm_sha256': sha256(OFFICIAL_MARDM),
        'autoencoder_checkpoint': str(AE_CHECKPOINT),
        'autoencoder_sha256': sha256(AE_CHECKPOINT),
        'training_mean': str(DATA_ROOT / 'Mean.npy'),
        'training_mean_sha256': sha256(DATA_ROOT / 'Mean.npy'),
        'training_std': str(DATA_ROOT / 'Std.npy'),
        'training_std_sha256': sha256(DATA_ROOT / 'Std.npy'),
        'panel_source': str(PANEL_SOURCE),
        'panel_source_sha256': sha256(PANEL_SOURCE),
        'panel64_count': len(panel),
        'device': str(torch.cuda.get_device_name(torch.cuda.current_device())) if torch.cuda.is_available() else 'unavailable',
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
    }
    (ROOT / 'experiments/temporal_diffusion_head/manifests/reproducibility.json').write_text(
        json.dumps(data, indent=2) + '\n')
    return data

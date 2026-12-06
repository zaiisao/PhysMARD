#!/usr/bin/env python
"""Verify parameter-shape compatibility and one shared random MARDM initialization."""
import hashlib, json, random
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from models.MARDM import MARDM_models

SEED=3407
OUT=Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch')

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def file_digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def make(name, direct_z0=False):
    seed_all()
    kw={'ae_dim':512, 'cond_mode':'text'}
    if direct_z0: kw['diffmlps_predict_xstart']=True
    return MARDM_models[name](**kw)

a=make('MARDM-DDPM-XL')
b=make('MARDM-SiT-XL')
c=make('MARDM-DDPM-XL', direct_z0=True)
sa={k:v.detach().cpu() for k,v in a.state_dict().items() if not k.startswith('clip_model.')}
sb={k:v.detach().cpu() for k,v in b.state_dict().items() if not k.startswith('clip_model.')}
sc={k:v.detach().cpu() for k,v in c.state_dict().items() if not k.startswith('clip_model.')}
assert set(sa)==set(sb), (set(sa)-set(sb),set(sb)-set(sa))
shape_mismatch={k:(list(sa[k].shape),list(sb[k].shape)) for k in sa if sa[k].shape!=sb[k].shape}
assert not shape_mismatch, shape_mismatch
not_equal=[k for k in sa if not torch.equal(sa[k],sb[k])]
assert not not_equal, not_equal[:10]
assert set(sa)==set(sc)
direct_different=[k for k in sa if not torch.equal(sa[k],sc[k])]
assert not direct_different, direct_different[:10]
clip_a={k:v.detach().cpu() for k,v in a.state_dict().items() if k.startswith('clip_model.')}
clip_b={k:v.detach().cpu() for k,v in b.state_dict().items() if k.startswith('clip_model.')}
assert set(clip_a)==set(clip_b)
clip_different=[k for k in clip_a if not torch.equal(clip_a[k],clip_b[k])]
assert not clip_different
path=OUT/'initialization_common.pt'
torch.save({'mardm':sa,'seed':SEED,'source_commit':'4579ec83a97340f5bffcad71ccbc212c0735028d','parameterization':'not encoded in weights; DDPM epsilon/SIT velocity share compatible prediction head shape'},path)
manifest={'seed':SEED,'source_commit':'4579ec83a97340f5bffcad71ccbc212c0735028d','DDPM_trainable_parameters':sum(p.numel() for k,p in a.named_parameters() if p.requires_grad and not k.startswith('clip_model.')),'SiT_trainable_parameters':sum(p.numel() for k,p in b.named_parameters() if p.requires_grad and not k.startswith('clip_model.')),'DDPM_all_parameters_including_frozen_CLIP':sum(p.numel() for p in a.parameters()),'SiT_all_parameters_including_frozen_CLIP':sum(p.numel() for p in b.parameters()),'state_keys_nonclip':len(sa),'exact_state_equality_nonclip':not not_equal,'exact_state_equality_CLIP':not clip_different,'exact_state_equality_DDPM_vs_direct_z0':not direct_different,'DDPM_direct_z0_non_equal_keys':direct_different,'shape_mismatches':shape_mismatch,'DDPM_SiT_non_equal_keys':not_equal,'initial_state_tensor_sha256':{k:digest(v) for k,v in sa.items()},'initialization_checkpoint':str(path),'initialization_checkpoint_bytes':path.stat().st_size,'initialization_checkpoint_sha256':file_digest(path),'DDPM_pretrained_generator_loaded':False,'SiT_pretrained_generator_loaded':False,'autoencoder_is_external_frozen_release':True}
(OUT/'manifests'/'initialization_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k!='initial_state_tensor_sha256'},indent=2))
del a,b,c,sa,sb,sc,clip_a,clip_b

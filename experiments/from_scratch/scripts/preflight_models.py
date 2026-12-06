#!/usr/bin/env python3
"""Real HumanML3D train-batch forward/backward/update/sample preflight."""
import copy, json, random, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.datasets import Text2MotionDataset
from torch.utils.data._utils.collate import default_collate
from utils.train_utils import update_ema

torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
SEED=3407; dev=torch.device('cuda:0')
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
root=Path('/disk4/jaehoon/HumanML3D')
mean=np.load(root/'Mean.npy'); std=np.load(root/'Std.npy')
ds=Text2MotionDataset(mean,std,str(root/'train.txt'),'t2m',str(root/'new_joint_vecs'),str(root/'texts'),4,196,20,evaluation=False)
batch=default_collate([ds[i] for i in range(64)])
captions,motion,lengths=batch
ae=AE_models['AE_Model'](input_width=67)
ck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
ae.load_state_dict(ck['ae']); ae.eval().to(dev)
for p in ae.parameters(): p.requires_grad_(False)
motion=motion.float().to(dev); lengths=lengths.to(dev,dtype=torch.long)
with torch.no_grad(): z=ae.encode(motion)
init=torch.load(ROOT/'experiments/from_scratch/initialization_common.pt',map_location='cpu',weights_only=False)['mardm']
results=[]
for arm,name,direct in [('A_DDPM_EPS','MARDM-DDPM-XL',False),('B_SIT','MARDM-SiT-XL',False),('C_DDPM_Z0','MARDM-DDPM-XL',True)]:
    torch.cuda.reset_peak_memory_stats(dev)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    kw={'ae_dim':512,'cond_mode':'text'}
    if direct: kw['diffmlps_predict_xstart']=True
    model=MARDM_models[name](**kw).to(dev)
    miss,unexp=model.load_state_dict(init,strict=False)
    assert not unexp and all(k.startswith('clip_model.') for k in miss)
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,betas=(0.9,0.99),weight_decay=1e-5)
    group_names=['DiffMLPs.net.final_layer.linear.weight','MARTransformer.0.attn.query.weight']
    before={k:dict(model.named_parameters())[k].detach().clone() for k in group_names}
    step_rows=[]
    for step in range(5):
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss=model.forward_loss(z,captions,lengths//4)
        assert torch.isfinite(loss)
        loss.backward()
        norms={}
        for group in ['DiffMLPs.','MARTransformer.','input_process.','cond_emb.']:
            sq=sum((p.grad.detach().float().square().sum() for n,p in model.named_parameters() if n.startswith(group) and p.grad is not None),torch.zeros((),device=dev))
            norms[group]=float(sq.sqrt())
        assert all(np.isfinite(v) for v in norms.values())
        assert norms['DiffMLPs.']>0
        optimizer.step(); update_ema(model,ema,0.9999)
        step_rows.append({'step':step+1,'loss':float(loss),'gradient_norms':norms})
    assert any(r['gradient_norms']['MARTransformer.']>0 for r in step_rows)
    assert any(r['gradient_norms']['cond_emb.']>0 for r in step_rows)
    deltas={k:float((dict(model.named_parameters())[k]-before[k]).norm()) for k in group_names}
    ema_delta=float((dict(ema.named_parameters())[group_names[0]]-dict(model.named_parameters())[group_names[0]]).norm())
    model.eval()
    with torch.no_grad():
        tokens=model.generate(['a person walks forward'],torch.tensor([8],device=dev),timesteps=2,cond_scale=4.5,temperature=1.0)
        decoded=ae.decode(tokens)
    assert tokens.shape==(1,512,8),tokens.shape
    assert decoded.shape==(1,32,67),decoded.shape
    results.append({'arm':arm,'losses_and_gradients':step_rows,'parameter_update_norms':deltas,'ema_vs_raw_head_norm':ema_delta,'generated_latent_shape':list(tokens.shape),'decoded_shape':list(decoded.shape),'peak_memory_bytes':torch.cuda.max_memory_allocated(dev),'finite_generation':bool(torch.isfinite(decoded).all())})
    del model,ema,optimizer,before,z,loss,decoded,tokens,step_rows,norms,deltas,ema_delta
    with torch.no_grad(): z=ae.encode(motion)
    torch.cuda.empty_cache()
out={'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'batch_size':64,'arms':results}
p=ROOT/'experiments/from_scratch/manifests/model_preflight_results.json'; p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/home/sogang/jaehoon/MARDM')
SANDBOX=Path('/tmp/MARDM-contact-cvae-sandbox')
RUN=SANDBOX/'experiments/contact_cvae/runs/joint16_seed20261028'
CKPT=RUN/'alpha_0p5/checkpoint_step_0032.pt'
DEVICE='cuda:3'
sys.path.insert(0,str(SANDBOX))
sys.path.insert(0,str(ROOT))

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

oldmod=load_module('archived_mardm_for_hybrid',ROOT/'private/physmard_source_review/MARDM_contact_conditioned_experimental.py')
old_diff=load_module('archived_diffmlps_for_hybrid',SANDBOX/'models/DiffMLPs.py')
oldmod.DiffMLPs_models=old_diff.DiffMLPs_models
runner=load_module('archived_minival_runner',ROOT/'private/physmard_source_review/joint_train_alpha_minivalidation.py')
runner.DEVICE=torch.device('cuda:3')
from models.MARDM import MARDM as PortMARDM
from models.contact_cvae import TextContactPrior
from models.AE import AE_models
from models.foot_contact_vae.inference import load_model as load_foot

torch.set_num_threads(4)
seed=20261028+100000
# Reproduce the archived model, data and latent preprocessing.
torch.manual_seed(20261028); torch.cuda.manual_seed_all(20261028)
ae_blob=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(ae_blob['ae'],strict=True); ae.to(DEVICE).eval().requires_grad_(False)
mean=np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype(np.float32)
std=np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype(np.float32)
foot=load_foot(DEVICE,SANDBOX/'models/foot_contact_vae/checkpoints/humanml3d_best.pt').eval().requires_grad_(True)
prior=TextContactPrior(text_dim=512,hidden_dim=256).to(DEVICE)
blob=torch.load(CKPT,map_location='cpu',weights_only=False)
prior.load_state_dict(blob['text_prior'],strict=True)

clip_path=str(SANDBOX/'cache/clip/ViT-B-32.pt')
kwargs=dict(ae_dim=512,cond_mode='text',latent_dim=1024,ff_size=4096,num_layers=1,
            num_heads=16,dropout=.2,clip_dim=512,diffmlps_batch_mul=4,
            diffmlps_model='DDPM-XL',cond_drop_prob=.1,clip_version=clip_path,
            use_kl=True,contact_conditioning=True)
old=oldmod.MARDM(**kwargs).to(DEVICE).eval()
new=PortMARDM(**kwargs).to(DEVICE).eval()
old.load_state_dict(blob['mardm'],strict=False); new.load_state_dict(blob['mardm'],strict=False)
ex=runner.load_example('000003','standing/reaching',ae,mean,std)

# Use the archived objective implementation and original random seeds, one batch, no optimizer step.
def run(model):
    model.zero_grad(set_to_none=True); foot.zero_grad(set_to_none=True); prior.zero_grad(set_to_none=True)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    loss,metrics,q,p,order,stats=runner.objective(model,foot,prior,ex,.5,seed,copies=1)
    loss.backward()
    grads={name:param.grad.detach().clone() for name,param in model.named_parameters()
           if param.grad is not None and name in ('contact_adapter.geometry.0.weight',
           'contact_adapter.state_projection.weight','ar_index_embedding.weight',
           'MARTransformer.0.attn.query.weight','DiffMLPs.net.input_layer.weight')}
    return loss.detach(),metrics,q,p,order,grads

oldout=run(old); newout=run(new)
metrics=sorted(set(oldout[1])&set(newout[1]))
metric_errors={k:abs(float(oldout[1][k])-float(newout[1][k])) for k in metrics}
grad_errors={k:float((oldout[5][k]-newout[5][k]).abs().max()) for k in oldout[5]}
out={'checkpoint':str(CKPT),'motion_id':'000003','device':torch.cuda.get_device_name(DEVICE),
     'alpha':.5,'updates':0,'losses':[float(oldout[0].cpu()),float(newout[0].cpu())],
     'metric_abs_errors':metric_errors,'gradient_max_abs_errors':grad_errors,
     'sampled_geometry_max_abs_error':float((oldout[2]['geometry']-newout[2]['geometry']).abs().max()),
     'sampled_contact_states_equal':bool(torch.equal(oldout[2]['contact_states'],newout[2]['contact_states'])),
     'sampled_prior_geometry_max_abs_error':float((oldout[3]['geometry']-newout[3]['geometry']).abs().max()),
     'sampled_prior_states_equal':bool(torch.equal(oldout[3]['contact_states'],newout[3]['contact_states'])),
     'ar_order_equal':bool(torch.equal(oldout[4],newout[4]))}
path=ROOT/'private/experiments/archived_hybrid_objective_parity.json'
path.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))

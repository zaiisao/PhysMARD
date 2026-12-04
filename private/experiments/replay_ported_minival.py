"""Replay the archived 32-step alpha mini-validation with ported MARDM code."""
import importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/home/sogang/jaehoon/MARDM')
SANDBOX=Path('/tmp/MARDM-contact-cvae-sandbox')
DATA=Path('/disk4/jaehoon/HumanML3D')
RUN=SANDBOX/'experiments/contact_cvae/runs/joint16_seed20261028'
OUT=ROOT/'private/experiments/ported_minival_replay'
DEVICE=torch.device('cuda:3'); SEED=20261028; ALPHAS=(1.,.5,0.)
TRAIN_IDS=('000003','000005','000034','000002','000036','001257','000011','000017','000527','000015','000671','000596','000047','000023','000009','000007')
TRAIN_TAGS=('standing/reaching','walking','running/jumping','jumping','turning','sliding','balance','kicking','dancing','bending','lying','crouching','reaching','stepping','waving','uneven gait')
VAL_IDS=('000382','000211','000133','000550','001742','001583')
VAL_TAGS=('standing','walking','running/jumping','side-step','sliding','sitting')

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

sys.path[:0]=[str(ROOT),str(SANDBOX)]
runner=load_module('archived_minival_runner_for_port',ROOT/'private/physmard_source_review/joint_train_alpha_minivalidation.py')
runner.DEVICE=DEVICE
runner.DATA=DATA
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.contact_cvae import TextContactPrior
from models.foot_contact_vae.inference import load_model as load_foot

OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=True
runner.seed_all(SEED)
mean=np.load(DATA/'Mean.npy').astype(np.float32); std=np.load(DATA/'Std.npy').astype(np.float32)
ae_blob=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location='cpu',weights_only=False)
ae=AE_models['AE_Model'](input_width=67); ae.load_state_dict(ae_blob['ae'],strict=True); ae.to(DEVICE).eval().requires_grad_(False); del ae_blob
foot=load_foot(DEVICE,SANDBOX/'models/foot_contact_vae/checkpoints/humanml3d_best.pt').eval().requires_grad_(True)
prior=TextContactPrior(text_dim=512,hidden_dim=256).to(DEVICE)
model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',use_kl=True,
    clip_version=str(SANDBOX/'cache/clip/ViT-B-32.pt'),contact_conditioning=True).to(DEVICE).eval()
initial=torch.load(RUN/'shared_initial.pt',map_location='cpu',weights_only=False)
model.load_state_dict(initial['mardm'],strict=False)
foot.load_state_dict(initial['foot'],strict=True); prior.load_state_dict(initial['text_prior'],strict=True)
for name,p in model.named_parameters(): p.requires_grad_(not name.startswith('clip_model.'))
train=[runner.load_example(mid,tag,ae,mean,std) for mid,tag in zip(TRAIN_IDS,TRAIN_TAGS)]
val=[runner.load_example(mid,tag,ae,mean,std) for mid,tag in zip(VAL_IDS,VAL_TAGS)]

def state_cpu(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items() if not k.startswith('clip_model.')}

def validate(alpha):
    rows=[]; model.eval(); foot.eval(); prior.eval()
    with torch.no_grad():
        for i,ex in enumerate(val):
            seed=SEED+20000+i; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            _,metrics,q,p,order,stats=runner.objective(model,foot,prior,ex,alpha,seed,copies=4)
            rows.append({'motion_id':ex['motion_id'],'tag':ex['tag'],'caption':ex['caption'],'seed':seed,
                         'order':order[0].cpu().tolist(),**metrics})
    return rows

results={'seed':SEED,'device':torch.cuda.get_device_name(DEVICE),'initial_validation':{},'final_validation':{},'training':{},'checkpoint_differences':{}}
for alpha in ALPHAS:
    results['initial_validation'][str(alpha)]=validate(alpha)
curves={}; order_rng=random.Random(SEED+70); start=time.time()
for alpha in ALPHAS:
    initial=torch.load(RUN/'shared_initial.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(initial['mardm'],strict=False); foot.load_state_dict(initial['foot'],strict=True); prior.load_state_dict(initial['text_prior'],strict=True)
    model.eval(); foot.eval(); prior.train()
    for name,p in model.named_parameters(): p.requires_grad_(not name.startswith('clip_model.'))
    foot.requires_grad_(True)
    optimizer=torch.optim.AdamW([p for module in (model,foot,prior) for p in module.parameters() if p.requires_grad],lr=1e-6)
    schedule=[]; curve=[]
    for epoch in range(2):
        ids=list(range(len(train))); order_rng.shuffle(ids); schedule.append([TRAIN_IDS[i] for i in ids])
        for pos,idx in enumerate(ids):
            step=epoch*len(train)+pos+1; ex=train[idx]; seed=SEED+100000+epoch*1000+idx
            optimizer.zero_grad(set_to_none=True); torch.manual_seed(seed)
            loss,metrics,q,p,order,stats=runner.objective(model,foot,prior,ex,alpha,seed,copies=1)
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params'] if p.grad is not None],1.)
            optimizer.step()
            row={'step':step,'epoch':epoch+1,'motion_id':ex['motion_id'],'sample_seed':seed,
                 'order':order[0].cpu().tolist(),'global_preclip_gradient_norm':float(grad_norm.cpu()),**metrics}
            curve.append(row)
            print(f'alpha={alpha:g} {step}/32 {ex["motion_id"]} loss={float(loss.detach()):.4f}',flush=True)
            if step%16==0:
                path=OUT/f'alpha_{str(alpha).replace(".","p")}_step_{step:04d}.pt'
                torch.save({'mardm':state_cpu(model),'foot':state_cpu(foot),'text_prior':state_cpu(prior),
                            'alpha':alpha,'step':step,'seed':SEED},path)
    curves[str(alpha)]=curve
    results['final_validation'][str(alpha)]=validate(alpha)
    results['training'][str(alpha)]={'schedule':schedule,'curve':curve}
    del optimizer; torch.cuda.empty_cache()
results['elapsed_seconds']=time.time()-start
# Compare the port replay to the archived 32-step weights and all corresponding scalar curves.
archived_curves=json.loads((RUN/'training_curves.json').read_text())['curves']
for alpha in ALPHAS:
    tag=str(alpha).replace('.','p'); saved=torch.load(RUN/f'alpha_{tag}/checkpoint_step_0032.pt',map_location='cpu',weights_only=False)
    port=torch.load(OUT/f'alpha_{tag}_step_0032.pt',map_location='cpu',weights_only=False)
    diffs={}
    for component in ('mardm','foot','text_prior'):
        diffs[component]=max(float((saved[component][k].float()-port[component][k].float()).abs().max()) for k in saved[component])
    results['checkpoint_differences'][str(alpha)]=diffs
    oldrows=archived_curves[str(alpha)]
    curve_errors=[]
    for oldrow,newrow in zip(oldrows,curves[str(alpha)]):
        for key in ('cvae_nll_bound','gsnn_nll_bound','cvae_base_objective','gsnn_base_objective','loss'):
            curve_errors.append(abs(float(oldrow[key])-float(newrow[key])))
    results['checkpoint_differences'][str(alpha)]['max_training_metric_abs_error']=max(curve_errors)
(OUT/'ported_minival_replay.json').write_text(json.dumps(results,indent=2))
print('REPLAY COMPLETE',json.dumps({'elapsed_seconds':results['elapsed_seconds'],'checkpoint_differences':results['checkpoint_differences'],'output':str(OUT/'ported_minival_replay.json')},indent=2))

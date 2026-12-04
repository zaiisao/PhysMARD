import importlib.util, json, math, sys
from pathlib import Path
import torch

ROOT=Path('/home/sogang/jaehoon/MARDM')
RUN=Path('/tmp/MARDM-contact-cvae-sandbox/experiments/contact_cvae/runs/joint16_seed20261028')
CKPT=RUN/'alpha_0p5/checkpoint_step_0032.pt'
DEVICE='cuda:3'
sys.path.insert(0, str(ROOT))
spec=importlib.util.spec_from_file_location('archived_experimental_mardm', ROOT/'private/physmard_source_review/MARDM_contact_conditioned_experimental.py')
oldmod=importlib.util.module_from_spec(spec); spec.loader.exec_module(oldmod)
diff_spec=importlib.util.spec_from_file_location('archived_experimental_diffmlps', Path('/tmp/MARDM-contact-cvae-sandbox/models/DiffMLPs.py'))
old_diff=importlib.util.module_from_spec(diff_spec); diff_spec.loader.exec_module(old_diff)
oldmod.DiffMLPs_models=old_diff.DiffMLPs_models
from models.MARDM import MARDM as PortMARDM

torch.set_num_threads(4)
torch.manual_seed(7654); torch.cuda.manual_seed_all(7654)
clip_path=str(Path('/tmp/MARDM-contact-cvae-sandbox/cache/clip/ViT-B-32.pt'))
kwargs=dict(ae_dim=512, cond_mode='text', latent_dim=1024, ff_size=4096,
            num_layers=1, num_heads=16, dropout=.2, clip_dim=512,
            diffmlps_batch_mul=4, diffmlps_model='DDPM-XL', cond_drop_prob=.1,
            clip_version=clip_path, use_kl=True, contact_conditioning=True)
old=oldmod.MARDM(**kwargs).to(DEVICE).eval()
new=PortMARDM(**kwargs).to(DEVICE).eval()
blob=torch.load(CKPT,map_location='cpu',weights_only=False)
old_load=old.load_state_dict(blob['mardm'],strict=False)
new_load=new.load_state_dict(blob['mardm'],strict=False)
print('old load missing/unexpected',len(old_load.missing_keys),old_load.unexpected_keys)
print('new load missing/unexpected',len(new_load.missing_keys),new_load.unexpected_keys)
assert old_load.missing_keys==new_load.missing_keys and old_load.unexpected_keys==new_load.unexpected_keys

generator=torch.Generator(device=DEVICE).manual_seed(810)
latents=torch.randn(1,512,8,device=DEVICE,generator=generator)
lengths=torch.tensor([8],device=DEVICE)
geometry=torch.tensor([[.08,.035,.09,.08,.035,.09,.08,.035,.09,.08,.035,.09]],device=DEVICE)
states=torch.randint(0,7,(1,2,32),device=DEVICE,generator=generator)
order=torch.tensor([[3,0,6,1,5,2,7,4]],device=DEVICE)
captions=['a person walks slowly forward then turns left']
with torch.no_grad():
    old_cond=old.encode_text(captions); new_cond=new.encode_text(captions)
    target=latents.permute(0,2,1).gather(1,order[...,None].expand(-1,-1,512))
    padding=torch.zeros(1,8,dtype=torch.bool,device=DEVICE)
    old_ctx=old._ar_context(target,old_cond,padding,geometry,states,order)
    new_ctx=new._ar_context(target,new_cond,padding,geometry,states,order)
ctx_error=float((old_ctx-new_ctx).abs().max())
print('context max abs error',ctx_error)

# Compare a single stochastic AR ELBO call with identical random streams.
torch.manual_seed(22331); torch.cuda.manual_seed_all(22331)
a=old.forward_autoregressive_nll(latents,captions,lengths,geometry=geometry,contact_states=states,order=order,copies=1)
torch.manual_seed(22331); torch.cuda.manual_seed_all(22331)
b=new.forward_autoregressive_nll(latents,captions,lengths,geometry=geometry,contact_states=states,order=order,copies=1,condition=new_cond)
keys=['per_example_nll_bound','diffusion_nll_bound','terminal_prior_nll']
errors={k:float((a[k]-b[k]).abs().max()) for k in keys}
print('ELBO metric max abs errors',errors)
print('ELBO old/new', {k:[float(a[k].detach().cpu().reshape(-1)[0]),float(b[k].detach().cpu().reshape(-1)[0])] for k in keys})
print('prediction outputs same keys?', set(a)==set(b))

# Compare gradients of the same ELBO objective for representative shared parameters.
torch.manual_seed(22331); torch.cuda.manual_seed_all(22331)
old.zero_grad(set_to_none=True)
old_loss=old.forward_autoregressive_nll(latents,captions,lengths,geometry=geometry,contact_states=states,order=order)['nll_bound']
old_loss.backward()
old_grads={k:p.grad.detach().clone() for k,p in old.named_parameters() if p.grad is not None and k in ['contact_adapter.geometry.0.weight','contact_adapter.state_projection.weight','ar_index_embedding.weight','MARTransformer.0.attn.query.weight','DiffMLPs.net.input_layer.weight']}
torch.manual_seed(22331); torch.cuda.manual_seed_all(22331)
new.zero_grad(set_to_none=True)
new_loss=new.forward_autoregressive_nll(latents,captions,lengths,geometry=geometry,contact_states=states,order=order,condition=new_cond)['nll_bound']
new_loss.backward()
new_grads={k:p.grad.detach() for k,p in new.named_parameters() if p.grad is not None and k in old_grads}
grad_errors={k:float((old_grads[k]-new_grads[k]).abs().max()) for k in old_grads}
print('gradient max abs errors',grad_errors)

# One-token ancestral generation checks the complete AR sampler with the archived DiffMLPs.
short_lengths=torch.tensor([1],device=DEVICE)
short_order=torch.tensor([[0]],device=DEVICE)
torch.manual_seed(44991); torch.cuda.manual_seed_all(44991)
old_sample=old.generate_autoregressive(captions,short_lengths,geometry=geometry,
    contact_states=states,order=short_order,temperature=1.)
torch.manual_seed(44991); torch.cuda.manual_seed_all(44991)
new_sample=new.generate_autoregressive(captions,short_lengths,geometry=geometry,
    contact_states=states,order=short_order,temperature=1.)
sample_error=float((old_sample-new_sample).abs().max())
print('one-token generated latent max abs error',sample_error)

out={'checkpoint':str(CKPT),'device':torch.cuda.get_device_name(DEVICE),'context_max_abs_error':ctx_error,
     'elbo_metric_max_abs_errors':errors,'gradient_max_abs_errors':grad_errors,
     'one_token_generated_latent_max_abs_error':sample_error,
     'old_loss':float(old_loss.detach().cpu()),'new_loss':float(new_loss.detach().cpu()),
     'old_state_missing':old_load.missing_keys,'new_state_missing':new_load.missing_keys}
path=ROOT/'private/experiments/archived_port_parity.json'; path.write_text(json.dumps(out,indent=2)); print('saved',path)

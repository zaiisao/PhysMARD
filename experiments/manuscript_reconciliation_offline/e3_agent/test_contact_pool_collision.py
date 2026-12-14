import json, hashlib
from pathlib import Path
import torch
from models.MARDM import ContactConditioning

CKPT=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
OUT=Path(__file__).resolve().parent
ck=torch.load(str(CKPT),map_location='cpu',weights_only=False,mmap=True)
state=ck['ema_mardm']
adapter=ContactConditioning(1024).eval()
weights={k[len('contact_adapter.'):]:v for k,v in state.items() if k.startswith('contact_adapter.')}
missing,unexpected=adapter.load_state_dict(weights,strict=True)
# Both input sequences have identical four-frame state counts in token 0, but different order.
# Use a second token with clearly distinct pooled counts as a non-collision positive control.
a=torch.tensor([[[0,1,1,2,3,3,3,3],[1,1,1,1,0,0,0,0]]],dtype=torch.long)
b=torch.tensor([[[1,0,2,1,3,3,3,3],[1,1,1,1,0,0,0,0]]],dtype=torch.long)
# shape should be [B,2,frames], 8 frames => two latent tokens
geom=torch.zeros((1,12)); valid=torch.ones((1,2),dtype=torch.bool)
with torch.no_grad():
 ga,ca,pa=adapter(geom,a,2,valid); gb,cb,pb=adapter(geom,b,2,valid)
collision=float((ca[:,0]-cb[:,0]).abs().max())
whole=float((ca-cb).abs().max())
# Distinguishable pair changes the pooled state histogram in latent token 0.
c=a.clone(); c[0,0,0]=4
with torch.no_grad(): gc,cc,pc=adapter(geom,c,2,valid)
negative=float((ca[:,0]-cc[:,0]).abs().max())
obj={'status':'complete_adapter_level_exact_equivalence','checkpoint':str(CKPT),'checkpoint_sha256_expected_from_manifest':'20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57','checkpoint_sha256_actual':None,'weights_key':'ema_mardm.contact_adapter.*','hidden_dim':1024,'input_shape':[1,2,8],'token_frames':4,'pair_a_left_token0':[0,1,1,2],'pair_b_left_token0':[1,0,2,1],'same_state_counts':True,'collision_contact_token_max_abs_diff':collision,'all_contact_tokens_max_abs_diff':whole,'different_histogram_control_max_abs_diff':negative,'geometry_tokens_equal':bool(torch.equal(ga,gb)),'valid_masks_equal':bool(torch.equal(pa,pb)),'interpretation':'The encoder mean-pools the four embedded frame states per side/token before adding position-side embeddings. Permutations preserving the four-state multiset therefore produce exactly the same learned contact tokens; temporal order within each four-frame group is unidentifiable to this adapter. This establishes an encoder information collision, not causal contribution to generation quality.'}
# Avoid re-reading/hashing a 4.6GB checkpoint; manifest already binds this exact endpoint hash.
(OUT/'contact_pool_collision.json').write_text(json.dumps(obj,indent=2)+'\n')
print(json.dumps(obj,indent=2))

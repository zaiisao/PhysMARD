#!/usr/bin/env python3
"""Compare a two-step uninterrupted run with one-step save plus exact resume."""
import json
from pathlib import Path
import torch

base=Path('/disk1/jaehoon/MARDM/repro_preflight_tmp')
a=torch.load(str(base/'split/latest.tar'),map_location='cpu',mmap=True,weights_only=False)
b=torch.load(str(base/'continuous/latest.tar'),map_location='cpu',mmap=True,weights_only=False)
def cmp_tree(x,y,path=''):
    mismatches=[]
    if isinstance(x,torch.Tensor) and isinstance(y,torch.Tensor):
        if x.shape!=y.shape or x.dtype!=y.dtype or not torch.equal(x,y): mismatches.append(path)
    elif isinstance(x,dict) and isinstance(y,dict):
        if x.keys()!=y.keys(): mismatches.append(path+':keys')
        else:
            for k in x: mismatches+=cmp_tree(x[k],y[k],path+'/'+str(k))
    elif isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):
        if len(x)!=len(y): mismatches.append(path+':len')
        else:
            for i,(xx,yy) in enumerate(zip(x,y)): mismatches+=cmp_tree(xx,yy,path+'/'+str(i))
    elif isinstance(x,np.ndarray) and isinstance(y,np.ndarray):
        if x.dtype!=y.dtype or x.shape!=y.shape or not np.array_equal(x,y): mismatches.append(path)
    elif x!=y:
        mismatches.append(path)
    return mismatches
import numpy as np
keys=['mardm','ema_mardm','opt_mardm','scheduler','epoch','total_it','sample_presentations','epoch_order','cursor','rng']
out={'compared_fields':keys,'field_mismatches':{},'sample_fingerprints_equal':False}
for k in keys:
    out['field_mismatches'][k]=cmp_tree(a[k],b[k],k)
fp_a=[x.split() for x in (base/'split/sample_stream.sha256').read_text().splitlines()]
fp_b=[x.split() for x in (base/'continuous/sample_stream.sha256').read_text().splitlines()]
out['sample_fingerprints_equal']=fp_a==fp_b
out['fingerprints_split']=fp_a; out['fingerprints_continuous']=fp_b
out['exact_state_match']=all(not v for v in out['field_mismatches'].values()) and out['sample_fingerprints_equal']
path=Path('/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/manifests/resume_equivalence.json')
path.write_text(json.dumps(out,indent=2,default=str)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['field_mismatches']},indent=2,default=str))
if not out['exact_state_match']:
    print(json.dumps({k:v[:10] for k,v in out['field_mismatches'].items() if v},indent=2))
    raise SystemExit(1)

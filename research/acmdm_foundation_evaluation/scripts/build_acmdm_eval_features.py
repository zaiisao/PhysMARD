#!/usr/bin/env python3
"""Convert saved ACMDM XYZ generations to the official HumanML3D 67D evaluator space."""
import json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];VENDOR=ROOT/'third_party/ACMDM';os.chdir(VENDOR);sys.path.insert(0,str(VENDOR))
if not hasattr(np,'float'):np.float=float
from utils.back_process import back_process
OUT=ROOT/'research/acmdm_foundation_evaluation';MEAN=np.load('/disk4/jaehoon/HumanML3D/Mean.npy');STD=np.load('/disk4/jaehoon/HumanML3D/Std.npy')
panel=json.loads((OUT/'manifests/screening_panel_128.json').read_text())['items'];dest=OUT/'artifacts/generated/acmdm_eval_features';dest.mkdir(parents=True,exist_ok=True)
items=[]
for p in sorted((OUT/'artifacts/generated/acmdm_s').glob('ACMDM_S_cfg*_seed*.npz')):
    d=np.load(p,allow_pickle=False);x=d['joints'];lens=d['lengths'];features=np.zeros((len(lens),196,67),np.float32);effective=[]
    for i,L in enumerate(lens):
        L=int(L); raw=np.asarray(back_process(x[i,:L].copy()),np.float32)
        n=min(L-1,len(raw));features[i,:n]=(raw[:n]-MEAN)/STD
        # pad one frame by repeating the last recovered feature for valid-length compatibility
        if n:features[i,n:L]=features[i,n-1]
        effective.append(n)
    out=dest/(p.stem+'_features.npz');np.savez_compressed(out,train_normalized_motions=features,lengths=lens.astype(np.int32),effective_feature_lengths=np.asarray(effective,np.int32),motion_ids=d['motion_ids'],captions=d['captions'],panel_indices=d['panel_indices'],cfg=d['cfg'],seed=d['seed'])
    items.append({'source':str(p.relative_to(ROOT)),'output':str(out.relative_to(ROOT)),'count':len(lens),'normalization':'HumanML3D /disk4/HumanML3D Mean.npy and Std.npy','feature_conversion':'official ACMDM utils.back_process.back_process, first 67 RIC features; 20 fps','feature_lengths':'T-1 produced by root velocity extraction; last feature repeated only for stored shape, evaluator uses effective length T-1'})
rec=np.load(OUT/'artifacts/reconstructions/acmdm_ae_reconstruction_panel128.npz',allow_pickle=False);motions=rec['reconstructed_xyz'];lens=rec['lengths'];features=np.zeros((len(lens),196,67),np.float32);effective=[]
for i,L in enumerate(lens):
    L=int(L);raw=np.asarray(back_process(motions[i,:L].copy()),np.float32);n=min(L-1,len(raw));features[i,:n]=(raw[:n]-MEAN)/STD
    if n:features[i,n:L]=features[i,n-1]
    effective.append(n)
out=dest/'ACMDM_AE_features.npz';np.savez_compressed(out,train_normalized_motions=features,lengths=lens.astype(np.int32),effective_feature_lengths=np.asarray(effective,np.int32),motion_ids=rec['motion_ids'],captions=rec['captions'],panel_indices=rec['panel_indices'])
items.append({'source':'artifacts/reconstructions/acmdm_ae_reconstruction_panel128.npz','output':str(out.relative_to(ROOT)),'count':len(lens),'normalization':'HumanML3D /disk4/HumanML3D Mean.npy and Std.npy','feature_conversion':'official ACMDM utils.back_process.back_process, first 67 RIC features; 20 fps','feature_lengths':'T-1 produced by root velocity extraction; evaluator uses effective length T-1'})
manifest={'conditions':items,'training_mean_sha256':__import__('hashlib').sha256(open('/disk4/jaehoon/HumanML3D/Mean.npy','rb').read()).hexdigest(),'training_std_sha256':__import__('hashlib').sha256(open('/disk4/jaehoon/HumanML3D/Std.npy','rb').read()).hexdigest()}
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'feature_arrays':len(items),'out':str(dest)},indent=2))

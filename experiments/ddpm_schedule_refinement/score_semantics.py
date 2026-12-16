#!/usr/bin/env python3
"""Score saved refined-DDPM motions with the repository's existing evaluator."""
import csv,json,re,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/physical_failure_attribution'))
from evaluate_training_matched import DATA,PANEL
from physmard_attention_generation_probe import semantic_scores

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--primary',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
    panel=json.loads(PANEL.read_text())['items'];ref=np.load('/disk4/jaehoon/physmard_scheme1_joint_training_20261216/generation/J0/J0_ema_step1000_generated.npz',allow_pickle=False)
    item_by_id={str(ref['motion_ids'][i]):panel[int(ref['panel_index'][i])] for i in np.flatnonzero(ref['plan']=='natural')}
    mean=np.load(Path(DATA)/'Mean.npy').astype('f');std=np.load(Path(DATA)/'Std.npy').astype('f')
    em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype('f');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype('f')
    arrays=[];items=[];lengths=[];records=[]
    patterns=[(a.primary,re.compile(r'^(J[023])_(\d+)_(fractional|nearest)_(\d+)\.npz$')),(a.original,re.compile(r'^(MARDM_EPS)_(\d+)_(fractional|nearest)_(\d+)\.npz$'))]
    for folder,pat in patterns:
        for path in sorted(folder.glob('*.npz')):
            match=pat.match(path.name)
            if not match:continue
            arm,n,mode,seed=match.group(1),int(match.group(2)),match.group(3),int(match.group(4))
            z=np.load(path,allow_pickle=False);feat=z['normalized_features'];lens=z['lengths'].astype(int);ids=z['ids'].astype(str)
            if feat.ndim!=3 or feat.shape[0]!=len(ids):raise ValueError(f'bad feature alignment in {path}')
            for k,mid in enumerate(ids):
                item=item_by_id[mid];arrays.append(feat[k].astype('f')*std[None,:]+mean[None,:]);items.append(item);lengths.append(int(lens[k]))
                records.append(dict(arm=arm,steps=n,mode=mode,seed=seed,id=mid,caption=item['caption']))
    scores=semantic_scores(arrays,items,np.asarray(lengths),em,es,dev,16)
    for r,(clip,dist) in zip(records,scores):r.update(clip_alignment=clip,matching_distance=dist)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    print('scored',len(records),'motions across',len({(r['arm'],r['steps'],r['mode']) for r in records}),'conditions')
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Add paired CLIP and matching-distance scores to saved native generations."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',nargs='+',required=True);ap.add_argument('--device',default='cuda:1');a=ap.parse_args()
    dev=torch.device(a.device);torch.cuda.set_device(dev); panel=json.loads(assets.PANEL.read_text())['items']
    mean=np.load(assets.EVAL/'eval_mean.npy').astype(np.float32);std=np.load(assets.EVAL/'eval_std.npy').astype(np.float32)
    for csv_path in a.inputs:
        path=Path(csv_path); rows=list(csv.DictReader(path.open(newline='')))
        arr=np.load(path.with_name(path.stem.replace('_per_case','_generated')+'.npz'),allow_pickle=False)
        items=[panel[int(r['panel_index'])] for r in rows]
        scores=probe.semantic_scores(arr['generated_physical'],items,arr['lengths'],mean,std,dev,32)
        for r,(clip,distance) in zip(rows,scores):r.update(clip_alignment=clip,matching_distance=distance)
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(f'Scored {len(rows)} motions in {path.name}.',flush=True)
if __name__=='__main__':main()

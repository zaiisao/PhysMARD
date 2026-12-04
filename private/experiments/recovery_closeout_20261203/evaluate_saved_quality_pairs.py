#!/usr/bin/env python3
"""Recompute paired quality quantities from saved validation arrays (no sampling)."""
import json, os, random, sys
from pathlib import Path
import numpy as np
import torch
SRC=Path('/tmp/physmard_validation_source_20261203'); sys.path.insert(0,str(SRC)); os.chdir(SRC)
from utils.evaluators import Evaluators
from utils.glove import GloVe
from utils.eval_utils import (calculate_activation_statistics,calculate_diversity,
    calculate_frechet_distance,calculate_R_precision,calculate_matching_score)
PANEL_DIR=Path('/home/sogang/jaehoon/MARDM/private/experiments/recovery_closeout_20261203')
ROOT=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
ARMS=['xstart_48k_ema','z0u_A_control','z0u_B_r0.1','z0u_C_r0.3','z0u_D_r1.0']

def text_tensors(rows,glove,device):
    we=[];po=[];lens=[]
    for r in rows:
        tok=['sos/OTHER']+r['tokens'][:20]+['eos/OTHER']; lens.append(len(tok)); tok+=['unk/OTHER']*(22-len(tok))
        a=[];b=[]
        for t in tok:
            x,y=glove[t];a.append(x[None]);b.append(y[None])
        we.append(np.concatenate(a));po.append(np.concatenate(b))
    return torch.tensor(np.stack(we),dtype=torch.float32,device=device),torch.tensor(np.stack(po),dtype=torch.float32,device=device),torch.tensor(lens,device=device)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--panel',type=Path,default=PANEL_DIR/'dev_panel_256.json');a=ap.parse_args()
    panel=json.loads(a.panel.read_text());rows=panel['items'];count=len(rows);device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ev=Evaluators('t2m',device);glove=GloVe(str(SRC/'glove'),'our_vab')
    refz=np.load(ROOT/f'validation_reference_panel_{count}.npz'); reference=refz['normalized_motions']; lens=refz['lengths']; caps=refz['captions'].astype(str); ids=refz['motion_ids'].astype(str)
    out={}
    for arm in ARMS:
        z=np.load(ROOT/arm/f'generated_dev_panel_{count}.npz'); pred=z['normalized_motions']
        if not(np.array_equal(z['lengths'],lens) and np.array_equal(z['captions'].astype(str),caps) and np.array_equal(z['motion_ids'].astype(str),ids)):
            raise ValueError('panel mismatch: '+arm)
        per=[]; re=[];ge=[]; clip=[]; top=[];match=[]
        with torch.no_grad():
            for start in range(0,len(rows),8):
                batch=rows[start:start+8]; batch=sorted(batch,key=lambda r:len(r['tokens'])+2,reverse=True); ix=np.array([r['panel_index'] for r in batch])
                words,pos,cl=text_tensors(batch,glove,device); L=torch.tensor([r['frames'] for r in batch],device=device); txt=[r['caption'] for r in batch]
                (et,er),(ct,cr)=ev.get_co_embeddings(words,pos,cl,txt,torch.from_numpy(reference[ix]).to(device),L)
                (et2,eg),(ct2,cg)=ev.get_co_embeddings(words,pos,cl,txt,torch.from_numpy(pred[ix]).to(device),L)
                # These embeddings are in the evaluator's matched, motion-length-sorted order.
                pr=calculate_R_precision(et2.cpu().numpy(),eg.cpu().numpy(),3,sum_all=False)
                md=calculate_matching_score(et2.cpu().numpy(),eg.cpu().numpy(),sum_all=False)
                ca=(ct2*cg).sum(-1).cpu().numpy()
                align_idx=np.argsort(L.cpu().numpy())[::-1]
                quality_by_ix={int(ix[align_idx[j]]):{'top1':float(pr[j,0]),'top2':float(pr[j,1]),'top3':float(pr[j,2]),'matching_distance':float(md[j])} for j in range(len(ix))}
                for j,panel_ix in enumerate(ix):
                    q=quality_by_ix[int(panel_ix)]
                    per.append({'panel_index':int(panel_ix),'motion_id':str(ids[panel_ix]),'category':rows[panel_ix]['category'],**q,'clip_alignment':float(ca[j])})
                re.append(er.cpu().numpy());ge.append(eg.cpu().numpy());clip.extend(ca.tolist());top.append(pr);match.extend(md.tolist())
        r=np.concatenate(re);g=np.concatenate(ge);rm,rc=calculate_activation_statistics(r);gm,gc=calculate_activation_statistics(g)
        fid=calculate_frechet_distance(rm,rc,gm,gc); random.seed(panel['selection_seed']);np.random.seed(panel['selection_seed'])
        div=calculate_diversity(g,100)
        prof_path=ROOT/arm/('quality_profile.json' if count==256 else f'quality_profile_{count}.json')
        profile=json.loads(prof_path.read_text())
        profile['quality']={'fid_dev_diagnostic':float(fid),'r_precision_top1_top2_top3':np.concatenate(top).mean(0).tolist(),'matching_distance':float(np.mean(match)),'diversity':float(div),'clip_alignment':float(np.mean(clip))}
        profile['paired_per_item_quality']=sorted(per,key=lambda x:x['panel_index'])
        prof_path.write_text(json.dumps(profile,indent=2)+'\n')
        out[arm]=profile['quality']
    Path(f'/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_quality_summary_{count}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()

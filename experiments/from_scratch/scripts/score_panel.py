#!/usr/bin/env python3
"""Score a saved validation generation array; no motions are regenerated."""
import json, random, sys
import hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (calculate_activation_statistics,calculate_diversity,
    calculate_frechet_distance,calculate_R_precision,calculate_matching_score)

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def text_tensors(rows,glove,device):
    we=[];po=[];lens=[]
    for r in rows:
        tok=['sos/OTHER']+r['tokens'][:20]+['eos/OTHER']; lens.append(len(tok)); tok+=['unk/OTHER']*(22-len(tok))
        a=[];b=[]
        for t in tok:
            x,y=glove[t];a.append(x[None]);b.append(y[None])
        we.append(np.concatenate(a));po.append(np.concatenate(b))
    return (torch.tensor(np.stack(we),dtype=torch.float32,device=device),
        torch.tensor(np.stack(po),dtype=torch.float32,device=device),
        torch.tensor(lens,dtype=torch.long,device=device))

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--panel',type=Path,default=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json');ap.add_argument('--reference',type=Path,default=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'));ap.add_argument('--device',type=int,default=0);args=ap.parse_args()
    torch.cuda.set_device(args.device);device=torch.device('cuda',args.device)
    # Existing evaluator assets are kept on disk1; upstream evaluator code is unchanged.
    original=evaluators.build_evaluators
    def build(*a,**kw):
        a=list(a); a[-2]='/disk1/jaehoon/MARDM/checkpoints'
        return original(*a,**kw)
    evaluators.build_evaluators=build
    ev=evaluators.Evaluators('t2m',device)
    glove=GloVe('/home/sogang/jaehoon/MARDM/glove','our_vab')
    panel=json.loads(args.panel.read_text());rows=panel['items'];n=len(rows)
    refz=np.load(args.reference)
    reference_hash=file_sha256(args.reference)
    expected_hash='57f2f3bff82eed3e9f1784dc6c6a2d1df36fe74e0f3f2e51838a5ef09ed518f2'
    if reference_hash!=expected_hash: raise ValueError('validation reference array hash mismatch')
    reference=refz['normalized_motions']; lengths=refz['lengths']; captions=refz['captions'].astype(str); ids=refz['motion_ids'].astype(str)
    if len(rows)!=n or not np.array_equal(lengths,np.array([r['frames'] for r in rows])): raise ValueError('panel/reference length mismatch')
    generated=np.load(ROOT/f'experiments/from_scratch/generations/{args.name}/generated_dev_panel_256.npz')
    pred=generated['normalized_motions']
    if not(np.array_equal(generated['lengths'],lengths) and np.array_equal(generated['captions'].astype(str),captions) and np.array_equal(generated['motion_ids'].astype(str),ids)):
        raise ValueError('generated/reference panel identity mismatch')
    per=[];re=[];ge=[];clip=[];top=[];match=[]
    with torch.no_grad():
        for start in range(0,n,8):
            batch=sorted(rows[start:start+8],key=lambda r:len(r['tokens'])+2,reverse=True)
            ix=np.array([r['panel_index'] for r in batch])
            words,pos,cl=text_tensors(batch,glove,device);L=torch.tensor([r['frames'] for r in batch],device=device);txt=[r['caption'] for r in batch]
            (et,er),(ct,cr)=ev.get_co_embeddings(words,pos,cl,txt,torch.from_numpy(reference[ix]).to(device),L)
            (et2,eg),(ct2,cg)=ev.get_co_embeddings(words,pos,cl,txt,torch.from_numpy(pred[ix]).to(device),L)
            pr=calculate_R_precision(et2.cpu().numpy(),eg.cpu().numpy(),top_k=3,sum_all=False)
            md=calculate_matching_score(et2.cpu().numpy(),eg.cpu().numpy(),sum_all=False)
            ca=(ct2*cg).sum(-1).cpu().numpy(); align=np.argsort(L.cpu().numpy())[::-1]
            by_ix={int(ix[align[j]]):{'r_precision_top1':float(pr[j,0]),'r_precision_top2':float(pr[j,1]),'r_precision_top3':float(pr[j,2]),'matching_distance':float(md[j])} for j in range(8)}
            for j,panel_ix in enumerate(ix):
                per.append({'panel_index':int(panel_ix),'motion_id':str(ids[panel_ix]),'category':rows[panel_ix]['category'],**by_ix[int(panel_ix)],'clip_alignment':float(ca[j])})
            re.append(er.cpu().numpy());ge.append(eg.cpu().numpy());clip.extend(ca.tolist());top.append(pr);match.extend(md.tolist())
    r=np.concatenate(re);g=np.concatenate(ge);rm,rc=calculate_activation_statistics(r);gm,gc=calculate_activation_statistics(g)
    random.seed(panel['selection_seed']);np.random.seed(panel['selection_seed'])
    quality={'fid_dev_diagnostic':float(calculate_frechet_distance(rm,rc,gm,gc)),
        'r_precision_top1_top2_top3':np.concatenate(top).mean(0).tolist(),
        'matching_distance':float(np.mean(match)),'diversity':float(calculate_diversity(g,100)),
        'clip_alignment':float(np.mean(clip)),'candidate_pool_size':8,
        'panel_sha256':__import__('hashlib').sha256(args.panel.read_bytes()).hexdigest(),
        'reference_array_sha256':reference_hash,'bootstrap_unit':'motion ID cluster; no training-seed replication'}
    quality['activity_stratified']={}
    for cat in sorted(set(x['category'] for x in per)):
        cat_rows=[x for x in per if x['category']==cat]
        quality['activity_stratified'][cat]={'n':len(cat_rows),
            'r_precision_top1':float(np.mean([x['r_precision_top1'] for x in cat_rows])),
            'matching_distance':float(np.mean([x['matching_distance'] for x in cat_rows])),
            'clip_alignment':float(np.mean([x['clip_alignment'] for x in cat_rows]))}
    outdir=ROOT/f'experiments/from_scratch/generations/{args.name}'
    (outdir/'quality_metrics.json').write_text(json.dumps(quality,indent=2)+'\n')
    (outdir/'quality_per_item.json').write_text(json.dumps(sorted(per,key=lambda x:x['panel_index']),indent=2)+'\n')
    np.savez_compressed(outdir/'quality_embeddings.npz',reference_motion_embeddings=r.astype(np.float32),
        generated_motion_embeddings=g.astype(np.float32),motion_ids=ids.astype(str))
    print(json.dumps(quality,indent=2))

if __name__=='__main__': main()

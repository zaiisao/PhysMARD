#!/usr/bin/env python3
"""Evaluate fixed-panel T2M quality and CLIP alignment for saved generations."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from utils import evaluators
from utils.glove import GloVe
from utils.eval_utils import (
    calculate_R_precision, calculate_matching_score, calculate_activation_statistics,
    calculate_frechet_distance, calculate_diversity, calculate_multimodality,
)


def text_tensors(rows, glove, device):
    words, poses, lengths = [], [], []
    for row in rows:
        tokens = ["sos/OTHER"] + row["tokens"][:20] + ["eos/OTHER"]
        lengths.append(len(tokens))
        tokens += ["unk/OTHER"] * (22-len(tokens))
        w, p = [], []
        for token in tokens:
            we, po = glove[token]
            w.append(we[None]); p.append(po[None])
        words.append(np.concatenate(w)); poses.append(np.concatenate(p))
    return (torch.tensor(np.stack(words),dtype=torch.float32,device=device),
            torch.tensor(np.stack(poses),dtype=torch.float32,device=device),
            torch.tensor(lengths,dtype=torch.long,device=device))


def make_evaluator(device, checkpoints_root):
    original = evaluators.build_evaluators
    def patched(*args, **kwargs):
        args = list(args)
        args[-2] = str(checkpoints_root)
        return original(*args, **kwargs)
    evaluators.build_evaluators = patched
    return evaluators.Evaluators("t2m", device)


def embed_panel(rows, motions, eval_wrapper, glove, device, batch_size=16):
    outputs = []
    records = []
    for start in range(0,len(rows),batch_size):
        indices = list(range(start,min(start+batch_size,len(rows))))
        batch_rows = sorted([rows[i] for i in indices],key=lambda r:len(r["tokens"])+2,reverse=True)
        index_by_row = {id(rows[i]):i for i in indices}
        sorted_indices = [index_by_row[id(r)] for r in batch_rows]
        words,pos,cap_lens=text_tensors(batch_rows,glove,device)
        captions=[r["caption"] for r in batch_rows]
        lengths=torch.tensor([int(r["frames"]) for r in batch_rows],device=device)
        batch_motion=torch.as_tensor(motions[sorted_indices],device=device)
        (text_emb,motion_emb),(clip_text,clip_motion)=eval_wrapper.get_co_embeddings(
            words,pos,cap_lens,captions,batch_motion,lengths
        )
        aligned=np.argsort(lengths.detach().cpu().numpy())[::-1]
        ids=np.asarray(sorted_indices)[aligned]
        rprec=calculate_R_precision(text_emb.cpu().numpy(),motion_emb.cpu().numpy(),top_k=3,sum_all=False)
        match=calculate_matching_score(text_emb.cpu().numpy(),motion_emb.cpu().numpy(),sum_all=False)
        clip=(clip_text*clip_motion).sum(-1).cpu().numpy()
        for j,index in enumerate(ids):
            records.append({"panel_index":int(index),"motion_id":rows[index]["motion_id"],
                            "category":rows[index]["category"],"r_precision_top1":float(rprec[j,0]),
                            "r_precision_top2":float(rprec[j,1]),"r_precision_top3":float(rprec[j,2]),
                            "matching_distance":float(match[j]),"clip_alignment":float(clip[j])})
        outputs.append((ids,motion_emb.cpu().numpy()))
    embeddings=np.zeros((len(rows),512),dtype=np.float32)
    for ids,emb in outputs: embeddings[ids]=emb
    records.sort(key=lambda r:r["panel_index"])
    return embeddings,records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archives",nargs="+",type=Path,required=True)
    ap.add_argument("--panel",type=Path,required=True)
    ap.add_argument("--reference",type=Path,required=True)
    ap.add_argument("--data-root",type=Path,default=Path("/disk4/jaehoon/HumanML3D"))
    ap.add_argument("--checkpoints-root",type=Path,default=Path("/disk1/jaehoon/MARDM/checkpoints"))
    ap.add_argument("--glove-root",type=Path,default=Path("/home/sogang/jaehoon/MARDM/glove"))
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    device=torch.device(args.device);torch.cuda.set_device(device)
    panel=json.loads(args.panel.read_text())["items"]
    ref=np.load(args.reference,allow_pickle=False)["normalized_motions"]
    eval_mean=np.load("utils/eval_mean_std/t2m/eval_mean.npy").astype(np.float32)
    eval_std=np.load("utils/eval_mean_std/t2m/eval_std.npy").astype(np.float32)
    glove=GloVe(str(args.glove_root),"our_vab")
    ev=make_evaluator(device,args.checkpoints_root)
    ref_emb,ref_rows=embed_panel(panel,ref,ev,glove,device)
    ref_mu,ref_cov=calculate_activation_statistics(ref_emb)
    summary={"reference":{"count":len(panel)},"generations":{}}
    motion_embs={}
    for path in args.archives:
        data=np.load(path,allow_pickle=False)
        phys=data["recorded_physical"]
        lengths=data["lengths"]
        eval_motion=np.zeros_like(phys)
        for i,n in enumerate(lengths): eval_motion[i,:n]=(phys[i,:n]-eval_mean)/eval_std
        emb,rows=embed_panel(panel,eval_motion,ev,glove,device)
        mu,cov=calculate_activation_statistics(emb)
        random.seed(3407);np.random.seed(3407)
        tag=path.stem
        summary["generations"][tag]={
            "archive":str(path),"count":len(rows),
            "fid_small_panel":float(calculate_frechet_distance(ref_mu,ref_cov,mu,cov)),
            "diversity":float(calculate_diversity(emb,min(100,len(emb)-1))),
            "r_precision_top1_top2_top3":np.mean([[r[f"r_precision_top{k}"] for k in (1,2,3)] for r in rows],axis=0).tolist(),
            "matching_distance":float(np.mean([r["matching_distance"] for r in rows])),
            "clip_alignment":float(np.mean([r["clip_alignment"] for r in rows])),
        }
        motion_embs[tag]=emb
        out=args.output/f"{tag}_quality_per_motion.csv";args.output.mkdir(parents=True,exist_ok=True)
        with out.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print(json.dumps({"tag":tag,**summary["generations"][tag]}),flush=True)
    # With only two seeds, report paired per-prompt embedding distance rather
    # than the benchmark multimodality estimator (which requires >10 draws).
    by_weight={}
    for tag,emb in motion_embs.items():
        if "seed712046" in tag: by_weight[tag.replace("seed712046","seedXXXX")]=[emb]
        elif "seed712047" in tag: by_weight.setdefault(tag.replace("seed712047","seedXXXX"),[]).append(emb)
    for tag,values in by_weight.items():
        if len(values)==2:
            summary["generations"].setdefault(tag,{})["paired_two_seed_motion_embedding_distance"] = float(np.linalg.norm(values[0]-values[1],axis=-1).mean())
    (args.output/"quality_summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":main()

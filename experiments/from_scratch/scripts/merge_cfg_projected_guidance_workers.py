#!/usr/bin/env python3
"""Merge disjoint GPU worker outputs into the canonical phase1_256 directory."""
import argparse, hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DEFAULT=ROOT/'experiments/from_scratch/diagnostics/cfg_projected_guidance/phase1_256'

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default=str(DEFAULT))
    ap.add_argument('workers',nargs='+',help='worker output directories')
    args=ap.parse_args();out=Path(args.output);gen=out/'generations';gen.mkdir(parents=True,exist_ok=True)
    manifests=[]
    existing=out/'generation_manifest.json'
    if existing.exists():manifests.append(json.loads(existing.read_text()))
    for worker in args.workers:
        worker=Path(worker);manifest_path=worker/'generation_manifest.json'
        if not manifest_path.exists():raise FileNotFoundError(manifest_path)
        manifests.append(json.loads(manifest_path.read_text()))
        for source in (worker/'generations').iterdir():
            if source.is_file():shutil.copy2(source,gen/source.name)
    if not manifests:raise RuntimeError('no worker manifests supplied')
    merged=dict(manifests[0]);runs={};replays={}
    for manifest in manifests:
        for row in manifest.get('chunk_runs',[]):
            key=(row['model'],float(row['cfg']),int(row['seed']),int(row['chunk']))
            runs[key]=row
        for row in manifest.get('replay_checks',[]):
            key=(int(row['seed']),int(row['chunk']));replays[key]=row
    merged['chunk_runs']=sorted(runs.values(),key=lambda r:(int(r['seed']),int(r['chunk']),r['model'],float(r['cfg'])))
    merged['replay_checks']=sorted(replays.values(),key=lambda r:(int(r['seed']),int(r['chunk'])))
    expected=len(merged['seeds'])*4*(1+2*len(merged['cfg_scales']))
    merged['expected_chunk_runs']=expected
    merged['complete']=len(merged['chunk_runs'])==expected and len(merged['replay_checks'])==len(merged['seeds'])*4 and all(x.get('bitwise_equal') for x in merged['replay_checks'])
    merged['parallel_workers']=[{'output':str(Path(w).resolve()),'chunks':json.loads((Path(w)/'generation_manifest.json').read_text()).get('worker_chunks')} for w in args.workers]
    merged['device']='NVIDIA RTX A6000; disjoint workers used physical GPUs 0 and 2'
    # Check every repeated stochastic realization agrees across models/scales.
    by_chunk={}
    expected_keys=set()
    for seed in merged['seeds']:
        for chunk in range(4):
            expected_keys.add(('Original_pretrained',1.0,int(seed),chunk))
            for model in ('B_VLB','C_VLB_physics'):
                for scale in merged['cfg_scales']:
                    expected_keys.add((model,float(scale),int(seed),chunk))
    actual_keys={(r['model'],float(r['cfg']),int(r['seed']),int(r['chunk'])) for r in merged['chunk_runs']}
    if actual_keys!=expected_keys:
        raise AssertionError(f'run-grid mismatch missing={sorted(expected_keys-actual_keys)} extra={sorted(actual_keys-expected_keys)}')
    for row in merged['chunk_runs']:
        row['artifact_sha256']=sha256(gen/row['file'])
    for row in merged['chunk_runs']:
        key=(int(row['seed']),int(row['chunk']))
        by_chunk.setdefault(key,set()).add((row['noise_bank_sha256'],row['token_order_sha256']))
    bad={str(k):v for k,v in by_chunk.items() if len(v)!=1}
    if bad:raise AssertionError(f'noise/token-order replay mismatch: {bad}')
    (out/'generation_manifest.json').write_text(json.dumps(merged,indent=2)+'\n')
    print(json.dumps({'chunk_runs':len(merged['chunk_runs']),'expected':expected,'replay_checks':len(merged['replay_checks']),'complete':merged['complete'],'chunks':sorted({int(x['chunk']) for x in merged['chunk_runs']})},indent=2))
    if not merged['complete']:raise SystemExit('merged generation is incomplete')

if __name__=='__main__':main()

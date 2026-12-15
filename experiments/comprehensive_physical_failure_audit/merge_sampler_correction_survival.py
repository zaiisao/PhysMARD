#!/usr/bin/env python3
"""Merge a panel run with a replacement source run using saved rows only."""
import argparse,csv,json
from pathlib import Path
import numpy as np

ARRAY_KEYS=('baseline_world_joints','immediate_world_joints','terminal_world_joints',
            'motion_ids','panel_index','seed','stage','lengths','states')

def read_rows(path):return list(csv.DictReader((path/'per_case.csv').open()))
def key(row):return (int(row['panel_index']),int(row['seed']),int(row['mar_stage']))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--replacement',type=Path,required=True);ap.add_argument('--drop-panel-index',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    sources=[a.base,a.replacement]; rows=[]; arrrows={k:[] for k in ARRAY_KEYS}; seen=set()
    loaded=[np.load(p/'motions.npz',allow_pickle=False) for p in sources]
    for src,archive in zip(sources,loaded):
        rr=read_rows(src)
        for i,r in enumerate(rr):
            if src==a.base and int(r['panel_index'])==a.drop_panel_index:continue
            k=key(r)
            if k in seen:raise ValueError(f'duplicate paired case {k}')
            seen.add(k);rows.append(r)
            for field in ARRAY_KEYS:arrrows[field].append(archive[field][i])
    order=sorted(range(len(rows)),key=lambda i:key(rows[i]))
    rows=[rows[i] for i in order];arrrows={k:[v[i] for i in order] for k,v in arrrows.items()}
    if len(rows)!=120:raise ValueError(f'Expected 120 cases after replacement, got {len(rows)}')
    if len({int(r['panel_index']) for r in rows})!=20:raise ValueError('Expected 20 unique panel indices')
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'per_case.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(a.output/'motions.npz',**{k:np.stack(v) for k,v in arrrows.items()})
    manifest=json.loads((a.base/'manifest.json').read_text());rep=json.loads((a.replacement/'manifest.json').read_text())
    manifest['selected_panel_indices']=sorted({int(r['panel_index']) for r in rows})
    manifest['seeds']=sorted({int(r['seed']) for r in rows})
    parity_by_case={}
    for source,source_manifest in ((a.base,manifest),(a.replacement,rep)):
        source_manifest=json.loads((source/'manifest.json').read_text())
        indices=source_manifest['selected_panel_indices'];seeds=source_manifest['seeds']
        entries=source_manifest['parity']
        if len(entries)!=len(indices)*len(seeds):raise ValueError('Parity manifest ordering/length is unexpected')
        for ix,panel_index in enumerate(indices):
            for sj,seed in enumerate(seeds):
                parity_by_case[(int(panel_index),int(seed))]=entries[ix*len(seeds)+sj]['custom_vs_native_max_abs']
    if len(parity_by_case)!=len(set(parity_by_case)):raise ValueError('duplicate parity keys')
    manifest['parity']=[dict(panel_index=int(r['panel_index']),motion_id=r['motion_id'],seed=int(r['seed']),
                             custom_vs_native_max_abs=float(parity_by_case[(int(r['panel_index']),int(r['seed']))]))
                        for r in rows if int(r['mar_stage'])==min(int(x['mar_stage']) for x in rows)]
    manifest['forward_parity_max_abs']=max(x['custom_vs_native_max_abs'] for x in manifest['parity'])
    replacement_indices=rep['selected_panel_indices']
    if len(replacement_indices)!=1:raise ValueError('Replacement archive must contain exactly one panel index')
    manifest['source_replacement']={'dropped_duplicate_panel_index':a.drop_panel_index,'replacement_panel_index':int(replacement_indices[0]),'note':'One duplicate canonical motion ID (M-prefix variant) was identified and replaced. All 20 canonical source IDs are now unique.'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'complete','cases':len(rows),'panel_indices':manifest['selected_panel_indices'],'output':str(a.output)},indent=2))
if __name__=='__main__':main()

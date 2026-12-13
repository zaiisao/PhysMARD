#!/usr/bin/env python3
"""Pin the first 128 records of the established HumanML3D validation panel."""
import argparse, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'experiments/from_scratch/manifests/dev_panel_256.json'
OUT=ROOT/'research/acmdm_foundation_evaluation/manifests/screening_panel_128.json'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--out',type=Path,default=OUT);a=p.parse_args()
 source=json.loads(a.source.read_text());rows=source['items'][:128]
 result={'panel_name':'ACMDM foundation screening panel: ordered first 128 of HumanML3D_validation_fixed_256_v1','item_count':len(rows),
  'source_panel':str(a.source.relative_to(ROOT)),'source_panel_sha256':sha(a.source),'source_panel_name':source['panel_name'],
  'selection':'Exact ordered prefix; motion keys, captions, requested frame lengths, categories, IDs, and original crop offsets preserved.',
  'seed_policy':{'seeds':[730000,731000],'seeds_are_evaluation_repeats':True,'per_batch_seed_rule':'seed + batch_index; every condition uses identical ordered panel and seed rule'},'items':rows}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps({'out':str(a.out),'count':len(rows),'sha256':sha(a.out)},indent=2))
if __name__=='__main__':main()

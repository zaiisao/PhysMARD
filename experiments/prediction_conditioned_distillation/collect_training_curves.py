#!/usr/bin/env python3
"""Collect saved milestone summaries without loading checkpoints."""
import argparse,csv,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 rows=[]
 for arm in 'ABC':
  f=Path(a.root)/f'arm_{arm}'/'milestones.jsonl'
  with f.open() as q:
   for line in q:
    x=json.loads(line);rows.append(x)
 rows.sort(key=lambda r:(r['arm'],r['step']))
 for r in rows:
  r['train_split_probe_raw_recovery']=r.pop('train_source_raw_recovery',None)
 fields=[k for k in rows[0]]
 with open(a.out,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Build the fixed, stratified 32-motion retrospective RD panel."""
import argparse,json
from pathlib import Path
import numpy as np
from run_coordinate_transfer import select_panel

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 z=np.load(a.source,allow_pickle=False);ix,split=select_panel(z['categories'])
 a.output.parent.mkdir(parents=True,exist_ok=True)
 payload={k:z[k][ix] for k in z.files};payload['panel_indices']=z['panel_indices'][ix]
 np.savez_compressed(a.output,**payload)
 m={'source':str(a.source),'output':str(a.output),'panel_seed':91427,'panel_indices':ix.tolist(),'categories':z['categories'][ix].tolist(),'motion_ids':z['motion_ids'][ix].tolist(),'split':[split[int(i)] for i in ix],'calibration_n':sum(split[int(i)]=='calibration' for i in ix),'heldout_n':sum(split[int(i)]=='heldout' for i in ix)}
 a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()

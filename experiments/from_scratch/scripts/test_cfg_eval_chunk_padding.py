#!/usr/bin/env python3
"""Regression check: evaluator aligns per-chunk variable frame padding."""
import importlib.util, tempfile
from pathlib import Path
import numpy as np

SCRIPT=Path(__file__).with_name('eval_cfg_projected_guidance_phase1.py')
spec=importlib.util.spec_from_file_location('cfg_eval_chunk_padding',SCRIPT)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def main():
    module.GEN=Path(tempfile.mkdtemp(prefix='cfg_eval_chunk_padding_'))
    for chunk,(n,frames) in enumerate(((64,100),(1,120))):
        ids=np.arange(chunk*64,chunk*64+n,dtype=np.int64)
        values=np.full((n,frames,67),chunk+1,dtype=np.float32)
        np.savez_compressed(module.GEN/f'B_VLB_cfg1_seed1_chunk{chunk}.npz',
                            panel_indices=ids,eval_normalized_motions=values)
    panel=[{'frames':100} for _ in range(64)]+[{'frames':120}]
    result=module.load_eval_cell('B_VLB',1.,1,panel)
    assert result.shape==(65,120,67),result.shape
    assert np.all(result[:64,:100]==1.) and np.all(result[64]==2.)
    print('variable chunk padding handled',result.shape)

if __name__=='__main__':main()

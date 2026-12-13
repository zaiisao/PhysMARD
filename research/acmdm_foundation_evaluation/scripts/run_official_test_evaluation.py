#!/usr/bin/env python3
"""Compatibility launcher for the pinned upstream 20-repeat HumanML3D evaluator."""
import os,runpy,sys
from pathlib import Path
import numpy as np
if not hasattr(np,'float'):np.float=float
ROOT=Path(__file__).resolve().parents[3];VENDOR=ROOT/'third_party/ACMDM'
sys.path.insert(0,str(VENDOR));os.chdir(VENDOR)
sys.argv=[str(VENDOR/'evaluation_ACMDM.py'),*sys.argv[1:]]
runpy.run_path(str(VENDOR/'evaluation_ACMDM.py'),run_name='__main__')

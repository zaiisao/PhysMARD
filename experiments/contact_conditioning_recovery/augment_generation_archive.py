#!/usr/bin/env python3
"""Attach exact captions, P3 plans, geometry, masks and motion IDs to saved outputs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets

P3=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archives',nargs='+',required=True);a=ap.parse_args()
    panel=json.loads(assets.PANEL.read_text())['items'];p3=np.load(P3,allow_pickle=False)
    for archive_name in a.archives:
        path=Path(archive_name);csv_path=path.with_name(path.name.replace('_generated.npz','_per_case.csv'))
        rows=list(csv.DictReader(csv_path.open(newline='')))
        z=np.load(path,allow_pickle=False);data={k:z[k] for k in z.files};n=len(rows)
        states=[];geoms=[];captions=[];ids=[];categories=[]
        plan_idx={'natural':0,'shifted':1,'stick':2,'slide':3,'air':4}
        for r in rows:
            mi=int(r['panel_index']);length=int(r['lengths']) if 'lengths' in r else int(data['lengths'][len(states)])
            natural=p3['contact_states'][mi,:,:length].astype(np.int64)
            plans,_,_=probe.make_plans(natural)
            states.append(np.pad(plans[plan_idx[r['plan']]],((0,0),(0,196-length))).astype(np.int16))
            geoms.append(p3['geometry'][mi].astype(np.float32));captions.append(panel[mi]['caption'])
            ids.append(str(p3['motion_ids'][mi]));categories.append(str(panel[mi]['category']))
        data.update(contact_states=np.stack(states),geometry=np.stack(geoms),captions=np.asarray(captions),
            motion_ids=np.asarray(ids),categories=np.asarray(categories),
            frame_mask=np.arange(196)[None,:]<data['lengths'][:,None])
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(path)
        manifest_path=path.with_name(path.name.replace('_generated.npz','_manifest.json'))
        manifest=json.loads(manifest_path.read_text())
        manifest.update(fps=20,coordinate_units='world_joints/support_points: meters; generated_physical: canonical mixed HumanML3D feature units (root angular velocity in radians/frame; root/local displacements and heights in meters)',normalization='generated_physical is denormalized HumanML3D 67D feature space; normalization for the frozen AE decoder is undone with HumanML3D Mean.npy/Std.npy',
            array_shapes={k:list(v.shape) for k,v in data.items()},array_dtypes={k:str(v.dtype) for k,v in data.items()},
            joint_convention='22-joint HumanML3D canonical recover_from_ric ordering; XYZ world coordinates',
            contact_state_axis='[sample, left/right foot, frame] P3 state IDs',
            contact_state_definitions={'0':'airborne','1':'flat_sticking','2':'flat_sliding','3':'forefoot_sticking','4':'forefoot_sliding','5':'toe_tip_sticking','6':'toe_tip_sliding'},
            geometry_features='P3 posterior geometry conditioning; exact 12D features per sample',
            frame_mask='True for valid original frames; padding to 196 is zero-filled')
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print(f'Augmented {path.name}: {n} samples.',flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Evaluate only the two unmeasured S2-B raw/EMA hybrids on saved cases."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import physmard_attention_generation_probe as probe
import physmard_dropout_probe as assets
from models.AE import AE_models
from models.PhysMARD import PhysMARD, physmard_manuscript
from models.foot_contact.p3_conditioner import sha256_file
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def conditioned(name, backbone, conditioner):
    result = {key: value.clone() for key, value in backbone.items()}
    for key, value in conditioner.items():
        if (key.startswith('contact_adapter.state_') or key.startswith('contact_adapter.ordered_state_') or
                '.contact_cross_attn.' in key):
            result[key] = value.clone()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    device = torch.device(args.device); torch.cuda.set_device(device)
    torch.set_num_threads(4)
    root = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204')
    base_path = root / 'runs/t2m/S2-B/model/it003000.tar'
    saved = torch.load(base_path, map_location='cpu', weights_only=False)
    states = {
        'H2_ema_backbone_raw_conditioner': conditioned('H2', saved['ema_mardm'], saved['mardm']),
        'H3_raw_backbone_ema_conditioner': conditioned('H3', saved['mardm'], saved['ema_mardm']),
    }
    inp = np.load(root / 'evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz', allow_pickle=False)
    data = np.load('/disk4/jaehoon/HumanML3D/Mean.npy'), np.load('/disk4/jaehoon/HumanML3D/Std.npy')
    mean, std = (torch.as_tensor(x, device=device, dtype=torch.float32) for x in data)
    cases_np = np.load(Path('physmard_attention_generation_probe_results/generated_motions.npz'), allow_pickle=False)
    panel = json.loads(assets.PANEL.read_text())['items']
    indices = cases_np['case_indices']; case_plans = cases_np['case_plans']
    intervals = cases_np['case_intervals']; interiors = cases_np['case_interiors']
    geometries = cases_np['case_geometry']
    names = list(map(str, cases_np['plan_names'].tolist()))
    plan_ids = [names.index(x) for x in ('natural', 'stick', 'slide', 'air')]
    checkpoint_sha = sha256_file(base_path)
    ae = AE_models['AE_Model'](input_width=67)
    ae_state = torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',
                          map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_state['ae'], strict=True); ae.eval().requires_grad_(False).to(device)
    rows=[]; motions=[]; world=[]; support=[]
    for hybrid_name, state in states.items():
        model=physmard_manuscript(ae_dim=512, cond_mode='text', prediction='xstart', use_kl=False,
            contact_conditioning=True, contact_attention_mode='aligned_local',
            physics_weighting='inverse_variance', physics_mask='full', physics_ddim_steps=0,
            c_pidm=0., use_penetration=False).eval().to(device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        invalid=[key for key in missing if not key.startswith('clip_model.') and
                 'ordered_state_projection.' not in key]
        if invalid or unexpected: raise RuntimeError(f'{hybrid_name} load mismatch: {invalid}, {unexpected}')
        del state
        for seed in probe.SEEDS:
            for start in range(0, len(indices), 4):
                group=list(range(start, min(start+4,len(indices))))
                case_ids=[int(indices[k]) for k in group]
                nmax=max(int(inp['lengths'][i]) for i in case_ids)
                latent_lengths=torch.tensor([int(inp['lengths'][i])//4 for i in case_ids],device=device)
                captions=[panel[i]['caption'] for i in case_ids]
                geom=torch.as_tensor(np.stack([inp['geometry'][i] for i in case_ids]),device=device)
                for pidx in plan_ids:
                    paths=np.stack([case_plans[k,pidx,:,:nmax] for k in group]).astype(np.int64)
                    seed_all(seed+start)
                    z=model.generate(captions,latent_lengths,timesteps=18,cond_scale=4.5,temperature=1.,
                                     hard_pseudo_reorder=False,geometry=geom,
                                     contact_states=torch.as_tensor(paths,device=device))
                    decoded=PhysMARD.decoder_time_major(ae.decode(z)).float().cpu().numpy()
                    for bi,k in enumerate(group):
                        mi=int(indices[k]); n=int(inp['lengths'][mi]);
                        physical=decoded[bi,:n]*std.cpu().numpy()+mean.cpu().numpy()
                        j=recover_from_ric(torch.as_tensor(physical,device=device)[None],22)[0]
                        pts=support_point_positions(j[:,[7,8]].transpose(0,1),j[:,[10,11]].transpose(0,1),
                            torch.as_tensor(geometries[k].reshape(2,6),device=device))
                        j_np=j.cpu().numpy(); pts_np=pts.cpu().numpy()
                        row=dict(hybrid=hybrid_name,motion_id=str(inp['motion_ids'][mi]),panel_index=mi,
                            seed=seed,plan=names[pidx],category=panel[mi]['category'])
                        row.update(probe.metrics(j_np,pts_np,case_plans[k,0,:,:n],
                                                 tuple(intervals[k]),tuple(interiors[k])))
                        rows.append(row)
                        motions.append(np.pad(physical,((0,196-n),(0,0))).astype(np.float32))
                        world.append(np.pad(j_np,((0,196-n),(0,0),(0,0))).astype(np.float32))
                        support.append(np.pad(pts_np,((0,0),(0,196-n),(0,0),(0,0))).astype(np.float32))
        del model
        torch.cuda.empty_cache()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    probe.write_csv(out/'hybrid_per_case.csv',rows)
    np.savez_compressed(out/'hybrid_generated.npz',generated_physical=np.stack(motions),
        world_joints=np.asarray(world,dtype=np.float32),support_points=np.asarray(support,dtype=np.float32),
        hybrid=np.asarray([r['hybrid'] for r in rows]),motion_id=np.asarray([r['motion_id'] for r in rows]),
        panel_index=np.asarray([r['panel_index'] for r in rows]),seed=np.asarray([r['seed'] for r in rows]),
        plan=np.asarray([r['plan'] for r in rows]),lengths=np.asarray([int(inp['lengths'][r['panel_index']]) for r in rows]))
    (out/'hybrid_manifest.json').write_text(json.dumps(dict(status='complete',checkpoint=str(base_path),
        checkpoint_sha256=checkpoint_sha,hybrids=list(states.keys()),plan_names=['natural','stick','slide','air'],
        seeds=list(probe.SEEDS),motion_indices=indices.tolist(),mar=18,cfg=4.5,sampler='native DDPM p_sample_loop',
        attention='aligned local; two contact keys per temporal token at l-1,l,l+1',
        contact_ordered_projection='zero-initialized, so unused at step 0'),indent=2)+'\n')
    print(f'Completed {len(rows)} hybrid generations.',flush=True)


if __name__=='__main__': main()

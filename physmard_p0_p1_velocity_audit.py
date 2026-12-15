#!/usr/bin/env python3
"""CPU-only audit of saved PhysMARD P0/P1 native generations. No training/sampling.

Usage: python physmard_p0_p1_velocity_audit.py --root /disk4/jaehoon/physmard_contact_conditioning_recovery_20261215 --out ./velocity_audit
Run --self-test for synthetic checks. Uses the campaign's fixed natural support masks.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

FPS = 20.0
EPS = 1e-14


def read_archive(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ('world_joints','support_points','panel_index','seed','plan','lengths','contact_states','motion_ids','frame_mask','geometry','captions','categories')}
    keys = [(int(i), int(s), str(p)) for i,s,p in zip(data['panel_index'], data['seed'], data['plan'])]
    assert len(set(keys)) == len(keys), f'Duplicate keys: {path}'
    return data, dict(zip(keys, range(len(keys))))


def energy(u, v):
    """u=root horizontal velocity, v=world-oriented root-relative support velocity."""
    if not len(u): return {}
    root = float(np.mean(np.sum(u*u, axis=-1)))
    relative = float(np.mean(np.sum(v*v, axis=-1)))
    cross = float(2*np.mean(np.sum(u*v, axis=-1)))
    residual = float(np.mean(np.sum((u+v)**2, axis=-1)))
    assert np.isclose(residual, root+relative+cross, rtol=1e-10, atol=1e-10)
    denom = root+relative
    return dict(root_energy=root, relative_energy=relative, cross_energy=cross,
                total_component_energy=denom, residual_energy=residual,
                residual_rms=np.sqrt(residual), mean_speed=float(np.mean(np.linalg.norm(u+v,axis=-1))),
                cancellation=-cross/denom if denom>EPS else np.nan,
                alignment=cross/(2*np.sqrt(root*relative)) if root*relative>EPS else np.nan,
                amplitude_balance=2*np.sqrt(root*relative)/denom if denom>EPS else np.nan,
                root_rms=np.sqrt(root), relative_rms=np.sqrt(relative))


def components(data, i, natural, n):
    # Identical landmark convention to physmard_attention_generation_probe.metrics.
    root = data['world_joints'][i,:n,0,:].astype(np.float64)
    points = data['support_points'][i,:,:n].astype(np.float64)
    idx = np.where(natural>=5,2,1)
    support = points[np.arange(2)[:,None],np.arange(n)[None,:],idx]
    # horizontal X/Z, no yaw frame approximation: world orientation is retained.
    u = np.broadcast_to(np.diff(root[:,[0,2]],axis=0)[None,:,:]*FPS,(2,n-1,2))
    w = np.diff(support[...,[0,2]],axis=1)*FPS
    v = np.diff((support-root[None,:,:])[...,[0,2]],axis=1)*FPS
    assert np.allclose(w,u+v,rtol=1e-10,atol=1e-10)
    return u,v


def regions(natural,n):
    persistent = np.isin(natural[:,1:],(1,3,5)) & (natural[:,1:]==natural[:,:-1])
    swing = (natural[:,:-1]==0)&(natural[:,1:]==0)
    l=n//4; width=max(1,min(6,l//4)); start=4*((l-width)//2); end=start+4*width
    inside=np.zeros(n,bool); inside[start:end]=True
    inn=inside[:-1]&inside[1:]; out=~inside[:-1]&~inside[1:]
    trim=2 if end-start>=8 else 1
    inner=np.zeros(n,bool); inner[start+trim:end-trim]=True
    edit=inner[:-1]&inner[1:]
    left=np.zeros_like(persistent);left[0]=edit
    return {'fixed_stick':persistent,'fixed_swing':swing,
            'fixed_stick_inside_edit':persistent&inn,'fixed_stick_outside_edit':persistent&out,
            'fixed_swing_inside_edit':swing&inn,'fixed_swing_outside_edit':swing&out,
            'left_edited_interior':left,
            'all_outside_edit':np.broadcast_to(out,persistent.shape),
            'left_fixed_stick':persistent & np.array([[True],[False]]),
            'right_fixed_stick':persistent & np.array([[False],[True]])}


def audit_pair(a,ak,b,bk,source,variant):
    assert set(ak)==set(bk), 'Unmatched case keys'
    rows=[]
    for key in sorted(ak):
        i,j=ak[key],bk[key]; p,s,plan=key
        ia,ib=ak[(p,s,'natural')],bk[(p,s,'natural')]
        n=int(a['lengths'][i]); assert n==int(b['lengths'][j])==int(a['lengths'][ia])==int(b['lengths'][ib])
        assert n%4==0
        for k in ('motion_ids','captions','categories','geometry','frame_mask','contact_states'):
            assert np.array_equal(a[k][i],b[k][j]), (key,k)
        assert np.array_equal(a['contact_states'][ia],b['contact_states'][ib])
        assert np.all(a['frame_mask'][i,:n]) and not np.any(a['frame_mask'][i,n:])
        natural=a['contact_states'][ia,:,:n]
        ua,va=components(a,i,natural,n); ub,vb=components(b,j,natural,n)
        for region,mask in regions(natural,n).items():
            # For the intervention contrast, always use the left ball even if natural state is heel.
            if region=='left_edited_interior':
                ball_a=components(a,i,np.ones_like(natural),n)
                ball_b=components(b,j,np.ones_like(natural),n)
                x,y=ball_a; z,w=ball_b
            else: x,y,z,w=ua,va,ub,vb
            if not np.any(mask): continue
            x,y,z,w=x[mask],y[mask],z[mask],w[mask]
            e0,e1=energy(x,y),energy(z,w)
            row=dict(source=source,variant=variant,panel_index=p,seed=s,plan=plan,region=region,
                     motion_id=str(a['motion_ids'][i]),category=str(a['categories'][i]),n_transitions=int(mask.sum()))
            for k in e0:
                row[k+'_P0']=e0[k];row[k+'_P1']=e1[k];row[k+'_delta']=e1[k]-e0[k]
            E0,E1=e0['total_component_energy'],e1['total_component_energy']
            C0,C1=e0['cancellation'],e1['cancellation']
            # Exact symmetric decomposition of change in residual energy R=E(1-C).
            amp=(E1-E0)*(1-(C0+C1)/2);coord=-(E0+E1)/2*(C1-C0)
            if np.isfinite(amp+coord):
                assert np.isclose(amp+coord,row['residual_energy_delta'],rtol=1e-9,atol=1e-9)
            row.update(amplitude_contribution=amp,coordination_contribution=coord,
                       P1_at_P0_component_energy=E0*(1-C1),
                       root_only_swap_energy=energy(z,y)['residual_energy'],
                       relative_only_swap_energy=energy(x,w)['residual_energy'])
            # Algebraic velocity swaps, NOT physically realizable trajectory interventions.
            rows.append(row)
    return rows


def bootstrap(values,rng,nboot):
    v=np.asarray(values,dtype=float);v=v[np.isfinite(v)]
    if not len(v):return {'n':0,'mean':None,'ci95':None,'positive':0}
    b=v[rng.integers(0,len(v),(nboot,len(v)))].mean(axis=1)
    return dict(n=len(v),mean=float(v.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),positive=int((v>0).sum()))


def summarize(rows,nboot):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in ('source','variant','plan','region')),[]).append(r)
    rng=np.random.default_rng(20261215);out=[]
    for key,g in sorted(groups.items()):
        clusters={}
        for r in g:clusters.setdefault(r['motion_id'].lstrip('M'),[]).append(r)
        nums=[k for k in g[0] if k.endswith(('_P0','_P1','_delta')) or k in ('amplitude_contribution','coordination_contribution','P1_at_P0_component_energy','root_only_swap_energy','relative_only_swap_energy')]
        result={k:v for k,v in zip(('source','variant','plan','region'),key)}
        result['metrics']={}
        for k in nums:
            means=[]
            for c in clusters.values():
                x=np.array([r[k] for r in c],float);x=x[np.isfinite(x)]
                if len(x):means.append(x.mean())
            result['metrics'][k]=bootstrap(means,rng,nboot)
        out.append(result)
    return out


def self_test():
    u=np.array([[1.,0.],[2.,0.]]);v=-u
    e=energy(u,v);assert e['residual_energy']==0 and np.isclose(e['cancellation'],1)
    e0=energy(u,np.zeros_like(u));e1=energy(u*.5,np.zeros_like(u));assert np.isclose(e1['residual_energy'],e0['residual_energy']/4) and e0['cancellation']==e1['cancellation']==0
    # Same amplitudes but reversed relative velocity = genuine cancellation improvement.
    e0=energy(u,u);e1=energy(u,-u);assert e0['total_component_energy']==e1['total_component_energy'] and e1['cancellation']>e0['cancellation']
    # End-to-end synthetic archive: translating root with exactly planted supports.
    n=32; j=np.zeros((1,n,22,3));j[0,:,0,0]=np.arange(n)/FPS
    s=np.zeros((1,2,n,3,3));nat=np.ones((2,n),int)
    x,y=components({'world_joints':j,'support_points':s},0,nat,n)
    assert np.isclose(energy(x.reshape(-1,2),y.reshape(-1,2))['cancellation'],1)
    masks=regions(nat,n);assert masks['fixed_stick'].sum()==2*(n-1) and masks['fixed_swing'].sum()==0
    print('Synthetic decomposition, suppression, cancellation, and mask checks passed.')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--bootstrap',type=int,default=5000);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:self_test();return
    if args.root is None or args.out is None:ap.error('--root and --out required')
    args.out.mkdir(parents=True,exist_ok=True)
    all_rows=[]; provenance=[]
    for source,variants in [('posterior_conditioned',('ema','raw')),('text_prior',('ema',))]:
        for variant in variants:
            paths=[args.root/'generated'/source/f'{arm}_{variant}_step5000_generated.npz' for arm in ('P0','P1')]
            for path in paths:provenance.append({'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            a,ak=read_archive(paths[0]);b,bk=read_archive(paths[1]);all_rows.extend(audit_pair(a,ak,b,bk,source,variant))
    with (args.out/'paired_velocity_components.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    summary=summarize(all_rows,args.bootstrap)
    (args.out/'velocity_summary.json').write_text(json.dumps({'provenance':provenance,'delta_direction':'P1 minus P0','units':'velocity m/s; squared velocity m^2/s^2','bootstrap':'source-motion clusters, average seeds first','groups':summary},indent=2,allow_nan=False))
    for g in summary:
        if g['plan']=='natural' and g['region']=='fixed_stick':
            print(g['source'],g['variant'],json.dumps({k:g['metrics'][k] for k in ('mean_speed_delta','root_energy_delta','relative_energy_delta','cross_energy_delta','cancellation_delta','amplitude_contribution','coordination_contribution')}))
    print(f'Wrote {len(all_rows)} paired case-region records to {args.out}')

if __name__=='__main__':main()

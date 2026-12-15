#!/usr/bin/env python3
"""One-pass CPU-only follow-up of PhysMARD saved P0/P1 native outputs.
No model loading, regeneration, training, or external dependencies except NumPy.
Uses the verified December 15 archive schema. Output comparisons are descriptive
paired interventions, not GT reconstruction errors or causal gradient attribution.
"""
import argparse, csv, json, math, os
from pathlib import Path
import numpy as np

FPS=20.; EPS=1e-12
DEFAULT='/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215'
SOURCES=(('posterior_conditioned','ema'),('posterior_conditioned','raw'),('text_prior','ema'))
FIELDS=('world_joints','support_points','panel_index','seed','plan','lengths','contact_states','motion_ids','frame_mask','geometry','categories','captions')
STATES=('air','flat_stick','flat_slide','forefoot_stick','forefoot_slide','tip_stick','tip_slide')

def load(p):
    with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in FIELDS}
    keys=[(int(i),int(s),str(q)) for i,s,q in zip(d['panel_index'],d['seed'],d['plan'])]
    if len(set(keys))!=len(keys): raise ValueError(f'duplicate case keys: {p}')
    return d,dict(zip(keys,range(len(keys))))

def avg(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; return float(x.mean()) if x.size else np.nan

def rms(x): return np.sqrt(avg(np.sum(np.asarray(x)**2,axis=-1)))
def norm2(x): return np.sum(x*x,axis=-1)
def div(a,b): return a/b if np.isfinite(b) and abs(b)>EPS else np.nan

def pairmeta(a,i,b,j):
    for k in ('lengths','geometry','contact_states','frame_mask','motion_ids','captions','categories'):
        if not np.array_equal(a[k][i],b[k][j]): raise ValueError(f'pair metadata mismatch: {k}, {i}, {j}')
    n=int(a['lengths'][i]); mask=a['frame_mask'][i]
    if n<2 or n%4 or not mask[:n].all() or mask[n:].any(): raise ValueError('unexpected length or mask')
    return n

def get(d,i,n):
    j=d['world_joints'][i,:n].astype(float); p=d['support_points'][i,:,:n].astype(float)
    g=d['geometry'][i].astype(float).reshape(2,3,2)
    s=d['contact_states'][i,:,:n].astype(int)
    if not (np.isfinite(j).all() and np.isfinite(p).all() and np.isfinite(g).all()): raise ValueError('nonfinite motion/geometry')
    if s.min()<0 or s.max()>6: raise ValueError('unknown contact state')
    return j,p,g,s

def signals(j,p,g,s):
    n=len(j); f=np.arange(2)[:,None]; t=np.arange(n)[None,:]; idx=np.where(s>=5,2,1)
    selected=p[f,t,idx]
    # Eq.48: same destination landmark at both endpoints, including switching transitions.
    a=p[f,t[:,:-1],idx[:,1:]]; b=p[f,t[:,1:],idx[:,1:]]
    u=np.broadcast_to(np.diff(j[:,0][:,[0,2]],axis=0)[None]*FPS,(2,n-1,2))
    w=(b-a)[...,[0,2]]*FPS; v=w-u
    d=(j[:,[10,11]]-j[:,[7,8]]).transpose(1,0,2)
    length=np.linalg.norm(d,axis=-1)
    pitch=np.degrees(np.arcsin(np.clip(np.divide(d[...,1],length,out=np.full_like(length,np.nan),where=length>EPS),-1,1)))
    along=g[:,0,0]-g[:,1,0]; normal=g[:,0,1]-g[:,1,1]
    target=np.degrees(np.arctan(np.divide(-normal,along,out=np.full_like(along,np.nan),where=np.abs(along)>EPS)))
    return dict(u=u,v=v,w=w,height=selected[...,1],pitch=pitch,flat_error=pitch-target[:,None],
                heel_pad_gap=p[:,:,0,1]-p[:,:,1,1],penetration=np.maximum(-p[...,1].min(axis=2),0))

def transition_masks(s):
    a,b=s[:,:-1],s[:,1:]; same=a==b
    stick=same&np.isin(b,[1,3,5]); air=same&(b==0)
    region=lambda x: np.where(x==0,0,(x+1)//2)
    slide=(region(a)==region(b))&(a>0)&~stick
    masks={'stick':stick,'air':air,'slide_likelihood':slide,'free_transition':~(stick|slide),
           'all':np.ones_like(stick),'contact_transition':(a>0)&(b>0)}
    masks.update({name:same&(b==k) for k,name in enumerate(STATES)})
    return masks

def frames_masks(s):
    m={'all':np.ones_like(s,bool),'contact':s>0,'stick':np.isin(s,[1,3,5]),'slide_likelihood':np.isin(s,[2,4,6]),'air':s==0,'flat':np.isin(s,[1,2])}
    m.update({name:s==k for k,name in enumerate(STATES)}); return m

def vel_stats(x,m):
    u,v,w=x['u'][m],x['v'][m],x['w'][m]
    E=avg(norm2(u))+avg(norm2(v)); R=avg(norm2(w)); C=1-div(R,E)
    align=div(avg(np.sum(u*v,axis=-1)),np.sqrt(avg(norm2(u))*avg(norm2(v))))
    return dict(speed=avg(np.linalg.norm(w,axis=-1)),root_energy=avg(norm2(u)),relative_energy=avg(norm2(v)),residual_energy=R,
                normalized_residual=div(R,E),cancellation=C,cosine=align)

def frame_stats(x,m,flat):
    h=x['height'][m]; pe=x['flat_error'][m&flat]
    return dict(height_signed=avg(h),height_abs=avg(abs(h)),height_sq=avg(h*h),
                penetration_mean=avg(x['penetration'][m]),penetration_over_10mm=avg(x['penetration'][m]>.01),
                pitch_mean_deg=avg(x['pitch'][m]),flat_pitch_abs_deg=avg(abs(pe)),flat_pitch_sq_deg=avg(pe*pe),
                heel_pad_gap_abs=avg(abs(x['heel_pad_gap'][m&flat])))

def runs(mask):
    a=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==1)
    b=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==-1)
    return zip(a,b)

def lag_episode(u,v,maxlag=3):
    # Common central u samples and equal length for every candidate lag. No circular wrap.
    n=len(u); t=np.arange(maxlag,n-maxlag)
    if len(t)<4:return None
    base=u[t]; vals=[]
    for l in range(-maxlag,maxlag+1):
        vv=v[t+l]; E=avg(norm2(base))+avg(norm2(vv))
        vals.append((avg(norm2(base+vv)),div(avg(norm2(base+vv)),E)))
    a=np.array(vals); zero=a[maxlag]; valid=np.isfinite(a[:,1])
    if not valid.any():return None
    # Prefer smaller absolute lag for ties; normalized metric avoids favoring mere amplitude changes.
    best=min(np.flatnonzero(valid),key=lambda k:(round(a[k,1],12),abs(k-maxlag),k))
    return dict(n_core=len(t),best_lag_frames=int(best-maxlag),best_lag_abs_frames=abs(int(best-maxlag)),
                zero_norm=zero[1],best_norm=a[best,1],oracle_norm_gain=zero[1]-a[best,1],
                zero_energy=zero[0],oracle_energy_at_norm_lag=a[best,0],
                **{f'norm_lag_{l:+d}':a[l+maxlag,1] for l in range(-maxlag,maxlag+1)})

def spectra(u,v):
    # Rectangular DFT on one contiguous episode; DC separated. Parseval exact.
    # No window/zero padding, so frequency resolution is limited by episode length.
    n=len(u)
    if n<10:return None
    U=np.fft.rfft(u,axis=0); V=np.fft.rfft(v,axis=0)
    weight=np.ones(len(U))*2; weight[0]=1
    if n%2==0:weight[-1]=1
    weight/=n*n
    A=weight*norm2(abs(U)); B=weight*norm2(abs(V)); X=2*weight*np.real(np.sum(U*np.conj(V),axis=-1)); R=A+B+X
    if not np.isclose(R.sum(),avg(norm2(u+v)),atol=1e-9,rtol=1e-9):raise ValueError('Parseval mismatch')
    f=np.fft.rfftfreq(n,1/FPS); out={}
    for name,m in [('dc',f==0),('low',(f>0)&(f<2)),('mid',(f>=2)&(f<5)),('high',f>=5)]:
        if not m.any():continue
        E=float((A+B)[m].sum()); r=float(R[m].sum())
        out[name]=dict(root_energy=float(A[m].sum()),relative_energy=float(B[m].sum()),cross_energy=float(X[m].sum()),
                       residual_energy=r,component_energy=E,normalized_residual=div(r,E),n_bins=int(m.sum()))
    return out

def summarize_episode(items):
    if not items:return {}
    keys=set().union(*(x.keys() for x in items)); return {k:avg([x.get(k,np.nan) for x in items]) for k in sorted(keys)}

def temporal(x,s):
    ls=[]; spec={}; count=0
    for foot in range(2):
        for k in (1,3,5):
            m=(s[foot,1:]==k)&(s[foot,:-1]==k)
            for a,b in runs(m):
                u=x['u'][foot,a:b]; v=x['v'][foot,a:b]
                if len(u)<10:continue
                count+=1; l=lag_episode(u,v)
                if l:ls.append(l)
                d=spectra(u,v)
                for band,z in (d or {}).items():spec.setdefault(band,[]).append(z)
    return summarize_episode(ls),{k:summarize_episode(v) for k,v in spec.items()},count

def edit_masks(n):
    l=n//4; width=max(1,min(6,l//4)); start=4*((l-width)//2); end=start+4*width; trim=2 if end-start>=8 else 1
    inside=np.zeros(n,bool);inside[start+trim:end-trim]=True
    outside=np.ones(n,bool);outside[start:end]=False
    return inside,outside

def locality(j0,j1,p0,p1,n):
    inside,outside=edit_masks(n); dr=j1-j0; dl=(j1-j1[:,0:1])-(j0-j0[:,0:1]); out={}
    # Report world and root-relative effects separately, not as errors.
    for region,m in [('inside',inside),('outside',outside)]:
        for label,idx in [('root',[0]),('left_foot',[7,10]),('right_foot',[8,11]),('upper',[12,13,14,15,16,17,18,19,20,21])]:
            out[f'{region}_{label}_world_rms']=rms(dr[m][:,idx]);out[f'{region}_{label}_relative_rms']=rms(dl[m][:,idx])
        out[f'{region}_left_pad_world_rms']=rms((p1-p0)[0,m,1]);out[f'{region}_right_pad_world_rms']=rms((p1-p0)[1,m,1])
    out['outside_inside_left_relative_ratio']=div(out['outside_left_foot_relative_rms'],out['inside_left_foot_relative_rms'])
    out['inside_right_left_relative_ratio']=div(out['inside_right_foot_relative_rms'],out['inside_left_foot_relative_rms'])
    return out

def intervention(j,p,n):
    m,_=edit_masks(n); tr=m[1:]&m[:-1]; u=np.diff(j[:,0][:,[0,2]],axis=0)*FPS; w=np.diff(p[0,:,1][:,[0,2]],axis=0)*FPS
    return dict(left_pad_height=avg(p[0,m,1,1]),left_pad_speed=avg(np.linalg.norm(w[tr],axis=-1)),root_speed=avg(np.linalg.norm(u[tr],axis=-1)))

def plan_stats(s):
    o={f'occ_{name}':avg(s==k) for k,name in enumerate(STATES)}
    o.update(switch_rate=avg(s[:,1:]!=s[:,:-1]),bilateral_air=avg((s==0).all(axis=0)),both_stick=avg(np.isin(s,[1,3,5]).all(axis=0)),
             mixed_four_frame_block=avg(np.any(s.reshape(2,-1,4)!=s.reshape(2,-1,4)[:,:,:1],axis=2)))
    for name,ks in [('air',[0]),('stick',[1,3,5]),('slide',[2,4,6])]:
        lengths=[b-a for f in s for a,b in runs(np.isin(f,ks))];o[f'dwell_{name}_frames']=avg(lengths)
    return o

def paired(base,exp,meta,kind,region):
    r=dict(meta,analysis=kind,region=region)
    for k in sorted(base.keys()&exp.keys()):
        r[k+'_P0']=base[k];r[k+'_P1']=exp[k];r[k+'_delta']=exp[k]-base[k]
    return r

def rows_for(a,ak,b,bk,source,variant):
    if ak.keys()!=bk.keys():raise ValueError('case keys differ')
    rows=[]; plans=[]; correlations=[]
    for key in sorted(ak):
        i,j=ak[key],bk[key]; panel,seed,plan=key;n=pairmeta(a,i,b,j)
        A=get(a,i,n); B=get(b,j,n); ia=ak[(panel,seed,'natural')]; ib=bk[(panel,seed,'natural')]
        nat=a['contact_states'][ia,:,:n];
        if not np.array_equal(nat,b['contact_states'][ib,:,:n]):raise ValueError('natural masks differ')
        meta=dict(source=source,variant=variant,panel_index=panel,seed=seed,plan=plan,motion_id=str(a['motion_ids'][i]),category=str(a['categories'][i]))
        # Score both actual provided plan and fixed natural plan; NEVER compare changing masks across interventions.
        modes=[('fixed_natural',nat)]
        if plan!='natural':modes.append(('supplied',A[3]))
        for mode,s in modes:
            xa=signals(*A[:3],s);xb=signals(*B[:3],s)
            for region,m in transition_masks(s).items():
                if m.any():
                    r=paired(vel_stats(xa,m),vel_stats(xb,m),meta,'state_velocity',mode+':'+region);r['n_transitions']=int(m.sum());rows.append(r)
            for region,m in frames_masks(s).items():
                if m.any():
                    r=paired(frame_stats(xa,m,np.isin(s,[1,2])),frame_stats(xb,m,np.isin(s,[1,2])),meta,'state_geometry',mode+':'+region);r['n_frames']=int(m.sum());rows.append(r)
            # Episode timing/frequency is expensive only in concept: saved arrays, no model calls.
            if mode=='fixed_natural':
                la,sa,na=temporal(xa,s);lb,sb,nb=temporal(xb,s)
                if la and lb:
                    r=paired(la,lb,meta,'lag','fixed_stick');r['n_episodes']=min(na,nb);rows.append(r)
                for band in sa.keys()&sb.keys():
                    r=paired(sa[band],sb[band],meta,'spectrum',band);r['n_episodes']=min(na,nb);rows.append(r)
                st=transition_masks(s)['stick']; flat=np.isin(s,[1,2]); con=s>0
                if st.any() and con.any() and flat.any():
                    rr=paired(dict(speed=vel_stats(xa,st)['speed'],norm=vel_stats(xa,st)['normalized_residual'],height=avg(abs(xa['height'][con])),pitch=avg(abs(xa['flat_error'][flat]))),
                              dict(speed=vel_stats(xb,st)['speed'],norm=vel_stats(xb,st)['normalized_residual'],height=avg(abs(xb['height'][con])),pitch=avg(abs(xb['flat_error'][flat]))),meta,'residual_correlation','fixed_natural')
                    correlations.append(rr)
        if plan=='natural':plans.append(dict(meta,**plan_stats(nat),**{f'geom_{k}':float(v) for k,v in enumerate(A[2].ravel())}))
        if plan in ('slide','air'):
            ka=(panel,seed,'stick'); As=get(a,ak[ka],n);Bs=get(b,bk[ka],n)
            rows.append(paired(locality(As[0],A[0],As[1],A[1],n),locality(Bs[0],B[0],Bs[1],B[1],n),meta,'locality',plan+'-stick'))
            aa=intervention(*A[:2],n);az=intervention(*As[:2],n);ba=intervention(*B[:2],n);bz=intervention(*Bs[:2],n)
            rows.append(paired({k:aa[k]-az[k] for k in aa},{k:ba[k]-bz[k] for k in ba},meta,'plan_response',plan+'-stick'))
    return rows,plans,correlations

def write_csv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def clusters(rows,k):
    groups={}
    for r in rows:groups.setdefault(r['motion_id'].lstrip('M'),[]).append(r.get(k,np.nan))
    return {q:avg(v) for q,v in groups.items()}

def bootstrap(v,rng,nboot):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not len(v):return dict(n=0,mean=None,ci95=None)
    if len(v)<2:return dict(n=len(v),mean=float(v.mean()),ci95=None)
    x=v[rng.integers(0,len(v),(nboot,len(v)))].mean(1)
    return dict(n=len(v),mean=float(v.mean()),ci95=np.quantile(x,[.025,.975]).tolist())

def summarize(rows,nboot):
    groups={};rng=np.random.default_rng(20261215);out=[]
    keys=('source','variant','analysis','plan','region')
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for g,rs in sorted(groups.items()):
        for k in sorted(set().union(*(r.keys() for r in rs))):
            if not k.endswith(('_P0','_P1','_delta')):continue
            v=list(clusters(rs,k).values());out.append(dict(zip(keys,g),metric=k,**bootstrap(v,rng,nboot)))
    return out

def rank(x):
    x=np.asarray(x);order=np.argsort(x,kind='stable');o=np.zeros(len(x));i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        o[order[i:j]]=(i+j-1)/2;i=j
    return o

def correlations(rows):
    groups={};out=[]
    for r in rows:groups.setdefault((r['source'],r['variant'],r['plan']),[]).append(r)
    for group,rs in sorted(groups.items()):
        for x,y in [('height','speed'),('pitch','speed'),('height','pitch'),('height','norm'),('pitch','norm')]:
            a=clusters(rs,x+'_delta');b=clusters(rs,y+'_delta');v=np.array([(a[k],b[k]) for k in sorted(a.keys()&b.keys())]);v=v[np.isfinite(v).all(1)]
            if len(v)<4 or (v.std(0)<EPS).any():continue
            out.append(dict(source=group[0],variant=group[1],plan=group[2],x=x,y=y,n=len(v),pearson=float(np.corrcoef(v.T)[0,1]),spearman=float(np.corrcoef(rank(v[:,0]),rank(v[:,1]))[0,1])))
    return out

def prior_comparison(rows):
    # Compare sample-level distributions of inferred vs prior plans, NOT accuracy.
    a={(r['panel_index'],r['seed']):r for r in rows if r['source']=='posterior_conditioned' and r['variant']=='ema'}
    b={(r['panel_index'],r['seed']):r for r in rows if r['source']=='text_prior' and r['variant']=='ema'}
    out=[]
    for key in sorted(a.keys()&b.keys()):
        x,y=a[key],b[key]
        if x['motion_id']!=y['motion_id']:continue
        r={k:x[k] for k in ('motion_id','panel_index','seed','category')}
        for k in x.keys()&y.keys():
            if k.startswith(('occ_','dwell_','geom_')) or k in ('switch_rate','bilateral_air','both_stick','mixed_four_frame_block'):
                r[k+'_posterior']=x[k];r[k+'_prior']=y[k];r[k+'_delta']=y[k]-x[k]
        out.append(r)
    return out

def selftest():
    u=np.c_[np.sin(np.arange(80)*.3),np.cos(np.arange(80)*.3)];v=-u
    l=lag_episode(u,v);assert l['best_lag_frames']==0 and abs(l['zero_norm'])<EPS
    v=-np.roll(u,2,axis=0);assert lag_episode(u,v)['best_lag_frames']==2
    assert sum(x['residual_energy'] for x in spectra(u,-u).values())<1e-10
    n=32;j=np.zeros((n,22,3));j[:,0,0]=np.arange(n)/FPS;j[:,10,0]=1;j[:,11,0]=1;p=np.zeros((2,n,3,3));g=np.array([[[0.,0.],[1.,0.],[2.,0.]]]*2);s=np.ones((2,n),int)
    x=signals(j,p,g,s);assert np.allclose(x['w'],0) and np.allclose(x['u'],-x['v']);assert vel_stats(x,transition_masks(s)['stick'])['cancellation']==1
    s[:,16:]=5;p[:,:,2,0]=2.;x=signals(j,p,g,s);assert np.allclose(x['w'],0) # no false switch impulse
    print('Synthetic checks passed (lag sign, Parseval, destination landmark, planted support).',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path(DEFAULT));ap.add_argument('--out',type=Path,default=Path('offline_followup'));ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:selftest();return
    args.out.mkdir(parents=True,exist_ok=True);allrows=[];plans=[];corr=[];missing=[];provenance=[]
    for source,variant in SOURCES:
        paths=[args.root/'generated'/source/f'{arm}_{variant}_step5000_generated.npz' for arm in ('P0','P1')]
        if not all(p.is_file() for p in paths):missing.extend(str(p) for p in paths if not p.is_file());continue
        print(f'Analyzing {source}/{variant}',flush=True)
        a,ak=load(paths[0]);b,bk=load(paths[1]);rs,ps,cs=rows_for(a,ak,b,bk,source,variant);allrows+=rs;plans+=ps;corr+=cs
        provenance.extend({'path':str(p),'size_bytes':p.stat().st_size} for p in paths)
        del a,b
    if not allrows:raise SystemExit('No matched archives found. Expected paths: '+str(missing))
    write_csv(args.out/'paired_case_metrics.csv',allrows);write_csv(args.out/'plan_metrics.csv',plans);write_csv(args.out/'residual_correlation_case.csv',corr)
    print('Summarizing paired source-motion clusters...',flush=True)
    summary=summarize(allrows,args.bootstrap);write_csv(args.out/'summary.csv',summary)
    cor=correlations(corr);write_csv(args.out/'residual_correlations.csv',cor)
    pc=prior_comparison(plans);write_csv(args.out/'posterior_prior_plan_differences.csv',pc)
    rng=np.random.default_rng(20261215);pstats=[]
    if pc:
        for k in sorted(pc[0]):
            if k.endswith('_delta'):pstats.append(dict(metric=k,**bootstrap(list(clusters(pc,k).values()),rng,args.bootstrap)))
    write_csv(args.out/'posterior_prior_summary.csv',pstats)
    selected=[]
    for r in summary:
        if r['variant']!='ema':continue
        if (r['plan']=='natural' and ((r['analysis']=='state_velocity' and r['region'] in ('fixed_natural:stick','fixed_natural:air','fixed_natural:slide_likelihood') and r['metric'] in ('speed_delta','normalized_residual_delta','cancellation_delta')) or (r['analysis']=='lag' and r['metric'] in ('oracle_norm_gain_P0','oracle_norm_gain_P1','best_lag_abs_frames_P0','best_lag_abs_frames_P1','zero_norm_delta')) or (r['analysis']=='spectrum' and r['metric'] in ('residual_energy_delta','normalized_residual_delta')) or (r['analysis']=='state_geometry' and r['region'] in ('fixed_natural:contact','fixed_natural:flat','fixed_natural:air') and r['metric'] in ('height_abs_delta','height_signed_delta','flat_pitch_abs_deg_delta','penetration_over_10mm_delta')))) or (r['analysis']=='plan_response' and r['metric'] in ('left_pad_speed_P0','left_pad_speed_P1','left_pad_speed_delta','left_pad_height_P0','left_pad_height_P1','left_pad_height_delta')):selected.append(r)
    manifest=dict(provenance=provenance,missing=missing,rows=len(allrows),bootstrap=args.bootstrap,fps=FPS,delta='P1-P0',limits=['No ground truth or checkpoint access; contact states are supplied plans, not verified labels.','Raw unstandardized height/pitch metrics; no claim about Gaussian residual contribution or gradients.','Lag oracle is descriptive and optimistic (fit and score same episode); no causal intervention or held-out lag selection.','Spectrum uses per-episode rectangular DFT; equal episode weighting, finite resolution and leakage; no global time series concatenation.','Plan prior vs posterior differences compare saved draws, not posterior/prior KL or calibration.','All confidence intervals are exploratory source-motion-cluster bootstrap, not training seed replication or multiplicity-adjusted.'])
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    (args.out/'key_results.json').write_text(json.dumps(dict(selected=selected,prior_differences=pstats,correlations=cor),indent=2,allow_nan=False))
    with (args.out/'REPORT.md').open('w') as f:
        f.write('# PhysMARD offline follow-up\n\nP1 minus P0; native generation archives only. Units: m, m/s, squared m/s, degrees, or dimensionless.\n\n')
        f.write(f'Analyzed {len(allrows)} case-region rows. Missing archives: {missing or "none"}.\n\n')
        f.write('| Source | Analysis | Plan | Region | Metric | Mean | 95% CI | n |\n|---|---|---|---|---|---:|---|---:|\n')
        for r in selected:
            mean='NA' if r['mean'] is None else f"{r['mean']:.5g}";ci='NA' if r['ci95'] is None else f"[{r['ci95'][0]:.5g}, {r['ci95'][1]:.5g}]"
            f.write(f"| {r['source']} | {r['analysis']} | {r['plan']} | {r['region']} | {r['metric']} | {mean} | {ci} | {r['n']} |\n")
        f.write('\n## Limits\n'+'\n'.join('- '+x for x in manifest['limits'])+'\n')
    print(f'Done: {args.out.resolve()} ({len(allrows)} rows, {len(summary)} summaries)',flush=True)

if __name__=='__main__':main()

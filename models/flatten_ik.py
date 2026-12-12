"""CPU-only, sequence-level flat-floor correction for HumanML3D joints.
Inputs: world joints [T,22,3], B6 states [2,T], geometry [2,6],
optional observed per-foot support heights [2,T] (meters; air ignored).
State 0=air; 1..6=contact. Preserves foot orientation, root XZ, non-leg
relative poses, and each frame's original thigh/shin lengths. This is a
restricted vertical IK solver, NOT full-body dynamics or semantic retargeting.
Requires numpy/scipy. Run this file for a reproducible synthetic test.
"""
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linprog
import json
from pathlib import Path

LEGS = [(1,4,7,10),(2,5,8,11)]
# Historical B6 geometry means; supplied geometry overrides these.
GEOM = np.array([[-.057399658845737576,-.5554873408790105,.8742025229334831,-.17766558007718497,1.4024810168743134,.056020757134048464],[-.1140456368625164,-.4964977965970563,.8587828885316848,-.19065765396408593,1.4080958211421966,.0038720518942745214]])
STAIRS=np.array([0.,.1946929544210434,.38714611530303955,.5863009095191956,.7776663303375244])

def support_points(joints, geom):
    """Exact NumPy equivalent of repository support_point_positions_torch."""
    ankle=joints[:,[7,8]]; toe=joints[:,[10,11]]
    d=toe-ankle; length=np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-6)
    along=d/length; side=np.cross(along,[0.,1.,0.]); sn=np.linalg.norm(side,axis=-1,keepdims=True)
    side=np.where(sn>1e-6,side/np.maximum(sn,1e-6),[1.,0.,0.]); up=np.cross(side,along)
    c=np.asarray(geom).reshape(1,2,3,2)
    return ankle[:,:,None]+length[:,:,None]*(c[...,0:1]*along[:,:,None]+c[...,1:2]*up[:,:,None])

def interpolate_levels(h,known):
    t=np.arange(len(h)); ids=np.flatnonzero(known)
    if not len(ids): return np.zeros_like(h)
    if len(ids)==1: return np.full_like(h,h[ids[0]])
    return PchipInterpolator(ids,h[ids])(np.clip(t,ids[0],ids[-1]))

def two_bone(hip,old_knee,ankle,l1,l2,reference_ankle=None):
    """Analytic IK: closest knee on intersection circle to reference knee.
    Reference bend direction is projected onto new hip-ankle normal plane.
    """
    delta=ankle-hip; d=np.linalg.norm(delta,axis=-1)
    if np.any(d<1e-8) or np.any(d>l1+l2+1e-6) or np.any(d<abs(l1-l2)-1e-6):
        raise ValueError('Unreachable or singular IK target')
    u=delta/d[:,None]; along=(l1*l1-l2*l2+d*d)/(2*d)
    rad=np.sqrt(np.maximum(l1*l1-along*along,0)); v=old_knee-hip
    v=v-(v*u).sum(-1)[:,None]*u; vn=np.linalg.norm(v,axis=-1)
    # Deterministic fallback for straight reference legs. No claim of joint-limit safety.
    alt=np.tile([0.,0.,1.],(len(d),1)); alt-=np.sum(alt*u,axis=-1)[:,None]*u
    bad=np.linalg.norm(alt,axis=-1)<1e-8; alt[bad]=np.cross(u[bad],[1.,0.,0.])
    v=np.where((vn>1e-8)[:,None],v,alt); v/=np.linalg.norm(v,axis=-1)[:,None]
    return hip+along[:,None]*u+rad[:,None]*v

def solve_qp(H,b,A,lo,hi,max_iter=20000,tol=1e-9):
    """Solve min 1/2 x'Hx-b'x with lo<=Ax<=hi using sparse ADMM.
    Feasibility certified separately by LP; fail explicitly on nonconvergence.
    """
    eq=np.isfinite(lo)&np.isfinite(hi)&(abs(hi-lo)<1e-12)
    low=np.isfinite(lo)&~eq; high=np.isfinite(hi)&~eq
    feas=linprog(np.zeros(H.shape[0]), A_ub=sparse.vstack([-A[low],A[high]]),b_ub=np.r_[-lo[low],hi[high]],A_eq=A[eq],b_eq=lo[eq],bounds=(None,None),method='highs')
    if not feas.success: raise ValueError('Infeasible vertical-only constraints: '+feas.message)
    rho=20.; At=A.T.tocsc(); fact=factorized((H+rho*(At@A)).tocsc())
    x=feas.x; z=np.clip(A@x,lo,hi); u=np.zeros_like(z)
    for i in range(max_iter):
        x=fact(b+rho*(At@(z-u))); ax=A@x; old=z; z=np.clip(ax+u,lo,hi); u+=ax-z
        p=np.max(abs(ax-z)); dual=np.max(abs(rho*(At@(z-old))))
        if p<tol and dual<tol: break
    else: raise RuntimeError(f'QP did not converge: primal={p:g}, dual={dual:g}')
    return x,{'iterations':i+1,'primal_inf_m':float(p),'dual_inf':float(dual)}

def flatten(joints,states,geom,levels=None, smooth=30., jerk=5., floor=0.):
    """Return flattened joints and diagnostics. All constraints are in meters.
    Root/ankle horizontal coordinates unchanged; rigid ankle-to-toe segment.
    Fixed contacts: lowest sole point at floor. Airborne: nonpenetration only.
    Reach enforced by joint-specific per-frame leg lengths, positive vertical
    hip-ankle separation (upright walking assumption). No explicit XZ locking.
    B6 state-specific contact landmark gap is reported, not hidden.
    """
    X=np.asarray(joints,dtype=float); st=np.asarray(states); g=np.asarray(geom,dtype=float); T=len(X)
    if X.shape!=(T,22,3) or st.shape!=(2,T) or g.shape!=(2,6) or T<4: raise ValueError('Invalid input shapes')
    if not np.isfinite(X).all() or not np.isfinite(g).all() or not np.isin(st,np.arange(7)).all(): raise ValueError('Invalid input values')
    if levels is not None and np.shape(levels)!=(2,T): raise ValueError('levels must be [2,T]')
    pts=support_points(X,g); lowest=pts[...,1].min(2).T; contact=st!=0
    # Actual measured contact point reaches plane; inferred support heights guide swing.
    ref=[]
    for s in range(2):
        h=lowest[s] if levels is None else np.asarray(levels)[s]
        if not np.isfinite(h[contact[s]]).all(): raise ValueError('Missing inferred height on contacting frame')
        ref.append(floor-interpolate_levels(h,contact[s]))
        ref[-1][contact[s]]=floor-lowest[s,contact[s]]
    ref=np.array(ref); root_ref=ref.mean(0)
    # Root and two rigid-foot vertical shift trajectories, optimized jointly.
    I=sparse.eye(T,format='csc'); Z=sparse.csc_matrix((T,T))
    D2=sparse.diags([np.ones(T-2),-2*np.ones(T-2),np.ones(T-2)],[0,1,2],shape=(T-2,T),format='csc')
    D3=sparse.diags([-np.ones(T-3),3*np.ones(T-3),-3*np.ones(T-3),np.ones(T-3)],[0,1,2,3],shape=(T-3,T),format='csc')
    block=I+smooth*(D2.T@D2)+jerk*(D3.T@D3)
    H=sparse.block_diag([block,block,block],format='csc'); b=np.r_[root_ref,ref.ravel()]
    As=[]; lows=[]; highs=[]; lens=[]
    for s,(hip,knee,ankle,toe) in enumerate(LEGS):
        # foot shift bound: no penetration, equality during contact
        As.append(sparse.hstack([Z,I if s==0 else Z,I if s==1 else Z])); lower=floor-lowest[s]; upper=np.where(contact[s],lower,np.inf)
        lows.append(lower); highs.append(upper)
        l1=np.linalg.norm(X[:,hip]-X[:,knee],axis=-1); l2=np.linalg.norm(X[:,knee]-X[:,ankle],axis=-1); lens.append((l1,l2))
        if min(l1.min(),l2.min())<1e-6: raise ValueError('Degenerate leg length')
        horiz=np.linalg.norm((X[:,hip]-X[:,ankle])[:,[0,2]],axis=-1); v0=X[:,hip,1]-X[:,ankle,1]
        if np.any(horiz>l1+l2-1e-7): raise ValueError('Horizontal reach leaves no vertical IK margin')
        low=np.sqrt(np.maximum((abs(l1-l2)+1e-7)**2-horiz*horiz,0.))+1e-7
        high=np.sqrt(np.maximum((l1+l2-1e-7)**2-horiz*horiz,0.))
        As.append(sparse.hstack([I,-I if s==0 else Z,-I if s==1 else Z])); lows.append(low-v0); highs.append(high-v0)
    x,info=solve_qp(H,b,sparse.vstack(As,format='csc'),np.concatenate(lows),np.concatenate(highs))
    shifts=x.reshape(3,T); Y=X.copy(); Y[:,:,1]+=shifts[0,:,None]
    for s,(hip,knee,ankle,toe) in enumerate(LEGS):
        Y[:,[ankle,toe]]=X[:,[ankle,toe]]; Y[:,[ankle,toe],1]+=shifts[s+1,:,None]
        Y[:,knee]=two_bone(Y[:,hip],X[:,knee]+np.array([0,1,0])*shifts[0,:,None],Y[:,ankle],*lens[s])
    py=support_points(Y,g); low_y=py[...,1].min(2).T; active=np.where(st>=5,2,1)
    selected=np.take_along_axis(py[...,1].transpose(1,0,2),active[...,None],axis=2)[...,0]
    bones=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),(9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
    def bone(z):return np.stack([np.linalg.norm(z[:,a]-z[:,b],axis=-1) for a,b in bones],axis=1)
    max0=lambda v:float(np.max(np.abs(v))) if np.size(v) else 0.
    info.update(contact_lowest_max_abs_mm=1000*max0((low_y-floor)[contact]),all_sole_max_pen_mm=1000*max0(np.minimum(py[...,1]-floor,0)),active_landmark_max_abs_mm=1000*max0((selected-floor)[contact]),bone_length_max_change_mm=1000*max0(bone(Y)-bone(X)),foot_xz_max_change_mm=1000*max0(py[...,[0,2]]-pts[...,[0,2]]),root_xz_max_change_mm=1000*max0(Y[:,0,[0,2]]-X[:,0,[0,2]]))
    return Y,info,shifts

def synthetic_stairs(levels=STAIRS,down=False):
    """Synthetic 22-joint staircase walk with prescribed contacts, NOT mocap."""
    levels=np.asarray(levels); levels=levels[::-1] if down else levels
    nstep=len(levels)-1; T=20*nstep+21; t=np.arange(T); state=np.ones((2,T),int)
    foot=np.zeros((T,2,3)); foot[:,:,0]=[-.10,.10]; foot[:,:,2]=[.0,-.12]; h=np.full((2,T),levels[0]); baseline=h.copy()
    for i in range(nstep):
        s=i%2; a=10+20*i; b=a+15; q=np.linspace(0,1,b-a+1); w=3*q*q-2*q*q*q
        h0=h[s,a]; z0=foot[a,s,2]; h1=levels[i+1]; z1=.22*(i+1)
        h[s,a:b+1]=h0+(h1-h0)*w; baseline[s,a:b+1]=h[s,a:b+1]; h[s,b+1:]=h1; baseline[s,b+1:]=h1
        foot[a:b+1,s,2]=z0+(z1-z0)*w; foot[b+1:,s,2]=z1
        h[s,a:b+1]+=.13*np.sin(np.pi*q)**2; state[s,a+1:b]=0
    X=np.zeros((T,22,3)); root=np.stack([np.zeros(T),.79+baseline.mean(0),foot[:,:,2].mean(1)],axis=-1); X[:,0]=root
    for s,(hip,knee,ankle,toe) in enumerate(LEGS):
        X[:,hip]=root+np.array([(-1 if s==0 else 1)*.10,0.,0.]); a=GEOM[s].reshape(3,2); pitch=np.arctan2(a[1,1]-a[0,1],a[1,0]-a[0,0]); length=[.13430221378803253,.1348194181919098][s]; off=(-a[:,0]*np.sin(pitch)+a[:,1]*np.cos(pitch))*length
        X[:,ankle]=foot[:,s]; X[:,ankle,1]=h[s]-off.min(); X[:,toe]=X[:,ankle]+length*np.array([0.,-np.sin(pitch),np.cos(pitch)])
        guess=(X[:,hip]+X[:,ankle])/2+np.array([0,0,.25]); X[:,knee]=two_bone(X[:,hip],guess,X[:,ankle],np.full(T,.45),np.full(T,.45))
    # Rigid, illustrative upper body.
    for k,offset in {3:[0,.12,0],6:[0,.27,0],9:[0,.43,0],12:[0,.53,0],15:[0,.69,0],13:[-.10,.43,0],14:[.10,.43,0],16:[-.21,.40,0],17:[.21,.40,0],18:[-.24,.14,.05],19:[.24,.14,-.05],20:[-.25,-.09,.10],21:[.25,-.09,-.10]}.items():X[:,k]=root+offset
    return X,state,baseline

def metrics(X,S):
    pts=support_points(X,GEOM); lo=pts[...,1].min(2).T; contact=S!=0
    return {'contact_abs_mean_mm':float(np.mean(abs(lo[contact]))*1000),'max_sole_pen_mm':float(np.maximum(-pts[...,1],0).max()*1000),'root_vertical_range_cm':float(np.ptp(X[:,0,1])*100),'root_mean_abs_jerk_cm_s3':float(np.mean(abs(np.diff(X[:,0,1],n=3)))*800000),'max_airborne_lowest_height_cm':float(np.max(lo[~contact])*100) if (~contact).any() else None}

def demo(outdir):
    out=Path(outdir); out.mkdir(exist_ok=True,parents=True); results={}
    for name,levels,down in [('ascent',STAIRS,False),('descent',STAIRS,True),('flat',np.zeros(5),False),('raised_flat',np.full(5,.18),False)]:
        X,S,H=synthetic_stairs(levels,down); Y,info,shift=flatten(X,S,GEOM,H); pts=support_points(X,GEOM); lowest=pts[...,1].min(axis=(1,2)); B=X.copy(); B[:,:,1]-=lowest[:,None]
        assert info['contact_lowest_max_abs_mm']<1e-4 and info['all_sole_max_pen_mm']<1e-4 and info['bone_length_max_change_mm']<1e-4 and info['foot_xz_max_change_mm']<1e-4
        if name=='flat':assert np.max(abs(Y-X))<1e-6
        if name=='raised_flat': assert np.max(abs(Y-X+np.array([0,.18,0])))<1e-6
        results[name]={'original':metrics(X,S),'global_lowest_projection':metrics(B,S),'ik':metrics(Y,S),'verification':info,'max_joint_change_cm':float(np.max(np.linalg.norm(Y-X,axis=-1))*100)}
        if name=='ascent':np.savez_compressed(out/'synthetic_stair_ik.npz',original=X,global_projection=B,flattened=Y,states=S,levels=H,geom=GEOM,shifts=shift)
    (out/'flatten_ik_results.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))


def joints_to_hml67_from_reference(orig_67: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Convert flattened [T, 22, 3] world joints back to HumanML3D [T, 67] preserving root XZ/yaw from orig_67."""
    T = int(orig_67.shape[0])
    out = np.array(orig_67, dtype=np.float32, copy=True)
    j = np.asarray(joints, dtype=np.float64)
    rot = np.asarray(orig_67[:, 0], dtype=np.float64)
    ang = np.zeros(T, dtype=np.float64)
    ang[1:] = rot[:-1]
    ang = np.cumsum(ang)
    quat = np.zeros((T, 4), dtype=np.float64)
    quat[:, 0] = np.cos(ang)
    quat[:, 2] = np.sin(ang)

    # World -> local heading frame for joints 1..21 (Y stays world Y per recover_from_ric_torch)
    rel = j[:, 1:, :].copy()
    rel[:, :, 0] -= j[:, 0:1, 0]
    rel[:, :, 2] -= j[:, 0:1, 2]

    q_t = torch.from_numpy(quat)[:, None, :].expand(T, 21, 4).reshape(-1, 4)
    v_t = torch.from_numpy(rel).reshape(-1, 3)
    qv = q_t[:, 1:]
    uv = torch.cross(qv, v_t, dim=1)
    uuv = torch.cross(qv, uv, dim=1)
    rel_local = (v_t + 2.0 * (q_t[:, :1] * uv + uuv)).view(T, 21, 3).numpy()

    out[:, 3] = j[:, 0, 1].astype(np.float32)
    out[:, 4:67] = rel_local.reshape(T, 63).astype(np.float32)
    return out


if __name__=='__main__':demo(Path(__file__).parent)

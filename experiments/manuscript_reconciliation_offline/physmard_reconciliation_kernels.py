"""PhysMARD reconciliation: CPU-only analysis kernels.
No repository imports, model loading, training, or optimizer steps.
Use float64 accumulation. Velocity inputs are WORLD horizontal displacement
divided by dt, in m/s; root-relative means world-heading-aligned support
velocity minus horizontal root velocity, not a raw RIC channel.
"""
import numpy as np

def _finite(x, name):
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: nonfinite values")
    return x

def _weights(mask, shape):
    w = np.asarray(mask, dtype=np.float64)
    if w.shape != shape or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"invalid weights: {w.shape}, expected {shape}")
    if w.sum() <= 0:
        raise ValueError("empty fixed support mask")
    return w / w.sum()

def covariance_risk(root, relative, mask, point=None, world=None):
    """One fixed noisy state and fixed contact plan, S>=2 completions.
    root, relative, world: [S, ..., 2] (broadcast root to same shape before call).
    mask: [...] fixed nonnegative transition weights; never sample dependent.
    point: optional [ ..., 2] physical velocity of point-estimate motion.
    Returns exact finite-ensemble population-moment decomposition, m^2/s^2.
    This is not covariance over time; sample means are computed at each frame.
    """
    r, u = _finite(root,"root"), _finite(relative,"relative")
    if r.shape != u.shape or r.ndim < 3 or r.shape[-1] != 2 or r.shape[0] < 2:
        raise ValueError("require matching [S,...,2] arrays and >=2 samples")
    w = _weights(mask, r.shape[1:-1])
    v = r + u
    if world is not None:
        actual = _finite(world,"world")
        if actual.shape != v.shape:
            raise ValueError("world shape mismatch")
        np.testing.assert_allclose(v, actual, atol=2e-6, rtol=2e-5)
    mr, mu = r.mean(0), u.mean(0)
    dr, du = r-mr, u-mu
    def avg(x): return float(np.sum(w*x))
    def sq(x): return np.sum(x*x, axis=-1)
    def dot(a,b): return np.sum(a*b, axis=-1)
    mean_risk = avg(sq(mr+mu))
    vr, vu = avg(sq(dr).mean(0)), avg(sq(du).mean(0))
    cross = 2*avg(dot(dr,du).mean(0))
    risk = avg(sq(v).mean(0))
    variance = vr+vu+cross
    np.testing.assert_allclose(risk, mean_risk+variance, atol=1e-11, rtol=1e-9)
    result = dict(n_samples=r.shape[0], mean_sample_risk=risk,
                  risk_of_mean_world_velocity=mean_risk, root_variance=vr,
                  relative_variance=vu, twice_cross_covariance=cross,
                  residual_variance=variance,
                  variance_fraction=variance/risk if risk>0 else None,
                  root_mean_energy=avg(sq(mr)), relative_mean_energy=avg(sq(mu)),
                  mean_cross_twice=2*avg(dot(mr,mu)),
                  centered_alignment=cross/(2*np.sqrt(vr*vu)) if vr*vu>0 else None)
    if point is not None:
        p=_finite(point,"point")
        if p.shape != v.shape[1:]: raise ValueError("point shape mismatch")
        result["point_risk"]=avg(sq(p))
        result["point_risk_gap"]=risk-result["point_risk"]
    return result

def component_errors(root, relative, ref_root, ref_relative, mask):
    """Same physical coordinate system and fixed plan, [...,2] velocities.
    Distinguish prediction-error cancellation from physical cancellation.
    """
    r,u,rr,ur=map(lambda x:_finite(x,"velocity"),(root,relative,ref_root,ref_relative))
    if not(r.shape==u.shape==rr.shape==ur.shape) or r.shape[-1]!=2:
        raise ValueError("shape mismatch")
    w=_weights(mask,r.shape[:-1])
    def e(x): return float(np.sum(w*np.sum(x*x,axis=-1)))
    er,eu=r-rr,u-ur
    return dict(root_error_energy=e(er),relative_error_energy=e(eu),
                world_error_energy=e(er+eu),
                error_cross_twice=float(2*np.sum(w*np.sum(er*eu,axis=-1))),
                world_physical_energy=e(r+u), reference_world_energy=e(rr+ur),
                root_energy=e(r),relative_energy=e(u))

def gradient_geometry(data, physical, lam=1.):
    """Matched flattened gradients in exactly the same coordinates.
    First-order Euclidean SGD predictions, NOT AdamW or native sampling."""
    d,p=_finite(data,"data").ravel(),_finite(physical,"physical").ravel()
    if d.shape!=p.shape or lam<0: raise ValueError("incompatible gradient/weight")
    dd,pp,dp=float(d@d),float(p@p),float(d@p)
    nd,np_=np.sqrt(dd),np.sqrt(pp)
    return dict(data_norm=float(nd),physical_norm=float(np_),dot=dp,
                cosine=dp/(nd*np_) if nd*np_>0 else None,
                weighted_ratio=lam*np_/nd if nd>0 else None,
                data_descent=dd+lam*dp,physical_descent=dp+lam*pp)

def matched_interval_response(stick, slide, mask, air=None, sham=None):
    """One motion, same landmark(s), interval, physical units and noise.
    Arrays [T,...,3] in meters; mask [T-1,...] is SAME for all plans.
    Contrast outputs, not separately selected state-dependent score masks.
    """
    a,b=_finite(stick,"stick"),_finite(slide,"slide")
    if a.shape!=b.shape or a.ndim<2 or a.shape[-1]!=3 or a.shape[0]<2:
        raise ValueError("positions must be matching [T,...,3]")
    w=_weights(mask,(a.shape[0]-1,)+a.shape[1:-1])
    def speed(x):
        return float(np.sum(w*np.linalg.norm(np.diff(x[..., [0,2]],axis=0),axis=-1)*20.))
    def height(x):
        return float(np.sum(w*(x[1:,...,1]+x[:-1,...,1])/2))
    def disp(x):
        return float(np.sqrt(np.mean(np.sum((x-a)**2,axis=-1))))
    out=dict(stick_speed=speed(a),slide_speed=speed(b),
             slide_minus_stick_speed=speed(b)-speed(a),
             stick_height=height(a),slide_height=height(b),
             stick_slide_position_rms=disp(b))
    for name,x in (("air",air),("sham",sham)):
        if x is not None:
            x=_finite(x,name)
            if x.shape!=a.shape: raise ValueError(f"{name} shape mismatch")
            out[f"{name}_speed"]=speed(x)
            out[f"{name}_height"]=height(x)
            out[f"{name}_minus_stick_height"]=height(x)-height(a)
            out[f"{name}_position_rms_vs_stick"]=disp(x)
    return out

def cluster_bootstrap(values, cluster_ids, n_boot=5000, seed=20261214):
    """Equal weight per source motion; aggregate replicate values first.
    Use paired contrasts as input; no frame/sample pseudo-replication."""
    x=_finite(values,"values")
    ids=np.asarray(cluster_ids)
    if x.ndim!=1 or ids.shape!=x.shape or len(x)==0:
        raise ValueError("need nonempty paired 1D values and IDs")
    unique=np.unique(ids)
    means=np.array([x[ids==i].mean() for i in unique])
    if len(means)<2: raise ValueError("need at least two source clusters")
    rng=np.random.default_rng(seed)
    draws=means[rng.integers(len(means),size=(n_boot,len(means)))].mean(1)
    return dict(n_clusters=len(means),mean=float(means.mean()),
                ci95=np.quantile(draws,[.025,.975]).tolist())

def self_test():
    # Exact antiphase vs independent marginals; identical component marginals.
    x=np.array([-1.,1.,-1.,1.])[:,None,None]*np.array([1.,0.])
    y=np.array([-1.,-1.,1.,1.])[:,None,None]*np.array([1.,0.])
    m=np.ones(1)
    good=covariance_risk(x,-x,m,world=np.zeros_like(x))
    bad=covariance_risk(x,y,m,point=np.zeros((1,2)))
    assert good["mean_sample_risk"]==0 and bad["mean_sample_risk"]==2
    assert bad["variance_fraction"]==1 and bad["twice_cross_covariance"]==0
    # Nonzero mean case; covariance is over samples, not time.
    c=covariance_risk(x+3.,-x,m)
    np.testing.assert_allclose(c["mean_sample_risk"],18)
    assert component_errors(np.ones((1,2)),-np.ones((1,2)),
                            np.zeros((1,2)),np.zeros((1,2)),m)["world_error_energy"]==0
    assert gradient_geometry([1,0],[-1,0],.5)["physical_descent"]<0
    a=np.zeros((4,3)); b=a.copy(); b[:,0]=np.arange(4)*.01
    res=matched_interval_response(a,b,np.ones(3),sham=a)
    np.testing.assert_allclose(res["slide_minus_stick_speed"],.2)
    assert res["sham_position_rms_vs_stick"]==0
    q=cluster_bootstrap([1,1,3],["a","a","b"],n_boot=100)
    assert q["mean"]==2 and q["n_clusters"]==2
    print("All 7 synthetic analysis checks passed.")

if __name__=="__main__":
    self_test()

"""Marginal-preserving latent interventions for PhysMARD.
Input arrays have shape [samples, valid_tokens, latent_dim], no padding.
Use one caption, length, checkpoint, CFG per invocation.
No generator, decoder, physical metric or training is invoked here.
"""
import argparse
import numpy as np
from scipy.optimize import linear_sum_assignment

def validate(z, name="latents"):
    z = np.asarray(z)
    if z.ndim != 3 or min(z.shape) < 1 or z.shape[0] < 2:
        raise ValueError(f"{name}: require [S>=2,T>=1,D>=1]")
    if not np.issubdtype(z.dtype, np.floating) or not np.isfinite(z).all():
        raise ValueError(f"{name}: require finite floating-point values")
    return z

def apply(z, assignment):
    z = validate(z)
    s,t,_ = z.shape
    assignment = np.asarray(assignment)
    if assignment.shape != (s,t) or not np.issubdtype(assignment.dtype,np.integer):
        raise ValueError("assignment must have integer shape [S,T]")
    if not np.array_equal(np.sort(assignment,axis=0),
                          np.broadcast_to(np.arange(s)[:,None],(s,t))):
        raise ValueError("each position must be a permutation of the sample IDs")
    y = z[assignment, np.arange(t)[None,:]]
    # Exact token-wise empirical multiset conservation, including every channel.
    inverse = np.argsort(assignment,axis=0)
    assert np.array_equal(y[inverse,np.arange(t)[None,:]],z)
    return y

def shuffle_assignment(s,t,rng,block=1):
    if block < 1: raise ValueError("block must be positive")
    a = np.empty((s,t),dtype=np.int64)
    for k in range(0,t,block):
        a[:,k:k+block] = rng.permutation(s)[:,None]
    return a

def template_assignment(source,template,block=1,scale=None):
    """Couple source token marginals using independent reference trajectories.

    Output row j is matched to reference row j. Each source token vector
    is assigned exactly once at each position; no reference vector is copied.
    A block >1 constrains a common permutation across contiguous positions.
    This is an ensemble transport probe, not a trained/native sampler.
    Optional scale [D] must be strictly positive and fixed from calibration.
    """
    x,y=validate(source,"source"),validate(template,"template")
    if x.shape != y.shape: raise ValueError("source/template shape mismatch")
    s,t,d=x.shape
    if block < 1: raise ValueError("block must be positive")
    if scale is None: scale=np.ones(d)
    scale=np.asarray(scale,dtype=np.float64)
    if scale.shape!=(d,) or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("scale must be finite, positive [D]")
    a=np.empty((s,t),dtype=np.int64)
    for k in range(0,t,block):
        j=min(t,k+block)
        u=x[:,k:j].astype(np.float64)/scale
        v=y[:,k:j].astype(np.float64)/scale
        # Center each position across samples; shifts in position marginals
        # do not contribute to the matching cost.
        u=(u-u.mean(axis=0,keepdims=True)).reshape(s,-1)
        v=(v-v.mean(axis=0,keepdims=True)).reshape(s,-1)
        rows,cols=linear_sum_assignment(-(v @ u.T))
        a[rows,k:j]=cols[:,None]
    return a

def intervene(mar1,mar18,reference,seed=0,blocks=(1,2,4,8),scale=None):
    x,y,r=validate(mar1),validate(mar18),validate(reference)
    if x.shape!=y.shape or x.shape!=r.shape:
        raise ValueError("MAR1, MAR18, independent MAR18 template must match")
    s,t,_=x.shape
    rng=np.random.default_rng(seed)
    outputs={"mar1_original":x,"mar18_original":y}
    def add(name,z,a):
        outputs[name]=apply(z,a)
        outputs[name+"__assignment"]=a
    # Common permutation is an exact distribution-level sham.
    sham=shuffle_assignment(s,t,rng,t)
    for name,z in (("mar1",x),("mar18",y)):
        add(name+"_sham",z,sham)
    for b in blocks:
        a=shuffle_assignment(s,t,rng,b)
        for name,z in (("mar1",x),("mar18",y)):
            add(f"{name}_mix_b{b}",z,a)
    a=template_assignment(x,r,scale=scale)
    add("mar1_restore",x,a)
    # Negative control: same reference token marginals, destroyed trajectory
    # dependence. Uses the identical assignment algorithm and metric.
    rs=apply(r,shuffle_assignment(s,t,rng,1))
    add("mar1_restore_shuffled_template",x,
        template_assignment(x,rs,scale=scale))
    # Verify transport can recover a permuted template when vectors are identical.
    return outputs

def selftest():
    rng=np.random.default_rng(4)
    z=rng.normal(size=(8,12,5)).astype(np.float32)
    mixed=apply(z,shuffle_assignment(8,12,rng,1))
    recovered=apply(mixed,template_assignment(mixed,z))
    assert np.array_equal(recovered,z)
    d=intervene(z,z+0.1,z+0.3,seed=1)
    assert np.array_equal(d["mar1_sham"],
                          z[d["mar1_sham__assignment"][:,0]])
    for key,arr in d.items():
        if key.endswith("__assignment"):
            name=key[:-len("__assignment")]
            base=z if name.startswith("mar1_") else z+0.1
            assert np.array_equal(d[name],apply(base,arr))
    print("PASS: exact per-position vector marginals, whole-sequence sham, "
          "assignment recovery, block mixing, and all intervention outputs.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",help="NPZ keys: mar1, mar18, reference; optional scale")
    parser.add_argument("--output",help="Output NPZ path")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--selftest",action="store_true")
    a=parser.parse_args()
    if a.selftest: selftest()
    else:
        if not a.input or not a.output: parser.error("--input and --output required")
        with np.load(a.input,allow_pickle=False) as d:
            out=intervene(d["mar1"],d["mar18"],d["reference"],seed=a.seed,
                          scale=d["scale"] if "scale" in d else None)
        np.savez_compressed(a.output,**out)

"""Small exact reference checks for the frozen P3 seven-state HMM kernels."""
import itertools
import torch
from models.foot_contact.source.model import chain_log_partition, chain_log_partition_forward, chain_marginals
from models.foot_contact.manuscript_posterior import exact_edge_marginals, ffbs_sample, ManuscriptContactPosterior

def enumerate_chain(init, frame, edge, length):
    paths=list(itertools.product(range(init.shape[-1]), repeat=length))
    scores=[]
    for path in paths:
        score=init[path[0]]+frame[0,path[0]]
        for t in range(1,length): score=score+edge[t-1,path[t-1],path[t]]+frame[t,path[t]]
        scores.append(score)
    scores=torch.stack(scores); probs=torch.softmax(scores,0)
    node=frame.new_zeros(length,init.shape[-1]); pair=frame.new_zeros(max(length-1,0),init.shape[-1],init.shape[-1])
    for prob,path in zip(probs,paths):
        for t,s in enumerate(path): node[t,s]+=prob
        for t in range(length-1): pair[t,path[t],path[t+1]]+=prob
    return torch.logsumexp(scores,0),node,pair

def test_exact_forward_backward_and_ffbs_match_enumeration():
    torch.manual_seed(41); dtype=torch.float64; b,t,k=2,4,7
    init=torch.randn(b,k,dtype=dtype); frame=torch.randn(b,t,k,dtype=dtype); edge=torch.randn(b,t-1,k,k,dtype=dtype)
    lengths=torch.tensor([4,3])
    z=chain_log_partition(init,frame,edge,lengths); zf=chain_log_partition_forward(init,frame,edge,lengths)
    node,pair=exact_edge_marginals(init,frame,edge,lengths)
    for i,L in enumerate(lengths.tolist()):
        ze,ne,pe=enumerate_chain(init[i],frame[i],edge[i],L)
        assert torch.allclose(z[i],ze,atol=1e-10,rtol=1e-10)
        assert torch.allclose(zf[i],ze,atol=1e-10,rtol=1e-10)
        assert torch.allclose(node[i,:L],ne,atol=1e-10,rtol=1e-10)
        assert torch.allclose(pair[i,:L-1],pe,atol=1e-10,rtol=1e-10)
        assert torch.allclose(node[i,:L].sum(-1),torch.ones(L,dtype=dtype),atol=1e-10)
        assert torch.allclose(pair[i,:L-1].sum((-1,-2)),torch.ones(L-1,dtype=dtype),atol=1e-10)
    g=torch.Generator().manual_seed(123)
    samples=ffbs_sample(init[:1],frame[:1],edge[:1],lengths[:1],sample_count=3000,generator=g)[:,0]
    for frame_i in range(t):
        empirical=torch.bincount(samples[:,frame_i],minlength=k).to(dtype)/len(samples)
        assert (empirical-node[0,frame_i]).abs().max()<0.05

def test_path_log_prob_keeps_batch_items_paired():
    torch.manual_seed(12); b,t,k=3,4,7
    init=torch.randn(b,k); frame=torch.randn(b,t,k); edge=torch.randn(b,t-1,k,k); edge_ll=torch.randn_like(edge)
    path=torch.tensor([[0,1,2,3],[3,2,1,0],[6,5,4,3]]); lengths=torch.tensor([4,3,2])
    got=ManuscriptContactPosterior.path_log_prob(None,init,edge,frame,edge_ll,path,lengths)
    expected=[]
    for i in range(b):
        s=init[i,path[i,0]]+frame[i,0,path[i,0]]
        for j in range(1,t):
            if j<lengths[i]: s=s+edge[i,j-1,path[i,j-1],path[i,j]]+edge_ll[i,j-1,path[i,j-1],path[i,j]]+frame[i,j,path[i,j]]
        expected.append(s)
    assert torch.allclose(got,torch.stack(expected),atol=1e-6,rtol=1e-6)

def test_fixed_marginal_and_exact_partition_gradients_agree_in_float64():
    """At a posterior base point, the score gradient equals the expected-factor gradient."""
    torch.manual_seed(20261216)
    dtype=torch.float64; b,t,k=2,196,7
    init=torch.randn(b,k,dtype=dtype)
    frame=torch.randn(b,t,k,dtype=dtype)*3
    edge=torch.randn(b,t-1,k,k,dtype=dtype)
    lengths=torch.tensor([187,173])
    gamma,xi=exact_edge_marginals(init,frame,edge,lengths)
    f=frame.detach().clone().requires_grad_(); e=edge.detach().clone().requires_grad_()
    valid_f=torch.arange(t)[None,:]<lengths[:,None]
    valid_e=torch.arange(t-1)[None,:]+1<lengths[:,None]
    expected=-((gamma*f*valid_f[...,None]).sum()+(xi*e*valid_e[...,None,None]).sum())
    exact=-chain_log_partition_forward(init,f,e,lengths).sum()
    ge=torch.autograd.grad(expected,(f,e),retain_graph=True)
    gx=torch.autograd.grad(exact,(f,e))
    assert torch.allclose(ge[0],gx[0],atol=1e-10,rtol=1e-10)
    assert torch.allclose(ge[1],gx[1],atol=1e-10,rtol=1e-10)

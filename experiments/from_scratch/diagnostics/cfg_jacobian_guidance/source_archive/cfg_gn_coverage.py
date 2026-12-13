import sys,json,torch,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent; bundle=root/'offline_bundle'; sys.path[:0]=[str(bundle),str(bundle/'source')]
from load_bundle import load_bundle
from motion_representation import recover_from_ric_torch as recover
from models.foot_contact.source.model import FootContactModel,support_point_positions,chain_marginals
from models.foot_contact.inference import ankle_toe_from_joints,_support_candidates,_support_hypotheses,_support_log_prior,_augmented_support_potentials
torch.set_num_threads(4);torch.manual_seed(21997)
b=load_bundle();ae=b['ae'].requires_grad_(False);mean=torch.from_numpy(np.load(root/'recorded_reference_supplement/probe_eval_mean.npy')).float();sd=torch.from_numpy(np.load(root/'recorded_reference_supplement/probe_eval_std.npy')).float(); ck=torch.load(bundle/'source/models/foot_contact/checkpoints/humanml3d_best.pt',weights_only=True,map_location='cpu');fc=FootContactModel(ck['encoder_input_mean'],ck['encoder_input_sd'],hidden=64).eval().requires_grad_(False);fc.load_state_dict(ck)
raw=np.load(root.parent/'cfg_direction_supplement/data/cfg_direction_examples.npz'); data={k:raw[k] for k in raw.files}; lengths=data['lengths']; mask=torch.from_numpy(data['valid_token_mask'])[:,None,:]; frame=torch.from_numpy(data['frame_mask']);
def xi(init,fr,edge,l):
 gamma,fwd=chain_marginals(init,fr,edge,l); beta=torch.zeros_like(fwd[:,0]); rev=[]
 for t in range(fr.shape[1]-2,-1,-1):
  v=fwd[:,t,:,None]+edge[:,t]+fr[:,t+1,None,:]+beta[:,None,:];rev.append(torch.softmax(v.flatten(1),dim=-1).reshape_as(v));beta=torch.logsumexp(edge[:,t]+fr[:,t+1,None,:]+beta[:,None,:],dim=2)
 return torch.stack(rev[::-1],1),torch.logsumexp(fwd[:,-1],dim=-1).sum()
@torch.no_grad()
def contacts(j):
 gs=[];ws=[];vs=[]
 for i,n in enumerate(lengths):
  f=ankle_toe_from_joints(j[i,:n],'cpu');a,t,l=f['ankle'],f['toe'],f['lengths'];g,_=fc.geometry_posterior.sample_and_kl(fc.encode(a,t,l),fc.geometry_mean,fc.geometry_cov,torch.zeros(1,2,6));g=g[0];p=support_point_positions(a,t,g);levels=_support_candidates(p);ps=[];logs=[]
  for h in _support_hypotheses(levels):
   ini,fr,e=_augmented_support_potentials(fc,a,t,l,g,levels,h);x,z=xi(ini,fr,e,l);k=len(h);x=x.reshape(2,n-1,7,k,7,k).diagonal(dim1=3,dim2=5).sum(-1);ps.append(torch.stack([x[:,:,1,1]+x[:,:,1,3]+x[:,:,3,1]+x[:,:,3,3],x[:,:,5,5]],-1));logs.append(z+_support_log_prior(h))
  w=sum(v*q for v,q in zip(ps,torch.softmax(torch.stack(logs),0))).float();ws.append(torch.nn.functional.pad(w,(0,0,0,195-(n-1))));gs.append(g)
  ht=p[:,:,1:,1];floor=ht.flatten().quantile(.05);near=((ht[:,:-1]<floor+.04)&(ht[:,1:]<floor+.04)).float();vs.append(torch.nn.functional.pad(near,(0,0,0,195-(n-1))))
 return torch.stack(gs),torch.stack(ws),torch.stack(vs)
def decode(z):return recover(ae.decode(z)*sd+mean)
def nrm(z):return z.flatten(1).norm(dim=1).clamp_min(1e-20)
def dot(a,b):return (a*b).flatten(1).sum(1)
def unit(a):return a/nrm(a)[:,None,None]
def support(j,g):
 B,T=j.shape[:2];p=support_point_positions(j[:,:,[7,8]].transpose(1,2).reshape(B*2,T,3),j[:,:,[10,11]].transpose(1,2).reshape(B*2,T,3),g.reshape(B*2,6)).reshape(B,2,T,3,3)[:,:,:,1:,:];u=p.diff(dim=2)[...,[0,2]];r=j[:,:,0][:,:,[0,2]].diff(dim=1)[:,None,:,None,:].expand_as(u);return u,r,u-r

def energy(u,w):return (u.square()*w[...,None]).flatten(1).sum(1)
def slip(u,w):return (energy(u,w)/(2*w.flatten(1).sum(1).clamp_min(1e-20))).sqrt()*1000
def metrics(j,g,w,v,j0):
 u,r,q=support(j,g);_,r0,q0=support(j0,g);dr=r-r0;dq=q-q0
 def jr(x,m):return ((x.square()*m[...,None,None]).flatten(1).sum(1)/(m.sum(1)*x.shape[-2]*x.shape[-1])).sqrt()*1000
 return {'stick':slip(u,w),'near':slip(u,v),'root_response':slip(dr,w),'relative_response':slip(dq,w),'response_cos':((dr*dq*w[...,None]).flatten(1).sum(1)/(energy(dr,w)*energy(dq,w)).clamp_min(1e-30).sqrt()),'joint_change':jr(j-j0,frame),'acc_change':jr((j-j0).diff(n=2,dim=1),frame[:,2:]),'acc_rms':jr(j.diff(n=2,dim=1),frame[:,2:])}
def bcast(x):return x[:,None,None]
def field_norm(x):return x.flatten(1).norm(dim=1)
rows=[]
for st in range(3):
 for arm in range(2):
  for seed in range(2):
   idx=(arm,seed,st);z=torch.from_numpy(data['conditional_z0'][idx]).transpose(1,2).contiguous();d=torch.from_numpy(data['cfg_direction'][idx]).transpose(1,2).contiguous()*1.75*mask; nd=unit(d); norm_d=nrm(d)
   j=decode(z).detach();g,w,v=contacts(j); j_native=decode(z+d).detach(); base=metrics(j,g,w,v,j); native=metrics(j_native,g,w,v,j)
   group=[{'arm':arm,'seed':int(data['seeds'][seed]),'reverse':int(data['reverse_indices'][st]),'id':str(data['motion_ids'][i]),'contact_mass':float(w[i].sum()),'near_mass':float(v[i].sum()),'base':{k:float(a[i]) for k,a in base.items()},'native':{k:float(a[i]) for k,a in native.items()},'methods':{}} for i in range(4)]
   # Broader near-ground weights include sliding, so this is sensitivity analysis only.
   for name,ww in [('stick',w),('near',v),('mixed',w/w.flatten(1).sum(1).clamp_min(1e-20)[:,None,None,None]+v/v.flatten(1).sum(1).clamp_min(1e-20)[:,None,None,None])]:
    W=ww[...,None].sqrt()
    def F(x):return support(decode(x),g)[0]*W
    zz=z.detach().requires_grad_(True); f=F(zz)
    def jvp(q):return torch.func.jvp(F,(z,),(q*mask,))[1].detach()
    def vjp(q):return torch.autograd.grad(f,zz,q,retain_graph=True)[0].detach()*mask
    basis=[];js=[];q=nd
    for k in range(7):
     y=jvp(q);vq=vjp(y);basis.append(q);js.append(y)
     for repeat in range(2):
      for bq in basis:vq=vq-bcast(dot(vq,bq))*bq
     q=unit(vq)
    B=torch.stack(basis,1); Y=torch.stack([a.flatten(1) for a in js],1);H=Y@Y.transpose(1,2); ray=H[:,0,0].clamp_min(1e-20);Hn=H/ray[:,None,None];eye=torch.eye(7)[None];rhs=torch.zeros(4,7,1);rhs[:,0]=1
    for lam in [.1,1.]:
     c=torch.linalg.solve(eye+lam*Hn,rhs).squeeze(-1);q=unit((B*c[:,:,None,None]).sum(1))*bcast(norm_d)
     with torch.no_grad():
      jj=decode(z+q);m=metrics(jj,g,w,v,j);joint_diff=((jj-j_native).square()*frame[...,None,None]).flatten(1).sum(1).div(frame.sum(1)*66).sqrt()*1000; root_diff=((jj[:,:,0]-j_native[:,:,0]).square()*frame[...,None]).flatten(1).sum(1).div(frame.sum(1)*3).sqrt()*1000
     rec=m|{'cos_native':dot(unit(q),nd),'relative_change':nrm(q-d)/norm_d,'joint_diff_from_guided':joint_diff,'root_diff_from_guided':root_diff}
     for i,row in enumerate(group):row['methods'][f'{name}_{lam:g}']={k:float(a[i]) for k,a in rec.items()}
   rows.extend(group);(root/'cfg_gn_coverage.json').write_text(json.dumps({'rows':rows,'protocol':'Near-ground versus sticking operator sensitivity; mixed = equal mass normalized weights for both. Equal-norm 7D Krylov ridge, two lambda values. Fixed conditional contacts. Near-ground includes possible sliding; no terminal/semantic evaluation.'},indent=2)); print(idx,flush=True)

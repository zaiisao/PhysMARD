import os,sys,json,torch,numpy as np
from pathlib import Path
root=Path(os.environ['PHYSMARD_CFG_G1_WORK']); bundle=root/'offline_bundle'; sys.path[:0]=[str(bundle),str(bundle/'source')]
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
def rms_field(x):return x.flatten(1).norm(dim=1)
rows=[]
for st in range(3):
 for arm in range(2):
  for seed in range(2):
   idx=(arm,seed,st);z=torch.from_numpy(data['conditional_z0'][idx]).transpose(1,2).contiguous();d=torch.from_numpy(data['cfg_direction'][idx]).transpose(1,2).contiguous()*1.75*mask
   j=decode(z).detach();g,w,v=contacts(j); W=w[...,None].sqrt(); norm_d=nrm(d); nd=unit(d)
   def F(x):return support(decode(x),g)[0]*W
   zz=z.detach().requires_grad_(True); f=F(zz); grad=torch.autograd.grad(f.square().sum(),zz,retain_graph=True)[0]*mask; ug=unit(grad)
   def jvp(q):return torch.func.jvp(F,(z,),(q*mask,))[1].detach()
   def vjp(q):return torch.autograd.grad(f,zz,q,retain_graph=True)[0].detach()*mask
   basis=[];js=[];q=nd; adjoint_rel=[]
   test_generator=torch.Generator().manual_seed(79013+st*100+arm*10+seed)
   test_y=torch.randn(f.shape,generator=test_generator,dtype=f.dtype,device=f.device)
   test_q=nd
   lhs=(jvp(test_q)*test_y).flatten(1).sum(1)
   rhs_adj=(test_q*vjp(test_y)).flatten(1).sum(1)
   adjoint_err=(lhs-rhs_adj).abs()/torch.maximum(lhs.abs(),rhs_adj.abs()).clamp_min(1e-20)
   for k in range(7):
    y=jvp(q);vq=vjp(y);basis.append(q);js.append(y)
    lhs_k=(y*y).flatten(1).sum(1); rhs_k=(q*vq).flatten(1).sum(1)
    adjoint_rel.append((lhs_k-rhs_k).abs()/torch.maximum(lhs_k.abs(),rhs_k.abs()).clamp_min(1e-20))
    for repeat in range(2):
     for bq in basis:vq=vq-bcast(dot(vq,bq))*bq
    q=unit(vq)
   B=torch.stack(basis,1); Y=torch.stack([a.flatten(1) for a in js],1); H=Y@Y.transpose(1,2); ray=H[:,0,0].clamp_min(1e-20); Hn=H/ray[:,None,None]; eye=torch.eye(len(basis))[None]; rhs=torch.zeros(4,len(basis),1);rhs[:,0]=1
   jd=js[0]*norm_d[:,None,None,None,None]; h=.001
   with torch.no_grad():fd=(F(z+h*d)-F(z-h*d))/(2*h)
   jvp_err=rms_field(fd-jd)/rms_field(jd).clamp_min(1e-20)
   proj=d-bcast(dot(d,ug).clamp_min(0))*ug
   rng=torch.Generator().manual_seed(991+st*100+arm*10+seed);r=torch.randn(z.shape,generator=rng)*mask; sm=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(r,(2,2),mode='replicate'),5,stride=1)*mask
   dirs={'native':d,'first_equal':unit(proj)*bcast(norm_d),'random':unit(r)*bcast(norm_d),'smooth':unit(sm)*bcast(norm_d)}
   linear_system={}
   for lam in [.1,1.,10.]:
    c=torch.linalg.solve(eye+lam*Hn,rhs).squeeze(-1);delta=(B*c[:,:,None,None]).sum(1)*bcast(norm_d); label=f'gn_{lam:g}';dirs[label]=delta;dirs[label+'_equal']=unit(delta)*bcast(norm_d);dirs[label+'_scale']=d*bcast(nrm(delta)/norm_d)
    full_res=delta+(lam/ray)[:,None,None]*vjp(jvp(delta))-d
    projected_res=torch.bmm(B.flatten(2),full_res.flatten(1).unsqueeze(-1)).squeeze(-1)
    linear_system[label]={'full_relative_residual':nrm(full_res)/norm_d,
                          'krylov_projected_relative_residual':nrm(projected_res)/norm_d,
                          'matched_norm_ratio':nrm(delta)/norm_d}
   base=metrics(j,g,w,v,j); group=[{'arm':arm,'seed':int(data['seeds'][seed]),'reverse':int(data['reverse_indices'][st]),'id':str(data['motion_ids'][i]),'contact_mass':float(w[i].sum()),'base':{k:float(a[i]) for k,a in base.items()},'jvp_fd_relerr':float(jvp_err[i]),'jvp_vjp_adjoint_relerr':float(adjoint_err[i]),'krylov_adjoint_max_relerr':float(torch.stack(adjoint_rel,1).max(1).values[i]),'linear_system':{k:{n:float(v[i]) for n,v in vals.items()} for k,vals in linear_system.items()},'native_rayleigh':float(ray[i]),'methods':{}} for i in range(4)]
   for name,q in dirs.items():
    y=jvp(q); lin=f.detach()+y
    with torch.no_grad():
     jj=decode(z+q); m=metrics(jj,g,w,v,j); actual=F(z+q)-f.detach(); linear_slip=(rms_field(lin)/(2*w.flatten(1).sum(1).clamp_min(1e-20)).sqrt())*1000
    rec={'jac_response':rms_field(y),'actual_response':rms_field(actual),'linear_slip':linear_slip,'linear_relerr':rms_field(actual-y)/rms_field(actual).clamp_min(1e-20),'norm_ratio':nrm(q)/norm_d,'cos_native':dot(unit(q),nd),'retained_along_native':dot(q,nd)/norm_d,'dist_native':nrm(q-d)/norm_d,'rayleigh_ratio':(rms_field(y)/nrm(q)).square()/ray,'gradient_dot':dot(q,grad)}|m
    for i,row in enumerate(group):row['methods'][name]={k:float(a[i]) for k,a in rec.items()}
   rows.extend(group);(root/'cfg_gn_results.json').write_text(json.dumps({'rows':rows,'protocol':'7-dimensional Krylov projected ridge solution; lambda relative to native Rayleigh; raw, equal-norm, matched-scale controls; fixed conditional B6 contacts'},indent=2));print(idx,'jvp err',jvp_err.tolist(), 'native', [a['methods']['native']['stick'] for a in group],'gn1 equal',[a['methods']['gn_1_equal']['stick'] for a in group],flush=True)

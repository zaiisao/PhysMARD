#!/usr/bin/env python3
"""Focused regressions for the Eq. 51 sampled-likelihood implementation."""
import sys, unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT))
import campaign as T
C=T.C
from models.PhysMARD import PhysMARD
from models.foot_contact.source.model import support_point_positions
from utils.motion_process import recover_from_ric

class ToyDiffusion:
    num_timesteps=7
    def __init__(self): self.grad_enabled=[]
    def p_sample(self,net,x,t,clip_denoised=False,model_kwargs=None):
        self.grad_enabled.append(torch.is_grad_enabled())
        return {'sample':.9*x+net.weight*model_kwargs['c']+.001*(t[:,None].float()+1)}
    def p_sample_loop(self,net,shape,noise,clip_denoised=False,model_kwargs=None):
        x=noise.clone()
        for s in range(self.num_timesteps-1,-1,-1):
            t=torch.full((len(x),),s,device=x.device,dtype=torch.long)
            x=self.p_sample(net,x,t,model_kwargs=model_kwargs)['sample']
        return x
class ToyNet(torch.nn.Module):
    def __init__(self): super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.25))

class Regressions(unittest.TestCase):
    def test_eq51_component_sum_and_identical_inputs(self):
        torch.manual_seed(37);B,F=2,12;joints=torch.randn(B,F,22,3)*.04
        joints[:,:,0,1]=.9;geom=torch.tensor([[.09,.11,.04,.10,.12,.05]*2]*B)
        states=torch.ones(B,2,F,dtype=torch.long);lengths=torch.tensor([F,F-2])
        cal=dict(air_height_mean=.18,air_height_sd=.15,contact_height_sd=.035,flat_pitch_sd=.25,
            other_pitch_mean=0.,other_pitch_sd=.8,stick_speed_sd=.06,slide_speed_sd=.2,free_speed_sd=1.)
        pred=PhysMARD.contact_sticking_residual(joints,geom,states,lengths,contact_calibration=cal,return_terms=True)
        ref=PhysMARD.contact_sticking_residual(joints.clone(),geom,states,lengths,contact_calibration=cal,return_terms=True)
        for k in pred: torch.testing.assert_close(pred[k],ref[k],rtol=0,atol=0)
        total=PhysMARD.contact_sticking_residual(joints,geom,states,lengths,contact_calibration=cal)
        torch.testing.assert_close(total,sum(pred.values()),rtol=0,atol=0)

    def test_canonical_recovery_matches_existing_physical_evaluator(self):
        torch.manual_seed(41);B,F=2,12
        physical=torch.randn(B,F,67);geom=torch.tensor([[.09,.11,.04,.10,.12,.05]*2]*B)
        states=torch.ones(B,2,F,dtype=torch.long);lengths=torch.tensor([F,F-2])
        j,u,v,w,mask=C.physical_parts(physical,geom,states,lengths)
        expected=recover_from_ric(physical.float(),22)
        torch.testing.assert_close(j,expected,rtol=0,atol=0)
        root=torch.diff(expected[:,:,0,(0,2)],dim=1)[:,None].expand_as(w)*C.FPS
        supports=[]
        for b in range(B):supports.append(support_point_positions(expected[b,:,[7,8]].transpose(0,1),expected[b,:,[10,11]].transpose(0,1),geom[b].reshape(2,6)))
        supports=torch.stack(supports);idx=torch.where(states[:,:,1:]>=5,2,1)[...,None,None].expand(-1,-1,-1,1,3)
        world=(supports[:,:,1:].gather(3,idx).squeeze(3)[...,(0,2)]-supports[:,:,:-1].gather(3,idx).squeeze(3)[...,(0,2)])*C.FPS
        torch.testing.assert_close(u,root,rtol=0,atol=0);torch.testing.assert_close(w,world,rtol=0,atol=0)
        torch.testing.assert_close(v,w-u,rtol=0,atol=0)

    def test_exactly_k_reverse_steps_have_distinct_graphs(self):
        result={}
        for k in (3,5):
            diff,net=ToyDiffusion(),ToyNet();x=torch.ones(2,4);h=torch.ones(2,4)
            y=C.reverse_chain(diff,net,x,h,total_k=k,checkpoint_tail=True)
            self.assertEqual(sum(diff.grad_enabled),k)
            self.assertEqual(diff.grad_enabled,[False]*(diff.num_timesteps-k)+[True]*k)
            y.sum().backward();result[k]=net.weight.grad.detach().clone()
        self.assertFalse(torch.equal(result[3],result[5]))

    def test_sampler_forward_parity_unchanged(self):
        diff,net=ToyDiffusion(),ToyNet();noise=torch.randn(3,5);ctx=torch.randn(3,5)
        with torch.no_grad():
            expected=diff.p_sample_loop(net,noise.shape,noise,model_kwargs={'c':ctx})
            actual=C.reverse_chain(diff,net,noise,ctx,total_k=diff.num_timesteps,checkpoint_tail=False)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

if __name__=='__main__':unittest.main()

"""Eight-geometry-draw packaged-original-teacher replay on the two S3 stair clips."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from models.foot_contact.inference import STATE_NAMES, load_model, support_set_posterior, ankle_toe_from_joints
from models.foot_contact.source.model import chain_marginals, support_point_positions
OUT=Path(__file__).resolve().parent
DATA=Path('/disk4/jaehoon/HumanML3D/new_joints')
SEED=95095; DRAWS=8; FPS=20; torch.set_num_threads(4)
EDGES=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(0,12),(12,13),(13,14),(14,15),(15,16),(16,17),(17,18),(18,19),(19,20),(20,21)]

def render(mid,joints,points,state,level,active,levels):
    W,H=1080,760
    xmin,xmax=float(joints[...,0].min()),float(joints[...,0].max()); ymin,ymax=float(joints[...,1].min()),float(joints[...,1].max())
    scale=min((W-180)/max(xmax-xmin,.5),(H-180)/max(max(ymax,float(levels.max()))-min(ymin,float(levels.min())),.7))
    xm=(xmin+xmax)/2; yl=min(ymin,float(levels.min()))-.10
    px=lambda x:int(W/2+(x-xm)*scale)
    py=lambda y:int(H-100-(y-yl)*scale)
    colors=[(25,105,230),(220,65,50)]; labels=['air','flat-stick','flat-slide','fore-stick','fore-slide','toe-stick','toe-slide']
    path=OUT/f'{mid}_8draw_fixed_camera.mp4'
    proc=subprocess.Popen(['/usr/bin/ffmpeg','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-crf','19',str(path)],stdin=subprocess.PIPE)
    for t in range(len(joints)):
        im=Image.new('RGB',(W,H),(250,250,248));d=ImageDraw.Draw(im)
        for k,z in enumerate(levels):
            yy=py(float(z));d.line((45,yy,W-65,yy),fill=(145,145,145),width=2);d.text((W-62,yy-8),f'L{k} {z:.3f}m',fill=(60,60,60))
        for a,b in EDGES:d.line((px(joints[t,a,0]),py(joints[t,a,1]),px(joints[t,b,0]),py(joints[t,b,1])),fill=(35,35,35),width=4)
        for j in range(22):
            x,y=px(joints[t,j,0]),py(joints[t,j,1]);d.ellipse((x-4,y-4,x+4,y+4),fill=(35,35,35))
        # Ankle and toe are visible plantar landmarks; ring denotes inferred support point.
        for side,(ankle,toe) in enumerate(((7,10),(8,11))):
            c=colors[side]
            for j in (ankle,toe):
                x,y=px(joints[t,j,0]),py(joints[t,j,1]);d.ellipse((x-8,y-8,x+8,y+8),fill=c)
            if active[side,t]:
                x,y=px(points[side,t,0]),py(points[side,t,1]);d.ellipse((x-10,y-10,x+10,y+10),outline=c,width=3)
                d.text((x+11,y-15),f'{side}:{levels[level[side,t]]:.2f}m',fill=c)
        ls=labels[int(state[0,t])];rs=labels[int(state[1,t])]
        d.text((25,18),f'{mid} | frame {t}/{len(joints)-1} | blue L {ls} | red R {rs}',fill=(10,10,10))
        d.text((25,H-35),'Original trajectories; no smoothing or snapping. Gray = every inferred support floor; circles = ankles/toes; rings = inferred plantar support points.',fill=(35,35,35))
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close()
    if proc.wait(): raise RuntimeError(f'ffmpeg failed: {path}')

def run(mid,model):
    joints=np.load(DATA/f'{mid}.npy').astype(np.float32); jt=torch.from_numpy(joints)
    state_sum=None; level_sum=None; levels_ref=None; geom=[]; hypotheses_ref=None
    for draw in range(DRAWS):
        torch.manual_seed(SEED+draw)
        g,levels,hyp,pots,logq,lengths=support_set_posterior(jt,model)
        lev=np.array([float(v) for v in levels]);
        if levels_ref is None: levels_ref=lev; hypotheses_ref=[list(h) for h in hyp]
        elif not np.array_equal(levels_ref,lev): raise RuntimeError('candidate levels changed across draws')
        w=logq.exp(); st=torch.zeros((2,len(joints),7),dtype=torch.float64); lp=torch.zeros((2,len(joints),7,len(levels)),dtype=torch.float64)
        for hi,subset in enumerate(hyp):
            init,em,edge=pots[hi];gamma,_=chain_marginals(init,em,edge,lengths);gamma=gamma.reshape(2,len(joints),7,len(subset)).double()
            st+=w[hi].double()*gamma.sum(-1)
            for j,globalj in enumerate(subset):lp[...,globalj]+=w[hi].double()*gamma[...,j]
        state_sum=st if state_sum is None else state_sum+st
        level_sum=lp if level_sum is None else level_sum+lp
        geom.append(g.detach().cpu().numpy().reshape(2,6))
    state_p=state_sum/DRAWS;level_p=level_sum/DRAWS
    pcontact=state_p[...,1:].sum(-1);contact_level=level_p[...,1:,:].sum(-2)
    active=pcontact.numpy()>.5;map_state=state_p.argmax(-1).numpy();map_level=contact_level.argmax(-1).numpy()
    geo=np.stack(geom);mean_geo=torch.from_numpy(geo.mean(0)).float()
    batch=ankle_toe_from_joints(joints,torch.device('cpu'))
    pts=support_point_positions(batch['ankle'],batch['toe'],mean_geo)
    indices=torch.tensor([1,1,1,1,1,2,2]);state_pts=pts[:,:,indices,:]
    one=torch.nn.functional.one_hot(torch.from_numpy(map_state),7).float()
    chosen=(state_pts*one[...,None]).sum(2).numpy()
    draw_points=[]
    for gg in geo:
        pp=support_point_positions(batch['ankle'],batch['toe'],torch.from_numpy(gg).float())
        draw_points.append(pp[:,:,indices,:].numpy())
    draw_points=np.stack(draw_points)
    ankle=batch['ankle'].numpy();toe=batch['toe'].numpy()
    def speed(x):return np.linalg.norm(np.diff(x,axis=1),axis=-1)*FPS
    a_speed=speed(ankle);t_speed=speed(toe);p_speed=speed(chosen)
    same_stick=np.isin(map_state[:,:-1],[1,3,5])&np.isin(map_state[:,1:],[1,3,5])
    same_region=(map_state[:,:-1]//2)==(map_state[:,1:]//2)
    same_level=map_level[:,1:]==map_level[:,:-1]
    pair=same_stick&same_region&same_level&active[:,:-1]&active[:,1:]
    sticking=p_speed[pair]
    cps=(state_p[...,1:]/pcontact.clamp_min(1e-12)[...,None]).mean((0,1)).numpy()
    region=[float(cps[i*2:(i+1)*2].sum()) for i in range(3)]
    pair_contact=active[:,:-1]&active[:,1:]
    level_sw=int(((map_level[:,1:]!=map_level[:,:-1])&pair_contact).sum())
    region_sw=int(((map_state[:,1:]//2!=map_state[:,:-1]//2)&pair_contact).sum())
    point_std=draw_points.std(0)
    out={
      'motion_id':mid,'frames':len(joints),'device':'cpu','seed_start':SEED,'geometry_draws':DRAWS,
      'checkpoint_sha256':'0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f',
      'support_levels_m':levels_ref.tolist(),'support_hypotheses':hypotheses_ref,
      'mean_contact_probability':float(pcontact.mean()),'airborne_fraction':float(state_p[...,0].mean()),
      'state_occupancy_all_frames':state_p.mean((0,1)).tolist(),'state_occupancy_given_contact':cps.tolist(),
      'contact_region_probability_flat_forefoot_toe_tip':region,
      'sticking_given_contact':float(cps[[0,2,4]].sum()),'sliding_given_contact':float(cps[[1,3,5]].sum()),
      'mean_top_support_probability':float((contact_level/pcontact.clamp_min(1e-12)[...,None]).max(-1).values[torch.from_numpy(active)].mean()),
      'support_level_switches_while_contact':level_sw,'contact_region_switches_while_contact':region_sw,
      'mean_ankle_speed_m_s':a_speed.mean(1).tolist(),'mean_toe_speed_m_s':t_speed.mean(1).tolist(),
      'mean_ankle_displacement_mm_frame':(a_speed.mean(1)*1000/FPS).tolist(),
      'mean_toe_displacement_mm_frame':(t_speed.mean(1)*1000/FPS).tolist(),
      'persistent_sticking_point_speed_mean_p95_m_s':[float(sticking.mean()),float(np.quantile(sticking,.95))] if sticking.size else None,
      'persistent_sticking_pairs':int(sticking.size),
      'geometry_parameter_std_across_draws':geo.std(0).tolist(),
      'mean_plantar_point_coordinate_sd_across_draws_m':float(point_std.mean()),
      'max_plantar_point_coordinate_sd_across_draws_m':float(point_std.max()),
      'geometry_note':'Each draw samples one sequence-level geometry; candidate floors are derived from posterior-mean geometry and were identical across all eight draws.'}
    np.savez_compressed(OUT/f'{mid}_8draw_posterior.npz',joints=joints,levels_m=levels_ref,state_probability=state_p.numpy(),state_level_probability=level_p.numpy(),map_state=map_state,map_level=map_level,geometry_draws=geo,plantar_points_by_draw=draw_points)
    render(mid,joints,chosen,map_state,map_level,active,levels_ref)
    return out

if __name__=='__main__':
    model=load_model('cpu').eval()
    results=[run(mid,model) for mid in ('005285','009035')]
    data={'model':'original packaged checkpoint + current unrestricted B6','geometry_draws':DRAWS,'seed_start':SEED,'device':'cpu','results':results}
    (OUT/'replay_metrics_8draw.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))

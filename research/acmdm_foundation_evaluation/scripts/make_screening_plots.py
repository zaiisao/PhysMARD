#!/usr/bin/env python3
"""Create compact plots from already computed screening records and arrays."""
import json,sys
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'research/acmdm_foundation_evaluation';E3=Path('/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/final256')
sys.path.insert(0,str(ROOT));from utils.motion_process import recover_from_ric
def main():
 g=json.load(open(OUT/'results/screening_geometric_metrics.json'))['summary_of_motion_level_medians'];t=json.load(open(OUT/'results/text_motion_metrics_screen.json'))['metrics'];r=json.load(open(OUT/'results/reconstruction_comparison.json'))['summary']
 figdir=OUT/'figures';figdir.mkdir(parents=True,exist_ok=True)
 fig,ax=plt.subplots(figsize=(7.2,5.2))
 for cfg,color in zip([1,2,3,4.5],['#2878B5','#56A36C','#EF8A17','#B54747']):
  tag=f'ACMDM_S_cfg{cfg:g}'; m=g[tag+'_seed712046'];n=g[tag+'_seed712047'];x=t[tag]
  clip=x['clip_text_motion_cosine'];jitter=np.mean([m['high_frequency_joint_rms_cm']['median'],n['high_frequency_joint_rms_cm']['median']]);travel=np.mean([m['root_net_travel_cm']['median'],n['root_net_travel_cm']['median']])
  ax.scatter(clip,jitter,s=30+travel*1.5,color=color,label=f'CFG {cfg:g}',edgecolor='black',linewidth=.5,zorder=3)
  ax.annotate(f'{travel:.0f} cm travel',(clip,jitter),xytext=(5,5),textcoords='offset points',fontsize=8)
 ax.set_xlabel('HumanML3D MotionCLIP text-motion cosine');ax.set_ylabel('5-frame residual joint RMS (cm)');ax.set_title('ACMDM-S CFG screening: alignment, rapid motion and root travel')
 ax.grid(alpha=.25);ax.legend(title='Guidance');fig.tight_layout();fig.savefig(figdir/'cfg_guidance_tradeoff.png',dpi=180);plt.close(fig)
 labels=['Position RMSE\n(cm)','Velocity RMSE\n(cm/s)','Acceleration RMSE\n(m/s²)','Sticking-foot vel RMSE\n(cm/s)']
 vals=[[r[n][key]['mean']*(100 if key!='all_joint_acceleration_rmse_m_s2' else 1) for key in ['world_joint_position_rmse_m','all_joint_velocity_rmse_m_s','all_joint_acceleration_rmse_m_s2','sticking_contact_foot_velocity_rmse_m_s']] for n in ['MARDM_AE','ACMDM_AE']]
 fig,axs=plt.subplots(1,4,figsize=(11,3.8));colors=['#2878B5','#EF8A17']
 for j,ax in enumerate(axs):
  ax.bar(['MARDM AE','ACMDM AE'],[vals[0][j],vals[1][j]],color=colors);ax.set_title(labels[j],fontsize=9);ax.grid(axis='y',alpha=.2);ax.tick_params(axis='x',rotation=25,labelsize=8)
 fig.suptitle('Paired autoencoder reconstruction errors on the same 128 motions');fig.tight_layout();fig.savefig(figdir/'ae_reconstruction_position_derivative_tradeoff.png',dpi=180);plt.close(fig)
 panel=json.load(open(OUT/'manifests/screening_panel_128.json'))['items'];sel={}
 for i,p in enumerate(panel):
  if p['category'] in ['stationary','walking','dancing','jumping'] and p['category'] not in sel:sel[p['category']]=i
 em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy');es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy')
 fig,axs=plt.subplots(2,2,figsize=(8.5,7));
 for ax,(cat,i) in zip(axs.flat,sel.items()):
  item=panel[i];ac=np.load(OUT/'artifacts/generated/acmdm_s/ACMDM_S_cfg3_seed712046.npz',allow_pickle=False)['joints'][i];L=int(item['frames']);ac=ac[:L,0,[0,2]];ac=ac-ac[:1]
  mpath=E3/'original_pretrained_seed712046'/'generations'/'original_pretrained_mardm_256.npz';md=np.load(mpath,allow_pickle=False);features=md['normalized_motions'][i:i+1,:L]*es+em;mj=recover_from_ric(torch.from_numpy(features).float(),22)[0].numpy()[:L,0][:,[0,2]];mj=mj-mj[:1]
  ax.plot(mj[:,0],mj[:,1],color='#2878B5',label='MARDM original');ax.plot(ac[:,0],ac[:,1],color='#EF8A17',label='ACMDM-S CFG3');ax.scatter([0],[0],c='black',s=10);ax.set_title(f'{cat}: {item["caption"][:42]}…',fontsize=8);ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('root X displacement (m)');ax.set_ylabel('root Z displacement (m)');ax.grid(alpha=.2)
 axs.flat[0].legend(fontsize=8);fig.suptitle('Matched prompt root trajectories (same caption, length, seed)');fig.tight_layout();fig.savefig(figdir/'root_trajectory_examples.png',dpi=180);plt.close(fig)
 print(json.dumps({'figures':[str(p.relative_to(ROOT)) for p in sorted(figdir.glob('*.png'))]},indent=2))
if __name__=='__main__':main()

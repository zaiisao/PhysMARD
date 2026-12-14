#!/usr/bin/env python3
"""Build the compact E4 paired table and package manifest from saved outputs."""
import csv,hashlib,json,subprocess,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

HERE=Path(__file__).resolve().parent; RESULTS=HERE/'results'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def git(path,args):
 try:return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
 except Exception as e:return 'unavailable: '+str(e)

# Expand E4 rows with MC reference and gradient comparisons.
e4=json.load(open(RESULTS/'E4_results.json'))
rows=[]
for rec in e4['mc_records']:
 for method,g in rec['method_gradients'].items():
  rows.append({'motion_id':rec['motion_id'],'length_frames':rec['length'],'timestep':rec['timestep'],
   'method':method,'model_calls':g['calls'],'physical_nll':g['loss'],
   'mc_samples':rec['n_mc'],'mc_reference_gradient_norm':rec['mc_grad_norm'],
   'input_gradient_cosine_vs_mc':g['input_cosine_vs_mc'],
   'input_gradient_norm_ratio_vs_mc':g['input_grad_norm_ratio_to_mc'],
   'conditioning_gradient_cosine_vs_mc':g['conditioning_cosine_vs_mc'],
   'final_projection_weight_gradient_cosine_vs_mc':g['final_layer_weight_cosine_vs_mc'],
   'sample_variance_fraction':rec['covariance_risk']['variance_fraction'],
   'mc_split_half_input_cosine':rec['mc_split_half_cosine_input'],
   'sampler':'conditional direct-z0'} )
with (RESULTS/'E4_per_case.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Reproduction and provenance manifest.
handoff=HERE/'HANDOFF.md'; kernel=HERE/'physmard_reconciliation_kernels.py'
paths={
 'official_mardm_ema':'/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar',
 'ae':'/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',
 'b6':'/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt',
 'arm_c_direct_z0_ema':'/disk2/janine/endpoint_recon_preflight/arm_C_96500/latest.tar',
 's2b_ema':'/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar',
 'e2_completion_latents':'/home/sogang/jaehoon/MARDM/physical_gradient_workspace/experiments/from_scratch/diagnostics/physical_gradient_coordination/denoising_completion_samples.npz',
 'e2_historical_summary':'/home/sogang/jaehoon/MARDM/physical_gradient_workspace/experiments/from_scratch/diagnostics/physical_gradient_coordination/estimator_uncertainty.json',
 'e3_interventions':'/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/contact_interventions.npz',
 'e3_p3_conditions':'/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz',
 'e3_descriptions':'/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/contact_interventions.json',
 'eval_mean':'/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/utils/eval_mean_std/t2m/eval_mean.npy',
 'eval_std':'/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/utils/eval_mean_std/t2m/eval_std.npy',
 'humanml_mean':'/disk4/jaehoon/HumanML3D/Mean.npy','humanml_std':'/disk4/jaehoon/HumanML3D/Std.npy',
 'validation_panel':'/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/private/experiments/recovery_closeout_20261203/dev_panel_256.json',
 'validation_reference_motions':'/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',
 'requested_pdf_actual_mismatch':'/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace/private/Phys_Informed_MDM_contact_aware_MARDM.pdf'}
known={
 'official_mardm_ema':'142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526',
 'ae':'a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79',
 'b6':'0a6b22e659561d07f07b567411ed4d7c8f5b5838a79bec23df3928c7e4ced16f',
 'arm_c_direct_z0_ema':'f7588cb6ebe1879820527fd429b23c68e4f2435d52d421cd63435f5755eba706',
 's2b_ema':'20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57',
 'requested_pdf_actual_mismatch':'1052bf191ec4c6bf15a9674de9cf5e5293079907767041cb5020197b3352fc40'}
inputs={}
for k,p in paths.items():
 q=Path(p)
 inputs[k]={'path':p,'exists':q.exists(),'sha256':known[k] if k in known else (sha(q) if q.exists() else None),
            'expected_sha256':('f8dc13cf56303b85cc44968836aaa8408bfa51f1b9739ceb212f4dfb4ad6f79d' if k=='requested_pdf_actual_mismatch' else known.get(k))}
source_worktrees={
 'manuscript_baseline':'/home/sogang/jaehoon/MARDM/manuscript_reconciliation_workspace',
 'physical_gradient_coordination':'/home/sogang/jaehoon/MARDM/physical_gradient_workspace',
 'separated_velocity_supervision':'/home/sogang/jaehoon/MARDM/separated_velocity_workspace',
 'arm_e_correction_transfer':'/home/sogang/jaehoon/MARDM/root_detached_workspace',
 'temporal_diffusion_head':'/home/sogang/jaehoon/MARDM/temporal_diffusion_head_workspace',
 'token_dependency_intervention':'/home/sogang/jaehoon/MARDM/token_dependency_workspace',
 'probabilistic_trajectory_likelihood':'/home/sogang/jaehoon/MARDM/probabilistic_trajectory_workspace'}
git_shas={k:{'path':v,'head':git(v,['rev-parse','HEAD']),'branch':git(v,['branch','--show-current'])} for k,v in source_worktrees.items()}
outputs={}
for p in sorted(HERE.rglob('*')):
 if p.is_file() and '.__pycache__' not in str(p) and '__pycache__' not in p.parts and p.name!='manifest.json':
  outputs[str(p.relative_to(HERE))]={'bytes':p.stat().st_size,'sha256':sha(p)}
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':{'E1':'partial_native_epsilon_latent_probe','E2':'partial_reconstructed_path_not_historical_exact','E3':'saved_output_replay_and_encoder_collision_complete','E4':'bounded_conditional_sampler_screen_partial_fd_validation'},
 'branch':{'name':'research/manuscript-reconciliation-offline','base_sha':'924af828a17e199a5fed169ad368715fb4b6e8a2','current_head_before_package_commit':git(HERE,['rev-parse','HEAD'])},
 'source_branch_shas':git_shas,'kernel':{'path':'physmard_reconciliation_kernels.py','source':'user attachment copied unchanged','sha256':sha(kernel),'self_test':'passed 7 synthetic checks'},
 'inputs':inputs,'normalization':{'humanml':'Mean.npy/Std.npy from HumanML3D training distribution','evaluator':'utils/eval_mean_std/t2m/eval_mean.npy and eval_std.npy','ric':'67D; inverse normalization applied once; Y-up world; 22 joints; meters; 20 FPS'},
 'models':{'E1':'official MARDM-DDPM-XL EMA, native epsilon; frozen AE/B6','E2_E4':'historical Arm C direct-z0 EMA; frozen AE/B6; separate estimand','E3':'P3-conditioned 48k initializer/S2-A/S2-B; saved P3 geometry and FFBS paths'},
 'splits_and_motion_ids':{'E1':'16 validation motions, 8 calibration/8 held-out; IDs/order in e1_agent/manifest.json','E2':'001637,M009433 at t24,t40; 8 saved latent completions/state','E3':'M006109,M007960,011911,009088; four selected validation prompts','E4':'001637,M009433,M005441,M014280 at t9,t24; 4 DDPM innovations/state'},
 'tensor_axes':{'E1_per_case.csv':'576 rows; one motion×timestep×mask×objective×radius row','E2_velocities.npz':{'root,relative,world':'[case=4,sample=8,padded_transition=195,xy=2] m/s','point,reference,mean_latent_decoded,mean_decoded_features':'[case=4,padded_transition=195,xy=2] m/s','transition_mask':'[case=4,padded_transition=195]'},'E3_substitution_world.npz':'aligned model×item×condition×frame×joint×xyz and support point tensors; see E3_replay_manifest.json','E4_MC_velocities.npz':'numeric named arrays [sample=4,transition,xy=2] or point/reference [transition,xy=2]'},
 'equations':{'E1_epsilon_to_x0':'x0_hat=(x_t-sqrt(1-alpha_bar_t)*epsilon_hat)/sqrt(alpha_bar_t)','velocity_decomposition':'world horizontal support velocity = root horizontal velocity + heading-aligned relative support velocity; relative obtained by subtraction','E2_covariance':'E||V||²=||E[V]||²+Var(V_root)+Var(V_relative)+2Cov_trace(V_root,V_relative)'},
 'reproducibility_commands':['$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/physmard_reconciliation_kernels.py','$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e1_agent/run_e1_probe.py','$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/replay_e2_covariance.py --device cuda:0','$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/replay.py','$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e3_agent/test_contact_pool_collision.py','$PROJECT_PYTHON experiments/manuscript_reconciliation_offline/e4_agent/run_e4.py'],
 'execution':{'devices':'E2 GPU0; E1/E3/E4 GPU2, RTX A6000','GPU1_and_GPU3':'occupied unrelated processes; left untouched','optimizer_steps':0,'weight_files_written':False,'test_partition_accessed':False},
 'initial_final_weight_state':'No weight or optimizer updates were performed and no checkpoint files were written. E4 checked its final projection parameter remained unchanged. No separate before/after rehash was done for large checkpoint files.',
 'known_deviations':['Requested manuscript PDF expected SHA was unavailable; similarly named PDF hash differs.','E2 B6 path/geometry could not be recovered exactly: serialized latent archive omitted them; re-inference transition counts differ from historical summaries.','E1 parameter-space VJP/JVP and complete root/heading/relative decomposition are absent.','E4 second finite-difference direction unstable; conditional MC gradient is noisy and not a native MAR reference.'],'outputs':outputs}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
print(f"wrote manifest for {len(outputs)} files")

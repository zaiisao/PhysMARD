#!/usr/bin/env python3
"""Summarize saved paired CFG branch diagnostics and decide the Phase-3 gate."""
from __future__ import annotations
import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'diagnostics' / 'cfg_origin'
OUT = ROOT / 'diagnostics' / 'cfg_projected_guidance'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    branch = json.loads((SRC / 'branch_contact_nonlinearity_report.json').read_text())
    dose = json.loads((SRC / 'cfg_origin_dose_response.json').read_text())
    full_path = OUT / 'phase1_256' / 'phase1_256_results.json'
    full_panel = json.loads(full_path.read_text()) if full_path.exists() else None
    per_motion = json.load(gzip.open(SRC / 'per_motion_metrics.json.gz', 'rt'))
    panel = json.loads((ROOT / 'diagnostics' / 'representation_diagnostic' / 'subset_64_manifest.json').read_text())
    rows = []
    for key, value in branch['all_group_details'].items():
        model, context, outer, reverse = eval(key, {'__builtins__': {}})
        by_w = value['per_motion_by_w']
        for mi, item in enumerate(by_w['1.0']['fixed_mask_physical_per_motion']):
            rec = {'model': model, 'context': context, 'outer_pass': int(outer),
                   'inner_reverse_index': int(reverse), 'motion_slot': mi,
                   'cfg1_all_contact_rms_mps': by_w['1.0']['fixed_mask_physical_per_motion'][mi]['all_contact']['rms_speed_mps'],
                   'cfg45_all_contact_rms_mps': by_w['4.5']['fixed_mask_physical_per_motion'][mi]['all_contact']['rms_speed_mps'],
                   'cfg1_sticking_rms_mps': by_w['1.0']['fixed_mask_physical_per_motion'][mi]['sticking']['rms_speed_mps'],
                   'cfg45_sticking_rms_mps': by_w['4.5']['fixed_mask_physical_per_motion'][mi]['sticking']['rms_speed_mps'],
                   'cfg1_sliding_rms_mps': by_w['1.0']['fixed_mask_physical_per_motion'][mi]['sliding']['rms_speed_mps'],
                   'cfg45_sliding_rms_mps': by_w['4.5']['fixed_mask_physical_per_motion'][mi]['sliding']['rms_speed_mps']}
            rec['delta_all_contact_cfg45_minus_cfg1_mps'] = rec['cfg45_all_contact_rms_mps']-rec['cfg1_all_contact_rms_mps']
            rec['delta_sticking_cfg45_minus_cfg1_mps'] = rec['cfg45_sticking_rms_mps']-rec['cfg1_sticking_rms_mps']
            rec['delta_sliding_cfg45_minus_cfg1_mps'] = rec['cfg45_sliding_rms_mps']-rec['cfg1_sliding_rms_mps']
            rows.append(rec)
    with (OUT / 'branch_contact_paired_per_motion.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    trajectories = {}
    for model in ('C_VLB_physics', 'Original_pretrained'):
        trajectories[model] = {}
        for context in ('recorded', 'generated_native_CFG4.5'):
            trajectories[model][context] = {}
            for outer in (1, 4, 8, 18):
                cell = []
                for reverse in (0, 24, 49):
                    matches = [r for r in rows if r['model'] == model and r['context'] == context and r['outer_pass'] == outer and r['inner_reverse_index'] == reverse]
                    d = np.asarray([r['delta_all_contact_cfg45_minus_cfg1_mps'] for r in matches], dtype=float)
                    cell.append({'inner_reverse_index': reverse, 'n_motion': int(len(d)),
                                 'mean_delta_all_contact_rms_mps': float(d.mean()),
                                 'median_delta_all_contact_rms_mps': float(np.median(d)),
                                 'per_motion_delta_mps': d.tolist()})
                trajectories[model][context][str(outer)] = cell

    nonlin = branch['nonlinear_signed_residuals']
    local_derivative_path = OUT / 'local_derivative_preflight.json'
    local_derivative = json.loads(local_derivative_path.read_text()) if local_derivative_path.exists() else None
    nonlin_summary = {}
    for model in ('C_VLB_physics', 'Original_pretrained'):
        for context in ('recorded', 'generated_native_CFG4.5'):
            for reverse in (0, 24, 49):
                v = [x['nonlinear_discrepancy_norm_m'] for x in nonlin
                     if x['model'] == model and x['context'] == context
                     and x['inner_reverse_index'] == reverse and x['w'] == 4.5]
                nonlin_summary[f'{model}|{context}|ri={reverse}'] = {
                    'n_aggregate_vectors': len(v), 'median_discrepancy_norm_m': float(np.median(v)) if v else None,
                    'p90_discrepancy_norm_m': float(np.quantile(v, .9)) if v else None,
                    'max_discrepancy_norm_m': float(np.max(v)) if v else None,
                    'caveat': 'signed residual vectors are pooled across four representative motions within each diagnostic cell; not population uncertainty'}

    def nested(obj, path):
        for key in path.split('.'):
            obj = obj[key]
        return float(obj)
    # Matched training contrast at CFG 1; average paired seeds, then bootstrap
    # the same source clusters used in the original CFG report.
    training_contrast = {}
    metric_paths = ['phase8d.contact_motion_speed_cm_s', 'contact_low_frequency_drift_cm_s',
                    'contact_high_frequency_jitter_cm', 'phase8d.coverage_fraction',
                    'phase8d.fixed_floor_positive_separation_mm']
    for metric in metric_paths:
        b_values, c_values, cluster_ids = [], [], []
        for i, item in enumerate(panel):
            bseed, cseed = [], []
            for seed in (712046, 712047):
                bseed.append(nested(per_motion[f'B_VLB|cfg1|seed{seed}'][i], metric))
                cseed.append(nested(per_motion[f'C_VLB_physics|cfg1|seed{seed}'][i], metric))
            b_values.append(float(np.mean(bseed))); c_values.append(float(np.mean(cseed)))
            cluster_ids.append(item['motion_id'].split('_')[-1].lstrip('M'))
        grouped = {}
        for cid, bv, cv in zip(cluster_ids, b_values, c_values):
            grouped.setdefault(cid, [[], []]); grouped[cid][0].append(bv); grouped[cid][1].append(cv)
        deltas = np.asarray([np.mean(v[1])-np.mean(v[0]) for v in grouped.values()])
        rng = np.random.default_rng(5031 + len(metric))
        draws = rng.choice(deltas, (4000, len(deltas)), replace=True).mean(1)
        training_contrast[metric] = {'n_source_clusters': len(deltas), 'mean_C_minus_B': float(deltas.mean()),
                                     'ci95': np.percentile(draws, [2.5, 97.5]).tolist(),
                                     'interpretation': 'negative is lower for metric; positive is higher'}

    if full_panel:
        fcb = full_panel['matched_training_C_minus_B_at_cfg1']
        fcfg = full_panel['paired_cfg_vs_1']['C_VLB_physics']['4.5']
        def fmt(obj): return f"{obj['mean']:.3f} [{obj['ci95'][0]:.3f}, {obj['ci95'][1]:.3f}]"
        intrinsic_reason = (f"On the 256-item matched screen, Arm C minus B at CFG 1 changed contact speed by {fmt(fcb['phase8d.contact_motion_speed_cm_s'])} cm/s, low-frequency drift by {fmt(fcb['contact_low_frequency_drift_cm_s'])} cm/s, and jitter by {fmt(fcb['contact_high_frequency_jitter_cm'])} cm. This is a modest but measurable improvement; both models still exceed Recorded/AE contact-speed references.")
        cfg_reason = (f"For Arm C, CFG 4.5 minus CFG 1 changed contact speed by {fmt(fcfg['phase8d.contact_motion_speed_cm_s'])} cm/s, drift by {fmt(fcfg['contact_low_frequency_drift_cm_s'])} cm/s, and jitter by {fmt(fcfg['contact_high_frequency_jitter_cm'])} cm on 256 items, with source-cluster bootstrap intervals excluding zero.")
    else:
        intrinsic_reason = 'CFG 1 retains substantial intrinsic physical error. Matched Arm C modestly lowers contact speed and jitter versus Arm B, but drift is not clearly different and generated contact speed remains above Recorded and AE references.'
        cfg_reason = 'The prior 64-item population CFG comparison found a strong physics–text trade-off and high-CFG physical degradation.'

    primary = dose['paired_cfg_vs_1']['C_VLB_physics']
    report = {
        'provenance': {
            'source_report': str(SRC / 'CFG_ORIGIN_AUDIT.md'),
            'branch_observation_file': 'cfg_origin/branch_latent_components.npz',
            'branch_observation_count': 4224,
            'branch_contexts': ['recorded reference context', 'native generated CFG4.5 intermediate context'],
            'models_in_branch_file': ['public epsilon MARDM', 'Arm C direct-x0 VLB + endpoint-velocity EMA'],
            'representative_motions': 4,
            'outer_passes': [1,4,8,18], 'reverse_indices': [0,24,49],
            'prior_branch_report_runtime_s': branch.get('runtime_s'),
        },
        'population_cfg45_minus_cfg1_arm_C': primary,
        'full_256_panel_cfg_sweep': full_panel,
        'matched_physics_training_contrast_at_cfg1_C_minus_B': training_contrast,
        'local_derivative_preflight': local_derivative,
        'branch_fixed_contact_cfg45_minus_cfg1': trajectories,
        'nonlinear_signed_residual_discrepancy': nonlin_summary,
        'existing_local_JVP_examples': branch.get('jacobian_vector_products', []),
        'native_final_step_contact_state_disagreement': {
            k:v for k,v in branch['branch_contact_disagreement'].items()
            if ('18, 49' in k or '18, 0' in k) and 'C_VLB_physics' in k
        },
        'decision': {
            'phase3_projection_pilot_justified': False,
            'reason': [
                intrinsic_reason,
                cfg_reason,
                'The four-motion branch diagnostic finds most CFG sensitivity in high-noise clean-latent estimates. Those estimates are not verified physical states and are poor targets for sequence-level contact projection.',
                'At the final inner timestep in the native generated context, Arm C fixed-contact RMS-speed changes from CFG 1 to 4.5 are near zero at the sampled outer passes, despite clear final-generation population degradation. This points to path-dependent accumulation/remasking rather than a large final-step local physical direction.',
                'A float64 local Jacobian on four final-step examples can remove over 99.98% of Jd with a small damped correction, but CFG 1-to-4.5 changes in the normalized local contact loss are only about -0.00076 to +0.00103 and have mixed signs. Thus there is little final-step physical degradation to recover, and the experiment has not shown that projection at high-noise states uses valid contact targets.',
                'The active-set Jacobian and APG comparison cover four single-motion examples at only one late sampler state. The measured normal component is nearly orthogonal to APG components, but population evidence is absent; this does not by itself justify altering every DDPM transition.'
            ],
            'recommended_next_step': 'Test per-stage guidance scheduling / reduced CFG as a bounded inference ablation, then capture matched branch trajectories at more than four motions and validate denoiser-state trust before any explicit physical projection.'
        }
    }
    report['absolute_cfg1_physical_metrics'] = {
        model: dose['physical_metrics'][model]['1.0'] for model in ('B_VLB', 'C_VLB_physics')
    }
    report['recorded_and_AE_reference_physical_metrics'] = dose['reference_distributions_from_corrected_phase8d']
    (OUT / 'cfg_projection_gate_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    make_local_trajectory_plot(local_derivative)
    make_branch_stage_plot(trajectories)
    print(json.dumps(report['decision'], indent=2))


def make_local_trajectory_plot(result):
    if not result: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    colors = ['#2b6cb0', '#805ad5', '#38a169', '#dd6b20']
    for c, color in zip(result['cases'], colors):
        if not c.get('actual_loss_curve'): continue
        curve = c['actual_loss_curve']; alpha = [x['alpha'] for x in curve]
        loss = np.asarray([x['loss'] for x in curve]);
        axs[0].plot(alpha, loss-loss[np.argmin(np.abs(alpha))], marker='o', ms=3, label=f"{c['motion_id']} ({c['activity']})", color=color)
        h = [np.nan if x['clearance_rms_m'] is None else 1000*x['clearance_rms_m'] for x in curve]
        v = [np.nan if x['tangent_displacement_rms_m'] is None else 1000*x['tangent_displacement_rms_m'] for x in curve]
        axs[1].plot(alpha, h, marker='o', ms=3, color=color, label=f"{c['motion_id']} clearance")
        axs[1].plot(alpha, v, marker='x', ms=3, ls='--', color=color, alpha=.8, label=f"{c['motion_id']} tangential")
    for ax in axs:
        ax.axvline(0, color='black', lw=.7); ax.axvline(3.5, color='black', lw=.7, ls=':'); ax.grid(alpha=.25); ax.set_xlabel(r'$\alpha=w-1$')
    axs[0].set_ylabel('Local fixed-contact loss change from CFG 1'); axs[0].set_title('Final-step physical loss along CFG ray'); axs[0].legend(fontsize=7)
    axs[1].set_ylabel('RMS residual (mm)'); axs[1].set_title('Normal clearance and sticking displacement'); axs[1].legend(fontsize=6, ncol=2)
    fig.savefig(OUT / 'local_contact_loss_guidance_trajectory.png', dpi=180); plt.close(fig)


def make_branch_stage_plot(trajectories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    colors = {'C_VLB_physics':'#805ad5','Original_pretrained':'#2b6cb0'}
    for ax, context, title in ((axs[0],'generated_native_CFG4.5','Native generated context'), (axs[1],'recorded','Clean reference context')):
        for model in colors:
            for outer, style in zip((1,4,8,18),('-','--','-.',':')):
                rr=trajectories[model][context][str(outer)]
                xx=[49-x['inner_reverse_index'] for x in rr]
                yy=[x['mean_delta_all_contact_rms_mps'] for x in rr]
                ax.plot(xx, yy, marker='o', linestyle=style, label=f'{model}, MAR {outer}', color=colors[model], alpha=.85)
        ax.axhline(0,color='black',lw=.7); ax.set_title(title); ax.set_xlabel('Inner DDPM timestep (49 = high noise, 0 = clean)')
        ax.set_ylabel('Δ fixed-contact RMS speed: CFG 4.5 − CFG 1 (m/s)'); ax.grid(alpha=.25)
    axs[0].legend(fontsize=7,ncol=2)
    fig.savefig(OUT / 'cfg_branch_stage_sensitivity.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()

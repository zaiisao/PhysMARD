#!/usr/bin/env python3
"""Aggregate per-run training status into the compact project status file."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/from_scratch'
OUT = BASE / 'status/experiment_status.json'
RUNS = {
    'A_DDPM_EPS': ('/disk1/jaehoon/MARDM/from_scratch_runs/A_DDPM_EPS/status.json', 'logs/A_DDPM_EPS.log'),
    'B_SIT': ('runs/B_SIT/status.json', 'logs/B_SIT.log'),
    'C_DDPM_Z0': ('runs/C_DDPM_Z0/status.json', 'logs/C_DDPM_Z0.log'),
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def collect_generation_metrics():
    results = {}
    generation_root = BASE / 'generations'
    for metrics_path in sorted(generation_root.glob('*/quality_metrics.json'),
                               key=lambda p: p.stat().st_mtime):
        metrics = read_json(metrics_path)
        manifest = read_json(metrics_path.parent / 'generation_manifest.json') or {}
        if not metrics:
            continue
        results[metrics_path.parent.name] = {
            'metrics_file': str(metrics_path.relative_to(BASE)),
            'sampler': manifest.get('sampler'),
            'checkpoint': manifest.get('checkpoint'),
            'checkpoint_sha256': manifest.get('checkpoint_sha256'),
            'panel_sha256': metrics.get('panel_sha256'),
            'fid_dev_diagnostic': metrics.get('fid_dev_diagnostic'),
            'r_precision_top1_top2_top3': metrics.get('r_precision_top1_top2_top3'),
            'matching_distance': metrics.get('matching_distance'),
            'diversity': metrics.get('diversity'),
            'clip_alignment': metrics.get('clip_alignment'),
            'scored_at_epoch_seconds': metrics_path.stat().st_mtime,
        }
    return results


def main():
    while True:
        status = read_json(OUT) or {}
        for arm, (relative_status, relative_log) in RUNS.items():
            run = read_json(BASE / relative_status)
            if run is not None:
                run_config = read_json(BASE / relative_status.replace('status.json', 'config.json')) or {}
                provenance = run_config.get('provenance', {})
                visible = provenance.get('cuda_visible_devices', 'unknown')
                status.setdefault('runs', {})[arm] = {
                    'state': 'running', 'updates': run.get('step', 0),
                    'epoch': run.get('epoch'),
                    'gpu': visible if visible != 'all host-visible GPUs' else run.get('gpu'),
                    'latest_checkpoint': run.get('latest_checkpoint'),
                    'recent_train_loss': run.get('recent_train'),
                    'recent_validation_loss': run.get('recent_validation'),
                    'log': relative_log,
                }
            elif Path(BASE / relative_log).exists():
                status.setdefault('runs', {}).setdefault(arm, {
                    'state': 'initializing', 'updates': 0,
                    'log': relative_log,
                })
            elif arm == 'B_SIT':
                status.setdefault('runs', {})[arm] = {
                    'state': 'queued; starts when A or C completes its full budget',
                    'updates': 0, 'gpu': None, 'tmux': 'mardm_repro_B_queue',
                    'log': relative_log,
                }
        active = [
            arm for arm, run in status.get('runs', {}).items()
            if arm in RUNS and run.get('state') == 'running'
        ]
        if len(active) == len(RUNS):
            status['phase'] = 'three-arm native training active'
        elif active:
            status['phase'] = 'native training active: ' + ', '.join(active)
        status['generation_evaluations'] = collect_generation_metrics()
        try:
            gpu_text = subprocess.check_output([
                'nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu',
                '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL)
            status['gpu_status'] = [line.strip() for line in gpu_text.splitlines()]
        except (OSError, subprocess.CalledProcessError):
            status['gpu_status'] = 'nvidia-smi unavailable'
        try:
            lines = subprocess.check_output(['df', '-h', str(ROOT)], text=True).splitlines()
            status['remaining_storage_worktree'] = lines[-1]
        except (OSError, subprocess.CalledProcessError):
            pass
        status['last_status_update_epoch'] = time.time()
        tmp = OUT.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        os.replace(tmp, OUT)
        time.sleep(30)


if __name__ == '__main__':
    main()

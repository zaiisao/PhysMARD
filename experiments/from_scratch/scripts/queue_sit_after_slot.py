#!/usr/bin/env python3
"""Start B_SIT on the first completed matched-DDPM GPU, without preemption."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/from_scratch'
PYTHON = '/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python'
OUT = BASE / 'runs/B_SIT'
LOG = BASE / 'logs/B_SIT.log'
ARM_STATUS = {
    'A_DDPM_EPS': (Path('/disk1/jaehoon/MARDM/from_scratch_runs/A_DDPM_EPS/status.json'), 0),
    'C_DDPM_Z0': (BASE / 'runs/C_DDPM_Z0/status.json', 2),
}


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def session_exists(name):
    return subprocess.run(['tmux', 'has-session', '-t', f'mardm_repro_{name}'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main():
    print('B_SIT queued: waiting for one matched DDPM arm to finish its official budget.', flush=True)
    while True:
        for arm, (status_path, gpu) in ARM_STATUS.items():
            status = read(status_path)
            if status.get('step') == 191500:
                break
        else:
            # If a run ended early, do not treat the freed GPU as a valid slot.
            ended_early = [arm for arm, (path, _) in ARM_STATUS.items()
                           if not session_exists(arm.split('_')[0]) and read(path).get('step', 0) < 191500]
            if ended_early:
                raise RuntimeError(f'Matched DDPM arm ended before its budget: {ended_early}; B_SIT not started.')
            time.sleep(60)
            continue

        arm, (_, gpu) = next((a, spec) for a, spec in ARM_STATUS.items()
                             if read(spec[0]).get('step') == 191500)
        OUT.mkdir(parents=True, exist_ok=True)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = [PYTHON, str(BASE / 'scripts/train_run.py'), '--arm', 'B_SIT', '--device', '0',
               '--out', str(OUT)]
        with LOG.open('a') as log:
            log.write(f'Queued B_SIT started on physical GPU {gpu} after {arm} completed.\n')
            log.flush()
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()

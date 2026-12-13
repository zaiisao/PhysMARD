# E3 contact-independent temporal reconstruction training

E3 is a matched, inference-evaluated continuation from the historical
Arm B VLB-only direct-z0 checkpoint at total update 101,000. Its full prehistory
cannot be certified B6-free in the E2 audit, so this is an exploratory
contact-independent continuation. The checkpoint, full resumable
states, stream hashes, and per-update logs remain on server storage at
`/disk4/jaehoon/MARDM/analysis/e3_contact_independent_temporal_training/`;
multi-gigabyte model files are intentionally not committed.

## Arms and loss

* **A:** direct-z0 DDPM VLB.
* **B:** A plus the separately calibrated normalized Gaussian first-difference
  likelihood on all 22 world-space joints. Variance `6.498516929237361e-6`
  `m²/frame²`.
* **C:** A plus the separately calibrated normalized Gaussian second-difference
  likelihood on the 21 root-relative joints. Variance
  `1.0124493196252296e-5` `m²/frame⁴`.

The full Gaussian normalization is retained and no FPS conversion is applied.
Only endpoint (`t=0`) sequences receive the extra NLL. The selected endpoint
subset uses inverse sampling weight 8; likelihoods and VLB are summed within
each sequence, averaged over the batch, then divided by 10,240. The two
derivative likelihoods are separate arms and are never multiplied together.
The AE remains frozen.

All arms fork identical raw/EMA model weights, AdamW moments, scheduler, saved
sample-order cursor, and RNG from the common checkpoint. The LR is set to
`2e-6` for all arms while inherited AdamW and scheduler state is retained.
Each process uses a different GPU, but its active CUDA generator is initialized
from the same physical-GPU-2 state stored in the parent checkpoint. Per-update
sample and stochastic hashes make the matched data, masks, timesteps, and
diffusion noise auditable.

The selected `arm_B_96500` historical checkpoint is labeled VLB-only and is the
most suitable common trained initializer in the saved artifacts. E2 could not
certify its earlier objective ancestry as B6-free. E3 is therefore an
**exploratory continuation with unresolved ancestry**, not a verified
contact-independent lineage. No B6 model, contact label, contact mask, physical
guidance, CFG alteration, position NLL, or architecture change enters training.

## Files

* `config.json` — fixed protocol, calibration, checkpoint and storage paths.
* `../../scripts/train_e3_temporal.py` — matched, resumable three-arm trainer.
* `../../scripts/eval_e3_reconstruction.py` — partial `t=0`, all-mask `t=0`,
  all-mask `t=24` reconstruction evaluation with fixed per-motion inputs.
* `../../scripts/run_e3_native64.py` — intermediate native generation screen
  using the established 64-motion pipeline at MAR=18, DDPM=50, CFG=1,
  temperature=1.
* `../../scripts/run_e3_native256.py` — final 256-motion native pipeline,
  supporting both direct-z0 arms and the original epsilon-prediction model.
* `../../scripts/eval_e3_geometric.py` — B6-independent world-joint,
  near-ground, root/foot cancellation and temporal metrics for generated
  motions, plus recorded and frozen-AE reference distributions.

The E2 audit Markdown includes the lightweight numeric reconciliation against
`e2_numerical_summary.json`; the first-batch `0.0701` update norm is distinct
from the first-16-batch median `0.1679`.

## Run commands

Run from the repository root with the project `MARDM` environment and access
to the documented HumanML3D, AE, and checkpoint mounts. Example final
reconstruction evaluation:

```bash
python experiments/from_scratch/scripts/eval_e3_reconstruction.py \
  --checkpoint A /path/to/A/update010000.tar \
  --checkpoint B /path/to/B/update010000.tar \
  --checkpoint C /path/to/C/update010000.tar \
  --out /path/to/e3/endpoint/final.json --device 3
```

Native 256 screening is run once per matched seed (the final comparison uses
seeds 712046 and 712047):

```bash
python experiments/from_scratch/scripts/run_e3_native256.py \
  --seed 712046 --mode direct_z0 --run-root /path/to/e3/native256
python experiments/from_scratch/scripts/run_e3_native256.py \
  --seed 712047 --mode direct_z0 --run-root /path/to/e3/native256
```

`run_e3_native256.py --mode original_pretrained` evaluates the public
epsilon-prediction reference with its matching parameterization. Recorded
motion and frozen-AE reference distributions are from the same established
development panel. FID on this finite panel is descriptive; paired
source-motion-cluster comparisons and the independent geometric metrics are
reported separately.

## Server result layout

The active matched restart is under `restart_from_B/{A,B,C}/` and contains
`update000000.tar`, the requested +300/+1,000/+3,000/+10,000 resume points,
`config.json`, `train.jsonl`, `milestone_metrics.jsonl`, and matching stream
hash files. The superseded C-initialized exploratory continuation and its
checkpoints are preserved under `restart_float32/` for audit and are not part
of the primary E3 results.

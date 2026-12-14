# Temporal diffusion head experiment plan

## Question

Does communication between neighboring evolving noisy tokens inside the frozen MARDM DDPM head improve intrinsic motion coherence, especially at MAR=1, relative to a parameter-matched token-local adapter?

## Arms

- T0: bottleneck residual adapter, kernel size 1, hidden width 33.
- T1: bottleneck residual adapter, kernel size 5, hidden width 32 (two tokens of context on either side).

Both adapters are inserted after the pretrained 16-block token-wise MLP and before its frozen final layer. Their final projections start at zero, preserving the initialized function. The adapter sees DDPM hidden states for current query tokens only. A masked five-token grid retains original time indices; visible and padded tokens remain empty and are never compacted into false neighbors.

## Controls and training

Use the official vanilla MARDM-DDPM-XL checkpoint SHA `142d99be16d04761f648101b9b627a7749332442902863163444e4021d116526`, its raw `mardm` weights as the frozen base, frozen AE checkpoint SHA `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`, and HumanML3D training Mean/Std files whose SHA values are in `manifests/reproducibility.json`. This matches the exact official checkpoint used in the Arm E correction-transfer branch. The baseline and both arms use identical base weights.

Train only T0 and T1 adapters for 1,000 optimizer updates. A single paired training process uses the same batch, masks, timestep draws, Gaussian noise, and dropout stream for both arms; it restores the pre-forward RNG state before each arm and advances the stream once per pair. Checkpoints are saved at 0, 16, 100, 300 and 1,000. The initial learning rate is chosen after the reversible stability preflight and is shared by both arms. No physical/contact objective is used.

## Evaluation

Use the fixed first 64 entries of the existing `dev_panel_256.json` in its original order. Compare the official base with each adapter at MAR=1 and MAR=18, CFG=1 (primary) and 4.5 (secondary), using the same per-panel seeds and batch boundaries. Evaluate the paired MAR=1 versus MAR=18 baseline before interpreting adapter recovery. At 100 updates run a 32-motion screen; at 300 and 1,000 use all 64 motions, with two seeds at 1,000. Intermediate checkpoint evaluations run in a separate process/GPU while training continues when resources allow.

The primary physical outcome is independent near-ground horizontal foot speed plus the fixed B6 posterior-weighted ankle/toe proxy. Preserve root travel, pose amplitude, swing speed, joint acceleration, penetration, clearance, and diversity as negative controls. Report paired motion-level results with source-motion bootstrap intervals. FID and text metrics are screening metrics at this sample size.

## Decision rule

T1 must outperform T0 under MAR=1 on more than one physical measure without suppressing motion or losing semantic alignment, and the trained adapter must show nonzero local cross-token Jacobian influence. An improvement shared by T0 and T1 is a capacity/optimization effect, not evidence for temporal communication. No extension beyond 1,000 updates is authorized by this experiment.

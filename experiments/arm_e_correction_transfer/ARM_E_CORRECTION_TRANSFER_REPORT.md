# Arm E correction transfer and failure localization — progress report

## Status

The dedicated branch `research/arm-e-correction-transfer` is created. The historical artifact audit and RD position-error reanalysis are complete. The supplied RD energy/cross-term figures reproduce exactly. Fresh inference is required for velocity/heading decomposition because committed CSVs do not retain decoded vectors.

## Current conclusion

No exact Arm E reproduction is possible from the local artifact set so far. Its direct coordinate correction target, contact geometry/state source, coordinate subset, and solver are missing. Phase 10C's temporal IK is a different intervention and will not be relabeled as Arm E.

The reproduced RD endpoint results show lower world-foot position-error energy alongside higher root-relative foot position-error energy and a more negative root/relative-foot cross term. This is consistent with increased position-error cancellation in the stated conditions. It does not prove improved velocity coordination or a causal effect of root-detached training. We need matched decoded-vector inference to separate root translation, heading, and local limb velocity errors.

## Next offline gates

1. Select a fixed stratified calibration/held-out motion subset and frozen B6 posterior geometry/contact paths.
2. Define an explicitly labeled Arm-E-style direct coordinate correction to target 10%, 25%, and 50% contact-support velocity reductions.
3. Measure frozen AE encode/decode retention and independent physical/bone/root effects.
4. Test unrestricted/root-detached latent correction and constrained target fitting through the frozen decoder.
5. Only if feasible, run reversible parameter updates and valid complete-sequence sampler-state interventions; no persistent training.

GPU check: host has four RTX A6000 devices, but default sandbox execution hides `/dev/nvidia*`. Under explicit approved host access, the project Python reports CUDA available. GPU2 is currently the least occupied device; use it without terminating other processes.

# Executive summary — output-preserving correction transfer

## Decision

**We have not reproduced Arm E’s local coordinate correction through actual MARDM parameter updates while preserving global motion.** The frozen AE can represent part of an Arm-E-style target, and per-motion root-detached latent optimization gives a favorable local root/foot trade-off. That does not transfer to shared denoiser parameters or native generation in the evaluated panel.

## Main evidence

- Correcting the Jacobian sign changes the mean descent alignment to **+0.173** for unrestricted B6 and **+0.230** for root-detached B6. The previously reported negative values were ascent-direction alignments. Re-evaluating root-detached VJPs through the unrestricted output map gives nonzero root and heading response; the previous zero was an artifact of using the detached map in both halves of the product.
- On eight held-out reference motions, per-motion root-detached latent B6 optimization reached about a 10% mean fixed-path speed reduction with 0.46 mm root and 0.76 mm foot displacement. This is an offline latent intervention, not a learned parameter update.
- A position+velocity correction teacher with root/non-contact preservation (G3) reached 8.8% mean reduction, with 0.66 mm root, 0.49 mm foot, and 0.41 mm non-contact response. It was materially more root-preserving than position+velocity fitting alone, but only four of eight motions reached the 10% target.
- Matrix-free DLS did not recover a useful correction at the chosen trust region: F3 achieved 3.2% and output-preserving F4 0.3% average reduction on held-out references.
- Calibration-derived parameter updates remained root-coupled. On held-out partial-mask t=0, the low-dimensional output-preserving combination H5 reduced absolute response sizes but kept root-to-foot response ratios near 1.5. At all-mask t=24, response magnitudes and physical NLL instability increased.
- Generated-motion teachers were rebuilt from exact sampler terminal latents. Replayed decoded outputs matched the saved baselines exactly for all eight motion/seed cases. Even so, the nominal 10% speed-reduction target was not reached by any teacher method; the measured reduction was about 1.4–1.5%.
- In four-prompt/two-seed native generation after corrected reversible updates, RD-init H0/H4/H5 had no resolved fixed-path speed change. Vanilla-init H4 and H5 worsened the metric by about 0.0053 and 0.0031 m/s, respectively; prompt-cluster bootstrap intervals exclude zero. These are screening results, not benchmark-quality or semantic conclusions.

## Provenance and limits

The historical Arm E implementation/raw outputs were unavailable, so the coordinate intervention remains a documented proxy. The original reversible D3/H4 target was found to include a second AE round trip; the corrected calibration deltas now encode the original coordinate-corrected motion directly. The direct target decode matches the saved AE projection exactly, and all ten calibration interventions report exact model/optimizer/RNG restoration. The vanilla and RD optimizer states and their resulting absolute update sizes differ, so they are separate initialization diagnostics rather than a matched checkpoint comparison.

All work is offline, inference-only, or reversible one-step parameter intervention. No persistent training was run. See [ARM_E_CORRECTION_TRANSFER_REPORT.md](ARM_E_CORRECTION_TRANSFER_REPORT.md) for methods, full results, limitations, and reproduction commands; per-motion records and tensor arrays are under `results/`.

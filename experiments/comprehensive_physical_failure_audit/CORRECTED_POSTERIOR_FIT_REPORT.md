# Corrected posterior fit: bounded comparison

## Question and closest prior test

This addresses registry item I02, which identified cross-batch indexing in the source posterior's weak-path score. The prior corruption tests evaluated only the inherited P3 posterior. This bounded follow-up freshly fit the same 512 training clips for 64 updates with corrected indexing, then compared that fit, the original defective 64-update fit, and saved P3 on 32 identical held-out HumanML3D validation sources. It does not repeat posterior fitting across seeds or launch generator training.

The comparison uses identical RIC recovery and four common-random-number geometry draws for every posterior. It reports geometry-encoder posterior means/uncertainty and exact seven-state chain marginals under uncorrupted observations and a rigid +0.15 m/s world-X root drift. The latter test asks whether the indexing correction materially changes the previously observed stick-to-slide reassignment. Source-motion cluster bootstrap intervals use 10,000 resamples. P3 is a descriptive lineage comparator, not a matched fit, because it includes later adaptation.

## Results

For the matched original-versus-corrected 64-update fits, corrected indexing changed the geometry encoding substantially. On clean GT, mean per-foot geometry-posterior mean norm fell from 1.139 to 0.923 in normalized encoder coordinates (paired difference −0.216, 95% CI [−0.225, −0.204]). Mean diagonal posterior scale fell from 0.0174 to 0.00163 (−0.0158, [−0.0159, −0.0157]). The source fit's own final logs also show collapsed/shifted geometry uncertainty relative to initialization. This is a warning about the corrected short fit's optimization outcome, not evidence that the defective fit is preferable.

The qualitative contact interpretation under drift persists. Under the old fit, drift changed mean stick occupancy by −0.298 and slide occupancy by +0.229. Under the corrected fit, the changes were −0.276 and +0.216. Relative to the old fit, the corrected fit retained 2.29 percentage points more stick occupancy under drift (95% CI [0.11, 4.66] pp), assigned 1.31 pp less to slide ([-2.58, −0.08] pp), and reduced the persistent-stick transition response by 2.51 pp ([-4.93, 0.05] pp). The first two intervals narrowly exclude zero. Thus the defect has a detectable quantitative effect, but it does not remove the substantial reclassification of a sustained slip as sliding.

The inherited P3 checkpoint differs much more from the source fit: it assigns more stick and less airborne occupancy on clean GT. Those differences cannot be attributed to the indexing defect alone because P3 contains subsequent updates with a different weak-path weight. It is retained only as historical context.

## Interpretation and limits

The defect matters for posterior geometry calibration and modestly changes state reassignment under a large sustained drift. The qualitative finding that the posterior interprets sustained support motion as sliding remains. Therefore I02 does not overturn the prior failure localization, but P3-dependent numeric magnitudes should continue to carry the ancestry caveat.

The corrected 64-update fit is not yet a replacement posterior. Its geometry uncertainty is sharply lower, and its geometry means shifted, so this run does not establish that corrected indexing improves geometry or corrective gradients. We did not compare frozen corrective-gradient fields across fits, evaluate posterior coverage/calibration against labels, or generate motions from the corrected fit. Those outcomes remain unresolved. The next useful posterior step, if needed, is a calibration/validation gate that monitors geometry coverage and held-out compatibility, rather than simply extending the same fit.

## Reproduction and artifacts

- Evaluator: `compare_posterior_fits.py`
- Fit invocation and source provenance: `POSTERIOR_PROVENANCE_AUDIT.md` plus manifest at `/disk4/jaehoon/physmard_posterior_bug_corrected_20261215/run_512_128_seed20261204/manifest.json`
- Corrected posterior checkpoint SHA-256: `5a89e15eec5a92676f051eef40cb16058412fd36bc247ddfc0382cb4c7fd4755`
- Defective source checkpoint SHA-256: `e6e379b6193cac89855473d17ec1e480eaf70cfad938cdd946151d5c15769473`
- P3 checkpoint SHA-256: `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7`
- Result tables and selected panel: `results/corrected_posterior_comparison/`
- Device: CUDA on GPU 0, RTX A6000. No model generator or checkpoint was modified.

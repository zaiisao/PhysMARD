# PhysMARD — Contact Regime and Endpoint Normal Supervision Audit

Date: 2026-12-12  
Branch: `research/endpoint-physical-reconstruction`

## Executive finding

The available history does **not** show an explicit fixed-reference normal-height likelihood trained inside the endpoint-only DDPM VLB reconstruction term. It does contain endpoint height diagnostics, penetration penalties in earlier physics formulations, contact-state supervision, and a separate tangential velocity likelihood. Those answer different questions. Phase 10A measured support-height residual at the endpoint for recorded, AE-reconstructed, and C/P/Q checkpoints and found checkpoint residuals close to the AE/reference residual floor under a fixed `y=0` diagnostic. It did not use a reference-specific support height `h*_{k,t}`, and 25 motions in the broader panel have B6 evidence of noncanonical support levels. This weakens the case for immediately adding a strong normal likelihood: the available matched endpoint signal may be small relative to reconstruction, geometry, and plane uncertainty.

The generation evidence does show fragmented B6 contact and poor sustained-sticking coverage. It does not establish that ambiguous normal contact causes horizontal drift. The current evidence supports the Phase A regime audit and the saved Phase B context-sensitivity diagnosis. It does **not justify** calibrating or optimizing a new normal likelihood yet: the intended support-height target is not verified, and fixed-zero endpoint residuals sit near the AE floor. No new training was started.

## Historical evidence table

| Work / evidence | What was supervised or measured | Established result | Status for the present hypothesis |
|---|---|---|---|
| Oct. 8–10 ground-likelihood scaffold (`models/PhysMARD.py`, timeline, archived runs) | Floor/penetration likelihoods in an earlier physics-informed training setup; terms were not the present B6 reference-conditioned endpoint normal likelihood | Penetration could be reduced, with trade-offs in airtime/foot height in historical evaluations; the older work does not isolate floating during clean-reference intended contact | Prior penetration work; not equivalent to the proposed normal-contact term |
| Structured foot-contact VAE, Oct. 24–29 (`models/contact_cvae.py`) | Joint posterior over contact state and support-height variables, with a geometry prior/ELBO | Contact state and support-height inference are modeled jointly; this is an inference/modeling result, not a MARDM endpoint reconstruction loss | Contact-state inference only; not generator normal supervision |
| B6 coherent inference (Phase 8 onward) | Joint state/level paths plus sampled geometry; state classes separate sticking, sliding and air | Coherent supervision paths and active regions are available; classification is a teacher posterior, not verified force/load-bearing ground truth | Enables a fixed clean-reference mask, subject to teacher/geometry uncertainty |
| Phase 2 representation diagnostics | Contact-like trajectories decoded from frozen AE and generated latents | AE round-trip adds measurable error but is much smaller than many generated-motion discrepancies; temporal encoding and decoder mixing limit local corrections | Motivates AE-floor calibration and cautions against millimeter targets |
| Phases 3–7 endpoint reconstruction / pilots | Direct-z0 DDPM VLB and, in C, endpoint tangential velocity likelihood in `L0`; endpoint reconstruction diagnostics and short pilots | VLB is tractable under corrected stratified Monte Carlo weights. C reduces some endpoint tangential residuals, but the short training pilots did not establish a reliable free-generation contact improvement | Tangential objective only; no trained reference-height likelihood found |
| Phase 8A/B anchoring | Horizontal independent-position anchor on sticking paths; gradient and statistical diagnostics | Anchor gradient amplification comes from cumulative root integration (`cumsum(root)`): 53.6× velocity at generator parameters in the corrected audit, with >99% of anchor norm from long episodes. Independent anchor predicts real trajectories worse than random-walk velocity | Rejected; horizontal position anchoring is not a normal constraint |
| Phase 8C/9 P/Q duration-conditioned velocity | Tangential Gaussian velocity likelihood, pooled vs inverse-duration | P/Q were matched for 2k continuation updates. Q did not meaningfully outperform P on sustained sticking or geometric stability; no long-episode drift reduction | Tangential-only; does not answer whether normal supervision helps |
| Phase 8D trajectories + Phase 9 generation | Actual world-space trajectory metrics plus each generation's own coherent B6 state paths | On the 256 panel, generated sticking coverage was about 0.15–0.18 versus 0.59 recorded/AE; generated sticking episodes were shorter and fragmented. Sustained-sticking samples were sparse; generated feet also show large sliding coverage. This is compatible with a contact-regime problem but does not prove causality | Strong unresolved diagnostic question; evaluate geometric proximity independently of B6 class |
| Phase 10A endpoint validation | Fixed B6 sticking episode paths and geometry applied to endpoint reconstructions; measures normal support-height residual, penetration and tangential residual. The validation panel has 32 motions and 380 episodes / 6,646 transitions | Recorded support-height RSS/frame `2.6950e-4 m²`; AE `2.8575e-4`; C EMA `2.8976e-4`; P EMA `2.9012e-4`; Q EMA `2.9055e-4`. Corresponding RMS clearances are approximately 16.4, 16.9, 17.0, 17.0 and 17.0 mm. C/P/Q are near the AE/reference floor under the fixed-zero diagnostic. This is an endpoint diagnostic, not a height loss. | Existing endpoint evidence; it argues against assuming a large endpoint normal-error signal |
| New 256-panel continuous regime audit | Saved recorded, AE, A/B/C and P/Q raw/EMA generations; fixed world `y=0`; 8-draw B6 state/level posterior; all three geometric regions, signed clearance, vertical/horizontal speed, proximity sensitivity and paired source-motion-cluster bootstrap | Full summary and plot below. Among 231 motions passing a conservative B6 multilevel screen, generated grounded probability is ~0.73, while generated sticking is ~0.18 and sliding ~0.55. On stationary motions, generated grounded probability ~0.93 with binary grounded/air entropy 0.016 nats; yet motion-averaged near-ground horizontal speed is ~0.133 m/s vs recorded ~0.018 m/s. The mean per-motion near-proximity episode duration is 4.56 vs 5.12 s in this screened subset. Near-ground speed differences persist at 5–60 mm thresholds. | Falsifies “the primary problem is an ambiguous grounded/airborne decision” for these categories. Supports grounded-but-sliding behavior, without proving force-bearing contact |
| Phase 10B grounding projection | Inference-time world-space vertical translation to the floor, with frozen original or re-inferred B6 paths | Contact-frame projection reduces height/penetration metrics, but introduces vertical jerk and does not resolve horizontal sliding; unconditional projection suppresses legitimate airborne motion and degrades quality | Rejected as a generator-learning result; not an endpoint likelihood |
| Phase 10C temporal IK flattening | Inference-time kinematic correction on recorded stairs and generated examples | Demonstrates correction feasibility but changes generated trajectories at inference | Not evidence that MARDM learned contact |
| Sensor-informed MVP, Dec. 5 | UnderPressure-transferred contact labels and heuristic physical terms in a different matched training setup | Did not improve free-generation physics; transferred active-contact labels missed airborne intervals and exposed a reconstruction/generation context gap | Reject transferred sensor labels as sufficient evidence; distinct from clean-reference B6 endpoint normal supervision |
| Ongoing geometric contact correction | Post-generation geometric correction work in separate artifacts/worktree | Must be treated as an independent active experiment; no checkpoint or GPU process was altered by this audit | Preserve; do not conflate correction with learned contact |

### The five distinct operations

| Operation | Penalizes | Does it enforce the other properties? |
|---|---|---|
| Penetration penalty | Negative signed clearance, usually one-sided | Does not penalize floating; does not classify contact or stop horizontal slip |
| Intended-contact height likelihood | Signed support-point height error on a fixed clean-reference contact mask | Penalizes both floating and penetration in intended contact; does not itself require stationarity |
| Contact-state classification | State posterior or labels such as stick/slide/air | Does not ensure world-space foot height, nonpenetration, or stationarity |
| Horizontal stationarity likelihood | Tangential displacement during reference sticking episodes | Does not enforce contact height and should not be applied to intentional sliding |
| Joint normal+tangential contact likelihood | Normal residual on reference stick/slide plus tangential residual only on reference stick | Enforces the two kinematic conditions jointly, subject to teacher and geometric uncertainty; still does not prove load-bearing force or dynamics |

## Endpoint reconstruction diagnosis from saved Phase 10A

Phase 10A used a fixed 32-motion panel, masked-token endpoint reconstruction under clean observed context, one fixed noise draw, shared B6 paths/geometry, and EMA checkpoints. The aligned support-height diagnostic uses fixed `floor_height=0` and the same sampled B6 geometry and coherent sticking episodes for each source. It therefore tests whether a normal residual exists in the reconstruction output, but does not establish that a fixed-reference height likelihood improves it.

| Source | Support-height RMS on B6 sticking episodes | Penetrating support-point fraction >1 mm | Interpretation |
|---|---:|---:|---|
| Recorded | 16.4 mm | 80.3% | B6 support geometry and `y=0` proxy are not a verified zero-error contact ground truth |
| Frozen AE reconstruction | 16.9 mm | 82.6% | Approximate reconstruction floor; already close to recorded |
| C 101k EMA | 17.0 mm | 82.6% | Only ~0.1 mm RMS above AE on this panel |
| P 103k EMA | 17.0 mm | 82.6% | Only ~0.1 mm RMS above AE on this panel |
| Q 103k EMA | 17.0 mm | 82.6% | Only ~0.1 mm RMS above AE on this panel |

The high `>1 mm` fraction is not evidence of gross joint-floor penetration: it concerns B6 support-point samples on teacher-inferred episodes with a fixed zero plane. The same report gives near-zero joint-foot penetration for these endpoints. These metrics need a consistent support-height target derived from clean reference geometry/path, and threshold sensitivity, before interpreting the support-point values physically. Recorded and AE height residuals set the relevant floor; optimizing toward zero without uncertainty calibration risks fitting B6 geometry/teacher error.

The original endpoint reconstruction mapping used a fixed 50% mask: masked tokens were reconstructed while unmasked tokens remained clean observed context. We then evaluated nested matched masks at 25%, 50%, and 75% masked tokens for raw and EMA B/C/P/Q checkpoints, using the same endpoint noise and reference-aligned B6 sticking paths. This measures reduced availability of clean context; it is not a corruption of visible context and it is not free generation.

Across the 25–75% mask range, fixed-zero support-height RMS stayed about 16.9–17.1 mm for all checkpoint/weight variants. For EMA weights, decoded joint MPJPE rose from about 12.7–12.9 mm at 25% masking to 30.1–30.7 mm at 75% masking; raw weights generally rose more. The endpoint tangential residual changed modestly and inconsistently with masking. The 50% C/P/Q tangent residuals were `1.0687e-5`, `9.9211e-6`, and `9.8706e-6 m²/transition`, while fixed-zero height RMS was `16.88`, `16.90`, and `16.91 mm`. This is consistent with small tangential changes and no measured normal improvement.

These normal values remain a floor-at-zero diagnostic over B6 sticking episodes, not the proposed reference-conditioned target `h*_{k,t}`. The saved panel also contains multilevel support candidates. Therefore, the endpoint panel does **not** yet establish that the proposed normal residual is small or large relative to its correctly inferred per-episode support-plane target. It does establish that no existing checkpoint shows a large height error over this particular fixed-zero diagnostic, even as general reconstruction error rises with less clean context.

### New Phase A continuous analysis (256-item development panel)

The new audit evaluates recorded and AE-reconstructed motion, A/B/C at 101k raw and EMA, and P/Q at 103k raw and EMA. All inputs are recovered to the same HumanML3D world convention at 20 Hz. The canonical plane stays at `y=0`; no framewise or generated-sequence floor fitting is done. For every motion, heel, PAD and TOE_TIP signed clearance, vertical velocity and horizontal velocity are kept continuous. Near-plane coverage and episode lengths are reported at 5, 10, 20, 40 and 60 mm. B6 probabilities marginalize sticking/sliding into grounded, with conditional stick/slide entropy weighted by grounded probability. Generated motions use their own B6 inference; reference masks are never transferred to unrelated generations.

| Motion/category | B6 grounded | B6 sticking | B6 sliding | B6 airborne | Ground/air entropy (nats) | Stick/slide entropy given ground (nats) | 20 mm near-plane coverage | Near-plane horizontal speed (m/s) | Near-plane episode duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded, all | 0.812 | 0.600 | 0.212 | 0.188 | 0.035 | 0.089 | 0.779 | 0.064 | 1.15 |
| Q EMA, all | 0.711 | 0.171 | 0.540 | 0.289 | 0.050 | 0.192 | 0.705 | 0.273 | 0.82 |
| Recorded, stationary | 0.970 | 0.888 | 0.082 | 0.030 | 0.007 | 0.037 | 0.941 | 0.018 | 3.26 |
| Q EMA, stationary | 0.933 | 0.411 | 0.522 | 0.067 | 0.016 | 0.162 | 0.883 | 0.133 | 2.55 |
| Recorded, walking | 0.766 | 0.573 | 0.193 | 0.234 | 0.049 | 0.075 | 0.740 | 0.064 | 1.09 |
| Q EMA, walking | 0.691 | 0.197 | 0.494 | 0.309 | 0.059 | 0.192 | 0.714 | 0.219 | 0.90 |

On the full paired panel, Q EMA minus recorded at 20 mm gives near-plane coverage `−0.074 [−0.104, −0.043]` and near-plane horizontal speed `+0.206 [+0.174, +0.236] m/s` (95% source-motion-cluster bootstrap intervals; 254 valid motions / 192 clusters for speed). On the B6-screened fixed-plane candidate subset (`n=231`, 172 source clusters), speed difference is `+0.215 [+0.186, +0.245] m/s`. In the screened stationary subset (`n=24`, 23 clusters), the difference is `+0.115 [+0.075, +0.167] m/s`. The screened stationary near-plane intervals average 4.56 s for Q EMA and 5.12 s for recorded motion, so the generated horizontal motion remains high during long proximity episodes. This is descriptive evidence that sliding persists near the plane and in teacher-confident grounded periods; it is not a causal test or proof of mechanical load.

For Q EMA, the screened whole-panel PAD clearance quantiles are approximately `−19, −8, +8, +57, +340 mm` at the 5th, 25th, 50th, 75th and 95th percentiles across all frames. The distribution includes swing and air; it is not a contact-only residual. The B6-grounded-weighted absolute clearance averages about 19.8 mm in the screened subset, compared with 10.9 mm for recorded motion. This differs from the endpoint reconstruction result because generated B6 paths/geometry are inferred independently and the endpoint result uses reference-aligned sticking episodes. B6-active geometry remains a proxy, especially with regional foot-geometry uncertainty.

At the 5–60 mm proximity thresholds, recorded coverage spans 0.368–0.886 and Q EMA spans 0.333–0.842. Q EMA's median horizontal speed among points inside the band stays around `0.26–0.31 m/s`; the recorded value stays around `0.06–0.07 m/s`. The joint continuous clearance/speed histograms are saved in the compressed result and the figure. This threshold sensitivity makes the high generated near-plane speed finding independent of one chosen binary cutoff.

The 8-draw B6 posterior is not especially uncertain about the grounded/airborne decision in the stationary examples: Q EMA binary entropy is 0.016 nats, and its conditional stick/slide entropy is 0.162 nats. In walking the corresponding values are 0.059 and 0.192 nats. The large shift is in posterior mass from sticking to sliding, not mass split between ground and air. Phase 8D and 9 also show fragmented sticking episodes, while sustained sticking coverage is very low. This rejects contact-state ambiguity as the primary explanation of walking/stationary slipping on this panel; it does not rule out geometric normal errors contributing to other activities.

### Floor and geometry screen

The continuous analysis keeps every motion's vertical coordinate unchanged and holds the canonical plane at `y=0`. Recorded references have 25 motions with more than 5% B6 contact posterior mass at support levels at least 50 mm from zero. Those motion IDs and categories are in `contact_regime_results.json.gz`; they are flagged from the fixed-plane candidate subset rather than silently normalized away. This B6-derived screen is not external stair annotation, so the 231 remaining items are **screened candidates**, not certified single-plane ground truth. The full panel and per-motion values remain available for sensitivity checks. Regional clearances are computed for heel/PAD/TOE_TIP using the same B6 geometric posterior-mean geometry convention; support-point penetration fractions are proxy quantities, not mesh collision measurements.

Flagged reference motion IDs (category; noncanonical contact-mass fraction): `M013763` (walking; .622), `M007960` (running; .215), `M000626` (deliberate foot lift; .084), `M010711` (jumping; .132), `M006109` (walking; .536), `M010082` (walking; .474), `008039` (other; .600), `M005041` (deliberate foot lift; .831), `014030` (jumping; .298), `M000516` (other; .350), `M005742` (deliberate foot lift; .143), `012296` (walking; .571), `010711` (running; .193), `003649` (walking; 1.000), `000626` (deliberate foot lift; .170), `004287` (walking; .152), `M007535` (running; .793), `000751` (walking; .142), `000605` (walking; .759), `M007189` (jumping; .570), `M009535` (walking; .384), `M004133` (deliberate foot lift; .738), `008973` (walking; .779), `M004616` (walking; .537), and `007960` (running; .214).

### Phase A–B conclusion and training gate

The strong version of the hypothesis—generated feet fail mainly because grounded versus airborne is ambiguous—is **not supported and is falsified for walking/stationary behavior in this panel**. Generated feet often receive high grounded posterior probability while receiving much more sliding than sticking probability, and near-plane horizontal movement remains high even on long stationary episodes. There are also vertical-clearance differences in generated motion, but endpoint reconstruction under matched partial clean context stays close to the recorded/AE floor under the available fixed-zero metric, and the reference-specific support plane target has not been validated.

Therefore, a Phase C likelihood calibration and Phase D normal-gradient preflight are **not justified yet**: the proposed `h*_{k,t}` values and active normal masks need a verified single-plane training subset and explicit geometry-error model first. Launching B/C/N/NV training now would confound a poorly established normal target with the known endpoint-to-generation gap. The requested 500-update pilot was not started. This is a falsifiable stop decision: if a corrected reference-level endpoint diagnostic shows material normal reconstruction error above the AE/geometry floor on a single-plane subset, resume with the fixed-reference likelihood and gradient preflight. Otherwise, investigate why endpoint reconstruction gains fail to transfer to free generation and why B6 assigns sliding on geometrically near-plane trajectories.

#### New artifacts

- Script: `experiments/from_scratch/scripts/run_contact_regime_diagnostic.py`
- Summary (including screened subset, paired confidence intervals and per-source distributions): `experiments/from_scratch/diagnostics/contact_regime/contact_regime_summary.json`
- Full per-motion data and joint histograms: `experiments/from_scratch/diagnostics/contact_regime/contact_regime_results.json.gz`
- Clearance–horizontal-speed figure: `experiments/from_scratch/diagnostics/contact_regime/clearance_horizontal_speed_joint.png`
- Context sensitivity script/results: `experiments/from_scratch/scripts/run_endpoint_context_sensitivity.py` and `experiments/from_scratch/diagnostics/phase10a_validation/endpoint_context_sensitivity.json`
- Representative synchronized trace plots, per-frame trace JSON and native Q EMA skeleton animations for walking and stationary examples: `experiments/from_scratch/diagnostics/contact_regime/representatives/` (produced with each generation’s own B6 posterior; no transferred reference mask).

Phase A also generated synchronized per-source clearance, PAD displacement, B6 grounded/sliding posterior and MAP-state trace plots, plus two Q EMA animations. Recorded and generated traces share a time axis only for visual comparison; generated clips are not phase-aligned to the recording. The animations display each frame’s B6 MAP contact state alongside world-space skeleton and clearance traces.

## Proposed falsifiable sequence

1. Reuse the saved 256-panel native generations (recorded, AE, A/B/C, P/Q, raw/EMA where present). On fixed single-plane references, compute continuous signed clearance, vertical/horizontal velocity, and their joint distributions for heel, PAD and TOE_TIP. Report threshold-sensitivity curves, duration and transition/fragmentation measures, and separately report B6 marginal grounded, stick, slide and air posteriors/entropies. Keep stair/elevated-support sequences excluded from single-plane estimates and list them explicitly.
2. Pair each reference episode with the same episode and region in recorded, AE, and endpoint reconstruction. Add the controlled corrupted-context endpoint condition if its saved inputs/checkpoints permit. Compare normal residuals against the recorded and AE floors. Reference masks are never applied to temporally unrelated generated samples.
3. If endpoint normal residual exceeds the AE/geometry floor and is material, calibrate `sigma_perp²` using training motions only. Use a Gaussian only if the clean-reference residual distribution supports it; otherwise compare a robust/heavy-tailed candidate. The fixed clean-reference contact mask is stick **or slide** for the normal term; tangential velocity remains restricted to stick. Select the active heel/PAD/toe-tip region from the coherent path and level so heel-to-toe transitions are respected. Do not supervise airborne frames or infer targets from model predictions.
4. Add the normal likelihood only to endpoint `L0`. Compare B/C/N/NV on one shared forward graph with identical model, AE/B6, endpoint timesteps, Monte Carlo weights, masks, noise, geometry and paths. Report total/root/local/latent gradients, VLB alignment, physics-gradient alignment, duration/region concentration, actual optimizer deltas and matched virtual-update physical outcomes. A stop criterion is any material root-gradient amplification, motion suppression, or worse normal/tangential/reconstruction behavior.
5. A 500-update B/C/N/NV pilot is justified only if steps 1–4 establish both a material reconstruction error above the AE floor and a well-scaled normal gradient. Reuse existing C only if checkpoint/optimizer/data-order/RNG equivalence is exact. If the endpoint normal residual is already near the AE floor and no substantial context-corruption gap is found, reject endpoint normal supervision as the next intervention and investigate the reconstruction-to-generation gap instead.

### Candidate likelihood definition (not implemented or trained)

For each clean-reference B6 episode `k` on side `s`, let `R_k` be its valid frames, `q_k` its coherent active region (HEEL, PAD, or TOE_TIP), and `h*_{k,t}` a fixed clean-reference support-plane height. For both reference sticking and sliding states:

`L_perp = sum_(s,k,t in R_k) [ (p_hat_(s,q_k,t)^y - h*_(k,t))^2 / (2 sigma_perp^2) + 0.5 log(2 pi sigma_perp^2) ]`.

The mask, region, geometry draw, and height target are detached clean-reference quantities. The term is absent in air and padding. Add it only to the `t=0` reconstruction term and multiply by the same endpoint Monte Carlo weight used by existing physical terms. For the joint NV condition, use the existing tangential velocity likelihood on sticking episodes only; never apply it to reference sliding. Do not add a nonpenetration term outside contact until the primary normal-contact comparison is complete. This auxiliary term can be described as an endpoint physical likelihood contribution; it is not a complete joint ELBO without a derivation of the combined generative model and normalization.

## Operational record

- The four host RTX A6000s are present. The project environment `/home/sogang/mnt/db_2/anaconda3/envs/MARDM` uses Python 3.10 and PyTorch 2.2.0; outside the restricted shell, `torch.cuda.is_available()` is true and reports four devices.
- GPU 1 and GPU 3 were occupied by VLLM processes at the initial host check. GPU 2 had 17 MiB reported use; GPU 0 had display processes. No training process was started and no existing checkpoint/artifact was changed by training.
- The initial sandboxed `nvidia-smi` and CUDA checks failed because the sandbox hid device nodes. Those failures do not indicate absent host GPUs.
- This audit is based on present local worktrees, saved reports and artifacts. It is not evidence that inaccessible remote/private storage contains no additional undocumented experiment. See source-reconciliation and server-reconciliation reports for historical recovery boundaries.

## Source artifacts reviewed

- `phase8a_anchor_audit.md`, `phase8b_statistical_anchor.md`, `phase8c_duration_velocity.md`, and `diagnostics/phase8d_trajectories/phase8d_trajectory_analysis.md`
- `diagnostics/phase9_pilot/phase9_sustained_sticking_report.md`, Phase 9 per-motion/summary JSON, and raw/EMA P/Q generations
- `diagnostics/phase10a_validation/phase10a_validation_results.json` and its SHA-256 panel manifest
- `diagnostics/phase10b_ground_projection/phase10b_report.md` and `diagnostics/phase10c_ik_flattening/phase10c_report.md`
- `PHYSMARD_SENSOR_INFORMED_GENERATION_MVP.md`, contact-CVAE source/tests, timeline, recovery and server-reconciliation reports


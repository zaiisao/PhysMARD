# Executive summary

Campaign training through +1,000 is complete for A and B from the same P0 raw state with matched inherited AdamW moments and the P0 EMA shadow. C was stopped after approximately +520 updates under the specified denominator-exploitation criterion. Native generation evaluation of the +1000 checkpoints is now the decision gate for any further continuation.

The preflight selected sampled estimator K=3. Its fixed-input native DDPM reverse-chain output matched the repository sampler exactly. Reversible updates restored raw parameters, EMA parameters, optimizer moments, and RNG exactly. On the small paired validation subset, B and C changed completed MAR=2 coordination measurements only slightly relative to the native update, without obvious root or relative-energy inflation. These observations are implementation gates, not evidence of generalizable physical improvement.

Preflight calibration set the auxiliary gradient-norm ratio to 10%. Coefficients were 0.131889 for B and 6.316054 for C. The actual incremental AdamW update norms were 0.00795 for B and 0.00736 for C, versus a native update norm of 0.13698. K=3 and K=5 were effectively tied in the bounded screen, so K=3 was selected for lower cost.

The two-pass sampled objective differentiates only through the last three inner DDPM transitions and the second MAR pass. It is an approximation, and generation evaluation will determine whether this training signal transfers to native MAR sampling.

The first sampled-training trace showed a sustained rise in root and relative sticking-component energies, accompanied by an unstable total gradient norm. C's last valid saved checkpoint is +300. Its later unsaved updates were not retained. A/B have completed +1,000. Paired generation screens at the +0/+100 checkpoints are available, with +1000 evaluation in progress.

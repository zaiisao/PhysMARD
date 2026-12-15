# Executive summary

Two defects were identified in the first auxiliary-training implementation. Decoded AE outputs were already denormalized, then denormalized a second time for physical scoring. The sampled-gradient helper also passed positional arguments so the requested K was ignored and only one reverse step retained gradients.

Both issues are corrected. Regression tests pass for canonical physical-coordinate parity, matching predicted/reference components, exactly K gradient-enabled reverse steps with different K=3 and K=5 graphs, and unchanged sampler forward output. The bounded GPU preflight passed fixed-input sampler parity (`max_abs=0`), exact reversible restoration of parameters/optimizer/EMA/RNG, and recalibrated the 10% auxiliary/native gradient target to B=0.0039351326 and C(K=3)=0.0472660179. K=5 calibration was 0.0422534272. K=3 remains the selected lower-cost estimator.

The earlier B/C runs and checkpoints are preserved, but their physical scores, auxiliary coefficients, and C gradient-depth claims are invalidated by these defects. They will not be used as corrected results. Native control A does not use either affected auxiliary path and remains valid for reuse. Corrected B and C are to restart from the original P0 checkpoint with the same inherited optimizer initialization and matched data/random streams. Actual native and auxiliary gradient norms, weighted ratio, and cosine are now measured every 100 updates during training without changing the combined update.

Corrected preflight outputs are in `results/preflight_corrected/`. They supersede the prior coefficient calibration. No physical efficacy conclusion is drawn from this bounded preflight.

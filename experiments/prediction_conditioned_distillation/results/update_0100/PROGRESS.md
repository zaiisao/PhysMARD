# +100 update interim result

The calibrated C auxiliary coefficient is `0.291686683340165`. On one
training-split calibration batch, the unweighted C auxiliary/native gradient
norm ratio was `0.1714`; the weighted ratio was `0.0500`. Two of two targets
were feasible in that calibration batch. The same coefficient is used for B
and C.

| Arm | Validation raw recovery, mean (n=8) | Validation EMA recovery, mean (n=8) | Training-source raw recovery, n=1 | Cumulative trainable parameter displacement |
|---|---:|---:|---:|---:|
| A | -0.4169 | -0.0482 | -0.1001 | 1.1872 |
| B | -0.3834 | -0.0448 | -0.0930 | 1.1834 |
| C | -0.3782 | -0.0438 | -0.0872 | 1.1827 |

Recovery is `1 - squared error to the corrected teacher / squared corrected
target displacement`. A negative value means the trained prediction is farther
from the corrected target than the frozen initial prediction. All eight
validation motions have negative recovery in every arm. The early relative
paired contrasts (bootstrap over the eight motion IDs) are B−A `+0.0335`
`[+0.0115,+0.0609]`, C−A `+0.0387` `[+0.0185,+0.0631]`, and C−B `+0.0052`
`[+0.0007,+0.0098]`. These small-panel intervals are descriptive. They do not
show positive correction recovery, physical improvement, or generalization.

Native losses and training batches are closely matched across arms. The
validation motion panel is fixed from `val.txt`; source checks use `train.txt`.
No test partition was accessed. The early result is not a stopping decision.

The first runtime attempt exposed a latent-layout mismatch in the new driver,
then a CPU/GPU contact-state conversion mismatch in the existing oracle call.
Both were corrected before successful calibration/training. A later rare
empty-mask exception triggered after +100; A and C resumed from their saved
+100 checkpoints with a bounded fresh-mask retry for nonempty sequences. B's
initial process is being allowed to reach its saved milestone before applying
the same resume path if needed. The mismatch and retry are implementation
notes, not experimental outcomes.

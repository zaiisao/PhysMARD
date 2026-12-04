# Original packaged teacher staircase replay

Two inference-only replays on original S3 HumanML3D motions using the original packaged teacher and current unrestricted B6. The first uses the previously archived one-geometry draw; the second averages eight sequence-level posterior geometry draws. Both preserve the recorded motion without smoothing or snapping.

Videos show the skeleton, ankle/toe landmarks, inferred plantar support points, contact state, and all inferred support floors. Frames are fixed-camera at 20 fps.

The eight-draw posterior finds the same candidate floors in every draw; mean support-point coordinate SD across draws is approximately 1.3 mm (maximum about 3.2 mm). For 005285 and 009035, ankle/toe motion remains about 16–22 mm per frame, with 17/22 (005285) and 22/22 (009035) contact-region switches and zero support-level switches. The earlier one-draw replay had 15 and 22 region switches, respectively. This is consistent with recorded foot trajectories plus region switching contributing more to visible jitter than geometry sampling.

See the included JSON files for all metrics.

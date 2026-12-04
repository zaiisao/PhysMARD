# Blinded PhysMARD motion review

Open `clip_01.mp4` through `clip_16.mp4` in order. Each is a synchronized six-panel comparison: the recorded validation reference is labeled; five generated motions have clip-specific anonymous labels. The same label can refer to a different model in another clip. Keep `ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv` closed until scoring is complete.

The 16 examples were chosen from the frozen validation manifest using caption/category rules before inspecting generated motions or model metrics. Each video uses the saved motions, a fixed world camera and scale, a visible Y=0 floor grid, and synchronized 20 fps playback. No motion was smoothed, snapped, repositioned, or corrected. Red markers show ankle/toe joints to make foot motion easier to see.

Use `review_sheet.csv` to rate each anonymous generated candidate from 1 (poor) to 5 (excellent) for caption correctness, naturalness, foot-contact stability, legitimate foot lift, and overall preference. Use the comment field for brief qualitative notes. The reference is shown for comparison and is not an anonymous candidate.

This is a small development-only human review, not a test-set evaluation.

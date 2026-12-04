# PhysMARD blinded orthographic motion review

This focused rerender contains six existing examples: two walking, two running, and two jumping motions. Each example has four fixed axis-aligned orthographic views (side, front, top-down, and lower-leg side close-up), each at normal and half speed. Each video shows six synchronized panels: the recorded reference plus five anonymous generated candidates. The skeletons occupy separate panels instead of being drawn on top of one another. Every panel uses identical fixed world-coordinate limits and scale; no model is shifted for display.

Normal files use 20 fps. Half-speed files retain all source frames, double timestamps, and add no interpolated motion; they play at 10 fps nominal and approximately twice the duration. The original candidate labels and separate answer-key mapping are preserved unchanged.

HumanML3D is Y-up. Views are direct world-coordinate projections, not 3D camera rotations: side is X/Y looking along Z; front is Z/Y looking along X; top is X/Z looking along Y. Ground is Y=0. The grid and camera bounds are stationary in world coordinates. The close-up uses fixed limits that contain the complete foot trajectory across all six motions rather than following a foot.

Circle points indicate recovered ankle/toe skeleton joints. Square, diamond, and triangle markers indicate inferred heel, forefoot-pad, and toe-tip support landmarks from the saved per-side SMPL population-mean geometry applied to the ankle-to-toe frame. These are inferred proxies, not observed mesh vertices or new teacher predictions. Teal and orange distinguish left and right foot landmarks. No motion was changed, regenerated, smoothed, snapped, repositioned, or evaluated.

Use `review_sheet.csv` to rate the five generated candidates. Keep `ANSWER_KEY_DO_NOT_OPEN_UNTIL_REVIEW_COMPLETE.csv` closed until scoring is complete.

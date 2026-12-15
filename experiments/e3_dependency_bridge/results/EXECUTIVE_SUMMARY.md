# Executive summary — E3 dependency bridge

## Bottom line

Arm B's lower near-floor foot speed than Arm A persists when token dependencies are destroyed by block shuffling. The size of that advantage does not reliably shrink with shuffling. This gives little support to cross-token dependency restoration as the mechanism behind B's measured near-floor-speed advantage.

That advantage is metric-specific. At MAR=18, B's intact-plan B6 sticking-speed, root–foot cancellation, and B6 sticking-probability contrasts versus A have confidence intervals that include zero. The robust intact MAR=18 signal is lower near-floor foot speed, with no resolved change in root travel, swing speed, or CLIP alignment. At MAR=1, B also has lower B6 support-speed proxy, but root travel and swing speed are lower, so movement suppression remains a plausible contributor.

## Selected results

- **MAR=18 near-floor speed, B minus A.** Intact is −0.00422 m/s [−0.00769, −0.00070]. After block sizes 1, 2, 4, and 8, the differences remain −0.00452, −0.00520, −0.00456, and −0.00447 m/s, with all four caption-bootstrap intervals below zero.
- **MAR=18 B6 sticking-speed proxy.** Intact is −0.00063 m/s [−0.00184, +0.00067], unresolved. Shuffling does not erase it. Block 2 yields −0.00800 m/s [−0.01186, −0.00423], and blocks 4 and 8 yield smaller negative differences with intervals below zero. The block-2 interaction relative to intact is −0.00737 m/s [−0.01097, −0.00371], meaning the measured B-vs-A difference becomes more favorable after that dependency destruction.
- **MAR=1.** B's near-floor-speed contrast remains around −0.0055 to −0.0059 m/s across the original and all shuffled conditions. Its B6 sticking-speed proxy contrast is −0.00530 m/s intact and remains negative under every block size, although larger-block intervals widen. Root travel falls by 0.0376 m and swing-foot speed by 0.00542 m/s versus A, consistent with a possible movement-suppression contribution.
- **Token-boundary localization.** The script defines phase 0 as transitions whose destination frame is a multiple of four. The MAR=18 B-vs-A sticking-speed advantage is not concentrated there. Under block-1 and block-2 shuffling, the clearest phase-specific differences and difference-in-differences occur in phases 2 and 3. Phase 0 intervals include zero. Phase 0 is a nominal token boundary and does not establish the decoder's actual receptive-field boundary.
- **Sticking probability and cancellation.** At intact MAR=18, B-minus-A is +0.00116 for B6 sticking probability and +0.00215 for cancellation efficiency, but both intervals include zero. Under block-2 shuffling both are positive with intervals above zero, yet the corresponding interactions versus intact are unresolved. Their co-improvement is not consistent enough to claim that probability and coordination improve together.
- **Quality guardrails.** CLIP alignment differences include zero. At MAR=18, root travel and swing-foot speed differences also include zero. At MAR=1, both movement measures decrease for B, so lower near-floor speed should not be read as pure coordination improvement.

Intervals are caption-cluster bootstrap intervals over 16 captions and two generation seeds. They do not measure uncertainty across independently trained checkpoints. Full per-motion records and every paired contrast are included with the results.

## Conclusion

The experiment does not show that E3 B's physical advantage depends on intact cross-token dependencies. Near-floor-speed differences survive dependency destruction, while specific B6 metrics vary by shuffle block and MAR regime. There is no clear boundary-localized benefit and no stable joint improvement in sticking probability and cancellation. These results do not establish a dependency-based research direction or justify interpreting lower foot speed alone as better physical coordination.

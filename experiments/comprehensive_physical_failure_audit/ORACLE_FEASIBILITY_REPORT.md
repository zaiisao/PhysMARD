# Contact-aware oracle correction feasibility

## Candidate and closest prior work

The candidate is a fixed-intent horizontal support-point correction. It uses the selected anatomical support point from saved geometry `g` and state path `s`, applies constraints only to persistent transitions with the same support landmark, minimizes a smooth minimum-change correction through non-sticking phases, and uses exact two-link inverse kinematics. It does not reassign states, freeze whole-foot landmarks, or penalize slide/air velocity toward zero. Closest historical approaches are registry entries N05, N09, N17, N19, N22, and N23.

## Feasibility by domain

- **Synthetic known-state motions:** flat stance, heel lift, forefoot pivot, toe pivot, and toe-transition push-off keep the intended support point stationary to ≤1e-7 m/s while non-support landmarks move. Added local slip is repaired without changing root/unrelated joints or bone lengths. This checks semantics and the solver on designed examples.
- **Recorded GT / AE:** with fixed inherited P3 draws on 31 validation sources, support speed moves 0.02427→0.00019 m/s for GT, 0.03391→0.00082 after AE round-trip, and 0.03651→0.00029 under local 3 cm slip corruption. This is oracle feasibility under inferred geometry/state, not true-contact validation.
- **Existing generated motions in coordinate space:** the smooth QP reduces fixed-path speed by 52.4% on 23 source clusters. Root, unrelated joints, and bones are held fixed by construction. Free-phase changes and correction-velocity outliers show the cost of temporal continuity.
- **Frozen AE latent:** on the full saved 32-motion × 2-seed × 5-plan panel, a decoded latent interpolation satisfies root/noncontact RMS ≤5 mm and max bone change ≤10 mm. The original selected interpolation reduced support speed by 27.3% on average, but 83 were no-op and 55 were unchanged or worse.
- **Accept-or-fallback policy replay:** accepting only feasible nonzero corrections with at least 5% fixed-path support-speed reduction retains 216/320 outputs and falls back on 104. Across 32 source clusters, policy support-speed delta is −0.0938 m/s (95% CI −0.1236 to −0.0666); policy reduction fraction is 27.1% (18.6–36.1%). This speed criterion is used for acceptance and is not independent validation. Guardrail deltas are smaller: root travel +0.55 mm (0.14–0.96), swing speed +0.0152 m/s (0.0075–0.0234), pose amplitude −0.00063 m (−0.00084 to −0.00044), penetration-depth change −0.012 mm (−0.032 to +0.005), CLIP −0.00013 (−0.00213 to +0.00212), matching distance −0.0023 (−0.0158 to +0.0130).

## Limitations and decision

The prescribed `g,s` on generated outputs are condition records, not oracle annotations. The fallback replay uses the support measure itself to accept candidates and is a reanalysis of the same 32-source panel. It does not validate generalization to new motions or prove human-perceived quality. Direct-space feasibility and partial AE-latent feasibility are supported. The denoiser update gate failed, and no corrected model was generated. Therefore, preserve this as a guarded inference-time candidate for posterior-conditioned outputs only; do not call it a learned PhysMARD solution or start persistent training from the current teacher.

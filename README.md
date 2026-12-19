# NIPS-2027


Can a classifier predict when one more look will repair a mistake? A frozen student classifies a low-resolution preview. An observer chooses whether to accept the answer or reveal one of four high-resolution quadrants.

- [Confidence diagnostics and spatial observers](research/answer_uncertainty/diagnostic_spatial_spec.md) and [runbook for both stages](research/answer_uncertainty/DIAGNOSTIC_SPATIAL_L40.md). Stage A checks whether predicted repairability adds information beyond confidence. Stage B tests whether local preview features help choose a quadrant.
- [Previous resolvability results](research/answer_uncertainty/resolvable_results/report.md). The matched comparison favored explicit repairability on average, but the intervals accounting for both seeds and images included zero.
- [Resolvable uncertainty protocol](research/answer_uncertainty/resolvable_uncertainty_spec.md) and [two-L40 launch guide](research/answer_uncertainty/RESOLVABLE_L40.md). Automobile vs Truck is the primary task. Cat vs Dog tests the pattern that motivated the study.
- [Previous Cat vs Dog report](research/answer_uncertainty/minimal_doubt_results/report.md) and [Minimal Doubt Observer protocol](research/answer_uncertainty/minimal_doubt_observer_spec.md). The first study did not establish a utility advantage over a certainty threshold. The resolvability study separates available repairs, missed repairs and damage.

# Stage A diagnostics

The repairability outcome is whether at least one of the four reveals corrects a wrong preview. Rankings and probability metrics use wrong test previews and are averaged across seeds. Average precision uses one threshold per tied group. ECE uses ten equal-width bins.

Each score is calibrated by a one-feature logistic fit on wrong validation previews. The constant is their repairability prevalence. The margin-only control fits a quadratic in absolute margin. The confidence model uses absolute logit margin, standalone certainty, recovery preview certainty, minimal preview certainty, and their squares. The augmented model adds r and its square. All logistic fits standardize features on their fit subset and use ridge strength 1 on summed negative log-likelihood with a free intercept.

The primary comparison is Automobile vs Truck conditional Brier improvement from adding r. The crossed bootstrap resamples seeds and shared test image IDs, including correct previews, and recomputes each seed's mean among sampled wrong previews. Draws missing errors in a sampled seed are omitted. The instability and localization analyses are exploratory.

## cat_dog

| Score | AUROC | Average precision | Calibrated Brier | Calibrated ECE |
|---|---:|---:|---:|---:|
| r | 0.87263 | 0.77870 | 0.14001 | 0.04688 |
| softmax_doubt | 0.86740 | 0.79227 | 0.14226 | 0.05342 |
| entropy | 0.86740 | 0.79227 | 0.14971 | 0.07771 |
| negative_margin | 0.86740 | 0.79227 | 0.14460 | 0.05993 |
| certainty_doubt | 0.82682 | 0.69124 | 0.16262 | 0.05857 |
| recovery_doubt | 0.84126 | 0.72525 | 0.15591 | 0.05757 |
| minimal_doubt | 0.82717 | 0.69283 | 0.16277 | 0.05695 |
| direct_max | 0.87129 | 0.77797 | 0.14058 | 0.04683 |
| direct_mean | 0.87352 | 0.78541 | 0.13924 | 0.04818 |

| Probability | Brier | ECE |
|---|---:|---:|
| raw_r | 0.15336 | 0.09891 |
| constant | 0.23423 | 0.03725 |
| margin_quadratic | 0.14402 | 0.06022 |
| confidence_only | 0.14018 | 0.05580 |
| confidence_plus_r | 0.13619 | 0.04875 |

Mean repairability prevalence 0.39331 on wrong validation previews and 0.37039 on wrong test previews.
Mean paired conditional Brier improvement +0.00400.
Paired t 95% interval [+0.00214, +0.00585].
Crossed bootstrap 95% interval [+0.00143, +0.00713] from 2000/2000 draws.

Any-flip rate across test previews 0.19115. AUROC of r for an eventual flip 0.92138 on correct previews and 0.87263 on wrong previews.

## auto_truck

| Score | AUROC | Average precision | Calibrated Brier | Calibrated ECE |
|---|---:|---:|---:|---:|
| r | 0.84089 | 0.80304 | 0.16048 | 0.06182 |
| softmax_doubt | 0.87891 | 0.86905 | 0.14431 | 0.06662 |
| entropy | 0.87891 | 0.86905 | 0.14375 | 0.05826 |
| negative_margin | 0.87891 | 0.86905 | 0.14439 | 0.05756 |
| certainty_doubt | 0.79203 | 0.74511 | 0.18293 | 0.07071 |
| recovery_doubt | 0.80235 | 0.75633 | 0.17935 | 0.06776 |
| minimal_doubt | 0.78770 | 0.73862 | 0.18417 | 0.06978 |
| direct_max | 0.85943 | 0.83481 | 0.15248 | 0.05755 |
| direct_mean | 0.86271 | 0.84422 | 0.15129 | 0.05947 |

| Probability | Brier | ECE |
|---|---:|---:|
| raw_r | 0.16827 | 0.09052 |
| constant | 0.25114 | 0.04273 |
| margin_quadratic | 0.14527 | 0.06214 |
| confidence_only | 0.14549 | 0.06305 |
| confidence_plus_r | 0.14597 | 0.06262 |

Mean repairability prevalence 0.52917 on wrong validation previews and 0.49790 on wrong test previews.
Mean paired conditional Brier improvement -0.00048.
Paired t 95% interval [-0.00134, +0.00037].
Crossed bootstrap 95% interval [-0.00244, +0.00142] from 2000/2000 draws.
The primary diagnostic did not establish an incremental benefit of r.

Any-flip rate across test previews 0.15060. AUROC of r for an eventual flip 0.91823 on correct previews and 0.84089 on wrong previews.


## Forced localization

Capture measures success among wrong previews for which at least one quadrant works. Uniform choice succeeds with probability K/4 when K reveals work. Fixed and fixed_repair maximize validation accuracy and repairs respectively. All figures use one reveal per image. Repair and damage rates use every image in the group.

### Cat Vs Dog

| Group | Policy | Accuracy | Repair | Damage | Capture |
|---|---|---:|---:|---:|---:|
| All (2000) | random | 0.7245 | 0.0466 | 0.0298 | 0.4296 |
| All (2000) | fixed | 0.7326 | 0.0570 | 0.0322 | 0.5254 |
| All (2000) | fixed_repair | 0.7326 | 0.0570 | 0.0322 | 0.5254 |
| All (2000) | factored | 0.7352 | 0.0570 | 0.0295 | 0.5261 |
| H=0 (1153) | random | 0.7598 | 0.0470 | 0.0265 | 0.4357 |
| H=0 (1153) | fixed | 0.7704 | 0.0590 | 0.0278 | 0.5460 |
| H=0 (1153) | fixed_repair | 0.7704 | 0.0590 | 0.0278 | 0.5460 |
| H=0 (1153) | factored | 0.7713 | 0.0585 | 0.0265 | 0.5442 |
| 0<H<0.5 (617) | random | 0.6979 | 0.0481 | 0.0339 | 0.4320 |
| 0<H<0.5 (617) | fixed | 0.7042 | 0.0574 | 0.0368 | 0.5161 |
| 0<H<0.5 (617) | fixed_repair | 0.7042 | 0.0574 | 0.0368 | 0.5161 |
| 0<H<0.5 (617) | factored | 0.7120 | 0.0598 | 0.0314 | 0.5381 |
| H≥0.5 (sparse) (227) | random | 0.6153 | 0.0410 | 0.0358 | 0.3953 |
| H≥0.5 (sparse) (227) | fixed | 0.6150 | 0.0471 | 0.0423 | 0.4557 |
| H≥0.5 (sparse) (227) | fixed_repair | 0.6150 | 0.0471 | 0.0423 | 0.4557 |
| H≥0.5 (sparse) (227) | factored | 0.6128 | 0.0427 | 0.0401 | 0.4133 |

Paired differences for factored minus each comparator. Crossed intervals resample seeds and common image IDs. Capture denominators are recomputed for each sampled seed. Sparse intervals may be unavailable.

| Group | Comparator | Accuracy Δ | Crossed 95% | Capture Δ | Crossed 95% |
|---|---|---:|---|---:|---|
| All | random | 0.0107 | [0.0062, 0.0152] | 0.0965 | [0.0642, 0.1292] |
| All | fixed | 0.0027 | [-0.0030, 0.0081] | 0.0007 | [-0.0353, 0.0356] |
| All | fixed_repair | 0.0027 | [-0.0030, 0.0081] | 0.0007 | [-0.0353, 0.0356] |
| H=0 | random | 0.0115 | [0.0054, 0.0175] | 0.1085 | [0.0693, 0.1515] |
| H=0 | fixed | 0.0009 | [-0.0071, 0.0082] | -0.0018 | [-0.0561, 0.0499] |
| H=0 | fixed_repair | 0.0009 | [-0.0071, 0.0082] | -0.0018 | [-0.0561, 0.0499] |
| 0<H<0.5 | random | 0.0141 | [0.0056, 0.0233] | 0.1061 | [0.0497, 0.1605] |
| 0<H<0.5 | fixed | 0.0078 | [-0.0026, 0.0185] | 0.0221 | [-0.0409, 0.0910] |
| 0<H<0.5 | fixed_repair | 0.0078 | [-0.0026, 0.0185] | 0.0221 | [-0.0409, 0.0910] |
| H≥0.5 | random | -0.0025 | [-0.0170, 0.0117] | 0.0180 | [-0.0811, 0.1109] |
| H≥0.5 | fixed | -0.0022 | [-0.0163, 0.0132] | -0.0424 | [-0.1341, 0.0533] |
| H≥0.5 | fixed_repair | -0.0022 | [-0.0163, 0.0132] | -0.0424 | [-0.1341, 0.0533] |

### Auto Vs Truck

| Group | Policy | Accuracy | Repair | Damage | Capture |
|---|---|---:|---:|---:|---:|
| All (2000) | random | 0.8457 | 0.0401 | 0.0224 | 0.4695 |
| All (2000) | fixed | 0.8491 | 0.0416 | 0.0205 | 0.4889 |
| All (2000) | fixed_repair | 0.8484 | 0.0415 | 0.0211 | 0.4881 |
| All (2000) | factored | 0.8507 | 0.0430 | 0.0204 | 0.5041 |

Paired differences for factored minus each comparator. Crossed intervals resample seeds and common image IDs. Capture denominators are recomputed for each sampled seed. Sparse intervals may be unavailable.

| Group | Comparator | Accuracy Δ | Crossed 95% | Capture Δ | Crossed 95% |
|---|---|---:|---|---:|---|
| All | random | 0.0050 | [0.0003, 0.0097] | 0.0346 | [0.0006, 0.0696] |
| All | fixed | 0.0015 | [-0.0036, 0.0064] | 0.0151 | [-0.0301, 0.0573] |
| All | fixed_repair | 0.0023 | [-0.0032, 0.0083] | 0.0160 | [-0.0310, 0.0655] |

![Forced localization](localization.png)


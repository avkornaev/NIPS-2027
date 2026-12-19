# Which errors can a single reveal repair?

On Automobile vs Truck, the factored model changed mean utility by +0.00227 against the matched direct repair model at price 0.01.
The primary test did not establish superiority. Equivalence remains untested.
The estimate reaches +0.002.
A gain above +0.002 remains unconfirmed.

Ten paired seeds share 2,000 test images per task. The crossed intervals independently resample seeds and image IDs 2,000 times with seed 41217. Both intervals condition on the training split and fitted validation decisions. All other comparisons are exploratory.

The factored model estimates whether any reveal can fix a wrong answer and which actions succeed conditional on that event. Both repair models use the same estimates of current correctness and damage. Utility subtracts the reveal price from final correctness when purchased.

![Matched budgets](budgets.png)

Budget curves rank a batch of previews at equal purchase counts. The right endpoint isolates localization. The same-selector control ranks by doubt and uses the factored quadrant choice.

![Conditional calibration](calibration.png)

Numbers beside points count erroneous previews across runs. Repeated images are correlated.

## Auto Vs Truck

Utility differences at 0.01 subtract each comparator from the factored model.

| Comparator | Difference | Seed t 95% | Crossed 95% |
|---|---:|---|---|
| direct | 0.0023 | [0.0004, 0.0042] | [-0.0012, 0.0058] |
| minimal | 0.0008 | [-0.0019, 0.0035] | [-0.0036, 0.0050] |
| recovery | 0.0002 | [-0.0018, 0.0022] | [-0.0033, 0.0035] |
| gain | 0.0007 | [-0.0017, 0.0031] | [-0.0032, 0.0046] |
| constant | 0.0052 | [0.0023, 0.0081] | [0.0018, 0.0086] |
| same_selector | 0.0000 | [-0.0020, 0.0020] | [-0.0026, 0.0027] |
| certainty | 0.0013 | [-0.0013, 0.0040] | [-0.0035, 0.0059] |

Paired differences against direct repair in seed order from 200 onward are -0.0030, 0.0007, 0.0023, 0.0038, 0.0013, 0.0064, 0.0019, 0.0025, 0.0011, 0.0057.

| Policy | Accuracy | Purchase | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.8492 | 0.4418 | 0.8447 | 0.0678 | 0.0390 | 0.0178 | 0.8489 |
| factored | 0.8512 | 0.4244 | 0.8470 | 0.0655 | 0.0398 | 0.0165 | 0.8506 |
| constant | 0.8480 | 0.6186 | 0.8418 | 0.0707 | 0.0328 | 0.0127 | 0.8498 |
| recovery | 0.8504 | 0.3593 | 0.8468 | 0.0657 | 0.0412 | 0.0187 | 0.8507 |
| minimal | 0.8510 | 0.4731 | 0.8462 | 0.0663 | 0.0429 | 0.0199 | 0.8508 |
| gain | 0.8501 | 0.3768 | 0.8463 | 0.0662 | 0.0428 | 0.0207 | 0.8500 |
| stop | 0.8280 | 0.0000 | 0.8280 | 0.0846 | 0.0000 | 0.0000 | 0.8491 |
| fixed | 0.8491 | 1.0000 | 0.8391 | 0.0734 | 0.0416 | 0.0205 | 0.8491 |
| certainty | 0.8491 | 0.3436 | 0.8457 | 0.0669 | 0.0391 | 0.0180 | 0.8491 |
| same_selector | 0.8494 | 0.2356 | 0.8470 | 0.0656 | 0.0361 | 0.0147 | 0.8506 |
| oracle | 0.9134 | 0.0854 | 0.9125 | 0.0000 | 0.0854 | 0.0000 | 0.9127 |

Among preview errors, conditional Brier was 0.1683 against 0.2511 for constant validation prevalence. AUROC was 0.8409 and ten-bin ECE was 0.0905. All-image opportunity Brier was 0.0605. The conditional probabilities summed to less than one on a fraction 0.2196 of previews.

Forced gain equals available repairs minus missed repairs and damage, each per image. Capture is conditional on an available repair. Purchase is optional at 0.01.

### Direct

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.1720 | 0.0854 | 0.0438 | 0.0207 | 0.0209 | 0.4979 | 0.4858 | 0.4418 |

### Factored

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.1720 | 0.0854 | 0.0424 | 0.0204 | 0.0227 | 0.4979 | 0.5041 | 0.4244 |

### Minimal

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.1720 | 0.0854 | 0.0415 | 0.0210 | 0.0229 | 0.4979 | 0.5153 | 0.4731 |

## Cat Vs Dog

Utility differences at 0.01 subtract each comparator from the factored model.

| Comparator | Difference | Seed t 95% | Crossed 95% |
|---|---:|---|---|
| direct | 0.0034 | [0.0007, 0.0060] | [-0.0008, 0.0075] |
| minimal | 0.0005 | [-0.0037, 0.0048] | [-0.0051, 0.0060] |
| recovery | -0.0019 | [-0.0047, 0.0009] | [-0.0063, 0.0023] |
| gain | -0.0009 | [-0.0046, 0.0029] | [-0.0060, 0.0037] |
| constant | 0.0132 | [0.0099, 0.0165] | [0.0083, 0.0178] |
| same_selector | 0.0010 | [-0.0026, 0.0046] | [-0.0037, 0.0057] |
| certainty | 0.0011 | [-0.0029, 0.0052] | [-0.0046, 0.0069] |

Paired differences against direct repair in seed order from 200 onward are 0.0027, 0.0001, 0.0026, -0.0029, 0.0035, 0.0011, 0.0053, 0.0103, 0.0074, 0.0037.

| Policy | Accuracy | Purchase | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.7278 | 0.5272 | 0.7226 | 0.0924 | 0.0439 | 0.0238 | 0.7309 |
| factored | 0.7311 | 0.5149 | 0.7260 | 0.0891 | 0.0440 | 0.0207 | 0.7352 |
| constant | 0.7207 | 0.7954 | 0.7127 | 0.1023 | 0.0238 | 0.0109 | 0.7333 |
| recovery | 0.7324 | 0.4573 | 0.7279 | 0.0871 | 0.0522 | 0.0275 | 0.7336 |
| minimal | 0.7318 | 0.6394 | 0.7254 | 0.0896 | 0.0525 | 0.0284 | 0.7319 |
| gain | 0.7317 | 0.4820 | 0.7268 | 0.0882 | 0.0542 | 0.0303 | 0.7326 |
| stop | 0.7078 | 0.0000 | 0.7078 | 0.1073 | 0.0000 | 0.0000 | 0.7326 |
| fixed | 0.7326 | 1.0000 | 0.7226 | 0.0924 | 0.0571 | 0.0322 | 0.7326 |
| certainty | 0.7290 | 0.4194 | 0.7248 | 0.0902 | 0.0478 | 0.0265 | 0.7326 |
| same_selector | 0.7285 | 0.3504 | 0.7250 | 0.0900 | 0.0407 | 0.0199 | 0.7352 |
| oracle | 0.8161 | 0.1083 | 0.8150 | 0.0000 | 0.1083 | 0.0000 | 0.8150 |

Among preview errors, conditional Brier was 0.1534 against 0.2342 for constant validation prevalence. AUROC was 0.8726 and ten-bin ECE was 0.0989. All-image opportunity Brier was 0.0790. The conditional probabilities summed to less than one on a fraction 0.1784 of previews.

Forced gain equals available repairs minus missed repairs and damage, each per image. Capture is conditional on an available repair. Purchase is optional at 0.01.

### Direct

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.2923 | 0.1083 | 0.0560 | 0.0292 | 0.0231 | 0.3704 | 0.4835 | 0.5272 |
| H=0 | 1153 | 0.2607 | 0.1075 | 0.0541 | 0.0256 | 0.0278 | 0.4119 | 0.4971 | 0.4943 |
| 0<H<0.5 | 617 | 0.3164 | 0.1118 | 0.0574 | 0.0332 | 0.0212 | 0.3528 | 0.4916 | 0.5713 |
| H≥0.5 | 227 | 0.3899 | 0.1044 | 0.0626 | 0.0370 | 0.0048 | 0.2678 | 0.4064 | 0.5740 |

### Factored

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.2923 | 0.1083 | 0.0513 | 0.0295 | 0.0275 | 0.3704 | 0.5261 | 0.5149 |
| H=0 | 1153 | 0.2607 | 0.1075 | 0.0490 | 0.0265 | 0.0320 | 0.4119 | 0.5442 | 0.4859 |
| 0<H<0.5 | 617 | 0.3164 | 0.1118 | 0.0520 | 0.0314 | 0.0284 | 0.3528 | 0.5381 | 0.5564 |
| H≥0.5 | 227 | 0.3899 | 0.1044 | 0.0617 | 0.0401 | 0.0026 | 0.2678 | 0.4133 | 0.5489 |

### Minimal

| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2000 | 0.2923 | 0.1083 | 0.0542 | 0.0300 | 0.0241 | 0.3704 | 0.4988 | 0.6394 |
| H=0 | 1153 | 0.2607 | 0.1075 | 0.0527 | 0.0272 | 0.0276 | 0.4119 | 0.5063 | 0.6136 |
| 0<H<0.5 | 617 | 0.3164 | 0.1118 | 0.0553 | 0.0324 | 0.0241 | 0.3528 | 0.5082 | 0.6710 |
| H≥0.5 | 227 | 0.3899 | 0.1044 | 0.0595 | 0.0379 | 0.0070 | 0.2678 | 0.4425 | 0.6863 |

![Cat vs Dog human strata](human.png)

The overall row includes all images. Entropy groups require ten cat/dog votes. Humans classified complete images in ten classes. Cat vs Dog motivated this study and these subgroup comparisons are descriptive.

Repairability depends on this student and these four views. A successful action in hindsight may be hard to identify from the preview. High discrimination alone does not demonstrate useful stopping. See summary.json for individual seeds, budget points and all six prices.

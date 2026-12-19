# Minimal doubt and recovery experiment

Seeds: 10. Per seed: 1000 validation and 2000 locked-test images. Primary reveal cost: 0.010 per action.

Utility is final classification correctness minus acquisition cost. The fixed quadrant and uncertainty thresholds are selected on validation, separately for each seed. The threshold reveals on strictly greater uncertainty and validation utility ties prefer fewer reveals. Uniform forced acquisition uses the exact expectation over four quadrants. The realized oracle is an upper bound based on outcomes.

## Primary and secondary paired contrasts

| Contrast | Mean difference | Seed-level t95 | Crossed seed/image bootstrap 95% |
|---|---:|---|---|
| Primary: minimal vs standalone certainty threshold (utility) | 0.0039 | [-0.0032, 0.0109] | [-0.0033, 0.0123] |
| Forced minimal selector vs fixed quadrant (accuracy) | 0.0043 | [-0.0037, 0.0123] | [-0.0036, 0.0132] |
| Minimal vs certainty threshold, same selector (utility) | 0.0003 | [-0.0016, 0.0022] | [-0.0023, 0.0032] |
| Recovery vs minimal (utility) | -0.0000 | [-0.0037, 0.0037] | [-0.0048, 0.0047] |
| Minimal vs its fixed-quadrant variant (utility) | 0.0039 | [-0.0028, 0.0105] | [-0.0030, 0.0120] |

The prespecified requirement for a positive effect was not met. The point estimate reaches the practical target of 0.002. The intervals do not jointly establish a gain above that target.

Forced minimal selector vs fixed quadrant (accuracy) has a difference classified as uncertain (exploratory).

Minimal vs certainty threshold, same selector (utility) has a difference classified as uncertain (exploratory).

Recovery vs minimal (utility) has a difference classified as uncertain (exploratory).

Minimal vs its fixed-quadrant variant (utility) has a difference classified as uncertain (exploratory).

The paired crossed bootstrap includes 2,000 draws (seed 41217) resampling common image IDs and seed IDs independently. The seed-level t interval treats seeds as independent runs on the shared test set. Both intervals condition on a fixed training split and validation decisions. They are descriptive in smoke mode, and the secondary contrasts are exploratory.

## Policies on locked test

Each entry is a mean across seeds. Repair and damage are per-image rates. Forced accuracy evaluates each selector as if acquisition occurred for every image, regardless of the stopping policy.

### Reveal cost 0.000

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.1081 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.0000 | 0.7275 | 0.0851 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.0000 | 0.7218 | 0.0907 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0000 | 0.8125 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7314 | 0.8491 | 0.0000 | 0.7314 | 0.0811 | 0.0556 | 0.0287 | 0.7318 |
| minimal fixed | 0.7277 | 0.6855 | 0.0000 | 0.7277 | 0.0849 | 0.0509 | 0.0276 | 0.7275 |
| recovery | 0.7311 | 0.9578 | 0.0000 | 0.7311 | 0.0814 | 0.0564 | 0.0297 | 0.7319 |
| threshold softmax | 0.7269 | 0.5700 | 0.0000 | 0.7269 | 0.0856 | 0.0529 | 0.0304 | 0.7275 |
| threshold entropy | 0.7269 | 0.5700 | 0.0000 | 0.7269 | 0.0856 | 0.0529 | 0.0304 | 0.7275 |
| threshold temperature | 0.7269 | 0.5700 | 0.0000 | 0.7269 | 0.0856 | 0.0529 | 0.0304 | 0.7275 |
| threshold certainty | 0.7263 | 0.5087 | 0.0000 | 0.7263 | 0.0862 | 0.0491 | 0.0273 | 0.7275 |
| threshold minimal c | 0.7258 | 0.4725 | 0.0000 | 0.7258 | 0.0867 | 0.0487 | 0.0272 | 0.7275 |
| threshold minimal selected | 0.7281 | 0.4074 | 0.0000 | 0.7281 | 0.0844 | 0.0480 | 0.0243 | 0.7318 |

### Reveal cost 0.005

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.1076 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.0050 | 0.7224 | 0.0895 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.0050 | 0.7168 | 0.0951 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0005 | 0.8120 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7314 | 0.7311 | 0.0037 | 0.7277 | 0.0843 | 0.0552 | 0.0282 | 0.7318 |
| minimal fixed | 0.7274 | 0.5797 | 0.0029 | 0.7245 | 0.0875 | 0.0497 | 0.0267 | 0.7275 |
| recovery | 0.7303 | 0.5597 | 0.0028 | 0.7275 | 0.0845 | 0.0544 | 0.0286 | 0.7319 |
| threshold softmax | 0.7268 | 0.5412 | 0.0027 | 0.7241 | 0.0879 | 0.0527 | 0.0304 | 0.7275 |
| threshold entropy | 0.7268 | 0.5412 | 0.0027 | 0.7241 | 0.0879 | 0.0527 | 0.0304 | 0.7275 |
| threshold temperature | 0.7268 | 0.5412 | 0.0027 | 0.7241 | 0.0879 | 0.0527 | 0.0304 | 0.7275 |
| threshold certainty | 0.7256 | 0.4045 | 0.0020 | 0.7236 | 0.0884 | 0.0478 | 0.0266 | 0.7275 |
| threshold minimal c | 0.7253 | 0.4319 | 0.0022 | 0.7231 | 0.0888 | 0.0479 | 0.0269 | 0.7275 |
| threshold minimal selected | 0.7282 | 0.3665 | 0.0018 | 0.7263 | 0.0856 | 0.0471 | 0.0234 | 0.7318 |

### Reveal cost 0.010

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.1070 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.0100 | 0.7175 | 0.0940 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.0100 | 0.7118 | 0.0996 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0011 | 0.8114 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7313 | 0.6364 | 0.0064 | 0.7250 | 0.0864 | 0.0543 | 0.0274 | 0.7318 |
| minimal fixed | 0.7261 | 0.4996 | 0.0050 | 0.7211 | 0.0903 | 0.0474 | 0.0257 | 0.7275 |
| recovery | 0.7294 | 0.4481 | 0.0045 | 0.7250 | 0.0864 | 0.0524 | 0.0274 | 0.7319 |
| threshold softmax | 0.7265 | 0.4453 | 0.0045 | 0.7220 | 0.0894 | 0.0516 | 0.0296 | 0.7275 |
| threshold entropy | 0.7265 | 0.4453 | 0.0045 | 0.7220 | 0.0894 | 0.0516 | 0.0296 | 0.7275 |
| threshold temperature | 0.7265 | 0.4453 | 0.0045 | 0.7220 | 0.0894 | 0.0516 | 0.0296 | 0.7275 |
| threshold certainty | 0.7245 | 0.3317 | 0.0033 | 0.7211 | 0.0903 | 0.0447 | 0.0246 | 0.7275 |
| threshold minimal c | 0.7251 | 0.3618 | 0.0036 | 0.7214 | 0.0900 | 0.0464 | 0.0258 | 0.7275 |
| threshold minimal selected | 0.7282 | 0.3463 | 0.0035 | 0.7247 | 0.0867 | 0.0471 | 0.0233 | 0.7318 |

### Reveal cost 0.020

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.1059 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.0200 | 0.7075 | 0.1029 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.0200 | 0.7018 | 0.1085 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0022 | 0.8103 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7288 | 0.4807 | 0.0096 | 0.7192 | 0.0912 | 0.0502 | 0.0258 | 0.7318 |
| minimal fixed | 0.7245 | 0.3664 | 0.0073 | 0.7171 | 0.0932 | 0.0430 | 0.0229 | 0.7275 |
| recovery | 0.7278 | 0.3204 | 0.0064 | 0.7214 | 0.0889 | 0.0473 | 0.0238 | 0.7319 |
| threshold softmax | 0.7218 | 0.3064 | 0.0061 | 0.7157 | 0.0946 | 0.0436 | 0.0261 | 0.7275 |
| threshold entropy | 0.7218 | 0.3064 | 0.0061 | 0.7157 | 0.0946 | 0.0436 | 0.0261 | 0.7275 |
| threshold temperature | 0.7218 | 0.3064 | 0.0061 | 0.7157 | 0.0946 | 0.0436 | 0.0261 | 0.7275 |
| threshold certainty | 0.7245 | 0.3025 | 0.0061 | 0.7184 | 0.0919 | 0.0433 | 0.0233 | 0.7275 |
| threshold minimal c | 0.7240 | 0.3125 | 0.0062 | 0.7178 | 0.0926 | 0.0433 | 0.0238 | 0.7275 |
| threshold minimal selected | 0.7262 | 0.2701 | 0.0054 | 0.7208 | 0.0895 | 0.0407 | 0.0190 | 0.7318 |

### Reveal cost 0.050

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.1027 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.0500 | 0.6774 | 0.1296 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.0500 | 0.6718 | 0.1353 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0054 | 0.8071 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7160 | 0.1547 | 0.0077 | 0.7083 | 0.0988 | 0.0237 | 0.0121 | 0.7318 |
| minimal fixed | 0.7122 | 0.0989 | 0.0049 | 0.7073 | 0.0998 | 0.0155 | 0.0077 | 0.7275 |
| recovery | 0.7187 | 0.1330 | 0.0067 | 0.7120 | 0.0950 | 0.0278 | 0.0135 | 0.7319 |
| threshold softmax | 0.7174 | 0.1487 | 0.0074 | 0.7100 | 0.0971 | 0.0301 | 0.0172 | 0.7275 |
| threshold entropy | 0.7174 | 0.1487 | 0.0074 | 0.7100 | 0.0971 | 0.0301 | 0.0172 | 0.7275 |
| threshold temperature | 0.7174 | 0.1487 | 0.0074 | 0.7100 | 0.0971 | 0.0301 | 0.0172 | 0.7275 |
| threshold certainty | 0.7229 | 0.2061 | 0.0103 | 0.7126 | 0.0945 | 0.0354 | 0.0169 | 0.7275 |
| threshold minimal c | 0.7220 | 0.1987 | 0.0099 | 0.7121 | 0.0950 | 0.0345 | 0.0169 | 0.7275 |
| threshold minimal selected | 0.7215 | 0.1907 | 0.0095 | 0.7120 | 0.0951 | 0.0320 | 0.0149 | 0.7318 |

### Reveal cost 0.100

| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stop | 0.7044 | 0.0000 | 0.0000 | 0.7044 | 0.0973 | 0.0000 | 0.0000 | 0.7275 |
| always fixed | 0.7275 | 1.0000 | 0.1000 | 0.6275 | 0.1742 | 0.0543 | 0.0313 | 0.7275 |
| uniform forced | 0.7218 | 1.0000 | 0.1000 | 0.6218 | 0.1799 | 0.0466 | 0.0292 | 0.7218 |
| oracle | 0.8125 | 0.1081 | 0.0108 | 0.8017 | 0.0000 | 0.1081 | 0.0000 | 0.8112 |
| minimal | 0.7048 | 0.0103 | 0.0010 | 0.7038 | 0.0979 | 0.0014 | 0.0009 | 0.7318 |
| minimal fixed | 0.7048 | 0.0078 | 0.0008 | 0.7040 | 0.0977 | 0.0009 | 0.0005 | 0.7275 |
| recovery | 0.7068 | 0.0198 | 0.0020 | 0.7048 | 0.0969 | 0.0049 | 0.0024 | 0.7319 |
| threshold softmax | 0.7107 | 0.0597 | 0.0060 | 0.7048 | 0.0969 | 0.0149 | 0.0085 | 0.7275 |
| threshold entropy | 0.7107 | 0.0597 | 0.0060 | 0.7048 | 0.0969 | 0.0149 | 0.0085 | 0.7275 |
| threshold temperature | 0.7107 | 0.0597 | 0.0060 | 0.7048 | 0.0969 | 0.0149 | 0.0085 | 0.7275 |
| threshold certainty | 0.7135 | 0.0756 | 0.0076 | 0.7059 | 0.0958 | 0.0149 | 0.0059 | 0.7275 |
| threshold minimal c | 0.7107 | 0.0626 | 0.0063 | 0.7045 | 0.0972 | 0.0115 | 0.0051 | 0.7275 |
| threshold minimal selected | 0.7103 | 0.0534 | 0.0053 | 0.7050 | 0.0967 | 0.0097 | 0.0038 | 0.7318 |

![Accuracy and cost](accuracy_cost.png)

## Calibration

ECE uses ten equal-width probability bins. The selected q calibration uses the argmax-selected quadrant for all test images, and the all-q calibration pools the four quadrants of all test images.

| Prediction | Brier | ECE |
|---|---:|---:|
| softmax c | 0.2037 | 0.1074 |
| temperature c | 0.1904 | 0.0225 |
| certainty c | 0.1867 | 0.0221 |
| minimal c | 0.1869 | 0.0201 |
| minimal q | 0.1846 | 0.0156 |
| minimal selected q | 0.1828 | 0.0163 |
| recovery c | 0.1867 | 0.0200 |
| recovery q | 0.1846 | 0.0143 |
| recovery selected q | 0.1825 | 0.0142 |

![Gain calibration](gain_calibration.png)

## Human uncertainty diagnostic

Excluded 3 images from this diagnostic. Votes outside the pair account for 2.94% of all votes. Humans judged full images across ten classes.

Human entropy is measured in bits after normalizing cat/dog votes, requiring at least ten cat/dog votes. Images lacking sufficient votes are excluded from this diagnostic. Mean predicted and observed gains are evaluated under forced acquisition of the minimal-selected quadrant. Reveal rate uses the minimal policy at cost 0.01.

| Entropy | Images per seed | Current error | Predicted error | Predicted gain | Actual gain | Reveal rate |
|---|---|---:|---:|---:|---:|---:|
| H=0 | 1153 | 0.2650 | 0.2839 | 0.0234 | 0.0324 | 0.6119 |
| 0<H<.5 | 617 | 0.3193 | 0.3076 | 0.0256 | 0.0253 | 0.6647 |
| .5≤H≤1 | 227 | 0.3899 | 0.3160 | 0.0262 | 0.0088 | 0.6841 |

![Human uncertainty strata](human_strata.png)

## Scope and interpretation

The results characterize frozen students on a binary cat/dog image task with one prespecified quadrant acquisition. The results depend on available students, image distribution, reveal geometry and the chosen acquisition costs. The recovery head parameterizes repair and damage of the current prediction, potentially trading calibration against additional conditional estimation. The forced selector contrast isolates patch choice, and the same-selector threshold contrast evaluates the cost-sensitive stopping rule conditional on that selector. Human entropy strata are observational diagnostics subject to vote availability, class conditioning and differences in image difficulty. The realized oracle assumes access to all potential outcomes and expresses headroom rather than a deployable method.

Per-seed metrics, fitted thresholds, fixed quadrants, calibration bins and interval details are in `summary.json`.

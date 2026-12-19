# Can an observer predict which errors a single reveal can repair?

**Protocol for Sol · two NVIDIA L40 GPUs · version 1**

Run the [archive audit and new study](RESOLVABLE_L40.md) separately. Preserve the [previous experiment](minimal_doubt_results/report.md), its raw predictions and its models. The researcher starts the GPU job. During preparation run only tests and smoke mode.

## Motivation and scope

In the prior Cat vs Dog study, forced reveals selected by the Minimal Doubt Observer improved accuracy by 3.24 percentage points on images with unanimous within-pair human votes and 0.88 points in the highest disagreement group. Purchase rates increased from 61.19% to 68.41%. The latter comparison concerns optional reveals. It cannot explain the forced gain by itself.

Three mechanisms could explain the lower gain. Fewer errors admit a repair, the selector misses an available repair, or extra details spoil more initially correct answers. Measure all three before interpreting a human disagreement effect. The previous comparison of learned stopping against a certainty threshold using the same selector was inconclusive.

**Resolvable** means that at least one of the four allowed single reveals makes this frozen student's wrong preview answer correct. An error that survives every reveal may still be solvable by a different model, multiple reveals or a different sensor. The experiment cannot identify intrinsic ambiguity.

## 1. Potential outcomes and an archive audit

Use the [original protocol](minimal_doubt_observer_spec.md) and original row IDs. Let $d_0$ and $d_1,\ldots,d_4$ be the five binary correctness indicators for preview and the four reveals in TL, TR, BL, BR order. Let $W=1-d_0$, $A=\max_{j>0}d_j$, $K=\sum_{j>0}d_j$. Define the observable training target for a repair opportunity as $O=WA$. An already correct image is outside the conditional repair population.

Before interpreting the new models, read the ten original worker archives if available. Use official test rows, the original minimal selector $J=\arg\max_j q_j$ and original CIFAR-10H votes. Check the original mean accuracy, purchase rate, human strata and forced gains against the published summary. Keep this analysis separate from all fitting. If the archives are missing, report that fact and use the fresh Cat vs Dog analysis as a replication only.

For every seed, overall and by human stratum, compute the following exact decomposition with all terms on a per-image denominator.

$$
\underbrace{E[d_J-d_0]}_{\text{forced gain}} =
\underbrace{E[WA]}_{\text{available repairs}} -
\underbrace{E[W(A-d_J)]}_{\text{missed repairs}} -
\underbrace{E[d_0(1-d_J)]}_{\text{damage}}.
$$

Also show $P(A=1\mid W=1)$, $P(d_J=1\mid O=1)$, preview error, distribution of K among errors, and the optional purchase rate. Use undefined values for empty denominators. For example, a wrong preview followed by [0,1,1,0] has one opportunity, two successful actions and a missed repair if TL is chosen. A correct preview followed by the same vector suffers damage if TL is chosen. The two examples differ in their targets despite identical reveal outcomes.

## 2. Locked design

- **Primary task** is Automobile vs Truck (CIFAR-10 classes 1 and 9). It was not used to select this binary method. **Exploratory replication** is Cat vs Dog (3 and 5), which generated the hypothesis. Both are from CIFAR-10. Do not describe the first as external dataset validation or pool the pairs to rescue a null result.
- Each pair uses a fresh binary student for each seed 200–209. Remap in listed order to 0 and 1. Use NumPy default_rng(2027) to permute original training IDs separately in class order. Partition each class into 3,000 student, 1,500 observer and 500 validation images. Evaluate the 1,000 official test images per class. Keep all views of each image together. Use a single shared student per pair and seed for every comparator.
- Reuse the [student and transforms](minimal_doubt_observer.py). Expand an 8 × 8 mean-pooled preview to 32 × 32. Replace one 16 × 16 quadrant at a time with original pixels. Append a visibility mask. Train on uniform random views with horizontal flipping before masking. Train the 32/64/96-channel CNN for 20 epochs using class cross-entropy, then freeze weights and batch statistics.
- The observer sees only the standardized preview embedding and logits (128 + 2). Fit standardization on observer training images. The teacher signal comes from the ground truth and frozen student predictions on the five views. No human votes, true correctness, high-resolution features or test statistics enter the networks. No reinforcement learning or joint student update.
- Use independent 130 → 64 ReLU → output networks, AdamW with learning rate 0.001, weight decay 0.0001, batch size 128, 25 epochs, final checkpoint. No class weighting, test tuning or seed selection. The two repair models use the same hidden initialization, shuffled wrong-only rows and optimizer schedule. Preserve original certainty, minimal and recovery training for comparability.

## 3. The models

Write $B$ for binary cross-entropy. Use logits for numerical stability. Refit the original certainty model, five-output Minimal Doubt Observer (MDO) and nine-output recovery model. The latter supplies **the same** preview certainty $c$ and four damage probabilities $L_j$ to both matched repair models. Also evaluate its native predictions as a baseline.

### Direct repair control

Fit four independent sigmoid outputs $R_j=P(d_j=1\mid W=1,S)$ using only wrong previews. Average $B(d_j,R_j)$ over actions and wrong rows. This control uses the same restricted training population as the new model.

### Explicit repair opportunity

Fit one sigmoid $r=P(A=1\mid W=1,S)$ and four sigmoids $u_j=P(d_j=1\mid A=1,W=1,S)$. On wrong previews minimize

$$
E\left[B(A,r)+\frac{A}{4}\sum_{j=1}^4 B(d_j,u_j)\mid W=1\right].
$$

Mask the second term for unrepairable errors. Several quadrants may work, so the four conditional outputs need not sum to one. The independent estimates may violate $\sum_j u_j\ge1$ in finite samples. Report the violation rate as a diagnostic. At inference use

$$
P(O=1\mid S)=(1-c)r,\qquad R_j=r u_j.
$$

The product follows from the chain rule since $d_j=1$ implies $A=1$. The event that some reveal works does not guarantee success for a particular choice. Never substitute $r$ for an action's repair probability. Never multiply an unconditional-on-A repair output by r again.

### Direct gain control

For each action predict three probabilities of damage, no change and repair. Average categorical cross-entropy across the four labels $d_j-d_0\in\{-1,0,1\}$. The gain estimate is repair probability minus damage probability. This tests whether learning changes directly helps without estimating conditional factors.

## 4. Decisions and matched controls

For both repair models and native recovery use $g_j=(1-c)R_j-cL_j$. For MDO use $q_j-c_{MDO}$. Select the first maximum. Buy that quadrant only if $\max_j g_j>\lambda$. Otherwise accept the preview. Cost is in units of one correct classification. Price grid 0, 0.005, **0.01**, 0.02, 0.05, 0.10. One paid action maximum. No policy may switch the student's answer.

Include always stop, always reveal the validation-best fixed quadrant, validation-tuned standalone certainty threshold with that quadrant, and a hindsight bound using all outcomes. For a stopping control hold the factored selector fixed and fit a threshold on $1-c$ by maximizing validation utility at each price. Keep equal scores together, prefer fewer purchases on ties. Also replace r by its validation prevalence among errors while holding c, u and L fixed. This intervention measures sensitivity to image-specific r and changes score calibration. It cannot by itself establish architectural superiority.

At matched budgets of 0, 10, 25, 50, 75 and 100 percent, rank test previews by predicted best gain, buy the highest scoring fraction and break ties by original image ID. Include certainty ranking with the same factored selector. This is a batch allocation benchmark using unlabeled scores. Do not present it as an online stopping rule. At 100% compare localization independently of stopping.

## 5. Endpoints and interpretation

**Single primary endpoint** is mean paired utility of factored minus direct repair on Automobile vs Truck at cost 0.01. For each image use $U=d_{chosen}-\lambda\,1[chosen\ne0]$. Report each seed difference and its mean, a two-sided 95% t interval on paired seed means (9 df), and a paired crossed bootstrap percentile interval with 2,000 draws (seed 41217). Independently sample seeds and image IDs with replacement and use the Cartesian product for both methods. Align image IDs first. These intervals condition on the data split and validation decisions. Ten seeds still share 2,000 test images.

Require both lower bounds above zero for support. Report whether the estimate reaches +0.002 utility, and separately whether both lower bounds exceed +0.002. If inconclusive, retain the direct model as the simpler control. No equivalence claim. Treat every secondary contrast and subgroup as exploratory.

- Evaluate r on actual wrong previews using Brier score, calibration and AUROC versus A. Compare Brier with the per-seed validation prevalence among errors. Evaluate $(1-c)r$ against O on all images separately. Discrimination alone cannot establish decision benefit.
- Report utility, accuracy, purchases, repairs and damage per image, hindsight regret, forced accuracy and matched budgets. Compare factored with MDO, native recovery, gain control, constant r and same-selector certainty. Inspect whether forced localization or purchase allocation changed.
- Repeat the archive decomposition for fresh Cat vs Dog students. Use original test IDs to join CIFAR-10H counts after prediction. Require at least ten cat/dog votes for this diagnostic. Use binary entropy in bits with bins 0, (0,0.5), [0.5,1]. Exclude insufficient votes only from subgroup statistics. Flag fewer than 30 images. Humans saw full images in ten classes. Their disagreement provides observational context only.
- If r predicts opportunities but utility stays flat, inspect missed repairs and damage before adding capacity. If opportunities are plentiful and localization is weak, a spatial encoder is the next separate experiment. If opportunity prediction itself fails, test richer preview representations. Do not modify this protocol after looking at official test results.

## 6. Execution and acceptance

Run the two pairs as 20 independent jobs balanced over visible GPUs 0 and 1. Keep archives local, record configuration, hashes and versions, and resume only compatible jobs. Verify deployment decisions use only preview outputs. Check probability bounds, splits, repair factorization, exact accounting, tied choices, empty strata and budget endpoints. Smoke runs use small training-only splits, one epoch, no human labels and no publication. Label smoke output clearly.

Generate Markdown, compact JSON, configuration and figures for matched budgets, conditional calibration and human strata. Publish only these artifacts on explicit full-run publication. Keep the optional historical audit local. See [the launch guide](RESOLVABLE_L40.md).

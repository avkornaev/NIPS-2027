# Beyond confidence · diagnostics and spatial observer experiment

**Two-stage protocol for Sol.** Run A on the machine with the previous archives, then B on two L40s. The [runbook](DIAGNOSTIC_SPATIAL_L40.md) lists commands. Freeze both designs before seeing either result. Stage A needs no new student or observer training. Stage B is independent of the archives and must keep its settings even if A is negative. Keep the [prior study](resolvable_results/report.md) and all its artifacts intact.

## Questions

1. **A · Does predicted repairability add information beyond confidence?** The earlier repairability AUROC was 0.841 on Automobile vs Truck and 0.873 on Cat vs Dog. A constant prevalence benchmark cannot tell us whether a confidence score would do just as well.
2. **B · Does preserving quadrant information help choose where to look?** In the earlier study the factored policy captured about half of the available repairs. Multiple quadrants can work. Uniform choice would already capture roughly 47% and 43%, respectively. Measure localization both against matched models and against simple fixed choices.

Both stages use Automobile vs Truck as the primary task and Cat vs Dog as a secondary comparison. The test images have appeared in previous analyses, including preliminary capture calculations. Treat the new results as evidence on these benchmarks. A claim of generalization requires independent data. Do not pool tasks or select a winner by scanning prices, layers or subgroups.

## Shared definitions

Use [the existing protocol](resolvable_uncertainty_spec.md). Each seed has a fixed binary student. For one image let $d_0$ be preview correctness and $d_j$ correctness after revealing quadrant j in TL, TR, BL, BR order. Write $W=1-d_0$, $K=\sum_{j=1}^4 d_j$, $A=1[K>0]$ and $O=WA$. An opportunity is a wrong preview for which at least one single reveal succeeds. A failure to repair is relative to this student and this set of actions.

The preview state S contains only observable features. The observer predicts

- $c=P(d_0=1\mid S)$, current certainty,
- $r=P(A=1\mid W=1,S)$, conditional repairability,
- $u_j=P(d_j=1\mid W=1,A=1,S)$, success given a repair opportunity,
- $L_j=P(d_j=0\mid d_0=1,S)$, damage to a correct answer.

The predicted gross gain is $g_j=(1-c)r u_j-cL_j$. Choose $J=\arg\max_j g_j$ with ties going to the first index. Force one reveal for localization. For optional acquisition buy only if $g_J>\lambda$. No hidden outcomes, human labels, future logits, ground truth or test-fitted parameters can enter a deployed decision. All five outcomes are available for supervision and scoring only. No gradient updates to the student from an observer.

## Stage A · Archived predictions

### A1. Integrity and populations

Use the 20 original NPZ files and their manifest from resolvable_results/workers on the L40 machine. Verify pair, seed, mode, manifest, dimensions, alignment of IDs and labels, probability ranges, split hashes and compatibility with the published configuration. Require all ten seeds per pair. Do not reconstruct an archive from the aggregate JSON or substitute predictions from a new student. Stop the historical analysis with a clear missing-data message if archives are unavailable. The new spatial experiment can still run.

Each seed uses the original 1,000 validation and 2,000 test images. Keep all views of one image together. Fit only small calibration models on validation mistakes. Test **conditional** repairability on wrong test previews. Eligibility is defined by labels at analysis time. This diagnostic cannot be used to decide whether a live preview is wrong.

### A2. Predictors and scores

Rank higher scores as more likely to admit a repair. Compare raw r against one minus maximum softmax, predictive entropy, negative absolute two-logit margin, one minus standalone certainty, one minus recovery c, one minus minimal c, and the maximum and mean of the four direct repair probabilities. On binary logits, the first three confidence rankings coincide in exact arithmetic. Check differences for ties or saturation. The direct repair scores use future-outcome supervision and form a separate comparator family.

For each score report AUROC with average ranks for ties, average precision with tied groups entering together, and Brier score and ten-bin equal-width ECE after one-dimensional logistic calibration. Also fit a nonlinear margin-only baseline using absolute margin and its square. All calibrators use the ridge convention below. Keep raw r Brier and ECE and a validation prevalence baseline. Report prevalence, counts and per-seed values. Undefined discrimination metrics stay unavailable. Use validation prevalence if calibration has only one outcome class.

### A3. Primary diagnostic

Let $x=(|l_1-l_0|,c_{standalone},c_{recovery},c_{minimal})$. Fit two prespecified logistic models per seed on the same wrong validation rows.

$$
M_0=\sigma(\beta_0+\beta^T[x,x^2]),\qquad
M_1=\sigma(\gamma_0+\gamma^T[x,x^2,r,r^2]).
$$

Squares are elementwise. Standardize each resulting column using only its fitting rows. Use summed negative log likelihood plus half the squared slope norm, leaving the intercept unpenalized. No regularization search. The primary statistic on Automobile vs Truck is

$$
D_A=E[(M_0-A)^2-(M_1-A)^2\mid W=1].
$$

Positive values favor adding r. This measures incremental predictive performance given this particular confidence model. It cannot prove independence from all confidence functions. A high raw AUROC with little Brier improvement suggests that the confidence features already explain much of that discrimination.

### A4. Instability check

Define $F=1[\exists j:h_j\ne h_0]$. On wrong binary previews F equals A exactly. On correct previews F indicates that some reveal damages the answer. Verify this identity. Report the fraction of all test previews with F=1 and AUROC of r for F separately on initially correct and incorrect previews. The latter must reproduce the repairability AUROC. Performance on correct rows is an out-of-population diagnostic for r. It cannot by itself identify the mechanism learned by the network.

### A5. Localization from the archives

Compare the archived factored selector with uniform choice, a fixed quadrant maximizing validation post-reveal accuracy, and a fixed quadrant maximizing repairs on validation errors. Choose each fixed quadrant once per seed before scoring. The two fixed choices can differ. Compute uniform performance by averaging the four outcomes exactly. For capture use

$$
C_J=E[d_J\mid O=1],\qquad C_{uniform}=E[K/4\mid O=1].
$$

Report forced accuracy, repair and damage per image, opportunity counts and capture separately. High capture could come at the expense of more damage. Recompute paired accuracy and capture differences with both uncertainty intervals. On Cat vs Dog repeat for CIFAR-10H entropy H=0, 0<H<0.5 and H≥0.5 bits among images with at least ten cat/dog votes, using original test IDs. Keep all images in overall metrics. Entropy groups are descriptive because humans saw full ten-class images. Flag sparse counts.

## Stage B · Spatial observer

### B1. Controlled training

Train fresh binary students for classes (1,9) and (3,5), seeds 200–209. Per class, use the original NumPy seed 2027 split of 3,000 student, 1,500 observer and 500 validation images, and 1,000 official test images. Use identical IDs across seeds. Within each job every variant shares the same student and the same five potential outcomes. Never subtract Stage A and B scores as a paired model comparison.

Reuse the original 20-epoch CNN, normalization, random horizontal flips before masking and uniform random training views. An 8 × 8 area-averaged preview is repeated onto a 32 × 32 grid with a fourth visibility-mask channel. Each acquisition replaces one 16 × 16 quadrant with original pixels. Freeze student weights and batch statistics. Run the preview through the student in eval mode. Capture only preview activations; using activations from revealed views for observer inputs is leakage.

Reuse the prior recovery observer for c and the prior factored observer for r. Freeze both and share these two vectors across all variants. They use the original standardized global vector of 128 embedding coordinates and two logits. The original factored u and recovery L define the historical architecture retrained within this job. The matched comparison below isolates changes to the action heads.

### B2. Spatial inputs

Use outputs after the second and third max-pooling operations. For each map split height and width in half. Average over the two spatial axes within each quadrant. Keep position order fixed. Each image produces four descriptors with 64 channels from the 8 × 8 map or 96 channels from the 4 × 4 map. Standardize channels using observer-fit previews pooled over positions. Guard near-zero variances. Use the same fitted transform on subsequent partitions.

| Name | Action inputs and purpose |
|---|---|
| baseline | Refit original factored model. Reference for continuity |
| global_control | Global vector and four-way position code. Match spatial8 action-head parameter count |
| spatial8 | Global vector, position and a 64-D descriptor from the intermediate map. Primary candidate |
| spatial4 | Global vector, position and a 96-D descriptor from the final map. Secondary comparison |
| shuffle8 | Same architecture as spatial8 with local descriptors permuted across the four positions independently per image |

For shuffle8 draw one uniform permutation per image, fixed across epochs, from a separate seeded generator for each partition. Keep the global vector, position codes, labels and action targets intact. Shuffle at both fitting and evaluation. The control retains the unordered collection of local features. A single global permutation could be inverted during training and is unsuitable. Natural receptive fields overlap adjacent quadrants. A positive result supports spatial correspondence, without proving pixel-level localization.

### B3. Shared action model

For each position concatenate global features, positional one-hot vector and local descriptor when present. Apply the **same** two-output MLP at all four positions. Use a 64-unit ReLU hidden layer for the spatial models and a wider global control. With input dimension D and width h the parameter count is $(D+3)h+2$. Match global width by rounding to the closest integer for spatial8. Record all counts. Give aligned and shuffled variants identical initial weights and minibatch order.

Output sigmoid estimates of $u_j,L_j$. Fit on all observer rows with binary cross-entropy B and the original availability masks. Average over images and actions with zero contribution from masked terms.

$$
\mathcal L=E\left[\frac14\sum_{j=1}^4
\left(O B(d_j,u_j)+d_0 B(1-d_j,L_j)\right)\right].
$$

Wrong previews with no possible repair train neither conditional action head. They already contribute to learning r. Use 25 epochs, AdamW, learning rate 0.001, weight decay 0.0001, batch size 128, final checkpoint. No ranking loss, spatial fine-tuning or normalization of the four success outputs. Multiple actions can succeed. Independent sigmoids still permit incoherent conditional estimates. A joint outcome model remains a separate question.

### B4. Primary endpoint and interpretation

On Automobile vs Truck require exactly one reveal per image, including when all predicted gains are negative. Primary difference

$$
D_B=E[d_{J_{spatial8}}-d_{J_{global}}].
$$

This removes the ability to improve by purchasing more often. A practical target of +0.002 corresponds to two additional correct answers per thousand forced reveals. Report the estimate and whether both interval lower bounds clear that target. Require positive lower limits in both intervals for the primary comparison. Attribute gains specifically to spatial correspondence only if aligned spatial8 also beats shuffle8 by both criteria. A win over the historical baseline alone can reflect the changed action-head training objective. Treat spatial4 and all other contrasts as exploratory.

### B5. Secondary decisions

Repeat A5 for each architecture. Also report mean accuracy, repair, damage, purchase rate and utility (accuracy minus price times purchase rate) at 0, 0.005, 0.01, 0.02, 0.05 and 0.10. Show 0.01 in the report and all six in JSON. Compare accuracy at fixed purchase budgets 0%, 10%, 25%, 50%, 75% and 100% by ranking test previews on maximum gain and resolving ties by ascending original ID. Include the spatial8 selector ranked by current doubt alone. This is allocation within an unlabeled batch. The zero-budget result must match preview accuracy. The full-budget result must match forced accuracy.

## Inference, reporting and next decisions

For both primary contrasts compute the mean of ten equally weighted paired seed estimates, a two-sided Student t 95% interval with 9 degrees of freedom and a paired crossed bootstrap percentile interval (2,000 draws, seed 41217). Resample seeds and common image IDs independently with replacement and use the same Cartesian product for both methods. For conditional metrics recompute every sampled seed's denominator inside each draw. Exclude undefined draws and flag insufficient support. Retain validation fits. Intervals condition on the fixed split and do not include validation refitting uncertainty.

Interpret the two primary questions separately. Require both lower limits above zero to support each. No joint claim across the two stages or multiplicity-adjusted conclusions from exploratory contrasts. A positive A with negative B supports incremental repairability information but leaves localization open. A positive B with negative A motivates simpler confidence inputs for a spatial selector. If neither is supported, prioritize a new benchmark with more discriminative reveals before adding model complexity. An inconclusive comparison does not demonstrate equivalence.

Use isolated output directories. Keep archives, logs and smoke results local. Smoke mode must avoid official test data and human votes. Test tied rankings, mask gradients, map geometry, paired resampling, exact uniform capture, allocation endpoints, publication restrictions and independent two-GPU scheduling. Include per-seed metrics, readable reports, figures, configuration and source hashes. Run the archive diagnostic on CPU and distribute the 20 fresh training jobs evenly between L40 devices. Never launch a full training job during preparation.

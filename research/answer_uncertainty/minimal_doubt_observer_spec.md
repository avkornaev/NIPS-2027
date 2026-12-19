# Minimal Doubt Observer · Cat vs Dog with CIFAR-10H

**Handoff to Sol.** Prepare this as the next independent L40 experiment. Leave the multiclass hypothesis-guided reveal study intact and defer its launch. Run only smoke tests during preparation. The researcher will start the full job. See [L40 instructions](MINIMAL_DOUBT_L40.md).

## 1. Question and decision

Can a classifier tell when another look will improve its answer, even among images where it has similar confidence? A blurry outline might become identifiable when a face is revealed. An image with an ambiguous label might remain difficult after every reveal. A useful observer must distinguish these cases before seeing the extra pixels.

Give a frozen binary student a low-resolution preview. The observer can stop or purchase exactly one of four high-resolution quadrants. The student always supplies the final class. No waiting, second reveal, class override, reinforcement learning or extra teacher network. During training the simulator can query all five views. Their correctness against the dataset label supplies supervision.

**Primary hypothesis.** At cost 0.01, the observer predicting correctness after each action improves mean net utility over a learned current-certainty threshold with a fixed quadrant. This compares two complete policies. Separate tests below identify whether gains come from stopping, localization or both.

**Human question.** Is disagreement among people looking at the full image associated with current model error, predicted benefit or actual benefit? This is exploratory. Human votes are unavailable to every policy.

## 2. Data and isolation

Use the original CIFAR-10 Python batches in canonical order. Keep cat (3 → 0) and dog (5 → 1). With one NumPy default_rng(2027), permute ascending training indices for cat then dog. Use consecutive blocks per class. Keep this split fixed across seeds.

| Partition | Per class | Total | Permitted use |
|---|---:|---:|---|
| Student | 3,000 | 6,000 | Normalization and CNN weights |
| Observer | 1,500 | 3,000 | Feature scaling and observer weights |
| Validation | 500 | 1,000 | Fixed quadrant, temperature and thresholds |
| Official test | 1,000 | 2,000 | Final paired evaluation and human analysis |

Keep original indices and split hashes. Never split views of one image across partitions. The official images appeared in prior multiclass studies, so this is a new binary protocol on a previously studied benchmark. Freeze decisions before scoring it. No retuning on the test results.

Train fresh binary students for seeds 200–209. All methods share the same frozen student, image order and action outcomes within each seed. Use no earlier multiclass caches. Ten seeds still provide only 2,000 distinct test images.

## 3. Five possible observations

1. Average each nonoverlapping 4 × 4 RGB block of a 32 × 32 image. Repeat each value over its block to obtain an 8 × 8 preview on the original grid.
2. For a reveal replace one 16 × 16 quadrant with its original pixels. Append a binary full-resolution mask channel. Preview has an all-zero mask.
3. Use order preview, top left, top right, bottom left, bottom right throughout. Break quadrant ties by lowest index. Stop on a net tie.
4. Evaluate the frozen student in evaluation mode on all views. Store current representation and logits separately from the four potential outcomes. At decision time only the preview representation and logits are visible. Hidden views may enter training targets and offline scoring only.

For image i and action a define $d_{ia}=1[h_{ia}=y_i]$, where action 0 denotes the preview. One image contributes one row of five correlated labels. The gross gain $d_{ia}-d_{i0}$ is +1 for repair, −1 for damage and 0 otherwise. A reveal can spoil an initially correct prediction.

## 4. Student and observers

Student input is standardized RGB plus mask. Estimate channel statistics on student training images only. Apply a random horizontal flip with probability 0.5 before masking and sample one of the five views uniformly per training image per epoch. No evaluation augmentation. Use three blocks of widths 32, 64, 96 each with two padded 3 × 3 convolutions, batch normalization and ReLU after each convolution, then 2 × 2 max pooling. Flatten, linear to 128, ReLU, linear to two logits. Train 20 epochs with cross-entropy. Freeze the last epoch.

Observer input $S$ is the 128-dimensional preview embedding concatenated with two preview logits. Standardize with observer-fit statistics only and guard near-constant features. Each observer is an independent 130 → 64 → output MLP with ReLU. Train for 25 epochs. All networks use AdamW, learning rate 0.001, weight decay 0.0001, batch 128, shuffled training batches and fixed final checkpoints. Record seeds, device and package versions. Use binary cross-entropy with logits for observer training. Below, B denotes BCE expressed in probabilities.

### Current certainty

One output $c(S)=P(d_0=1|S)$ minimizes $B(d_0,c)$. This is the original binary doubt model.

### Minimal Doubt Observer

Five sigmoid outputs predict $c$ and $q_a(S)=P(d_a=1|S)$ for the four reveals. Marginal probabilities need not sum to one. Minimize the image average of

$$
B(d_0,c)+\frac14\sum_{a=1}^4 B(d_a,q_a).
$$

At inference choose $j=\arg\max_a q_a$. Reveal j exactly when $q_j-c>\lambda$. The same predictions support all costs. By linearity of expectation this maximizes expected one-step correctness minus cost if the probabilities are correct. It requires no independence assumption. It gives no guarantee for a longer horizon.

### Conditional recovery model

Use nine outputs for c, four repair probabilities $R_a=P(d_a=1|d_0=0,S)$ and four damage probabilities $L_a=P(d_a=0|d_0=1,S)$. Minimize

$$
B(d_0,c)+\frac14\sum_a [(1-d_0)B(d_a,R_a)+d_0 B(1-d_a,L_a)].
$$

Reconstruct $q_a=(1-c)R_a+c(1-L_a)$ and use the same decision rule. This is the binary form of the recovery decomposition. With only one wrong alternative there is no alternative-class distribution to learn. Keep the encoder identical to isolate the parameterization. This study cannot establish the value of competing class identities.

## 5. Policies and fair comparisons

Use costs 0, 0.005, **0.01**, 0.02, 0.05 and 0.10 in units of one correct answer. Charge once per reveal. At 0.01, 100 purchases cost one correct answer. Use one fixed quadrant per seed maximizing validation post-reveal accuracy.

| Policy | When to reveal | Where |
|---|---|---|
| Always stop | Never | — |
| Always fixed | Always | Validation winner |
| Uniform forced | Always | Exact average of four outcomes |
| Softmax, entropy, temperature, standalone certainty | Validation threshold | Validation winner |
| Minimal, recovery | Positive predicted net gain | Highest predicted q |
| Minimal fixed | Positive net gain for fixed quadrant | Validation winner |
| Minimal certainty threshold | Threshold on 1 − minimal c | Validation winner or highest minimal q, evaluated separately |
| Hindsight bound | Best realized net payoff including stop | Uses all labels and outcomes, infeasible at deployment |

For thresholds use uncertainty scores 1 − maximum softmax, predictive entropy, 1 − maximum temperature-scaled softmax and 1 − c. Fit one positive temperature per seed by validation preview NLL. For each score, selector and cost maximize validation utility over strict score > threshold, including always and never. Keep equal scores together and prefer fewer purchases on ties. Freeze thresholds for test. Binary softmax, entropy and positive temperature scaling induce the same ranking in exact arithmetic. Treat agreement as a check, not independent evidence.

Force one reveal for every image to compare localization at identical spend. For stopping, hold the minimal selector fixed and compare net gain against a threshold on its own c. For a second control hold the quadrant fixed and compare predicted gain with certainty alone. These comparisons separate policy effects from auxiliary training effects.

## 6. Estimands and uncertainty

Score $U_i=d_{i,chosen}-\lambda 1[chosen\ne0]$. Report accuracy, purchase rate, mean spend, utility, regret to hindsight, repairs and damage per image. Check that accuracy equals preview accuracy plus repairs minus damage. Compute uniform forced metrics as expectations. Report calibration of current and future correctness with Brier score and ten equal-width ECE bins, including the selected maximum q because selection can amplify optimistic errors. Plot mean realized gain against predicted best gross gain with bin counts.

At the primary price compute these paired differences on the same seed and image.

1. **Primary** — minimal utility minus standalone certainty threshold utility with fixed quadrant.
2. **Localization** — forced minimal accuracy minus forced fixed accuracy.
3. **Stopping** — minimal utility minus minimal certainty threshold utility with the same learned selector.
4. **Complexity** — recovery utility minus minimal utility.

Report each seed, mean, two-sided 95% Student t interval across ten paired seed means (9 df), and 2,000 paired crossed bootstrap replicates. Independently resample seed indices and image IDs with replacement, use their Cartesian product for both methods, then take percentile limits. Fix and report the bootstrap seed. Keep fitted validation decisions fixed. Intervals omit uncertainty from redrawing the training split. Do not count views or repeated seeds as distinct images.

Call the primary result supported only if both lower limits exceed zero. A practical target is +0.002 utility (two net correct answers per thousand). Distinguish reaching it in the point estimate from clearing it with both lower limits. All other contrasts, costs and strata are exploratory. A wide interval around zero leaves the comparison unresolved. Prefer the simpler model operationally if added complexity shows no clear gain, without claiming equivalence.

## 7. CIFAR-10H diagnostic

Use [the original CIFAR-10H release](https://github.com/jcpeterson/cifar-10h), file `data/cifar10h-counts.npy`. Verify the pinned SHA-256 in the launcher, 10,000 × 10 nonnegative counts, and index by **original test row**, never the position in the filtered subset. Join only after predictions are frozen. Keep CIFAR-10 hard labels for all accuracy and utility calculations.

Let $m=n_{cat}+n_{dog}$ and $p=n_{cat}/m$. For $m\ge10$ compute

$$
H=-p\log_2 p-(1-p)\log_2(1-p)
$$

with zero terms set to zero. Report the number excluded from this diagnostic and the fraction of votes outside the pair. Keep every image in the main analysis. Stratify by H = 0, 0 < H < 0.5 and H ≥ 0.5. Show unique image counts, current error, mean predicted doubt, predicted best gross gain, realized forced gain of the chosen quadrant and purchase rate at 0.01. Mark empty bins unavailable and flag bins under 30 images. Avoid assuming monotonicity.

Humans saw complete images and chose among ten classes. Conditioning their votes on cat/dog does not reproduce a binary forced-choice study. Unanimity may coexist with a wrong majority relative to the dataset label. A small gain could reflect missing useful evidence, a weak student or a weak selector. These data cannot identify irreducible uncertainty.

## 8. Acceptance and deliverables

- Smoke mode uses 100/50/20/20 disjoint training-pool images per class for student, observer, validation and simulated test, one epoch and no human data. Label all smoke outputs, isolate them and forbid publication.
- Check split disjointness, mask geometry, probability bounds, action ties, zero-cost and prohibitive-cost behavior, utility accounting, aligned IDs and deterministic seed pairing. Verify that changing hidden outcomes with predictions fixed cannot change deployed decisions.
- Run one worker per visible GPU, resume only compatible complete jobs, store raw arrays locally and report all ten seeds together. Missing human counts must stop the full report. Exclude raw data, arrays and logs from Git.
- Produce Markdown, compact JSON, configuration, accuracy versus mean spend, gain calibration and human disagreement figures. Include the costs, assumptions, limitations and conclusions for each contrast. Publish only explicit report artifacts when requested.
- If there is little room between a fixed reveal and hindsight, examine available headroom before adding models. If localization works but stopping fails, inspect calibration of selected gains. If stopping works but localization fails, try a simpler single acquisition action next. Prioritize replication before extending to text or longer sequences.

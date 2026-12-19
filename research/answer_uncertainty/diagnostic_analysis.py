"""Diagnose conditional repairability on archived preview predictions."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy

from minimal_doubt_analysis import calibration, interval
from resolvable_analysis import discrimination


def average_precision(score, outcome):
    """Compute stepwise average precision with a threshold per tied group."""
    positives = outcome.sum()
    if not positives:
        return None
    order = np.argsort(-score)
    ordered = score[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(order) - 1]
    hits = np.cumsum(outcome[order])[ends]
    return float(np.dot(np.diff(hits, prepend=0) / positives, hits / (ends + 1)))


def fit_logistic(features, outcome, evaluation, ridge=1.0):
    """Fit a validation-only logistic model with train-only standardization."""
    if not len(outcome):
        raise ValueError("No wrong validation previews for logistic calibration")
    prevalence = outcome.mean()
    if prevalence in (0, 1):
        return np.full(len(evaluation), prevalence)
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    rows = np.column_stack((np.ones(len(features)), (features - center) / scale))

    def objective(weights):
        logits = rows @ weights
        loss = np.sum(np.logaddexp(0, logits) - outcome * logits)
        gradient = rows.T @ (expit(logits) - outcome)
        loss += 0.5 * ridge * np.dot(weights[1:], weights[1:])
        gradient[1:] += ridge * weights[1:]
        return loss, gradient

    initial = np.zeros(rows.shape[1])
    initial[0] = np.log(prevalence / (1 - prevalence))
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Logistic calibration failed: {fit.message}")
    return expit(fit.x[0] + ((evaluation - center) / scale) @ fit.x[1:])


def score_features(run):
    margin = np.abs(np.diff(run["logits"].astype(float), axis=1)[:, 0])
    confidence = run["p"].astype(float)
    certainty = run["certainty"].astype(float)
    recovery = run["recovery"][:, 0].astype(float)
    minimal = run["minimal"][:, 0].astype(float)
    scores = dict(r=run["r"].astype(float), softmax_doubt=1 - confidence,
                  entropy=-xlogy(confidence, confidence) - xlogy(1-confidence, 1-confidence),
                  negative_margin=-margin, certainty_doubt=1-certainty,
                  recovery_doubt=1-recovery, minimal_doubt=1-minimal,
                  direct_max=run["direct"].max(axis=1).astype(float),
                  direct_mean=run["direct"].astype(float).mean(axis=1))
    confidence = np.column_stack((margin, certainty, recovery, minimal))
    return scores, np.column_stack((confidence, confidence ** 2))


def evaluate(run):
    test = run["test"]
    pred = run["pred"]
    wrong = pred[:, 0] != run["y"]
    success = (pred[:, 1:] == run["y"][:, None]).any(axis=1)
    flip = (pred[:, 1:] != pred[:, :1]).any(axis=1)
    np.testing.assert_array_equal(flip[wrong], success[wrong])
    np.testing.assert_array_equal(flip[~wrong], (pred[~wrong, 1:] != run["y"][~wrong,None]).any(1))
    val_wrong = ~test & wrong
    test_wrong = test & wrong
    outcome = success[test_wrong]
    if not len(outcome):
        raise ValueError("No wrong test previews to evaluate")
    scores, features = score_features(run)
    raw_r = scores["r"]
    nested = np.column_stack((features, raw_r, raw_r ** 2))

    def calibrate(design, ridge=1.0):
        return fit_logistic(design[val_wrong], success[val_wrong], design[test_wrong], ridge=ridge)

    ranking = {}
    for name, score in scores.items():
        prediction = calibrate(score[:, None])
        ranking[name] = dict(auroc=discrimination(score[test_wrong], outcome),
                             average_precision=average_precision(score[test_wrong], outcome),
                             calibrated=calibration(prediction, outcome))

    # A curved margin-only control avoids treating three monotone confidence
    # transforms as independent sources of information.
    margin_only = calibrate(features[:, [0, 4]])
    baseline = calibrate(features)
    augmented = calibrate(nested)
    prevalence = float(success[val_wrong].mean())
    difference = np.zeros(test.sum())
    difference[wrong[test]] = (baseline - outcome) ** 2 - (augmented - outcome) ** 2
    result = dict(seed=int(run["seed"]), validation_errors=int(val_wrong.sum()),
                  test_errors=int(test_wrong.sum()), validation_prevalence=prevalence,
                  test_prevalence=float(outcome.mean()), ranking=ranking,
                  raw_r=calibration(raw_r[test_wrong], outcome),
                  constant=calibration(np.full(len(outcome), prevalence), outcome),
                  margin_quadratic=calibration(margin_only, outcome),
                  confidence_only=calibration(baseline, outcome),
                  confidence_plus_r=calibration(augmented, outcome),
                  instability=dict(flip_rate=float(flip[test].mean()),
                                   auroc_correct=discrimination(raw_r[test & ~wrong], flip[test & ~wrong]),
                                   auroc_wrong=discrimination(raw_r[test_wrong], flip[test_wrong])))
    return result, difference, wrong[test]


def crossed_error_bootstrap(difference, wrong, draws=2000, seed=41217):
    """Resample seeds and shared image IDs, then average seed-specific error ratios."""
    n_seeds, n_images = difference.shape
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        seeds = rng.integers(n_seeds, size=n_seeds)
        images = rng.integers(n_images, size=n_images)
        counts = wrong[np.ix_(seeds, images)].sum(axis=1)
        if np.all(counts):
            totals = difference[np.ix_(seeds, images)].sum(axis=1)
            estimates.append(np.mean(totals / counts))
    return dict(ci95=np.quantile(estimates, [.025, .975]).tolist() if estimates else None,
                valid_draws=len(estimates), draws=draws, seed=seed)


def summarize(entries, smoke):
    per_seed, differences, wrong = zip(*(evaluate(run) for run in entries))
    differences, wrong = np.stack(differences), np.stack(wrong)
    effects = differences.sum(axis=1) / wrong.sum(axis=1)
    primary = interval(effects)
    primary["per_seed"] = effects.tolist()
    if not smoke:
        primary["crossed"] = crossed_error_bootstrap(differences, wrong)
    return dict(per_seed=per_seed, confidence_adjusted_brier_improvement=primary)


def _display(values):
    finite = [value for value in values if value is not None]
    return f"{np.mean(finite):.5f}" if finite else "—"


def report_rows(data):
    rows = []
    for pair, summary in data.items():
        records = summary["per_seed"]
        effect = summary["confidence_adjusted_brier_improvement"]
        rows += [f"## {pair}", "",
                 "| Score | AUROC | Average precision | Calibrated Brier | Calibrated ECE |",
                 "|---|---:|---:|---:|---:|"]
        for name in records[0]["ranking"]:
            values = [run["ranking"][name] for run in records]
            fields = [_display([value[key] for value in values]) for key in ("auroc", "average_precision")]
            fields += [_display([value["calibrated"][key] for value in values]) for key in ("brier", "ece")]
            rows.append("| " + " | ".join((name, *fields)) + " |")
        rows += ["", "| Probability | Brier | ECE |", "|---|---:|---:|"]
        for name in ("raw_r", "constant", "margin_quadratic", "confidence_only", "confidence_plus_r"):
            fields = [_display([run[name][key] for run in records]) for key in ("brier", "ece")]
            rows.append("| " + " | ".join((name, *fields)) + " |")
        val_prevalence = _display([run["validation_prevalence"] for run in records])
        test_prevalence = _display([run["test_prevalence"] for run in records])
        rows += ["", f"Mean repairability prevalence {val_prevalence} on wrong validation previews "
                  f"and {test_prevalence} on wrong test previews.",
                  f"Mean paired conditional Brier improvement {effect['mean']:+.5f}."]
        if effect["t95"] is not None:
            t_low, t_high = effect["t95"]
            rows.append(f"Paired t 95% interval [{t_low:+.5f}, {t_high:+.5f}].")
        crossed = effect.get("crossed")
        if crossed and crossed["ci95"] is not None:
            low, high = crossed["ci95"]
            rows.append(f"Crossed bootstrap 95% interval [{low:+.5f}, {high:+.5f}] "
                        f"from {crossed['valid_draws']}/{crossed['draws']} draws.")
        elif crossed:
            rows.append("The crossed bootstrap yielded no draws with errors in every sampled seed.")
        if crossed and pair == 'auto_truck':
            if crossed['valid_draws'] < 1900:
                rows.append('Insufficient defined resamples for a primary conclusion.')
            elif min(crossed['ci95'][0],effect['t95'][0]) > 0:
                rows.append('Both intervals support incremental value for r beyond the fitted confidence baseline.')
            else:
                rows.append('The primary diagnostic did not establish an incremental benefit of r.')
        instability = [_display([run["instability"][key] for run in records])
                       for key in ("flip_rate", "auroc_correct", "auroc_wrong")]
        rows += ["", f"Any-flip rate across test previews {instability[0]}. "
                  f"AUROC of r for an eventual flip {instability[1]} on correct previews "
                  f"and {instability[2]} on wrong previews.", ""]
    return rows


def analyze(runs, out, smoke):
    from diagnostic_localization import analyze as localize

    out.mkdir(parents=True, exist_ok=True)
    pairs = {pair: summarize(entries, smoke) for pair, entries in runs.items()}
    localization, localization_lines = localize(runs, out, smoke)
    summary = dict(smoke=smoke, primary_pair="auto_truck", pairs=pairs, localization=localization)
    lines = ["# Stage A diagnostics", ""]
    if smoke:
        lines += ["**Smoke run using training-pool holdouts.**", ""]
    lines += [
        "The repairability outcome is whether at least one of the four reveals corrects a wrong preview. "
        "Rankings and probability metrics use wrong test previews and are averaged across seeds. "
        "Average precision uses one threshold per tied group. ECE uses ten equal-width bins.", "",
        "Each score is calibrated by a one-feature logistic fit on wrong validation previews. "
        "The constant is their repairability prevalence. The margin-only control fits a quadratic in absolute margin. The confidence model uses absolute logit margin, "
        "standalone certainty, recovery preview certainty, minimal preview certainty, and their squares. "
        "The augmented model adds r and its square. All logistic fits standardize features on their fit "
        "subset and use ridge strength 1 on summed negative log-likelihood with a free intercept.", "",
        "The primary comparison is Automobile vs Truck conditional Brier improvement from adding r. "
        "The crossed bootstrap resamples seeds and shared test image IDs, including correct previews, "
        "and recomputes each seed's mean among sampled wrong previews. Draws missing errors in a "
        "sampled seed are omitted. The instability and localization analyses are exploratory.", "",
    ]
    lines += report_rows(pairs) + localization_lines
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary

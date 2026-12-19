"""Locked-test analysis for minimal doubt and recovery heads."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t

COSTS = (0., .005, .01, .02, .05, .10)
PRIMARY = .01
QUADRANTS = ('TL', 'TR', 'BL', 'BR')


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(mean=None, t95=None, n=0)
    mean = float(values.mean())
    half = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
    return dict(mean=mean, t95=None if half is None else [mean - half, mean + half], n=len(values))


def crossed_bootstrap(differences, draws=2000):
    """Resample seed identities and shared image identities independently and jointly."""
    data = np.asarray(differences, dtype=float)
    ns, ni = data.shape
    rng = np.random.default_rng(41217)
    estimates = np.empty(draws)
    for i in range(draws):
        selected_seeds = rng.integers(ns, size=ns)
        selected_images = rng.integers(ni, size=ni)
        estimates[i] = data[selected_seeds][:, selected_images].mean()
    return np.quantile(estimates, [.025, .975]).tolist()


def threshold(score, gain, cost):
    """Max utility on validation, strictly greater score, ties prefer fewer reveals."""
    order = np.argsort(-score, kind='stable')
    sorted_scores = score[order]
    group_end = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(score) - 1]
    values = np.r_[0., np.cumsum(gain[order])[group_end] - cost * (group_end + 1)]
    best = int(np.argmax(values.round(10)))
    if best == 0:
        return float(sorted_scores[0])
    if best == len(group_end):
        return -1.0  # All uncertainty scores are nonnegative.
    return float(sorted_scores[group_end[best - 1] + 1])


def temp_scale(logits, y, val):
    def loss(log_temp):
        z = logits[val] / np.exp(log_temp)
        return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), y[val]])
    result = minimize_scalar(loss, bounds=(-6., 6.), method='bounded')
    temperature = float(np.exp(result.x))
    z = logits / temperature
    return np.exp(z - logsumexp(z, axis=1, keepdims=True)).max(axis=1), temperature


def bin_stats(prob, outcome, bounds):
    group = np.clip(np.searchsorted(bounds, prob, side='right') - 1, 0, len(bounds) - 2)
    return [dict(n=int(mask.sum()), prediction=float(prob[mask].mean()) if mask.any() else None,
                 observed=float(outcome[mask].mean()) if mask.any() else None)
            for i in range(len(bounds) - 1) for mask in [group == i]]


def calibration(prob, outcome):
    prob, outcome = prob.ravel(), outcome.ravel()
    bins = bin_stats(prob, outcome, np.linspace(0, 1, 11))
    return dict(brier=float(np.mean((prob - outcome) ** 2)),
                ece=float(sum(b['n'] * abs(b['prediction'] - b['observed']) for b in bins if b['n']) / len(prob)),
                bins=bins)


def evaluate_run(run):
    order = np.argsort(run['ids'])
    a = {k: np.asarray(v)[order] for k, v in run.items() if np.asarray(v).ndim and len(v) == len(order)}
    test = a['test'].astype(bool)
    val = ~test
    y = a['y'].astype(int)
    correct = (a['pred'] == y[:, None]).astype(float)
    current = correct[:, 0]
    forced = correct[:, 1:]
    gains = forced - current[:, None]
    fixed = int(np.argmax(forced[val].mean(axis=0)))
    rows = np.arange(len(y))
    minimal, recovery = a['minimal'], a['recovery']
    select = minimal[:, 1:].argmax(axis=1)
    recovery_select = recovery[:, 1:].argmax(axis=1)
    gross = minimal[rows, 1 + select] - minimal[:, 0]
    recovery_gross = recovery[rows, 1 + recovery_select] - recovery[:, 0]
    confidence = np.clip(a['p'].astype(float), 1e-12, 1 - 1e-12)
    temperature_confidence, temperature = temp_scale(a['logits'].astype(float), y, val)
    scores = {
        'threshold_softmax': 1 - confidence,
        'threshold_entropy': -(confidence * np.log2(confidence) + (1 - confidence) * np.log2(1 - confidence)),
        'threshold_temperature': 1 - temperature_confidence,
        'threshold_certainty': 1 - a['certainty'],
        'threshold_minimal_c': 1 - minimal[:, 0],
        'threshold_minimal_selected': 1 - minimal[:, 0],
    }
    recorded = {}
    thresholds = {}
    utilities = {}
    forced_test = forced[test]
    comparisons_forced = (forced[rows, select] - forced[:, fixed])[test]
    for cost in COSTS:
        oracle_gain = np.maximum(0, gains.max(axis=1) - cost)
        oracle = current + oracle_gain
        metrics = {}
        per_image = {}
        cutoffs = {}

        def add(name, gate, choice, forced_accuracy=None):
            gate = np.broadcast_to(gate, current.shape).astype(float)
            if choice is None:  # Uniform random forced, integrated exactly over four patches.
                acquired = forced.mean(axis=1)
            else:
                acquired = forced[rows, choice]
            outcome = current + gate * (acquired - current)
            utility = outcome - cost * gate
            repairs = gate * (1 - current) * acquired
            damage = gate * current * (1 - acquired)
            metrics[name] = {k: float(v[test].mean()) for k, v in dict(
                accuracy=outcome, reveal=gate, spend=cost*gate, utility=utility, regret=oracle - utility,
                repair=repairs, damage=damage, forced_accuracy=acquired).items()}
            per_image[name] = utility[test]

        add('stop', False, fixed)
        add('always_fixed', True, fixed)
        add('uniform_forced', True, None)
        add('oracle', gains.max(axis=1) > cost, gains.argmax(axis=1))
        add('minimal', gross > cost, select)
        add('minimal_fixed', minimal[:, 1 + fixed] - minimal[:, 0] > cost, fixed)
        add('recovery', recovery_gross > cost, recovery_select)
        for name, score in scores.items():
            score = score.astype(float)
            choice = select if name == 'threshold_minimal_selected' else fixed
            gain = gains[rows, choice]
            cutoff = threshold(score[val], gain[val], cost)
            cutoffs[name] = cutoff
            add(name, score > cutoff, choice)
        recorded[str(cost)] = metrics
        thresholds[str(cost)] = cutoffs
        utilities[str(cost)] = per_image

    selected_correct = forced[rows, select]
    human = np.asarray(a['human'])
    human_groups = [human == 0, (human > 0) & (human < .5), (human >= .5) & (human <= 1)]
    human_stats = []
    for group in human_groups:
        mask = test & group
        human_stats.append(dict(n=int(mask.sum()), **{
            k: float(v[mask].mean()) if mask.any() else None for k, v in dict(
                current_error=1-current, predicted_error=1-minimal[:, 0], predicted_gain=gross,
                observed_gain=selected_correct-current, reveal=(gross > PRIMARY)).items()}))
    calibrations = {'softmax_c': calibration(confidence[test], current[test]),
                    'temperature_c': calibration(temperature_confidence[test], current[test]),
                    'certainty_c': calibration(a['certainty'][test], current[test])}
    gain_bins = {}
    for name, head, selected in [('minimal', minimal, select), ('recovery', recovery, recovery_select)]:
        calibrations[f'{name}_c'] = calibration(head[test, 0], current[test])
        calibrations[f'{name}_q'] = calibration(head[test, 1:], forced_test)
        calibrations[f'{name}_selected_q'] = calibration(head[rows, 1 + selected][test], forced[rows, selected][test])
        gain_bins[name] = bin_stats((head[rows, 1 + selected] - head[:, 0])[test],
                                    gains[rows, selected][test], np.linspace(-1, 1, 21))
    return dict(test_ids=a['ids'][test], policy=recorded, threshold=thresholds, fixed_quadrant=QUADRANTS[fixed],
                temperature=temperature, utilities=utilities, forced_contrast=comparisons_forced,
                human=human_stats, calibration=calibrations, gain_bins=gain_bins,
                n_test=int(test.sum()), n_validation=int(val.sum()))


def analyze(runs, out: Path, smoke: bool):
    out.mkdir(parents=True, exist_ok=True)
    evaluated = [evaluate_run(run) for run in runs]
    if any(not np.array_equal(r['test_ids'], evaluated[0]['test_ids']) for r in evaluated):
        raise ValueError('Crossed bootstrap requires a shared test set with identical original image IDs across seeds.')
    names = list(evaluated[0]['policy'][str(PRIMARY)])
    summary = dict(smoke=bool(smoke), n_seeds=len(runs), costs=list(COSTS), primary_cost=PRIMARY,
                   practical_utility_difference=.002, bootstrap_draws=2000,
                   n_test=evaluated[0]['n_test'], n_validation=evaluated[0]['n_validation'])
    summary['policy'] = {str(cost): {name: {metric: interval([r['policy'][str(cost)][name][metric] for r in evaluated])
         for metric in evaluated[0]['policy'][str(cost)][name]} for name in names} for cost in COSTS}
    primary_utilities = [r['utilities'][str(PRIMARY)] for r in evaluated]
    differences = {
        'minimal_minus_threshold_certainty': [r['minimal'] - r['threshold_certainty'] for r in primary_utilities],
        'forced_minimal_selector_minus_fixed': [r['forced_contrast'] for r in evaluated],
        'minimal_minus_same_selector_threshold': [r['minimal'] - r['threshold_minimal_selected'] for r in primary_utilities],
        'recovery_minus_minimal': [r['recovery'] - r['minimal'] for r in primary_utilities],
        'minimal_minus_minimal_fixed': [r['minimal'] - r['minimal_fixed'] for r in primary_utilities],
    }
    summary['contrasts'] = {name: dict(**interval([d.mean() for d in diffs]),
                                     paired_means=[float(d.mean()) for d in diffs], crossed95=crossed_bootstrap(diffs)) for name, diffs in differences.items()}
    summary['calibration'] = {name: {metric: interval([r['calibration'][name][metric] for r in evaluated])
        for metric in ('brier', 'ece')} for name in evaluated[0]['calibration']}
    summary['human_bins'] = {label: dict(count_per_seed=[r['human'][i]['n'] for r in evaluated],
                 **{key: interval([r['human'][i][key] if r['human'][i][key] is not None else np.nan for r in evaluated])
                    for key in ('current_error', 'predicted_error', 'predicted_gain', 'observed_gain', 'reveal')})
                 for i, label in enumerate(('H=0', '0<H<.5', '.5≤H≤1'))}
    summary['bootstrap_seed'] = 41217
    if not smoke:
        votes = runs[0]['votes'][runs[0]['test']]
        summary['outside_pair'] = float(1 - votes[:, [3, 5]].sum() / votes.sum())
        summary['excluded'] = int((votes[:, [3, 5]].sum(1) < 10).sum())
    summary['per_seed'] = [{k: v for k, v in r.items() if k not in ('test_ids', 'utilities', 'forced_contrast')} for r in evaluated]
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    figures(summary, evaluated, out)
    report(summary, out)
    return summary


def figures(summary, evaluated, out):
    fig, ax = plt.subplots(figsize=(8.5, 5.4), layout='constrained')
    plotted = ['stop', 'always_fixed', 'uniform_forced', 'oracle', 'threshold_certainty',
               'threshold_minimal_selected', 'minimal', 'minimal_fixed', 'recovery']
    for name in plotted:
        x = [cost * summary['policy'][str(cost)][name]['reveal']['mean'] for cost in COSTS]
        y = [summary['policy'][str(cost)][name]['accuracy']['mean'] for cost in COSTS]
        ax.plot(x, y, 'o-', label=name.replace('_', ' '), markersize=4)
    ax.set(xlabel='Mean acquisition cost per image', ylabel='Accuracy', title='Accuracy vs acquisition spend')
    ax.legend(fontsize=8, loc='best')
    fig.savefig(out / 'accuracy_cost.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.4), layout='constrained')
    ax.plot([-1, 1], [-1, 1], ':', color='gray', label='Perfect calibration')
    for name in ('minimal', 'recovery'):
        points = []
        for i in range(20):
            bins = [r['gain_bins'][name][i] for r in evaluated]
            populated = [b for b in bins if b['n']]
            if populated:
                count = sum(b['n'] for b in populated)
                points.append((sum(b['n'] * b['prediction'] for b in populated) / count,
                               sum(b['n'] * b['observed'] for b in populated) / count, count))
        if points:
            p, o, n = np.asarray(points).T
            ax.plot(p, o, '-', label=name)
            ax.scatter(p, o, s=12 + 80 * n / n.max())
            for x, y, count in points:
                ax.annotate(str(count), (x, y), xytext=(0, 7 if name == 'minimal' else -12),
                            textcoords='offset points', ha='center', fontsize=7)
    ax.set(xlabel='Predicted best gross gain', ylabel='Observed selected forced gain',
           title='Gain calibration after quadrant selection', xlim=(-1, 1), ylim=(-1, 1))
    ax.legend()
    fig.savefig(out / 'gain_calibration.png', dpi=160)
    plt.close(fig)

    if not summary['smoke']:
        fig, ax = plt.subplots(figsize=(8.5, 5), layout='constrained')
        strata = summary['human_bins']
        x = np.arange(len(strata))
        metrics = ('current_error', 'predicted_error', 'predicted_gain', 'observed_gain', 'reveal')
        for i, key in enumerate(metrics):
            y = [s[key]['mean'] if s[key]['mean'] is not None else np.nan for s in strata.values()]
            ax.bar(x + .15 * (i - 2), y, width=.14, label=key.replace('_', ' '))
        ax.set_xticks(x, [f'{label}\n(n={s["count_per_seed"][0]})' for label, s in strata.items()])
        ax.set(ylabel='Mean across seeds', title='Human uncertainty strata, primary acquisition cost')
        ax.legend(fontsize=8)
        fig.savefig(out / 'human_strata.png', dpi=160)
        plt.close(fig)


def fmt(value):
    return '—' if value is None else f'{value:.4f}'


def fmt_ci(bounds):
    return '—' if bounds is None else f'[{fmt(bounds[0])}, {fmt(bounds[1])}]'


def report(summary, out):
    lines = ['# Minimal doubt and recovery experiment', '']
    if summary['smoke']:
        lines.extend(['**Smoke run — reduced setup, for execution verification only.**', ''])
    lines.extend([f"Seeds: {summary['n_seeds']}. Per seed: {summary['n_validation']} validation and "
                  f"{summary['n_test']} locked-test images. Primary reveal cost: {PRIMARY:.3f} per action.", '',
                  'Utility is final classification correctness minus acquisition cost. The fixed quadrant and uncertainty '
                  'thresholds are selected on validation, separately for each seed. The threshold reveals on strictly '
                  'greater uncertainty and validation utility ties prefer fewer reveals. Uniform forced acquisition uses '
                  'the exact expectation over four quadrants. The realized oracle is an upper bound based on outcomes.', '',
                  '## Primary and secondary paired contrasts', '',
                  '| Contrast | Mean difference | Seed-level t95 | Crossed seed/image bootstrap 95% |',
                  '|---|---:|---|---|'])
    labels = {
        'minimal_minus_threshold_certainty': 'Primary: minimal vs standalone certainty threshold (utility)',
        'forced_minimal_selector_minus_fixed': 'Forced minimal selector vs fixed quadrant (accuracy)',
        'minimal_minus_same_selector_threshold': 'Minimal vs certainty threshold, same selector (utility)',
        'recovery_minus_minimal': 'Recovery vs minimal (utility)',
        'minimal_minus_minimal_fixed': 'Minimal vs its fixed-quadrant variant (utility)',
    }
    for name, stats in summary['contrasts'].items():
        lines.append(f"| {labels[name]} | {fmt(stats['mean'])} | {fmt_ci(stats['t95'])} | {fmt_ci(stats['crossed95'])} |")
    primary = summary['contrasts']['minimal_minus_threshold_certainty']
    lower, upper = primary['crossed95']
    margin = summary['practical_utility_difference']
    if summary['smoke']:
        result = 'Execution check only. No scientific inference.'
    else:
        floor = min(lower, primary['t95'][0])
        result = ('Both lower limits exceed zero.' if floor > 0 else
                  'The prespecified requirement for a positive effect was not met.')
        result += (' The point estimate reaches' if primary['mean'] >= margin else
                   ' The point estimate falls below') + f' the practical target of {margin:.3f}.'
        result += (' Both lower limits exceed that target.' if floor > margin else
                   ' The intervals do not jointly establish a gain above that target.')
        for name, stats in list(summary['contrasts'].items())[1:]:
            direction = ('positive' if min(stats['t95'][0], stats['crossed95'][0]) > 0 else
                         'negative' if max(stats['t95'][1], stats['crossed95'][1]) < 0 else 'uncertain')
            result += chr(10)*2 + labels[name] + f' has a difference classified as {direction} (exploratory).'
    lines.extend(['', result, '', 'The paired crossed bootstrap includes 2,000 draws (seed 41217) resampling common image IDs and seed IDs independently. '
                  'The seed-level t interval treats seeds as independent runs on the shared test set. Both intervals condition on a fixed training split and validation decisions. They are descriptive '
                  'in smoke mode, and the secondary contrasts are exploratory.', '',
                  '## Policies on locked test', '',
                  'Each entry is a mean across seeds. Repair and damage are per-image rates. Forced accuracy evaluates each '
                  'selector as if acquisition occurred for every image, regardless of the stopping policy.', ''])
    for cost in COSTS:
        lines.extend([f'### Reveal cost {cost:.3f}', '',
                      '| Policy | Accuracy | Reveal rate | Spend | Utility | Regret | Repair | Damage | Forced accuracy |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for name, metrics in summary['policy'][str(cost)].items():
            values = ' | '.join(fmt(metrics[key]['mean']) for key in ('accuracy', 'reveal', 'spend', 'utility', 'regret', 'repair', 'damage', 'forced_accuracy'))
            lines.append(f"| {name.replace('_', ' ')} | {values} |")
        lines.append('')
    lines.extend(['![Accuracy and cost](accuracy_cost.png)', '', '## Calibration', '',
                  'ECE uses ten equal-width probability bins. The selected q calibration uses the argmax-selected quadrant '
                  'for all test images, and the all-q calibration pools the four quadrants of all test images.', '',
                  '| Prediction | Brier | ECE |', '|---|---:|---:|'])
    for name, metrics in summary['calibration'].items():
        lines.append(f"| {name.replace('_', ' ')} | {fmt(metrics['brier']['mean'])} | {fmt(metrics['ece']['mean'])} |")
    lines.extend(['', '![Gain calibration](gain_calibration.png)', '',
                  '## Human uncertainty diagnostic', ''])
    if summary['smoke']:
        lines.append('Human entropy is unavailable in this smoke run.')
    else:
        lines.extend([f"Excluded {summary['excluded']} images from this diagnostic. Votes outside the pair account for "
                      f"{summary['outside_pair']:.2%} of all votes. Humans judged full images across ten classes.", '',
                      'Human entropy is measured in bits after normalizing cat/dog votes, requiring at least ten cat/dog votes. '
                      'Images lacking sufficient votes are excluded from this diagnostic. Mean predicted and observed gains are '
                      'evaluated under forced acquisition of the minimal-selected quadrant. Reveal rate uses the minimal policy at cost 0.01.', '',
                      '| Entropy | Images per seed | Current error | Predicted error | Predicted gain | Actual gain | Reveal rate |',
                      '|---|---|---:|---:|---:|---:|---:|'])
        for label, group in summary['human_bins'].items():
            values = ' | '.join(fmt(group[key]['mean']) for key in ('current_error', 'predicted_error', 'predicted_gain', 'observed_gain', 'reveal'))
            if group['count_per_seed'][0] < 30:
                label += ' (sparse)'
            lines.append(f"| {label} | {group['count_per_seed'][0]} | {values} |")
        lines.extend(['', '![Human uncertainty strata](human_strata.png)'])
    lines.extend(['', '## Scope and interpretation', '',
                  'The results characterize frozen students on a binary cat/dog image task with one prespecified quadrant acquisition. '
                  'The results depend on available students, image distribution, reveal geometry and the chosen acquisition costs. '
                  'The recovery head parameterizes repair and damage of the current prediction, potentially trading calibration against '
                  'additional conditional estimation. The forced selector contrast isolates patch choice, and the same-selector '
                  'threshold contrast evaluates the cost-sensitive stopping rule conditional on that selector. Human entropy strata '
                  'are observational diagnostics subject to vote availability, class conditioning and differences in image difficulty. '
                  'The realized oracle assumes access to all potential outcomes and expresses headroom rather than a deployable method.', '',
                  'Per-seed metrics, fitted thresholds, fixed quadrants, calibration bins and interval details are in `summary.json`.'])
    if summary['smoke']:
        lines = [line.replace('locked-test', 'simulated test').replace('locked test', 'simulated test') for line in lines]
    (out / 'report.md').write_text('\n'.join(lines) + '\n')

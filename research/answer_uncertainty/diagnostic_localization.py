"""Forced quadrant comparisons. The same image may be repairable in only some seeds."""
import numpy as np

from minimal_doubt_analysis import crossed_bootstrap, interval, fmt, fmt_ci, plt
from resolvable_analysis import scores, mean, GROUPS


def choices(run, spatial=False):
    correct = (run['pred'] == run['y'][:, None]).astype(int)
    test = run['test']
    val = ~test
    views = correct[:, 1:]
    fixed = views[val].sum(0).argmax()
    # Pick the best fixed repair quadrant separately from the accuracy winner.
    repair = views[val & (correct[:, 0] == 0)].sum(0).argmax()
    policies = dict(random=views.mean(1), fixed=views[:, fixed], fixed_repair=views[:, repair])
    estimates = ({name: run[name] for name in ('baseline','global_control','spatial4','spatial8','shuffle8')}
                 if spatial else dict(factored=scores(run, 0)['factored']))
    for name, gain in estimates.items():
        policies[name] = views[np.arange(len(test)), gain.argmax(1)]
    return correct[test], {name: v[test] for name,v in policies.items()}


def paired(values, smoke, eligible=None):
    values = np.asarray(values, float)
    if eligible is None:
        means = values.mean(1)
        ci = None if smoke else crossed_bootstrap(values)
    else:
        eligible = np.asarray(eligible, bool)
        means = [mean(row[m]) for row, m in zip(values,eligible)]
        ci = None
        if not smoke and None not in means:
            # Restrict columns to the common stratum before this function.
            rng = np.random.default_rng(41217)
            ns, ni = values.shape
            samples = []
            masked = values * eligible
            for _ in range(2000):
                seeds, ids = rng.integers(ns, size=ns), rng.integers(ni, size=ni)
                den = eligible[seeds][:,ids].sum(1)
                if den.min():
                    samples.append(float((masked[seeds][:,ids].sum(1)/den).mean()))
            if len(samples) >= 1900:
                ci = np.quantile(samples, [.025,.975]).tolist()
    result = interval([np.nan if x is None else x for x in means])
    valid = len(samples) if eligible is not None and not smoke and None not in means else None
    return dict(**result, seeds=list(means), crossed=ci, valid_conditional_draws=valid)


def localize(runs, smoke, spatial=False):
    outcomes = [choices(run, spatial) for run in runs]
    current = np.stack([d[:,0] for d,_ in outcomes])
    k = np.stack([d[:,1:].sum(1) for d,_ in outcomes])
    opportunities = (current == 0) & (k > 0)
    human = runs[0]['human'][runs[0]['test']]
    for run in runs:
        np.testing.assert_array_equal(run['ids'][run['test']], runs[0]['ids'][runs[0]['test']])
        np.testing.assert_array_equal(run['human'][run['test']], human)
    names = outcomes[0][1].keys()
    results = {}
    for label, m in zip(GROUPS, (np.ones(len(human),bool), human==0,
                                 (human>0)&(human<.5), human>=.5)):
        if not m.any():
            continue
        eligible = opportunities[:,m]
        y = {name: np.stack([p[name][m] for _,p in outcomes]) for name in names}
        stats = {}
        for name, after in y.items():
            capture = [mean(a[e]) for a,e in zip(after, eligible)]
            stats[name] = dict(accuracy=float(after.mean()), capture=mean([x for x in capture if x is not None]),
                repair=float((after*(1-current[:,m])).mean()), damage=float(((1-after)*current[:,m]).mean()),
                capture_per_seed=capture, accuracy_per_seed=after.mean(1).tolist())
        main = 'spatial8' if spatial else 'factored'
        comparisons = {}
        for name in names:
            if name == main:
                continue
            delta = y[main]-y[name]
            comparisons[name] = dict(accuracy=paired(delta,smoke), capture=paired(delta,smoke,eligible))
        results[label] = dict(n=int(m.sum()), opportunities=eligible.sum(1).tolist(),
                              stats=stats, comparisons=comparisons)
    return results


def render(groups, main, smoke, out):
    lines = ['','## Forced localization','',
             'Capture measures success among wrong previews for which at least one quadrant works. '
             'Uniform choice succeeds with probability K/4 when K reveals work. Fixed and fixed_repair '
             'maximize validation accuracy and repairs respectively. All figures use one reveal per image. '
             'Repair and damage rates use every image in the group.','']
    fig, axes = plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax, (pair, data) in zip(axes, groups.items()):
        title = pair.replace('_',' vs ').title()
        lines += ['### '+title,'','| Group | Policy | Accuracy | Repair | Damage | Capture |',
                  '|---|---|---:|---:|---:|---:|']
        for label, row in data.items():
            if row['n'] < 30 or min(row['opportunities']) < 30:
                label += ' (sparse)'
            for name, s in row['stats'].items():
                lines.append(f"| {label} ({row['n']}) | {name} | {fmt(s['accuracy'])} | {fmt(s['repair'])} | {fmt(s['damage'])} | {fmt(s['capture'])} |")
        lines += ['', f'Paired differences for {main} minus each comparator. Crossed intervals resample seeds and common image IDs. '
                  'Capture denominators are recomputed for each sampled seed. Sparse intervals may be unavailable.', '',
                  '| Group | Comparator | Accuracy Δ | Crossed 95% | Capture Δ | Crossed 95% |',
                  '|---|---|---:|---|---:|---|']
        for label, row in data.items():
            for name, comp in row['comparisons'].items():
                a, c = comp['accuracy'], comp['capture']
                lines.append(f"| {label} | {name} | {fmt(a['mean'])} | {fmt_ci(a['crossed'])} | {fmt(c['mean'])} | {fmt_ci(c['crossed'])} |")
        lines += ['']
        labels = list(data)
        names = list(data['All']['stats'])
        for i,name in enumerate(names):
            x = np.arange(len(labels)) + .78*((i+.5)/len(names)-.5)
            vals = [data[k]['stats'][name]['capture'] for k in labels]
            ax.bar(x,[np.nan if v is None else v for v in vals],width=.76/len(names),label=name)
        ax.set_xticks(range(len(labels)),labels)
        ax.set(title=title,ylim=(0,1),ylabel='Capture conditional on an opportunity')
        ax.legend(ncol=2,fontsize=8)
    if smoke:
        fig.suptitle('Smoke test only')
    fig.savefig(out/'localization.png',dpi=160)
    plt.close(fig)
    return lines+['![Forced localization](localization.png)','']


def analyze(runs,out,smoke):
    groups = {pair:localize(r,smoke) for pair,r in runs.items()}
    return groups,render(groups,'factored',smoke,out)

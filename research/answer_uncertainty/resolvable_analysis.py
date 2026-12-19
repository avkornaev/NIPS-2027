"""One-reveal decisions and paired analysis for the resolvable uncertainty study."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from minimal_doubt_analysis import (COSTS, PRIMARY, calibration, crossed_bootstrap,
                                    fmt, fmt_ci, interval, plt, threshold)

BUDGETS = (0, .1, .25, .5, .75, 1)
GROUPS = ('All', 'H=0', '0<H<0.5', 'H≥0.5')


def mean(x):
    return float(np.mean(x)) if len(x) else None


def discrimination(p, y):
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    return float((rankdata(p)[y == 1].sum() - positives*(positives+1)/2) / (positives*negatives))


def decompose(d, choice, buy, mask):
    current = d[mask, 0]
    k = d[mask, 1:].sum(1)
    after = d[mask, 1:][np.arange(len(k)), choice[mask]]
    wrong = current == 0
    opportunity = wrong & (k > 0)
    missed = opportunity & (after == 0)
    damage = (current == 1) & (after == 0)
    np.testing.assert_array_equal(after-current, opportunity.astype(int)-missed-damage)
    return dict(n=len(k), error=mean(wrong), available=mean(opportunity), missed=mean(missed),
                damage=mean(damage), forced_gain=mean(after-current), purchase=mean(buy[mask]),
                repairable_given_error=mean(opportunity[wrong]), capture=mean(after[opportunity]),
                k_counts=np.bincount(k[wrong], minlength=5).tolist())


def strata(run, choice, buy):
    h = run['human']
    d = (run['pred'] == run['y'][:, None]).astype(int)
    masks = (run['test'], h == 0, (h > 0) & (h < .5), h >= .5)
    return {name: decompose(d, choice, buy, mask & run['test'])
            for name, mask in zip(GROUPS, masks)}


def summarize_groups(records):
    result = {}
    for group in GROUPS:
        rows = [r[group] for r in records]
        if len(set(r['n'] for r in rows)) != 1:
            raise ValueError('Different human strata across seeds')
        result[group] = {k: mean([r[k] for r in rows if r[k] is not None])
                         for k in rows[0] if k not in ('n', 'k_counts')}
        result[group]['n'] = rows[0]['n']
    return result


def group_table(groups):
    lines = ['| Group | Images | Error | Available | Missed | Damage | Forced gain | Repairable given error | Capture | Purchase |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in groups.items():
        fields = ('error','available','missed','damage','forced_gain','repairable_given_error','capture','purchase')
        n = row['n']
        lines.append('| ' + ' | '.join([name, str(n) + (' (sparse)' if n < 30 else '')] +
                                       [fmt(row[k]) for k in fields]) + ' |')
    return lines


def audit(runs, out):
    """Check historical inputs against the published metrics before decomposing."""
    old = json.loads((Path(__file__).parent/'minimal_doubt_results/summary.json').read_text())
    records = []
    if len(runs) != 10:
        raise ValueError('Need all ten original seeds for audit')
    for run, previous in zip(runs, old['per_seed']):
        q = run['minimal']
        choice = q[:, 1:].argmax(1)
        buy = q[:, 1:].max(1) - q[:, 0] > PRIMARY
        rows = strata(run, choice, buy)
        p = previous['policy'][str(PRIMARY)]
        np.testing.assert_allclose([rows['All']['error'], rows['All']['purchase'], rows['All']['forced_gain']],
                                   [1-p['stop']['accuracy'], p['minimal']['reveal'],
                                    p['minimal']['forced_accuracy']-p['stop']['accuracy']], atol=1e-10)
        for group, ref in zip(GROUPS[1:], previous['human']):
            np.testing.assert_allclose([rows[group][key] for key in ('n','error','forced_gain','purchase')],
                                       [ref[key] for key in ('n','current_error','observed_gain','reveal')], atol=1e-10)
        records.append(rows)
    out.mkdir(parents=True, exist_ok=True)
    groups = summarize_groups(records)
    write(out, dict(per_seed=records, groups=groups),
          ['# Historical Cat vs Dog audit', '', 'All ten seeds matched published outcomes. Forced gain equals available repairs minus misses and damage. Purchase refers to the optional policy at cost 0.01.', ''] + group_table(groups))


def scores(run, prevalence):
    c = run['recovery'][:, :1].astype(float)
    r = run['r'][:, None]
    damage = c * run['damage']
    return dict(direct=(1-c)*run['direct']-damage,
                factored=(1-c)*r*run['u']-damage,
                constant=(1-c)*prevalence*run['u']-damage,
                recovery=(1-c)*run['repair']-damage,
                minimal=run['minimal'][:, 1:]-run['minimal'][:, :1],
                gain=run['gain'][:, :, 2]-run['gain'][:, :, 0])


def allocate(score, ids, fraction):
    gate = np.zeros(len(ids), bool)
    gate[np.lexsort((ids, -score))[:round(fraction*len(ids))]] = True
    return gate


def evaluate(run):
    test = run['test']
    val = ~test
    d = (run['pred'] == run['y'][:, None]).astype(int)
    wrong = d[:, 0] == 0
    any_success = d[:, 1:].max(1)
    mask = test & wrong
    prevalence = mean(any_success[val & wrong])
    if prevalence is None:
        raise ValueError('No validation errors to estimate base rate')
    r = run['r'].astype(float)
    c = run['recovery'][:, 0].astype(float)
    diagnostics = dict(prevalence=prevalence, errors=int(mask.sum()),
                       auc=discrimination(r[mask], any_success[mask]),
                       conditional=calibration(r[mask], any_success[mask]) if mask.any() else None,
                       base_brier=mean((any_success[mask]-prevalence)**2),
                       opportunity=calibration(((1-c)*r)[test], (wrong*any_success)[test]),
                       incoherent=mean(run['u'][test].sum(1) < 1))
    fixed = int(d[val, 1:].mean(0).argmax())
    pred = scores(run, prevalence)
    choice = {k: v.argmax(1) for k, v in pred.items()}
    rank = {k: v.max(1) for k, v in pred.items()}
    for key in ('stop','fixed','certainty'):
        choice[key] = np.full(len(test), fixed)
    rank['certainty'] = 1-run['certainty'].astype(float)
    choice['same_selector'] = choice['factored']
    rank['same_selector'] = 1-c
    choice['oracle'] = d[:, 1:].argmax(1)
    rank['oracle'] = any_success-d[:, 0]
    current = d[test, 0]
    policies, budget, groups, paired = {}, {}, {}, {}
    for name, j in choice.items():
        delta = d[np.arange(len(d)), 1+j] - d[:, 0]
        change = delta[test]
        policies[name] = {}
        for price in COSTS:
            if name in ('certainty','same_selector'):
                cutoff = threshold(rank[name][val], delta[val], price)
                gate = rank[name] > cutoff
            elif name in ('stop','fixed'):
                gate = np.full(len(test), name == 'fixed')
            else:
                gate = rank[name] > price
            buy = gate[test]
            final = current + buy*change
            utility = final - price*buy
            oracle = current + np.maximum(0, rank['oracle'][test]-price)
            policies[name][str(price)] = dict(accuracy=mean(final), purchase=mean(buy),
                utility=mean(utility), regret=mean(oracle-utility), repair=mean(buy & (change > 0)),
                damage=mean(buy & (change < 0)), forced=mean(current+change))
            if price == PRIMARY:
                paired[name] = utility
                if name in ('minimal','direct','factored'):
                    groups[name] = strata(run, j, gate)
        if name in rank:
            budget[name] = [mean(current + change*allocate(rank[name][test], run['ids'][test], b))
                            for b in BUDGETS]
    return dict(diagnostics=diagnostics, policies=policies, budget=budget, groups=groups), paired


def summarize(runs, smoke):
    records, paired = [], []
    for run in runs:
        for key in ('ids', 'test', 'y', 'human'):
            np.testing.assert_array_equal(run[key], runs[0][key])
        record, u = evaluate(run)
        records.append(record)
        paired.append(u)
    contrasts = {}
    for name in ('direct','minimal','recovery','gain','constant','same_selector','certainty'):
        diff = np.stack([u['factored']-u[name] for u in paired])
        contrasts[name] = dict(**interval(diff.mean(1)), seeds=diff.mean(1).tolist(),
                               crossed=None if smoke else crossed_bootstrap(diff))
    groups = {k: summarize_groups([r['groups'][k] for r in records]) for k in records[0]['groups']}
    return dict(records=records, contrasts=contrasts, groups=groups)


def write(out, summary, lines):
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+chr(10))
    (out/'report.md').write_text(chr(10).join(lines)+chr(10))


def plot(data, out, smoke):
    for kind in ('budgets','calibration'):
        fig, axes = plt.subplots(1, 2, figsize=(11,4.6), layout='constrained')
        for ax, (pair, result) in zip(axes, data.items()):
            rows = result['records']
            ax.set_title(pair.replace('_',' vs ').title())
            if kind == 'budgets':
                for name in ('factored','direct','minimal','recovery','gain','same_selector'):
                    y = np.mean([r['budget'][name] for r in rows], axis=0)
                    ax.plot(BUDGETS, y, '.-', label=name.replace('_',' '))
                ax.set(xlabel='Fraction of images receiving one reveal', ylabel='Accuracy')
                ax.legend(fontsize=8)
            else:
                ax.plot([0,1],[0,1], '--', color='gray')
                bins = [r['diagnostics']['conditional']['bins'] for r in rows
                        if r['diagnostics']['conditional']]
                for group in zip(*bins):
                    n = sum(b['n'] for b in group)
                    if n:
                        x, y = [sum(b['n']*b[k] for b in group if b['n'])/n
                                for k in ('prediction','observed')]
                        ax.scatter(x,y,color='teal')
                        ax.annotate(str(n), (x,y), xytext=(3,4), textcoords='offset points', fontsize=8)
                ax.set(xlabel='Predicted repairability among errors', ylabel='Observed fraction repairable',
                       xlim=(-.03,1.05), ylim=(-.03,1.06))
        if smoke:
            fig.suptitle('Smoke test only')
        fig.savefig(out/(kind+'.png'), dpi=160)
        plt.close(fig)
    if smoke:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11,4.6), layout='constrained', sharey=True)
    for ax, name in zip(axes, ('minimal','factored')):
        groups = data['cat_dog']['groups'][name]
        for i,k in enumerate(('available','missed','damage','forced_gain')):
            ax.bar(np.arange(3)+.19*(i-1.5),
                   [groups[g][k] if groups[g][k] is not None else np.nan for g in GROUPS[1:]],
                   width=.19,label=k.replace('_',' '))
        ax.set_xticks(range(3), GROUPS[1:])
        ax.set_title(name.title())
        ax.set_xlabel('CIFAR-10H within-pair entropy')
        ax.axhline(0,color='gray',linewidth=.6)
    axes[0].set_ylabel('Rate per image')
    axes[1].legend(fontsize=8)
    fig.savefig(out/'human.png',dpi=160)
    plt.close(fig)


def analyze(runs, out, smoke):
    out.mkdir(parents=True, exist_ok=True)
    data = {pair: summarize(runs[pair], smoke) for pair in ('auto_truck','cat_dog')}
    lines = ['# Which errors can a single reveal repair?', '']
    if smoke:
        lines += ['**Smoke test only. Training-pool holdouts, no human annotations or inference.**','']
    else:
        p = data['auto_truck']['contrasts']['direct']
        floor = min(p['crossed'][0], p['t95'][0])
        lines += [f"On Automobile vs Truck, the factored model changed mean utility by {p['mean']:+.5f} "
                  "against the matched direct repair model at price 0.01.",
                  ('Both lower limits exceed zero.' if floor > 0 else
                   'The primary test did not establish superiority. Equivalence remains untested.'),
                  ('The estimate reaches +0.002.' if p['mean'] >= .002 else 'The estimate falls below +0.002.'),
                  ('Both lower limits exceed +0.002.' if floor > .002 else 'A gain above +0.002 remains unconfirmed.'),'',
                  'Ten paired seeds share 2,000 test images per task. The crossed intervals independently '
                  'resample seeds and image IDs 2,000 times with seed 41217. Both intervals condition on the '
                  'training split and fitted validation decisions. All other comparisons are exploratory.','']
    lines += ['The factored model estimates whether any reveal can fix a wrong answer and which actions '
              'succeed conditional on that event. Both repair models use the same estimates of current '
              'correctness and damage. Utility subtracts the reveal price from final correctness when purchased.','',
              '![Matched budgets](budgets.png)', '',
              'Budget curves rank a batch of previews at equal purchase counts. The right endpoint isolates localization. '
              'The same-selector control ranks by doubt and uses the factored quadrant choice.', '',
              '![Conditional calibration](calibration.png)', '',
              'Numbers beside points count erroneous previews across runs. Repeated images are correlated.','']
    for task, result in data.items():
        rows = result['records']
        lines += ['## '+task.replace('_',' vs ').title(), '',
                  'Utility differences at 0.01 subtract each comparator from the factored model.', '',
                  '| Comparator | Difference | Seed t 95% | Crossed 95% |','|---|---:|---|---|']
        for k,v in result['contrasts'].items():
            lines.append(f"| {k} | {fmt(v['mean'])} | {fmt_ci(v['t95'])} | {fmt_ci(v['crossed'])} |")
        lines += ['', 'Paired differences against direct repair in seed order from 200 onward are ' +
                  ', '.join(fmt(x) for x in result['contrasts']['direct']['seeds'])+'.','',
                  '| Policy | Accuracy | Purchase | Utility | Regret | Repair | Damage | Forced accuracy |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name in rows[0]['policies']:
            metrics = [r['policies'][name][str(PRIMARY)] for r in rows]
            lines.append('| '+name+' | '+' | '.join(fmt(mean([m[k] for m in metrics]))
                         for k in ('accuracy','purchase','utility','regret','repair','damage','forced'))+' |')
        diagnostics = [r['diagnostics'] for r in rows]
        def avg(key, sub=None):
            vals = [d[key] for d in diagnostics if d[key] is not None]
            return fmt(mean([v[sub] for v in vals] if sub else vals))
        lines += ['', f"Among preview errors, conditional Brier was {avg('conditional','brier')} "
                  f"against {avg('base_brier')} for constant validation prevalence. AUROC was {avg('auc')} "
                  f"and ten-bin ECE was {avg('conditional','ece')}. All-image opportunity Brier was "
                  f"{avg('opportunity','brier')}. The conditional probabilities summed to less than one "
                  f"on a fraction {avg('incoherent')} of previews.", '',
                  'Forced gain equals available repairs minus missed repairs and damage, each per image. '
                  'Capture is conditional on an available repair. Purchase is optional at 0.01.','']
        for name, groups in result['groups'].items():
            shown = groups if task == 'cat_dog' and not smoke else {'All':groups['All']}
            lines += ['### '+name.title(), ''] + group_table(shown) + ['']
    if not smoke:
        lines += ['![Cat vs Dog human strata](human.png)','',
                  'The overall row includes all images. Entropy groups require ten cat/dog votes. '
                  'Humans classified complete images in ten classes. Cat vs Dog motivated this study and '
                  'these subgroup comparisons are descriptive.','']
    lines += ['Repairability depends on this student and these four views. A successful action in hindsight '
              'may be hard to identify from the preview. High discrimination alone does not demonstrate useful '
              'stopping. See summary.json for individual seeds, budget points and all six prices.']
    plot(data, out, smoke)
    write(out, dict(smoke=smoke, budgets=BUDGETS, costs=COSTS, primary_price=PRIMARY, tasks=data), lines)

"""Evaluation of spatial observers at equal spend, fixed prices and forced reveals."""
import numpy as np
from diagnostic_localization import localize, paired, render
from minimal_doubt_analysis import COSTS, PRIMARY, plt, fmt, fmt_ci
from resolvable_analysis import BUDGETS, allocate, write

MODELS = ('baseline','global_control','spatial4','spatial8','shuffle8')


def evaluate(run):
    test = run['test']
    ids = run['ids'][test]
    d = (run['pred'][test] == run['y'][test,None]).astype(int)
    current = d[:,0]
    rows = np.arange(len(ids))
    policies, budget, utilities = {}, {}, {}
    for name in MODELS + ('certainty8',):
        g = run['spatial8' if name=='certainty8' else name][test]
        change = d[rows,1+g.argmax(1)] - current
        score = 1-run['c'][test] if name=='certainty8' else g.max(1)
        budget[name] = [float((current+change*allocate(score,ids,b)).mean()) for b in BUDGETS]
        if name == 'certainty8':
            continue
        policies[name] = {}
        for price in COSTS:
            gate = score>price
            final = current+change*gate
            utility = final-price*gate
            if price == PRIMARY:
                utilities[name] = utility
            policies[name][str(price)] = dict(accuracy=float(final.mean()),purchase=float(gate.mean()),
                utility=float(utility.mean()), repair=float((gate & (change>0)).mean()),
                damage=float((gate & (change<0)).mean()))
    return dict(budget=budget,policies=policies),utilities


def analyze(runs,out,smoke):
    out.mkdir(parents=True,exist_ok=True)
    groups, summary = {}, dict(smoke=smoke, costs=COSTS, budgets=BUDGETS, tasks={})
    fig, axes = plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    lines = ['# Does spatial information help the observer choose a quadrant?', '']
    if smoke:
        lines += ['**Smoke test only. Training-pool holdouts with no scientific conclusions.**','']
        fig.suptitle('Smoke test only')
    lines += ['Each comparison shares a frozen student, preview certainty and repairability. '
              'Forced accuracy is measured after one mandatory reveal. The main contrast is spatial8 '
              'minus global_control on Automobile vs Truck. Each model sees the same test images. '
              'The intervals condition on the training split. Other comparisons are exploratory.','']
    for ax, pair in zip(axes,('auto_truck','cat_dog')):
        entries = runs[pair]
        groups[pair] = localize(entries,smoke,spatial=True)
        comparisons = groups[pair]['All']['comparisons']
        rows, utilities = zip(*(evaluate(r) for r in entries))
        contrasts = {k:paired(np.stack([u['spatial8']-u[k] for u in utilities]),smoke)
                     for k in MODELS if k!='spatial8'}
        summary['tasks'][pair] = dict(records=rows,utility_contrasts=contrasts,groups=groups[pair])
        title = pair.replace('_',' vs ').title()
        lines += ['## '+title,'','Forced accuracy differences for spatial8 minus each comparator.','',
                  '| Comparator | Δ accuracy | Seed t 95% | Crossed 95% |','|---|---:|---|---|']
        for name, comparison in comparisons.items():
            a = comparison['accuracy']
            lines.append(f"| {name} | {fmt(a['mean'])} | {fmt_ci(a['t95'])} | {fmt_ci(a['crossed'])} |")
        lines += ['','Seed differences against global_control from 200 onward are '+
                  ', '.join(fmt(v) for v in comparisons['global_control']['accuracy']['seeds'])+'.','']
        if pair=='auto_truck' and not smoke:
            def floor(k):
                a = comparisons[k]['accuracy']
                return min(a['t95'][0],a['crossed'][0])
            main = floor('global_control')
            lines += ['Both primary intervals favor spatial8.' if main>0 else
                      'The primary test did not establish an advantage for spatial8.',
                      'Both lower limits exceed the practical target of 0.002.' if main>.002 else
                      'The intervals do not jointly establish a gain above 0.002.',
                      'The shuffle control also favors aligned features in both intervals.' if floor('shuffle8')>0 else
                      'The shuffle comparison leaves the role of quadrant correspondence unresolved.','']
        lines += ['Optional utility subtracts 0.01 per purchase. The paired difference is spatial8 minus each row.','',
                  '| Method | Accuracy | Purchase | Repair | Damage | Utility | Δ utility | Crossed 95% |',
                  '|---|---:|---:|---:|---:|---:|---:|---|']
        for name in MODELS:
            p = [r['policies'][name][str(PRIMARY)] for r in rows]
            fields = ' | '.join(fmt(np.mean([v[k] for v in p])) for k in ('accuracy','purchase','repair','damage','utility'))
            c = contrasts.get(name,{})
            lines.append(f"| {name} | {fields} | {fmt(c.get('mean'))} | {fmt_ci(c.get('crossed'))} |")
        lines += ['','Matched-budget accuracy. Certainty8 uses the spatial8 quadrant but ranks images by current doubt.','',
                  '| Method | '+' | '.join(f'{b:.0%}' for b in BUDGETS)+' |','|---|'+'---:|'*len(BUDGETS)]
        for name in rows[0]['budget']:
            avg = np.mean([r['budget'][name] for r in rows],axis=0)
            lines.append('| '+name+' | '+' | '.join(fmt(v) for v in avg)+' |')
            ax.plot(BUDGETS,avg,'.-',label=name)
        ax.set(title=title,xlabel='Fraction receiving one reveal',ylabel='Accuracy')
        ax.legend(fontsize=8)
        lines += ['']
    fig.savefig(out/'budgets.png',dpi=160)
    plt.close(fig)
    lines += ['![Matched budgets](budgets.png)','']
    lines += render(groups,'spatial8',smoke,out)
    lines += ['Human entropy uses only the Cat vs Dog subset with at least ten within-pair votes. '
              'Humans saw the complete image. Subgroups are descriptive. A localized feature can have a '
              'receptive field extending outside its quadrant. This experiment cannot establish pixel-level causality. '
              'Full per-seed metrics and six prices are in summary.json.']
    write(out,summary,lines)

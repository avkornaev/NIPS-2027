"""Small protocol checks without CUDA, CIFAR or network access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import resolvable_analysis as ra
from resolvable_observer import resolvability_loss, split, PAIRS
from run_resolvable import assign_jobs, SEEDS, REPORT_FILES


def fixture(seed):
    rng = np.random.default_rng(seed)
    n = 80
    run = dict(ids=np.arange(n), test=np.arange(n)>=40, human=np.tile([0., .2, .8, np.nan], 20),
               pred=rng.integers(2, size=(n, 5)), y=np.arange(n)%2,
               gain=rng.dirichlet(np.ones(3), size=(n,4)))
    for k, width in [('r',0),('certainty',0),('direct',4),('damage',4),('u',4),
                     ('minimal',5),('recovery',5),('repair',4)]:
        run[k] = rng.random((n,width) if width else n)
    return run


class Resolvable(unittest.TestCase):
    def test_schedule_and_splits(self):
        jobs = assign_jobs(SEEDS, [0,1])
        self.assertEqual(len(set(sum(jobs,[]))),20)
        for name, pair in PAIRS.items():
            for batch in jobs:
                self.assertEqual(sum(j.startswith(name+':') for j in batch),5)
            parts = split(np.repeat(pair,5000),False,pair)
            self.assertEqual(len(np.unique(np.concatenate(parts))),10000)

    def test_mask_and_decomposition(self):
        z = torch.zeros(2,5,requires_grad=True)
        loss = resolvability_loss(z, torch.tensor([[0.,0.,0.,0.],[0.,1.,1.,0.]]))
        loss.backward()
        self.assertTrue(torch.all(z.grad[0,1:]==0))
        self.assertTrue(torch.all(z.grad[1,2:4]<0))
        d = np.array([[0,0,1,1,0],[1,0,1,1,0]])
        result = ra.decompose(d,np.zeros(2,int),np.ones(2,bool),np.ones(2,bool))
        self.assertEqual([result[k] for k in ('available','missed','damage','forced_gain')], [.5,.5,.5,-.5])
        self.assertIsNone(ra.decompose(d,np.zeros(2,int),np.ones(2,bool),np.zeros(2,bool))['capture'])

    def test_budgets_and_hidden_views(self):
        for fraction in ra.BUDGETS:
            ids = np.arange(20)[::-1]
            np.testing.assert_array_equal(ra.allocate(np.ones(20),ids,fraction),ids<20*fraction)
        run = fixture(5)
        before, _ = ra.evaluate(run)
        scores = ra.scores(run,.4)
        run['pred'][run['test'],1:] ^= 1
        after, _ = ra.evaluate(run)
        for k, v in ra.scores(run,.4).items():
            np.testing.assert_array_equal(scores[k],v)
        for name, row in before['policies'].items():
            for price, metrics in row.items():
                if name != 'oracle':
                    self.assertEqual(metrics['purchase'],after['policies'][name][price]['purchase'])
                self.assertAlmostEqual(metrics['utility'],metrics['accuracy']-float(price)*metrics['purchase'])

    def test_reports(self):
        runs = [fixture(i) for i in SEEDS]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ra.analyze(dict(cat_dog=runs,auto_truck=runs),out,False)
            for name in REPORT_FILES:
                if name != 'configuration.json':
                    self.assertTrue((out/name).stat().st_size)
            # Construct a historical summary in the previous format independently.
            from minimal_doubt_analysis import evaluate_run
            old = []
            for run in runs:
                run.update(p=np.full(80,.6),logits=np.zeros((80,2)))
                row = evaluate_run(run)
                old.append(dict(policy=row['policy'],human=row['human']))
            with patch.object(Path,'read_text',return_value=json.dumps(dict(per_seed=old))):
                ra.audit(runs,out/'audit')
            self.assertTrue((out/'audit/report.md').exists())


if __name__ == '__main__':
    unittest.main()

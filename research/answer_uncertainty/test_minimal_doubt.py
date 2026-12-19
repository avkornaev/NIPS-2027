"""Small deterministic protocol checks. No external files required."""
import unittest
import numpy as np
import torch
from minimal_doubt_observer import MASKS, split, view
from minimal_doubt_analysis import evaluate_run, threshold
from run_minimal_doubt import join_votes


class Protocol(unittest.TestCase):
    def test_views_and_split(self):
        x = torch.arange(3*32*32).reshape(1,3,32,32).float().expand(5,-1,-1,-1)
        z = view(x, MASKS)
        self.assertEqual(MASKS.sum((1,2,3)).tolist(), [0,256,256,256,256])
        self.assertTrue(torch.equal(z[:, :3], torch.where(MASKS.bool(), x, z[:1,:3])))
        self.assertTrue(torch.equal(MASKS[1:].sum(0), torch.ones_like(MASKS[0])))
        parts = split(np.repeat([3,5], 5000), False)
        self.assertEqual([len(x) for x in parts], [6000,3000,1000])
        self.assertEqual(len(np.unique(np.concatenate(parts))), 10000)

    def test_human(self):
        r = dict(ids=np.array([99999,2,0,1]), test=np.array([False,True,True,True]))
        a = np.zeros((3,10), int)
        a[:, [3,5]] = [[10,0],[4,5],[5,5]]
        join_votes(r, a)
        np.testing.assert_allclose(r['human'], [np.nan,1,0,np.nan])

    def test_threshold(self):
        self.assertEqual(threshold(np.array([.5,.5]), np.array([1,-1]), 0), .5)
        self.assertEqual(threshold(np.array([.5,.4]), np.array([1,1]), .01), -1)

    def test_decisions(self):
        a = np.array([[.5,.5,.5,.5,.5], [.5,.55,.55,.4,.4]]*4)
        r = dict(ids=np.arange(8), test=np.arange(8)>=4, y=np.zeros(8,int),
                 pred=np.tile([1,0,1,1,1],(8,1)), p=np.full(8,.6), logits=np.zeros((8,2)),
                 minimal=a, recovery=a, certainty=a[:,0], human=np.full(8,np.nan))
        policies = evaluate_run(r)['policy']
        self.assertEqual(policies['0.0']['minimal']['accuracy'], .5)
        self.assertEqual(policies['0.1']['minimal']['reveal'], 0)
        r['pred'][4:,1:] = 1 - r['pred'][4:,1:]
        changed = evaluate_run(r)['policy']
        for cost, group in policies.items():
            for name, row in group.items():
                if name != 'oracle':
                    self.assertEqual(row['reveal'], changed[cost][name]['reveal'])
                self.assertAlmostEqual(row['accuracy'], group['stop']['accuracy']+row['repair']-row['damage'])
                self.assertAlmostEqual(row['utility'], row['accuracy']-row['spend'])


if __name__ == '__main__':
    unittest.main()

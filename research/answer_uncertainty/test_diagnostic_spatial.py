"""Checks of the two-stage protocol with no external data."""
import unittest
import numpy as np

from diagnostic_analysis import average_precision, crossed_error_bootstrap, evaluate, fit_logistic
from diagnostic_localization import choices, paired
from spatial_analysis import evaluate as spatial_evaluate, MODELS
from test_resolvable import fixture


class DiagnosticTests(unittest.TestCase):
    def test_average_precision_ties(self):
        y = np.array([0,1,1,0])
        self.assertEqual(average_precision(np.ones(4), y),.5)
        self.assertEqual(average_precision(y.astype(float),y),1.)
        self.assertIsNone(average_precision(y,np.zeros(4)))
        x = np.arange(4)[:,None].astype(float)
        self.assertTrue(np.all(fit_logistic(x, np.ones(4), x)==1))

    def test_error_ratio(self):
        mask = np.array([[1,0,0,1],[1,1,1,1]],bool)
        d = .07*mask
        result = crossed_error_bootstrap(d,mask,draws=100)
        np.testing.assert_allclose(result['ci95'],[.07,.07])
        result = paired(d,False,mask)
        self.assertAlmostEqual(result['mean'],.07)

    def test_binary_identity_and_uniform(self):
        r = fixture(203)
        r.update(p=np.full(80,.6),logits=np.zeros((80,2)),seed=203)
        metrics,_,_ = evaluate(r)
        self.assertEqual(metrics['ranking']['r']['auroc'],metrics['instability']['auroc_wrong'])
        d,selected = choices(r)
        np.testing.assert_array_equal(selected['random'],d[:,1:].sum(1)/4)
        r['pred'][r['test'],1:] ^= 1
        _,other = choices(r)
        for name in selected:
            np.testing.assert_allclose(other[name],1-selected[name])

    def test_budget_limits(self):
        r = fixture(200)
        r.update(c=r['certainty'])
        for name in MODELS:
            r[name] = r['direct']-.5
        row,_ = spatial_evaluate(r)
        d,selected = choices(r,spatial=True)
        for name in MODELS:
            self.assertEqual(row['budget'][name][0],d[:,0].mean())
            self.assertEqual(row['budget'][name][-1],selected[name].mean())
            for price,v in row['policies'][name].items():
                self.assertAlmostEqual(v['accuracy']-float(price)*v['purchase'],v['utility'])
        self.assertEqual(row['budget']['certainty8'][-1],row['budget']['spatial8'][-1])


class SpatialTests(unittest.TestCase):
    def test_quadrants(self):
        import torch
        from spatial_observer import quadrant_pool, shuffle_descriptors, GLOBAL_WIDTH
        tiles = torch.arange(4.).reshape(1,1,2,2)
        for size in (4,8):
            x = tiles.repeat_interleave(size//2,2).repeat_interleave(size//2,3)
            np.testing.assert_array_equal(quadrant_pool(x).numpy().flatten(), np.arange(4))
        q = np.tile(np.arange(4)[None,:,None],(16,1,1))
        shuffled = shuffle_descriptors(q, 27)
        np.testing.assert_array_equal(np.sort(shuffled,axis=1),q)
        self.assertGreater(len(np.unique(shuffled,axis=0)),1)
        self.assertLess(abs(137*GLOBAL_WIDTH - 201*64), 70)

    def test_gradients(self):
        import torch
        from spatial_observer import action_loss
        out = torch.zeros(3,4,2,requires_grad=True)
        labels = torch.tensor([[1,1,0,0,1],[0,0,1,1,0],[0,0,0,0,0]],dtype=torch.float)
        action_loss(out,labels).backward()
        self.assertTrue(torch.all(out.grad[0,:,0]==0))
        self.assertTrue(torch.all(out.grad[1,:,1]==0))
        self.assertTrue(torch.all(out.grad[2]==0))
        self.assertLess(out.grad[1,1,0],0)
        self.assertLess(out.grad[0,1,1],0)

    def test_preview_only(self):
        import torch
        from minimal_doubt_observer import Student
        from spatial_observer import extract
        net = Student().eval()
        x = torch.randn(1,3,32,32)
        # A swap inside a 4x4 pooling cell preserves the preview exactly for integers.
        x = (10*x).round()
        y = x.clone()
        y[:,:,:,0], y[:,:,:,1] = x[:,:,:,1], x[:,:,:,0]
        feats, maps, _ = extract(net, torch.cat([x,y]), torch.device('cpu'))
        for arr in (feats,maps[4],maps[8]):
            np.testing.assert_allclose(arr[0],arr[1],atol=1e-6)

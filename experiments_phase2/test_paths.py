"""Small CPU tests for intervention geometry, statistics and oracle conventions."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import bootstrap, metrics
from design import (CUT, gap, histories, interventions, many, net, task, targets)
from isolation import maxgap, prefill, quadrature, twins
from run import KEYS, contrasts, reference, statistics


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        many.compute('cpu', 2)
        cls.model = net.new('cont', 12, 'single', width=64, layers=6).eval()
        cls.key = ('unit', 93)
        cls.phi, cls.h, _ = histories('cont', 8, cls.key)

    def test_parent_invariance_and_independent_halves(self):
        for parent in ('a', 'b'):
            a, b = self.h[parent], self.h[parent+'1']
            np.testing.assert_allclose(a.transpose(0, 2, 1) @ a,
                                       b.transpose(0, 2, 1) @ b, atol=2e-12)
        h = self.h
        self.assertGreater(np.linalg.norm(task.sufficient(h['00'])-task.sufficient(h['10'])), .1)
        np.testing.assert_array_equal(h['00'][:, 4:], h['10'][:, 4:])
        np.testing.assert_array_equal(h['00'][:, :4], h['01'][:, :4])
        # S is additive, but its posterior shrinkage and normalization need not be.
        s = np.stack([task.sufficient(h[k]) for k in KEYS], 1)
        np.testing.assert_allclose(contrasts(s)['interaction'], 0, atol=1e-12)

    def test_references_and_rotation(self):
        y, _ = targets(self.phi, self.key)
        r = reference(self.h, y, 'cont')
        for i, k in enumerate(KEYS):
            np.testing.assert_allclose(r[:, i], task.ref(self.h[k], y, 'cont'), atol=1e-12)
        pair, _ = twins(self.key)
        (phi, h), (rotated, hh) = pair
        np.testing.assert_allclose(rotated, phi+np.pi/2)
        np.testing.assert_array_equal(h['00'][..., :2], hh['00'][..., :2])
        v = task.rot(h['00'][..., 2:], task.direction(rotated-phi))
        np.testing.assert_allclose(hh['00'][..., 2:], v, atol=1e-12)
        y, w = quadrature(17)
        known = task.A * task.rot(np.eye(2)[None], task.direction(phi)[:, None])
        np.testing.assert_allclose(y @ known, task.A*task.rot(y[None], task.direction(phi)[:, None]),
                                   atol=1e-12)
        np.testing.assert_allclose(((y @ known)**2).mean(-1)@w, .512, atol=1e-12)

    @torch.inference_mode()
    def test_only_designated_slots_change(self):
        m, h = self.model, self.h
        cells, _, _ = interventions(m, h)
        w = many.cache(m, h['w0'])
        local, other = cells['00']['local'], cells['11']['local']
        self.assertEqual(maxgap(local[2:], other[2:], slice(None)), 0.)
        self.assertGreater(float(gap(local[1], other[1])), .01)
        for mode, start, stop in [('relay', CUT, 41), ('body', CUT, 40), ('end', 40, 41)]:
            changed = cells['00'][mode]
            expected = cells['00']['native']
            self.assertEqual(maxgap(changed[:2], w[:2], slice(None)), 0.)
            self.assertEqual(maxgap(changed[2:], expected[2:], slice(start, stop)), 0.)
            self.assertEqual(maxgap(changed[2:], w[2:], slice(0, start)), 0.)
            if stop < 41:
                self.assertEqual(maxgap(changed[2:], w[2:], slice(stop, None)), 0.)

    @torch.inference_mode()
    def test_isolation_in_every_layer(self):
        m, h = self.model, self.h['00']
        isolated = prefill(m, h, 'private')
        for task_index in range(8):
            altered = h.copy()
            altered[:, task_index] *= -1.5
            other = prefill(m, altered, 'private')
            mask = torch.arange(41)//5 != task_index
            self.assertEqual(maxgap(isolated, other, mask), 0.)
            self.assertGreater(maxgap(isolated, other, ~mask), .01)
        for mode in ['cut', 'private']:
            self.assertEqual(maxgap(prefill(m, h, mode), prefill(m, self.h['10'], mode),
                                    slice(CUT, None)), 0.)
        # One verifies a real input-dependent path exists in the random full model.
        self.assertGreater(maxgap(prefill(m, h, 'full'), prefill(m, self.h['10'], 'full'),
                                  slice(CUT, None)), 1e-6)
        self.assertEqual(maxgap(prefill(m, h, 'body'), isolated, slice(40, None)), 0.)
        self.assertEqual(maxgap(prefill(m, h, 'end'), isolated, slice(0, 40)), 0.)

    @torch.inference_mode()
    def test_cached_suffix_and_independent_targets(self):
        m = self.model
        h, y = self.h['00'], targets(self.phi, self.key)[0]
        full = prefill(m, h, 'full')
        t = many.suffix(m, full, y)
        direct = net.predict(m, np.repeat(h, 8, 0), y.reshape(-1, 2)).reshape(y.shape)
        np.testing.assert_allclose(t.numpy(), direct, atol=1e-5)
        for mode in ['full', 'private', 'cut', 'body', 'end']:
            cache = prefill(m, h, mode)
            second = y.copy()
            second[:, :-1] += 10
            np.testing.assert_allclose(many.suffix(m, cache, y)[:, -1].numpy(),
                                       many.suffix(m, cache, second)[:, -1].numpy(), atol=1e-6)

    def test_known_metric_limits(self):
        y, truth = targets(self.phi, self.key)
        g = np.random.default_rng(128)
        native = g.normal(size=(8, 4, 9, 2))
        zero = np.zeros_like(native)
        raw = dict(native=native, local=native, broken=zero, deep=-native, other=native,
                   relay=native*.25, relay_broken=zero, body=zero, end=native)
        parents = {k: g.normal(size=(8, 9, 2)) for k in ['a', 'a1', 'b', 'bad_a']}
        v = statistics(raw, parents, self.h, y, truth)
        m = metrics(list(v), np.array(list(v.values())).T.mean(0, keepdims=True))
        self.assertAlmostEqual(m['local.interaction.skill'][0], 1.)
        self.assertAlmostEqual(m['broken.interaction.skill'][0], 0.)
        self.assertAlmostEqual(m['deep.first.skill'][0], -3.)
        self.assertAlmostEqual(m['relay.first.slope'][0], .25)
        self.assertAlmostEqual(m['relay.first.skill'][0], 1-.75**2)
        ab = bootstrap(np.column_stack((np.arange(8), -np.arange(8))), 12, 200)
        np.testing.assert_array_equal(ab.sum(1), np.zeros(200))


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""Synthetic-only unit tests: never use held-out wine test labels."""
import unittest
import torch
from train import seed_all, ranking_loss, fit_nn

class TrainingTests(unittest.TestCase):
    def test_invalid_arguments(self):
        values = torch.ones(2, 1)
        with self.assertRaises(ValueError):
            ranking_loss(values, values, pairs=0)
        with self.assertRaises(ValueError):
            ranking_loss(values, values, margin=-1)
        with self.assertRaises(ValueError):
            ranking_loss(values, values.flatten())

    def test_equal_labels(self):
        pred = torch.tensor([[1.0], [2.0]], requires_grad=True)
        loss = ranking_loss(pred, torch.ones(2, 1))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_single_sample(self):
        pred = torch.ones(1, 1, requires_grad=True)
        loss = ranking_loss(pred, torch.ones(1, 1))
        loss.backward()
        self.assertEqual(loss.item(), 0)

    def test_ordering(self):
        y = torch.tensor([[0.0], [1.0]])
        self.assertEqual(ranking_loss(y, y).item(), 0)
        self.assertAlmostEqual(ranking_loss(-y, y).item(), 1.5)

    def test_repeatability_and_best_checkpoint(self):
        seed_all(8)
        x = torch.randn(24, 3)
        y = x[:, :1] * 2
        args = (x[:16], y[:16], x[16:], y[16:], 0.5, 42, 20, 5)
        a, ha, ea = fit_nn(*args)
        b, hb, eb = fit_nn(*args)
        self.assertEqual(ha, hb)
        self.assertEqual(ea, eb)
        with torch.no_grad():
            self.assertTrue(torch.equal(a(x), b(x)))
            observed = torch.nn.functional.mse_loss(a(x[16:]), y[16:]).item()
        self.assertAlmostEqual(observed, min(row['validation_mse'] for row in ha), places=7)

if __name__ == '__main__':
    unittest.main(verbosity=2)

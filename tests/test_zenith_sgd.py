"""Compare against the actual supplied notebook function, not a rewritten oracle."""
import ast
from collections import deque
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import runpy
import time
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
from zenith import ZENITH_SGD


def reference_function():
    return runpy.run_path(str(ROOT / "tests/_reference.py"))


class ZenithTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare_original(self, *, window=4, steps=12, device='cpu', **sgd_kwargs):
        torch.manual_seed(42)
        original = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).to(device)
        converted = deepcopy(original)
        batches = [(torch.randn(4, 3, device=device), torch.randint(2, (4,), device=device))
                   for _ in range(steps)]
        reference = reference_function()
        old_opt = torch.optim.SGD(original.parameters(), lr=0.1, **sgd_kwargs)
        new_opt = ZENITH_SGD(converted.parameters(), lr=0.1, window_size=window, **sgd_kwargs)
        criterion = nn.CrossEntropyLoss()
        with redirect_stdout(io.StringIO()):
            reference['train_model_adaptive'](original, batches, batches[:1], criterion,
                                             old_opt, device, epochs=1, window_size=window)
        for (inputs, labels), row in zip(batches, reference['batch_log_data']):
            new_opt.zero_grad()
            loss = criterion(converted(inputs), labels)
            loss.backward()
            new_opt.step()
            self.assertEqual(loss.item(), row['Batch Loss'])
            self.assertEqual(new_opt.last_grad_norm, row['L2 Norm'])
            self.assertEqual(new_opt.param_groups[0]['lr'], row['LR'])
        for p, q in zip(original.parameters(), converted.parameters()):
            self.assertTrue(torch.equal(p, q), (p - q).abs().max().item())
        return new_opt

    def test_reference_fixture_matches_recorded_source(self):
        import hashlib
        fixture = (ROOT / "tests/_reference.py").read_text()
        node = next(n for n in ast.parse(fixture).body if isinstance(n, ast.FunctionDef))
        function = ast.get_source_segment(fixture, node)
        manifest = json.loads((ROOT / "tests/reference_manifest.json").read_text())
        self.assertEqual(hashlib.sha256(function.encode()).hexdigest(), manifest["function_sha256"])
        self.assertEqual(len(manifest["source_notebooks"]), 7)

    def test_reference_default_sgd(self):
        self.compare_original()

    def test_reference_window_one_and_timing(self):
        self.compare_original(window=1)
        p = nn.Parameter(torch.tensor([0.]))
        opt = ZENITH_SGD([p], lr=.1, window_size=1)
        for value in [2., 1., 1.]:
            p.grad = torch.tensor([value])
            opt.step()
        # Steps use .1, .1, .05, not the LR computed from that same gradient.
        self.assertAlmostEqual(p.item(), -.35, places=6)

    def test_reference_full_5000_step_window(self):
        opt = self.compare_original(window=5000, steps=5005)
        self.assertEqual(opt.step_count, 5005)
        self.assertEqual(len(opt.lr_window), 5000)

    def test_reference_sgd_features(self):
        for options in [dict(momentum=.9, weight_decay=.01),
                        dict(momentum=.9, nesterov=True, weight_decay=.01),
                        dict(momentum=.9, dampening=.2), dict(maximize=True),
                        dict(foreach=False), dict(foreach=True)]:
            with self.subTest(options=options):
                self.compare_original(**options)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_reference_cuda(self):
        self.compare_original(device='cuda')

    def test_checkpoint_resume_before_at_and_after_window(self):
        for split in [2, 5, 9]:
            with self.subTest(split=split):
                p = nn.Parameter(torch.tensor([1., -2.]))
                opt = ZENITH_SGD([p], lr=.1, momentum=.9, window_size=5)
                def step(parameter, optimizer, i):
                    parameter.grad = torch.tensor([1. / (i + 1), -.5 / (i + 1)])
                    optimizer.step()
                for i in range(split): step(p, opt, i)
                # Real serialization, including momentum and window history.
                buffer = io.BytesIO()
                torch.save(opt.state_dict(), buffer)
                buffer.seek(0)
                q = nn.Parameter(p.detach().clone())
                restored = ZENITH_SGD([q], lr=.7, window_size=99)
                restored.load_state_dict(torch.load(buffer, weights_only=True))
                for i in range(split, 15):
                    step(p, opt, i); step(q, restored, i)
                    self.assertTrue(torch.equal(p, q))
                    self.assertEqual(opt.state_dict()['zenith'], restored.state_dict()['zenith'])
                    self.assertEqual(opt.param_groups[0]['lr'], restored.param_groups[0]['lr'])

    def test_groups_global_norm_and_late_group(self):
        p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
        opt = ZENITH_SGD([{'params': [p], 'lr': .1}, {'params': [q], 'lr': .01}], window_size=1)
        p.grad, q.grad = torch.tensor([3.]), torch.tensor([4.])
        opt.step()
        self.assertEqual(opt.last_grad_norm, 5.)
        p.grad, q.grad = torch.tensor([1.5]), torch.tensor([2.])
        opt.step()
        self.assertEqual([g['lr'] for g in opt.param_groups], [.05, .005])
        extra = nn.Parameter(torch.zeros(1))
        opt.add_param_group({'params': [extra], 'lr': .2})
        self.assertEqual(opt.param_groups[-1]['lr'], .1)
        self.assertEqual(len(opt._norm_params), 3)

    def test_zero_and_tiny_norm_guard(self):
        for value in [0., 1e-10]:
            p = nn.Parameter(torch.ones(1))
            opt = ZENITH_SGD([p], window_size=2)
            for _ in range(4):
                p.grad = torch.tensor([value]); opt.step()
                self.assertEqual(opt.param_groups[0]['lr'], .1)

    def test_closure_is_evaluated_once_with_gradients_enabled(self):
        p = nn.Parameter(torch.ones(1))
        opt = ZENITH_SGD([p], window_size=1)
        calls = []
        def closure():
            calls.append(True)
            opt.zero_grad()
            loss = p.square().sum()
            loss.backward()
            return loss
        loss = opt.step(closure)
        self.assertEqual(len(calls), 1)
        self.assertEqual(loss.item(), 1.)
        self.assertEqual(opt.last_grad_norm, 2.)
        self.assertAlmostEqual(p.item(), .8, places=6)

    def test_invalid_inputs(self):
        for window in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError): ZENITH_SGD([nn.Parameter(torch.ones(1))], window_size=window)
        for kw in [dict(fused=True), dict(differentiable=True), dict(lr=float('inf'))]:
            with self.assertRaises(ValueError): ZENITH_SGD([nn.Parameter(torch.ones(1))], **kw)
        with self.assertRaises(ValueError):
            ZENITH_SGD([nn.Parameter(torch.ones(1))]).load_state_dict({})


if __name__ == '__main__':
    unittest.main(verbosity=2)

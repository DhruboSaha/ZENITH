"""Exact comparisons to the supplied Adam notebook, with native Adam/AdamW."""
import ast
from collections import deque
from contextlib import redirect_stdout
from copy import deepcopy
import inspect
import io
import json
from pathlib import Path
import runpy
import time
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
from zenith import ZENITH_Adam
from zenith import ZENITH_AdamW

VARIANTS = [(ZENITH_Adam, torch.optim.Adam), (ZENITH_AdamW, torch.optim.AdamW)]


def reference_function():
    return runpy.run_path(str(ROOT / "tests/_reference.py"))


class AdamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_nested_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a: self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b): self.assert_nested_equal(x, y)
        else:
            self.assertEqual(a, b)

    def compare_original(self, cls, native, *, window=4, steps=12, device='cpu', **options):
        torch.manual_seed(42)
        original = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).to(device)
        converted = deepcopy(original)
        batches = [(torch.randn(4, 3, device=device), torch.randint(2, (4,), device=device))
                   for _ in range(steps)]
        reference = reference_function()
        old_opt = native(original.parameters(), lr=.001, **options)
        new_opt = cls(converted.parameters(), lr=.001, window_size=window, **options)
        criterion = nn.CrossEntropyLoss()
        with redirect_stdout(io.StringIO()):
            reference['train_model_adaptive'](
                original, batches, batches[:1], criterion, old_opt, device,
                epochs=1, initial_lr=.001, window_size=window)
        for (inputs, labels), row in zip(batches, reference['batch_log_data']):
            new_opt.zero_grad()
            loss = criterion(converted(inputs), labels)
            loss.backward()
            new_opt.step()
            self.assertEqual(loss.item(), row['Batch Loss'])
            self.assertEqual(new_opt.last_grad_norm, row['L2 Norm'])
            self.assertEqual(new_opt.param_groups[0]['lr'], row['LR'])
        for p, q in zip(original.parameters(), converted.parameters()):
            self.assertTrue(torch.equal(p, q))
        # This also checks the Adam moments, step counters and AMSGrad buffers.
        self.assert_nested_equal(old_opt.state_dict()['state'], new_opt.state_dict()['state'])
        return new_opt

    def test_reference_manifest_includes_adam_experiment(self):
        manifest = json.loads((ROOT / "tests/reference_manifest.json").read_text())
        self.assertIn("Copy_of_Copy_of_Mine_CIFAR100_ZENITH_Adam.ipynb", manifest["source_notebooks"])

    def test_native_inheritance_and_defaults(self):
        for cls, native in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                p = nn.Parameter(torch.ones(1))
                opt = cls([p])
                self.assertIsInstance(opt, native)
                self.assertEqual(opt.defaults, native([nn.Parameter(torch.ones(1))]).defaults)
                self.assertEqual(opt.window_size, 5000)
                self.assertEqual(opt.last_grad_norm, None)

    def test_exact_reference_updates(self):
        for cls, native in VARIANTS:
            for window in [1, 4]:
                with self.subTest(optimizer=cls.__name__, window=window):
                    self.compare_original(cls, native, window=window)

    def test_default_5000_step_window(self):
        for cls, native in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                opt = self.compare_original(cls, native, window=5000, steps=5005)
                self.assertEqual(opt.step_count, 5005)
                self.assertEqual(len(opt.lr_window), 5000)

    def test_native_adam_options(self):
        options = [dict(amsgrad=True), dict(betas=(.8, .95), eps=1e-6),
                   dict(weight_decay=.1), dict(maximize=True),
                   dict(foreach=False), dict(foreach=True)]
        for cls, native in VARIANTS:
            for opt in options:
                with self.subTest(optimizer=cls.__name__, options=opt):
                    self.compare_original(cls, native, **opt)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_exact_reference_cuda(self):
        for cls, native in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                self.compare_original(cls, native, device='cuda', amsgrad=True, weight_decay=.01)

    def test_checkpoint_resume_before_at_and_after_window(self):
        for cls, _ in VARIANTS:
            for split in [2, 5, 9]:
                with self.subTest(optimizer=cls.__name__, split=split):
                    p = nn.Parameter(torch.tensor([1., -2.]))
                    opt = cls([p], amsgrad=True, weight_decay=.02, window_size=5)
                    def step(parameter, optimizer, i):
                        parameter.grad = torch.tensor([1. / (i + 1), -.5 / (i + 1)])
                        optimizer.step()
                    for i in range(split): step(p, opt, i)
                    buffer = io.BytesIO()
                    torch.save(opt.state_dict(), buffer)
                    buffer.seek(0)
                    q = nn.Parameter(p.detach().clone())
                    restored = cls([q], lr=.7, window_size=99)
                    saved = torch.load(buffer, weights_only=True)
                    preserved = deepcopy(saved)
                    restored.load_state_dict(saved)
                    self.assert_nested_equal(saved, preserved)  # No mutation of caller state.
                    for i in range(split, 15):
                        step(p, opt, i); step(q, restored, i)
                        self.assertTrue(torch.equal(p, q))
                        self.assert_nested_equal(opt.state_dict(), restored.state_dict())

    def test_group_rates_global_norm_and_addition(self):
        for cls, _ in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
                opt = cls([{'params': [p], 'lr': .001}, {'params': [q], 'lr': .002}], window_size=1)
                p.grad, q.grad = torch.tensor([3.]), torch.tensor([4.])
                opt.step()
                self.assertEqual(opt.last_grad_norm, 5.)
                p.grad, q.grad = torch.tensor([1.5]), torch.tensor([2.])
                opt.step()
                self.assertEqual([g['lr'] for g in opt.param_groups], [.0005, .001])
                extra = nn.Parameter(torch.zeros(1))
                opt.add_param_group({'params': [extra], 'lr': .004})
                self.assertEqual(opt.param_groups[-1]['lr'], .002)
                extra.grad = torch.tensor([1.])
                p.grad = q.grad = None
                old_p = p.detach().clone()
                opt.step()
                self.assertEqual(opt.last_grad_norm, 1.)
                self.assertTrue(torch.equal(p, old_p))
                self.assertEqual(len(opt._norm_params), 3)
                # Restore all group rates and the added group's Adam buffers too.
                saved = deepcopy(opt.state_dict())
                restored = cls([{'params': [nn.Parameter(torch.zeros(1))]} for _ in range(3)])
                restored.load_state_dict(saved)
                self.assert_nested_equal(opt.state_dict(), restored.state_dict())

    def test_current_step_uses_previous_lr(self):
        for cls, native in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
                opt, ref = cls([p], window_size=1), native([q])
                for gradient, expected_lr in [(2., .001), (1., .0005), (1., .0005)]:
                    p.grad = torch.tensor([gradient]); q.grad = p.grad.clone()
                    ref.param_groups[0]['lr'] = opt.param_groups[0]['lr']
                    ref.step(); opt.step()
                    self.assertTrue(torch.equal(p, q))
                    self.assertEqual(opt.param_groups[0]['lr'], expected_lr)

    def test_raw_norm_precedes_decay_and_moments(self):
        for cls, _ in VARIANTS:
            p = nn.Parameter(torch.tensor([100.]))
            opt = cls([p], weight_decay=.1, window_size=1)
            p.grad = torch.tensor([3.]); opt.step()
            self.assertEqual(opt.last_grad_norm, 3.)

    def test_zero_tiny_and_absent_gradients(self):
        for cls, _ in VARIANTS:
            for gradient in [0., 1e-10, None]:
                with self.subTest(optimizer=cls.__name__, gradient=gradient):
                    p = nn.Parameter(torch.ones(1))
                    opt = cls([p], window_size=2)
                    for _ in range(4):
                        p.grad = None if gradient is None else torch.tensor([gradient])
                        opt.step()
                        self.assertEqual(opt.param_groups[0]['lr'], .001)

    def test_closure_runs_once(self):
        for cls, _ in VARIANTS:
            p = nn.Parameter(torch.ones(1)); opt = cls([p], window_size=1)
            calls = []
            def closure():
                self.assertTrue(torch.is_grad_enabled())
                calls.append(True); opt.zero_grad()
                loss = p.square().sum(); loss.backward(); return loss
            loss = opt.step(closure)
            self.assertEqual(len(calls), 1)
            self.assertEqual(loss.item(), 1.)
            self.assertEqual(opt.last_grad_norm, 2.)

    def test_rejects_incompatible_checkpoint_kinds(self):
        for cls, other in [(ZENITH_Adam, ZENITH_AdamW), (ZENITH_AdamW, ZENITH_Adam)]:
            opt = cls([nn.Parameter(torch.ones(1))])
            for state in [{}, other([nn.Parameter(torch.ones(1))]).state_dict()]:
                with self.assertRaises(ValueError): opt.load_state_dict(state)

    def test_invalid_or_unsupported_arguments(self):
        for cls, _ in VARIANTS:
            for window in [0, -1, True, 1.5]:
                with self.assertRaises(ValueError): cls([nn.Parameter(torch.ones(1))], window_size=window)
            for kw in [dict(fused=True), dict(differentiable=True), dict(capturable=True),
                       dict(lr=float('inf')), dict(lr=-1.)]:
                with self.assertRaises(ValueError): cls([nn.Parameter(torch.ones(1))], **kw)
            with self.assertRaises(TypeError): cls([nn.Parameter(torch.ones(1))], lr=torch.tensor(.001))
            for flag in ['fused', 'capturable', 'differentiable']:
                with self.assertRaises(ValueError): cls([{'params': [nn.Parameter(torch.ones(1))], flag: True}])
                opt = cls([nn.Parameter(torch.ones(1))])
                with self.assertRaises(ValueError): opt.add_param_group({'params': [nn.Parameter(torch.ones(1))], flag: True})
                state = opt.state_dict(); state['param_groups'][0][flag] = True
                with self.assertRaises(ValueError): opt.load_state_dict(state)

    @unittest.skipUnless('decoupled_weight_decay' in inspect.signature(torch.optim.Adam).parameters,
                         'Native Adam does not expose decoupled_weight_decay')
    def test_optional_native_decoupled_adam(self):
        self.compare_original(ZENITH_Adam, torch.optim.Adam, decoupled_weight_decay=True, weight_decay=.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)

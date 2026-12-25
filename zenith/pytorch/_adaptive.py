"""Shared ZENITH schedule for the Adam and AdamW optimizer subclasses.

Arithmetic and update order match train_model_adaptive in the supplied notebooks.
The established standalone SGD implementation is kept independently compatible.
"""

from collections import deque
from copy import deepcopy
import math

import torch


class _ZenithAdaptive:
    """Cooperative mixin; the next class in the MRO must be a torch optimizer."""

    def __init__(self, params, *, window_size=5000, **kwargs):
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self._validate_execution_options(kwargs)
        super().__init__(params, **kwargs)
        self.window_size = window_size
        self.lr_window = deque(maxlen=window_size)
        self.lr_window_sum = 0.0
        self.lr_max_so_far = 0.0
        self.last_grad_norm = None
        self.step_count = 0
        self._applied_scale = 1.0

    @staticmethod
    def _validate_execution_options(options):
        if any(options.get(key, False) for key in ("capturable", "differentiable", "fused")):
            raise ValueError("ZENITH requires capturable=False, differentiable=False, and fused=False/None")

    def add_param_group(self, param_group):
        """Keep group-specific initial LRs and cache the parameter traversal."""
        group = dict(param_group)
        self._validate_execution_options(group)
        initial_lr = group.get("lr", self.defaults["lr"])
        if isinstance(initial_lr, torch.Tensor):
            raise TypeError("ZENITH requires scalar Python learning rates")
        if not math.isfinite(initial_lr) or initial_lr < 0:
            raise ValueError("lr must be finite and nonnegative")
        group["zenith_initial_lr"] = initial_lr
        group["lr"] = initial_lr * getattr(self, "_applied_scale", 1.0)
        super().add_param_group(group)
        self._norm_params = [p for g in self.param_groups for p in g["params"]]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Same reduction, gradient handling and scalar sync as the notebook.
        # Measure the RAW gradient before Adam's moments/weight-decay processing.
        val_l2 = torch.nn.utils.clip_grad_norm_(
            self._norm_params, max_norm=float("inf")
        ).item()
        if not math.isfinite(val_l2):
            raise RuntimeError("Nonfinite ZENITH gradient norm")
        super().step()

        if len(self.lr_window) == self.window_size:
            self.lr_window_sum -= self.lr_window[0]
        self.lr_window.append(val_l2)
        self.lr_window_sum += val_l2

        if len(self.lr_window) == self.window_size:
            rolling_mean = self.lr_window_sum / float(self.window_size)
            self.lr_max_so_far = max(self.lr_max_so_far, rolling_mean)
            if self.lr_max_so_far > 1e-8:
                scale = (rolling_mean / self.lr_max_so_far) ** 1.0
            else:
                scale = 1.0
            if self._applied_scale != scale:
                for group in self.param_groups:
                    group["lr"] = group["zenith_initial_lr"] * scale
                self._applied_scale = scale

        self.last_grad_norm = val_l2
        self.step_count += 1
        return loss

    def state_dict(self):
        """Save the native optimizer state and the exact scalar/window history."""
        state = super().state_dict()
        state["zenith"] = {
            "version": 1,
            "optimizer": self.__class__.__name__,
            "window_size": self.window_size,
            "lr_window": list(self.lr_window),
            "lr_window_sum": self.lr_window_sum,
            "lr_max_so_far": self.lr_max_so_far,
            "last_grad_norm": self.last_grad_norm,
            "step_count": self.step_count,
            "applied_scale": self._applied_scale,
        }
        return state

    def load_state_dict(self, state_dict):
        """Restore Adam's buffers and ZENITH without re-summing the window."""
        history = state_dict.get("zenith", {})
        if history.get("version") != 1 or history.get("optimizer") != self.__class__.__name__:
            raise ValueError(f"Expected a version-1 {self.__class__.__name__} state_dict")
        for group in state_dict["param_groups"]:
            self._validate_execution_options(group)
        state = dict(state_dict)
        history = deepcopy(state.pop("zenith"))
        super().load_state_dict(state)
        self.window_size = history["window_size"]
        self.lr_window = deque(history["lr_window"], maxlen=self.window_size)
        self.lr_window_sum = history["lr_window_sum"]
        self.lr_max_so_far = history["lr_max_so_far"]
        self.last_grad_norm = history["last_grad_norm"]
        self.step_count = history["step_count"]
        self._applied_scale = history["applied_scale"]
        self._norm_params = [p for g in self.param_groups for p in g["params"]]

"""SGD with the ZENITH schedule from the supplied experiment notebooks."""

from collections import deque
from copy import deepcopy
import math

import torch
from torch.optim import SGD


class ZENITH_SGD(SGD):
    """SGD whose next learning rate tracks the rolling gradient-norm mean.

    Matches ``train_model_adaptive`` in the reference notebooks: measure the
    global L2 norm with ``clip_grad_norm_(max_norm=inf)``, take the SGD step,
    then update the window and the LR for the NEXT step. Until ``window_size``
    observations exist, the initial LR is unchanged. There is no patience,
    actual gradient clipping, LR floor, or epoch-wise reset.

    Each parameter group keeps its own initial LR and receives the same global
    ZENITH multiplier. The single-group default is the original experiment.
    Read ``last_grad_norm`` and ``param_groups[i]['lr']`` after ``step()`` to
    obtain the original batch-log values (the latter is the NEXT step's LR).

    Accumulate gradients normally before calling step. With AMP, unscale them
    before step; the reference experiments use full precision without AMP.
    Sparse gradients, differentiable SGD, fused SGD, and CUDA graph capture
    are not supported. ``foreach`` retains PyTorch SGD's default behavior.
    Nonfinite gradient norms are rejected before updating parameters.
    Do not combine this optimizer with an external LR scheduler.
    """

    def __init__(
        self, params, lr=0.1, momentum=0, dampening=0, weight_decay=0,
        nesterov=False, *, window_size=5000, maximize=False, foreach=None,
        differentiable=False, fused=None,
    ):
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self._validate_execution_options({"differentiable": differentiable, "fused": fused})
        super().__init__(
            params, lr=lr, momentum=momentum, dampening=dampening,
            weight_decay=weight_decay, nesterov=nesterov, maximize=maximize,
            foreach=foreach, differentiable=False, fused=fused,
        )
        self.window_size = window_size
        self.lr_window = deque(maxlen=window_size)
        self.lr_window_sum = 0.0
        self.lr_max_so_far = 0.0
        self.last_grad_norm = None
        self.step_count = 0
        self._applied_scale = 1.0

    @staticmethod
    def _validate_execution_options(options):
        if any(options.get(key, False) for key in ("differentiable", "fused")):
            raise ValueError("ZENITH_SGD requires differentiable=False and fused=False/None")

    def add_param_group(self, param_group):
        """Include new parameters in the global norm and the current schedule."""
        group = dict(param_group)
        self._validate_execution_options(group)
        initial_lr = group.get("lr", self.defaults["lr"])
        if isinstance(initial_lr, torch.Tensor):
            raise TypeError("ZENITH_SGD requires scalar Python learning rates")
        if not math.isfinite(initial_lr) or initial_lr < 0:
            raise ValueError("lr must be finite and nonnegative")
        group["zenith_initial_lr"] = initial_lr
        group["lr"] = initial_lr * getattr(self, "_applied_scale", 1.0)
        super().add_param_group(group)
        # Cache the traversal, not gradients: grad can change after zero_grad().
        self._norm_params = [p for g in self.param_groups for p in g["params"]]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Keep this exact kernel/reduction path and scalar sync from the source.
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
            # As in the reference, avoid writing unchanged parameter-group LRs.
            if self._applied_scale != scale:
                for group in self.param_groups:
                    group["lr"] = group["zenith_initial_lr"] * scale
                self._applied_scale = scale

        self.last_grad_norm = val_l2
        self.step_count += 1
        return loss

    def state_dict(self):
        """Save SGD state and the scalar ZENITH history (O(window_size))."""
        state = super().state_dict()
        state["zenith"] = {
            "version": 1,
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
        """Restore the running sum verbatim, rather than recomputing its rounding."""
        if "zenith" not in state_dict or state_dict["zenith"].get("version") != 1:
            raise ValueError("Expected a version-1 ZENITH_SGD state_dict")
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

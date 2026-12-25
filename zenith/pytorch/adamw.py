"""AdamW with the same ZENITH schedule as the supplied Adam experiment."""

from torch.optim import AdamW

from ._adaptive import _ZenithAdaptive

__all__ = ["ZENITH_AdamW"]


class ZENITH_AdamW(_ZenithAdaptive, AdamW):
    """PyTorch AdamW with ZENITH, retaining native decoupled weight decay.

    Uses the identical raw-gradient norm, bounded window, running sum,
    historical maximum and NEXT-step LR timing as ZENITH_Adam and the notebook.
    PyTorch's AdamW performs the actual parameter updates and decoupled decay.

    Defaults match torch.optim.AdamW: lr=0.001, betas=(0.9, 0.999), eps=1e-8,
    weight_decay=0.01, amsgrad=False. ZENITH adds window_size=5000.
    In particular, the default decay is 0.01, whereas ZENITH_Adam defaults to 0.

    Per-group initial LRs share one ZENITH multiplier. last_grad_norm provides
    the norm for logging without another reduction. state_dict() includes the
    native moment buffers and complete ZENITH history for exact resumption.

    Requires Python-scalar LRs and dense gradients. Capturable, differentiable
    and fused modes are unsupported. With AMP, unscale gradients before step.
    Nonfinite gradient norms are rejected before updating parameters.
    Do not attach an external LR scheduler.
    """

    def __init__(
        self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.01, amsgrad=False, *, window_size=5000,
        maximize=False, foreach=None, capturable=False,
        differentiable=False, fused=None,
    ):
        super().__init__(
            params, window_size=window_size, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize,
            foreach=foreach, capturable=capturable,
            differentiable=differentiable, fused=fused,
        )

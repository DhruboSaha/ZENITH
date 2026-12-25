"""Adam with the ZENITH schedule used in the supplied Adam experiment."""

from torch.optim import Adam

from ._adaptive import _ZenithAdaptive

__all__ = ["ZENITH_Adam"]


class ZENITH_Adam(_ZenithAdaptive, Adam):
    """PyTorch Adam with the reference ZENITH gradient-history LR schedule.

    Uses raw gradient L2 norms, not Adam-preconditioned updates. Takes the Adam
    step first, then sets the NEXT step's LR from the rolling mean divided by
    its historical maximum. No patience or finite-threshold gradient clipping.

    Defaults match torch.optim.Adam and the active Adam reference experiment:
    lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False.
    ZENITH adds window_size=5000; adaptation starts when that window is full.
    Each group retains its initial LR, scaled by the same global multiplier.

    Read last_grad_norm after step() to reuse the measured norm for logging.
    param_groups[i]['lr'] then contains the NEXT update's LR. state_dict()
    includes both Adam's moment buffers and the exact ZENITH window/history.

    Requires Python-scalar LRs and dense gradients. Capturable, differentiable
    and fused modes are unsupported. With AMP, unscale gradients before step.
    Nonfinite gradient norms are rejected before updating parameters.
    Do not combine with an external LR scheduler. decoupled_weight_decay=True
    requires a PyTorch version whose native Adam supports that option; use
    ZENITH_AdamW for a dedicated AdamW interface.
    """

    def __init__(
        self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0, amsgrad=False, *, window_size=5000,
        foreach=None, maximize=False, capturable=False, differentiable=False,
        fused=None, decoupled_weight_decay=False,
    ):
        options = {}
        # Omit the newer keyword for older supported PyTorch versions when off.
        if decoupled_weight_decay:
            options["decoupled_weight_decay"] = True
        super().__init__(
            params, window_size=window_size, lr=lr, betas=betas, eps=eps,
            weight_decay=weight_decay, amsgrad=amsgrad, foreach=foreach,
            maximize=maximize, capturable=capturable,
            differentiable=differentiable, fused=fused, **options,
        )

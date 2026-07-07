"""Muon optimizer and a small multi-optimizer wrapper.

Muon (MomentUm Orthogonalized by Newton-schulz) updates 2D weight matrices with
an orthogonalized momentum step. It is applied to the transformer's hidden
weight matrices only; embeddings, the LM head, norms and biases stay on AdamW.

DDP note: this is the single-device Muon. Under DDP every rank holds identical
(all-reduced) gradients, so each rank computes the same orthogonalized update and
parameters stay in sync. That is correct but recomputes the Newton-Schulz
iteration on every rank; a bandwidth-optimal sharded variant is a future
optimization, not a correctness issue.
"""

from typing import List

import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Return an (approximately) orthogonal matrix with the same shape as ``grad``.

    Quintic Newton-Schulz iteration (Bernstein & Jordan). Runs in bfloat16 for
    speed; the coefficients are tuned so the singular values are pushed toward 1.
    """

    assert grad.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if transposed:
        x = x.T
    return x


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.ndim > 2:
                    grad = grad.view(grad.size(0), -1)

                state = self.state[param]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(grad)
                    state["momentum_buffer"] = buf
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf

                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Scale so the update RMS roughly matches an Adam step regardless
                # of the matrix aspect ratio.
                scale = max(1.0, grad.size(0) / grad.size(1)) ** 0.5

                if weight_decay > 0:
                    param.mul_(1.0 - lr * weight_decay)
                param.add_(ortho.view_as(param).to(param.dtype), alpha=-lr * scale)

        return loss


class CombinedOptimizer:
    """Duck-typed optimizer that drives several sub-optimizers as one.

    Exposes a concatenated ``param_groups`` so a single LR scheduler scales every
    group by the same factor (preserving the Muon:AdamW LR ratio), and forwards
    ``zero_grad``/``step``/``state_dict`` to each sub-optimizer.
    """

    def __init__(self, optimizers: List[torch.optim.Optimizer]):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return [group for opt in self.optimizers for group in opt.param_groups]

    @property
    def state(self):
        merged = {}
        for opt in self.optimizers:
            merged.update(opt.state)
        return merged

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        for opt in self.optimizers:
            opt.step()

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict) -> None:
        for opt, sub_state in zip(self.optimizers, state_dict["optimizers"]):
            opt.load_state_dict(sub_state)

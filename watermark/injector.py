"""Server-side gradient-descent watermark injector with early stopping & clean interleaving."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model.resnet_cifar import ResNet18CIFAR


@dataclass(frozen=True)
class InjectionResult:
    """Output of one server-side watermark injection pass."""

    params: list[np.ndarray]
    trigger_accuracy: float
    trigger_loss: float
    steps_used: int
    direction_dot: float
    clean_steps_used: int = 0


class WatermarkInjector:
    """Injects a backdoor watermark via server-side gradient descent.

    Update rule (gradient DESCENT with optional momentum — subtracts trigger gradient):
        v <- momentum * v + lr_wm * grad_w CE(f_w(T), y_wm)
        w <- w - v

    Every ``clean_interleave_every`` trigger steps (default 3 when clean loader is
    provided), one gradient-descent step is taken on a clean reference batch
    (scaled by ``clean_lr_scale``) to prevent class-0 logit bias and preserve
    clean task accuracy.

    GroupNorm parameters are frozen/masked out so only Conv2d and Linear weights
    (returned by ``model.get_target_layer_names()``) are perturbed.
    """

    def __init__(
        self,
        model: ResNet18CIFAR,
        trigger_pairs: list[tuple[torch.Tensor, int]],
        device: torch.device | str,
        *,
        lr_wm: float = 2.0e-3,
        k_max: int = 120,
        momentum: float = 0.9,
        early_stop_threshold: float | None = 0.95,
        start_round: int = 1,
        clean_ref_loader: DataLoader[Any] | None = None,
        clean_interleave_every: int = 3,
        clean_lr_scale: float = 8.0,
    ) -> None:
        if lr_wm <= 0.0:
            raise ValueError(f"lr_wm must be > 0, got {lr_wm}.")
        if k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {k_max}.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
        if not trigger_pairs:
            raise ValueError("trigger_pairs must not be empty.")
        if clean_lr_scale <= 0.0:
            raise ValueError(f"clean_lr_scale must be > 0, got {clean_lr_scale}.")

        self.model = model
        self.device = torch.device(device)
        self.lr_wm = lr_wm
        self.k_max = k_max
        self.momentum = momentum
        self.early_stop_threshold = early_stop_threshold
        self.start_round = start_round
        self.clean_ref_loader = clean_ref_loader
        self.clean_interleave_every = clean_interleave_every
        self.clean_lr_scale = clean_lr_scale
        self._clean_iter: Iterator[Any] | None = None

        self.criterion = nn.CrossEntropyLoss()
        self._target_names = set(model.get_target_layer_names(last_blocks_only=False))

        # Pre-stack trigger batch on target device once for fast server-side steps.
        trig_imgs = torch.stack([img for img, _ in trigger_pairs], dim=0).to(
            device=self.device
        )
        if trig_imgs.ndim == 4:
            trig_imgs = trig_imgs.to(memory_format=torch.channels_last)
        self._trigger_imgs = trig_imgs
        self._trigger_labels = torch.tensor(
            [label for _, label in trigger_pairs],
            dtype=torch.long,
            device=self.device,
        )

    def _next_clean_batch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.clean_ref_loader is None:
            return None
        if self._clean_iter is None:
            self._clean_iter = iter(self.clean_ref_loader)
        try:
            batch = next(self._clean_iter)
        except StopIteration:
            self._clean_iter = iter(self.clean_ref_loader)
            batch = next(self._clean_iter)
        return batch[0], batch[1]

    def compute_trigger_gradient(
        self,
        params: Sequence[np.ndarray],
    ) -> tuple[list[np.ndarray], float]:
        """Compute gradient of CrossEntropyLoss on the full trigger set."""
        self.model.set_parameters_from_ndarrays(params)
        self.model.train()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(self._trigger_imgs)
        loss = self.criterion(logits, self._trigger_labels)
        loss.backward()

        grads: list[np.ndarray] = []
        for name, param in self.model.named_parameters():
            if name in self._target_names and param.grad is not None:
                grads.append(param.grad.detach().cpu().numpy().copy())
            else:
                grads.append(np.zeros(param.shape, dtype=np.float32))

        return grads, float(loss.detach().item())

    def _evaluate_trigger_on_current_model(self) -> float:
        self.model.eval()
        with torch.no_grad():
            preds = self.model(self._trigger_imgs).argmax(dim=1)
            return float((preds == self._trigger_labels).float().mean().item())

    def evaluate_trigger_accuracy(
        self,
        params: Sequence[np.ndarray] | None = None,
    ) -> float:
        """Return fraction of trigger images classified as ``watermark_class``."""
        if params is not None:
            self.model.set_parameters_from_ndarrays(params)
        return self._evaluate_trigger_on_current_model()

    def inject(
        self,
        aggregated_params: Sequence[np.ndarray],
        current_round: int = 1,
    ) -> InjectionResult:
        """Apply K-step device-resident gradient-descent injection with early stopping."""
        w_before = [np.asarray(p, dtype=np.float32).copy() for p in aggregated_params]

        if current_round < self.start_round:
            acc = self.evaluate_trigger_accuracy(w_before)
            return InjectionResult(
                params=w_before,
                trigger_accuracy=acc,
                trigger_loss=float("nan"),
                steps_used=0,
                direction_dot=0.0,
                clean_steps_used=0,
            )

        self.model.set_parameters_from_ndarrays(w_before)

        named_params = list(self.model.named_parameters())
        is_target = [name in self._target_names for name, _ in named_params]
        for flag, (_, p) in zip(is_target, named_params, strict=True):
            p.requires_grad_(flag)

        velocities = [
            torch.zeros_like(p) if flag else None
            for flag, (_, p) in zip(is_target, named_params, strict=True)
        ]
        w_before_tensors = [
            p.detach().clone() if flag else None
            for flag, (_, p) in zip(is_target, named_params, strict=True)
        ]
        pure_trig_after_tensors: list[torch.Tensor | None] | None = None
        first_trigger_grads: list[torch.Tensor | None] | None = None

        last_loss = float("nan")
        steps_used = 0
        clean_steps_used = 0
        trig_acc = 0.0

        try:
            for step in range(1, self.k_max + 1):
                self.model.train()
                self.model.zero_grad(set_to_none=True)
                logits = self.model(self._trigger_imgs)
                loss_t = self.criterion(logits, self._trigger_labels)
                loss_t.backward()
                last_loss = float(loss_t.detach().item())

                if first_trigger_grads is None:
                    first_trigger_grads = [
                        (p.grad.detach().clone() if (flag and p.grad is not None) else None)
                        for flag, (_, p) in zip(is_target, named_params, strict=True)
                    ]

                # Gradient DESCENT: subtract velocity / lr_wm * grad to minimize trigger loss.
                with torch.no_grad():
                    for idx, (flag, (_, p)) in enumerate(
                        zip(is_target, named_params, strict=True)
                    ):
                        if not flag or p.grad is None:
                            continue
                        v = velocities[idx]
                        assert v is not None
                        v.mul_(self.momentum).add_(p.grad, alpha=self.lr_wm)
                        p.sub_(v)

                    if step == 1:
                        pure_trig_after_tensors = [
                            p.detach().clone() if flag else None
                            for flag, (_, p) in zip(is_target, named_params, strict=True)
                        ]

                steps_used = step

                # Every Nth step (default every 3rd step), run one clean reference step
                # to counteract class-0 logit bias and preserve clean task accuracy.
                ran_clean_step = False
                if (
                    self.clean_interleave_every > 0
                    and step % self.clean_interleave_every == 0
                    and self.clean_ref_loader is not None
                ):
                    clean_batch = self._next_clean_batch()
                    if clean_batch is not None:
                        cx = clean_batch[0].to(device=self.device, non_blocking=True)
                        if cx.ndim == 4:
                            cx = cx.to(memory_format=torch.channels_last)
                        cy = clean_batch[1].to(device=self.device, non_blocking=True)

                        self.model.train()
                        self.model.zero_grad(set_to_none=True)
                        loss_c = self.criterion(self.model(cx), cy)
                        loss_c.backward()

                        lr_clean = self.lr_wm * self.clean_lr_scale
                        with torch.no_grad():
                            for idx, (flag, (_, p)) in enumerate(
                                zip(is_target, named_params, strict=True)
                            ):
                                if not flag or p.grad is None:
                                    continue
                                v = velocities[idx]
                                assert v is not None
                                v.mul_(self.momentum).add_(p.grad, alpha=lr_clean)
                                p.sub_(v)
                        clean_steps_used += 1
                        ran_clean_step = True

                can_early_stop = (
                    self.clean_ref_loader is None
                    or self.clean_interleave_every <= 0
                    or ran_clean_step
                )
                if (
                    can_early_stop
                    and self.early_stop_threshold is not None
                ):
                    trig_acc = self._evaluate_trigger_on_current_model()
                    if trig_acc >= self.early_stop_threshold:
                        break
                elif step == self.k_max:
                    trig_acc = self._evaluate_trigger_on_current_model()
        finally:
            for _, p in named_params:
                p.requires_grad_(True)

        assert first_trigger_grads is not None
        assert pure_trig_after_tensors is not None
        # When no clean steps ran, measure total (w_after - w_before) . g_1 directly;
        # when clean reference steps interleaved, measure pure trigger step-1 update
        # (w_after_trig1 - w_before) . g_1 so clean-task gradients do not pollute the sign check.
        ref_after_tensors = (
            [p.detach() if flag else None for flag, (_, p) in zip(is_target, named_params, strict=True)]
            if clean_steps_used == 0
            else pure_trig_after_tensors
        )
        direction_dot_t = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        grad_norm_sq_t = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            for p_after_ref, p_init, g1 in zip(
                ref_after_tensors, w_before_tensors, first_trigger_grads, strict=True
            ):
                if p_after_ref is not None and p_init is not None and g1 is not None:
                    d64 = (p_after_ref - p_init).to(dtype=torch.float64).reshape(-1)
                    g64 = g1.to(dtype=torch.float64).reshape(-1)
                    direction_dot_t += torch.dot(d64, g64)
                    grad_norm_sq_t += torch.dot(g64, g64)

        direction_dot = float(direction_dot_t.item())
        grad_norm_sq = float(grad_norm_sq_t.item())

        if grad_norm_sq > 0.0 and direction_dot >= 0.0:
            raise RuntimeError(
                f"Watermark injection moved in the WRONG direction "
                f"(dot(trigger_delta, trigger_grad) = {direction_dot:.6e} >= 0). "
                "Must subtract trigger gradient (gradient descent)."
            )

        updated_params = self.model.get_parameters_as_ndarrays()
        return InjectionResult(
            params=updated_params,
            trigger_accuracy=trig_acc,
            trigger_loss=last_loss,
            steps_used=steps_used,
            direction_dot=direction_dot,
            clean_steps_used=clean_steps_used,
        )

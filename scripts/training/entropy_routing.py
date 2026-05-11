#!/usr/bin/env python3
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EntropyHeadConfig:
    enabled: bool = False
    window_size: int = 32
    hidden_dim: int = 128
    min_n: float = 3.0
    max_n: float = 10.0
    default_n: float = 6.0
    router_bias_strength: float = 0.1
    router_target_mix: float = 0.0
    router_delta_strength: float = 0.0
    router_delta_l2_alpha: float = 0.0
    router_prob_nudge_max_shift: float = 0.35
    router_input_adapter_strength: float = 0.0
    router_input_adapter_warmup_steps: int = 0
    router_input_adapter_max_rms_fraction: float = 0.5
    residual_compute_strength: float = 0.0
    residual_compute_warmup_steps: int = 0
    residual_compute_hidden_dim: int = 128
    residual_compute_max_rms_fraction: float = 0.1
    residual_compute_gate_l1_alpha: float = 0.0
    entropy_prior_strength: float = 0.0
    target_residual_scale: float = 1.0
    router_budget_strength: float = 0.0
    router_budget_min_boundaries: int = 1
    router_budget_anchor_to_base: bool = False
    router_budget_keep_base: bool = False
    router_budget_max_change_fraction: float = 1.0
    router_budget_warmup_steps: int = 0
    router_intervention_mode: str = "legacy"
    router_soft_only: bool = False
    router_soft_strength: float = 0.0
    router_soft_warmup_steps: int = 0
    router_selected_prob_strength: float = 0.0
    router_selected_prob_warmup_steps: int = 0
    router_selected_prob_max_shift: float = 0.6
    adaptive_ratio_loss_alpha: float = 0.03
    entropy_guidance_loss_alpha: float = 0.0
    lm_guidance_loss_alpha: float = 0.0
    target_n_min_std: float = 0.0
    target_n_std_loss_alpha: float = 1.0
    target_rate_balance_strength: float = 0.0
    head_learning_rate: float = 1.0e-3
    router_learning_rate: float = 5.0e-5
    freeze_backbone_steps: int = 0

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "EntropyHeadConfig":
        raw = raw or {}
        return cls(
            enabled=bool(raw.get("enabled", False)),
            window_size=int(raw.get("window_size", cls.window_size)),
            hidden_dim=int(raw.get("hidden_dim", cls.hidden_dim)),
            min_n=float(raw.get("min_n", cls.min_n)),
            max_n=float(raw.get("max_n", cls.max_n)),
            default_n=float(raw.get("default_n", cls.default_n)),
            router_bias_strength=float(raw.get("router_bias_strength", cls.router_bias_strength)),
            router_target_mix=float(raw.get("router_target_mix", cls.router_target_mix)),
            router_delta_strength=float(raw.get("router_delta_strength", cls.router_delta_strength)),
            router_delta_l2_alpha=float(raw.get("router_delta_l2_alpha", cls.router_delta_l2_alpha)),
            router_prob_nudge_max_shift=float(
                raw.get("router_prob_nudge_max_shift", cls.router_prob_nudge_max_shift)
            ),
            router_input_adapter_strength=float(
                raw.get("router_input_adapter_strength", cls.router_input_adapter_strength)
            ),
            router_input_adapter_warmup_steps=int(
                raw.get("router_input_adapter_warmup_steps", cls.router_input_adapter_warmup_steps)
            ),
            router_input_adapter_max_rms_fraction=float(
                raw.get("router_input_adapter_max_rms_fraction", cls.router_input_adapter_max_rms_fraction)
            ),
            residual_compute_strength=float(raw.get("residual_compute_strength", cls.residual_compute_strength)),
            residual_compute_warmup_steps=int(
                raw.get("residual_compute_warmup_steps", cls.residual_compute_warmup_steps)
            ),
            residual_compute_hidden_dim=int(raw.get("residual_compute_hidden_dim", cls.residual_compute_hidden_dim)),
            residual_compute_max_rms_fraction=float(
                raw.get("residual_compute_max_rms_fraction", cls.residual_compute_max_rms_fraction)
            ),
            residual_compute_gate_l1_alpha=float(
                raw.get("residual_compute_gate_l1_alpha", cls.residual_compute_gate_l1_alpha)
            ),
            entropy_prior_strength=float(raw.get("entropy_prior_strength", cls.entropy_prior_strength)),
            target_residual_scale=float(raw.get("target_residual_scale", cls.target_residual_scale)),
            router_budget_strength=float(raw.get("router_budget_strength", cls.router_budget_strength)),
            router_budget_min_boundaries=int(
                raw.get("router_budget_min_boundaries", cls.router_budget_min_boundaries)
            ),
            router_budget_anchor_to_base=bool(
                raw.get("router_budget_anchor_to_base", cls.router_budget_anchor_to_base)
            ),
            router_budget_keep_base=bool(raw.get("router_budget_keep_base", cls.router_budget_keep_base)),
            router_budget_max_change_fraction=float(
                raw.get("router_budget_max_change_fraction", cls.router_budget_max_change_fraction)
            ),
            router_budget_warmup_steps=int(raw.get("router_budget_warmup_steps", cls.router_budget_warmup_steps)),
            router_intervention_mode=str(raw.get("router_intervention_mode", cls.router_intervention_mode)),
            router_soft_only=bool(raw.get("router_soft_only", cls.router_soft_only)),
            router_soft_strength=float(raw.get("router_soft_strength", cls.router_soft_strength)),
            router_soft_warmup_steps=int(raw.get("router_soft_warmup_steps", cls.router_soft_warmup_steps)),
            router_selected_prob_strength=float(
                raw.get("router_selected_prob_strength", cls.router_selected_prob_strength)
            ),
            router_selected_prob_warmup_steps=int(
                raw.get("router_selected_prob_warmup_steps", cls.router_selected_prob_warmup_steps)
            ),
            router_selected_prob_max_shift=float(
                raw.get("router_selected_prob_max_shift", cls.router_selected_prob_max_shift)
            ),
            adaptive_ratio_loss_alpha=float(raw.get("adaptive_ratio_loss_alpha", cls.adaptive_ratio_loss_alpha)),
            entropy_guidance_loss_alpha=float(
                raw.get("entropy_guidance_loss_alpha", cls.entropy_guidance_loss_alpha)
            ),
            lm_guidance_loss_alpha=float(raw.get("lm_guidance_loss_alpha", cls.lm_guidance_loss_alpha)),
            target_n_min_std=float(raw.get("target_n_min_std", cls.target_n_min_std)),
            target_n_std_loss_alpha=float(raw.get("target_n_std_loss_alpha", cls.target_n_std_loss_alpha)),
            target_rate_balance_strength=float(
                raw.get("target_rate_balance_strength", cls.target_rate_balance_strength)
            ),
            head_learning_rate=float(raw.get("head_learning_rate", cls.head_learning_rate)),
            router_learning_rate=float(raw.get("router_learning_rate", cls.router_learning_rate)),
            freeze_backbone_steps=int(raw.get("freeze_backbone_steps", cls.freeze_backbone_steps)),
        )


@dataclass
class EntropyMetrics:
    adaptive_ratio_loss: torch.Tensor
    window_ratio_loss: torch.Tensor
    entropy_guidance_loss: torch.Tensor
    lm_guidance_loss: torch.Tensor
    target_n_std_loss: torch.Tensor
    target_n_mean: torch.Tensor
    target_n_min: torch.Tensor
    target_n_max: torch.Tensor
    target_n_std: torch.Tensor
    target_boundary_rate: torch.Tensor
    target_rate_balance_error: torch.Tensor
    selected_fraction: torch.Tensor
    base_selected_fraction: torch.Tensor
    effective_n: torch.Tensor
    base_effective_n: torch.Tensor
    boundary_rate_gap: torch.Tensor
    routing_change_fraction: torch.Tensor
    routing_added_fraction: torch.Tensor
    routing_pruned_fraction: torch.Tensor
    router_budget_strength: torch.Tensor
    prob_fraction: torch.Tensor
    base_prob_fraction: torch.Tensor
    selected_prob_mean: torch.Tensor
    base_selected_prob_mean: torch.Tensor
    boundary_prob_delta_mean: torch.Tensor
    soft_boundary_delta_abs: torch.Tensor
    selected_prob_delta_mean: torch.Tensor
    selected_prob_delta_abs: torch.Tensor
    selected_prob_up_fraction: torch.Tensor
    selected_prob_down_fraction: torch.Tensor
    router_soft_strength: torch.Tensor
    router_selected_prob_strength: torch.Tensor
    router_input_adapter_strength: torch.Tensor
    input_adapter_delta_abs: torch.Tensor
    input_adapter_delta_l2: torch.Tensor
    router_delta_abs: torch.Tensor
    router_delta_l2: torch.Tensor


@dataclass
class EntropyComputeMetrics:
    adaptive_compute_loss: torch.Tensor
    entropy_guidance_loss: torch.Tensor
    lm_guidance_loss: torch.Tensor
    target_n_std_loss: torch.Tensor
    residual_gate_l1_loss: torch.Tensor
    target_n_mean: torch.Tensor
    target_n_min: torch.Tensor
    target_n_max: torch.Tensor
    target_n_std: torch.Tensor
    residual_compute_strength: torch.Tensor
    residual_gate_mean: torch.Tensor
    residual_gate_min: torch.Tensor
    residual_gate_max: torch.Tensor
    residual_gate_std: torch.Tensor
    residual_delta_abs: torch.Tensor
    residual_delta_l2: torch.Tensor
    residual_applied_abs: torch.Tensor
    residual_applied_l2: torch.Tensor
    residual_applied_rms_ratio: torch.Tensor


class EntropyHead(nn.Module):
    def __init__(self, d_model: int, config: EntropyHeadConfig, device=None, dtype=None) -> None:
        super().__init__()
        if config.min_n <= 1.0:
            raise ValueError("min_n must be greater than 1.0")
        if config.max_n <= config.min_n:
            raise ValueError("max_n must be greater than min_n")
        if not (config.min_n <= config.default_n <= config.max_n):
            raise ValueError("default_n must be inside [min_n, max_n]")
        self.config = config
        self.d_model = d_model
        factory_kwargs = {"device": device, "dtype": dtype}
        self.proj = nn.Sequential(
            nn.Linear(d_model + 1, config.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, 1, **factory_kwargs),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(d_model + 1, config.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, 1, **factory_kwargs),
        )
        self.adapter_proj = nn.Sequential(
            nn.Linear(d_model + 1, config.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, d_model, **factory_kwargs),
        )
        self._init_default_target()

    def _init_default_target(self) -> None:
        final = self.proj[-1]
        nn.init.zeros_(final.weight)
        default_pos = (self.config.default_n - self.config.min_n) / (self.config.max_n - self.config.min_n)
        default_pos = min(max(default_pos, 1e-4), 1.0 - 1e-4)
        with torch.no_grad():
            final.bias.fill_(math.log(default_pos / (1.0 - default_pos)))
        delta_final = self.delta_proj[-1]
        nn.init.zeros_(delta_final.weight)
        nn.init.zeros_(delta_final.bias)
        adapter_final = self.adapter_proj[-1]
        nn.init.zeros_(adapter_final.weight)
        nn.init.zeros_(adapter_final.bias)

    def token_entropy(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float().abs()
        probs = torch.softmax(values, dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        return entropy / math.log(hidden_states.shape[-1])

    def causal_window_mean(self, values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        window = max(int(self.config.window_size), 1)
        values = values.float()
        if mask is None:
            mask_f = torch.ones_like(values)
        else:
            mask_f = mask.to(dtype=values.dtype)
            values = values * mask_f
        padded_values = F.pad(values.cumsum(dim=1), (1, 0))
        padded_counts = F.pad(mask_f.cumsum(dim=1), (1, 0))
        idx = torch.arange(values.shape[1], device=values.device) + 1
        start = (idx - window).clamp_min(0)
        total = padded_values[:, idx] - padded_values[:, start]
        count = (padded_counts[:, idx] - padded_counts[:, start]).clamp_min(1.0)
        return total / count

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        entropy = self.causal_window_mean(self.token_entropy(hidden_states), mask=mask)
        features = torch.cat((hidden_states, entropy.to(hidden_states.dtype).unsqueeze(-1)), dim=-1)
        learned_position = torch.sigmoid(self.proj(features).squeeze(-1).float())
        prior_strength = min(max(float(self.config.entropy_prior_strength), 0.0), 1.0)
        if prior_strength > 0.0:
            default_position = (self.config.default_n - self.config.min_n) / (
                self.config.max_n - self.config.min_n
            )
            entropy_position = (1.0 - entropy.float()).clamp(0.0, 1.0)
            residual_scale = max(float(self.config.target_residual_scale), 0.0)
            residual = (learned_position - default_position) * residual_scale
            position = (1.0 - prior_strength) * default_position + prior_strength * entropy_position + residual
            position = position.clamp(0.0, 1.0)
        else:
            position = learned_position
        target_n = self.config.min_n + position * (self.config.max_n - self.config.min_n)
        router_delta = torch.tanh(self.delta_proj(features).squeeze(-1).float())
        input_adapter_delta = torch.tanh(self.adapter_proj(features).float()).to(hidden_states.dtype)
        if mask is not None:
            target_n = torch.where(mask, target_n, torch.full_like(target_n, self.config.default_n))
            router_delta = torch.where(mask, router_delta, torch.zeros_like(router_delta))
            input_adapter_delta = torch.where(mask.unsqueeze(-1), input_adapter_delta, torch.zeros_like(input_adapter_delta))
        target_n = self._balance_target_rate(target_n, mask=mask)
        return target_n, entropy, router_delta, input_adapter_delta

    def _balance_target_rate(self, target_n: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        strength = min(max(float(self.config.target_rate_balance_strength), 0.0), 1.0)
        if strength <= 0.0:
            return target_n
        target_rate = (1.0 / target_n.float()).clamp(1.0 / self.config.max_n, 1.0 / self.config.min_n)
        default_rate = target_rate.new_tensor(1.0 / self.config.default_n)
        if target_rate.ndim == 1:
            if mask is None:
                mean_rate = target_rate.mean().clamp_min(1e-4)
            else:
                mask_f = mask.to(dtype=target_rate.dtype)
                mean_rate = ((target_rate * mask_f).sum() / mask_f.sum().clamp_min(1.0)).clamp_min(1e-4)
        else:
            if mask is None:
                mean_rate = target_rate.mean(dim=-1, keepdim=True).clamp_min(1e-4)
            else:
                mask_f = mask.to(dtype=target_rate.dtype)
                total_rate = (target_rate * mask_f).sum(dim=-1, keepdim=True)
                total_count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_rate = (total_rate / total_count).clamp_min(1e-4)
        balanced_rate = (target_rate * (default_rate / mean_rate)).clamp(
            1.0 / self.config.max_n,
            1.0 / self.config.min_n,
        )
        balanced_target_n = 1.0 / balanced_rate
        return (1.0 - strength) * target_n + strength * balanced_target_n.to(target_n.dtype)


class EntropyRoutingModule(nn.Module):
    def __init__(self, base_routing_module: nn.Module, config: EntropyHeadConfig) -> None:
        super().__init__()
        self.base_routing_module = base_routing_module
        self.config = config
        self.current_step = 0
        d_model = int(getattr(base_routing_module, "d_model"))
        sample_param = next(base_routing_module.parameters(), None)
        device = sample_param.device if sample_param is not None else None
        dtype = sample_param.dtype if sample_param is not None else None
        self.entropy_head = EntropyHead(d_model, config, device=device, dtype=dtype)

    def allocate_inference_cache(self, *args, **kwargs):
        return self.base_routing_module.allocate_inference_cache(*args, **kwargs)

    def set_training_step(self, step: int) -> None:
        self.current_step = max(int(step), 0)

    def _native_ratio_mode(self) -> bool:
        return self.config.router_intervention_mode in {
            "native_ratio",
            "native_ratio_soft_prob",
            "native_ratio_input_adapter",
        }

    def _native_soft_prob_mode(self) -> bool:
        return self.config.router_intervention_mode == "native_ratio_soft_prob"

    def _native_input_adapter_mode(self) -> bool:
        return self.config.router_intervention_mode == "native_ratio_input_adapter"

    def _effective_budget_strength(self) -> float:
        strength = min(max(float(self.config.router_budget_strength), 0.0), 1.0)
        warmup_steps = max(int(self.config.router_budget_warmup_steps), 0)
        if warmup_steps > 0:
            strength *= min(float(self.current_step) / float(warmup_steps), 1.0)
        return strength

    def _effective_soft_strength(self) -> float:
        strength = min(max(float(self.config.router_soft_strength), 0.0), 1.0)
        warmup_steps = max(int(self.config.router_soft_warmup_steps), 0)
        if warmup_steps > 0:
            strength *= min(float(self.current_step) / float(warmup_steps), 1.0)
        return strength

    def _effective_selected_prob_strength(self) -> float:
        strength = max(float(self.config.router_selected_prob_strength), 0.0)
        warmup_steps = max(int(self.config.router_selected_prob_warmup_steps), 0)
        if warmup_steps > 0:
            strength *= min(float(self.current_step) / float(warmup_steps), 1.0)
        return strength

    def _effective_input_adapter_strength(self) -> float:
        strength = max(float(self.config.router_input_adapter_strength), 0.0)
        warmup_steps = max(int(self.config.router_input_adapter_warmup_steps), 0)
        if warmup_steps > 0:
            strength *= min(float(self.current_step) / float(warmup_steps), 1.0)
        return strength

    def _prepare_head_inputs(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        if cu_seqlens is None:
            return hidden_states, mask, False
        head_hidden = hidden_states.unsqueeze(0)
        head_mask = torch.ones(head_hidden.shape[:-1], device=hidden_states.device, dtype=torch.bool)
        return head_hidden, head_mask, True

    def _flatten_if_needed(self, tensor: torch.Tensor, was_packed: bool) -> torch.Tensor:
        return tensor.squeeze(0) if was_packed else tensor

    def _apply_input_adapter(
        self,
        hidden_states: torch.Tensor,
        input_adapter_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        strength = self._effective_input_adapter_strength()
        if strength <= 0.0:
            return hidden_states, torch.zeros_like(input_adapter_delta)
        delta = input_adapter_delta.to(dtype=hidden_states.dtype)
        max_fraction = max(float(self.config.router_input_adapter_max_rms_fraction), 0.0)
        if max_fraction > 0.0:
            hidden_rms = hidden_states.float().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta_rms = delta.float().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            max_delta_rms = hidden_rms * max_fraction
            delta = delta * (max_delta_rms / delta_rms).clamp_max(1.0).to(delta.dtype)
        applied_delta = strength * delta
        return hidden_states + applied_delta, applied_delta

    def _bias_boundary_prob(
        self,
        boundary_prob: torch.Tensor,
        target_n: torch.Tensor,
        router_delta: torch.Tensor,
        base_boundary_prob: torch.Tensor,
    ) -> torch.Tensor:
        target_shift = self._target_boundary_logit_shift(target_n)
        boundary_rate = (1.0 / target_n).clamp(1e-4, 1.0 - 1e-4)
        target_logits = torch.logit(boundary_rate)
        base_logits = torch.logit(boundary_prob[..., 1].float().clamp(1e-4, 1.0 - 1e-4))
        biased_logits = base_logits + self.config.router_bias_strength * target_shift
        mix = min(max(float(self.config.router_target_mix), 0.0), 1.0)
        mixed_logits = (1.0 - mix) * biased_logits + mix * target_logits
        adjusted_logits = mixed_logits + self.config.router_delta_strength * router_delta
        adjusted_boundary = torch.sigmoid(adjusted_logits)
        forced_boundary = base_boundary_prob[..., 1].float() >= 1.0 - 1e-6
        adjusted_boundary = torch.where(forced_boundary, torch.ones_like(adjusted_boundary), adjusted_boundary)
        return torch.stack((1.0 - adjusted_boundary, adjusted_boundary), dim=-1).to(boundary_prob.dtype)

    def _target_boundary_logit_shift(self, target_n: torch.Tensor) -> torch.Tensor:
        boundary_rate = (1.0 / target_n).clamp(1e-4, 1.0 - 1e-4)
        default_rate = torch.full_like(boundary_rate, 1.0 / self.config.default_n)
        return torch.logit(boundary_rate) - torch.logit(default_rate)

    def _blend_soft_boundary_prob(
        self,
        base_boundary_prob: torch.Tensor,
        adjusted_boundary_prob: torch.Tensor,
    ) -> torch.Tensor:
        strength = self._effective_soft_strength()
        if strength <= 0.0:
            return base_boundary_prob
        base_boundary = base_boundary_prob[..., 1].float().clamp(1e-4, 1.0 - 1e-4)
        adjusted_boundary = adjusted_boundary_prob[..., 1].float().clamp(1e-4, 1.0 - 1e-4)
        base_logits = torch.logit(base_boundary)
        adjusted_logits = torch.logit(adjusted_boundary)
        mixed_boundary = torch.sigmoid((1.0 - strength) * base_logits + strength * adjusted_logits)
        forced_boundary = base_boundary_prob[..., 1].float() >= 1.0 - 1e-6
        mixed_boundary = torch.where(forced_boundary, torch.ones_like(mixed_boundary), mixed_boundary)
        return torch.stack((1.0 - mixed_boundary, mixed_boundary), dim=-1).to(base_boundary_prob.dtype)

    def _native_soft_boundary_prob(
        self,
        base_boundary_prob: torch.Tensor,
        target_n: torch.Tensor,
    ) -> torch.Tensor:
        strength = self._effective_soft_strength()
        if strength <= 0.0:
            return base_boundary_prob
        base_boundary = base_boundary_prob[..., 1].float().clamp(1e-4, 1.0 - 1e-4)
        base_logits = torch.logit(base_boundary)
        target_shift = self._target_boundary_logit_shift(target_n).to(base_logits.device)
        max_shift = max(float(self.config.router_prob_nudge_max_shift), 0.0)
        if max_shift > 0.0:
            target_shift = target_shift.clamp(min=-max_shift, max=max_shift)
        nudged_boundary = torch.sigmoid(base_logits + strength * target_shift)
        forced_boundary = base_boundary_prob[..., 1].float() >= 1.0 - 1e-6
        nudged_boundary = torch.where(forced_boundary, torch.ones_like(nudged_boundary), nudged_boundary)
        return torch.stack((1.0 - nudged_boundary, nudged_boundary), dim=-1).to(base_boundary_prob.dtype)

    def _adjust_selected_probs(
        self,
        selected_probs: torch.Tensor,
        target_n: torch.Tensor,
        boundary_mask: torch.Tensor,
        base_selected_probs: torch.Tensor,
    ) -> torch.Tensor:
        strength = self._effective_selected_prob_strength()
        if strength <= 0.0:
            return selected_probs
        selected = selected_probs.float().squeeze(-1).clamp(1e-4, 1.0 - 1e-4)
        target_shift = self._target_boundary_logit_shift(target_n).to(selected.device)
        selected_shift = strength * torch.where(boundary_mask, target_shift, -target_shift)
        max_shift = max(float(self.config.router_selected_prob_max_shift), 0.0)
        if max_shift > 0.0:
            selected_shift = selected_shift.clamp(min=-max_shift, max=max_shift)
        adjusted = torch.sigmoid(torch.logit(selected) + selected_shift)
        forced_selected = base_selected_probs.float().squeeze(-1) >= 1.0 - 1e-6
        adjusted = torch.where(forced_selected, torch.ones_like(adjusted), adjusted)
        return adjusted.to(selected_probs.dtype).unsqueeze(-1)

    def _budget_boundary_mask(
        self,
        adjusted_boundary_prob: torch.Tensor,
        target_n: torch.Tensor,
        base_boundary_prob: torch.Tensor,
        base_boundary_mask: torch.Tensor,
        mask: torch.Tensor | None,
        budget_strength: float,
    ) -> torch.Tensor:
        boundary_scores = adjusted_boundary_prob[..., 1].float()
        target_rate = (1.0 / target_n.float()).clamp(1e-4, 1.0)
        forced_boundary = base_boundary_prob[..., 1].float() >= 1.0 - 1e-6
        was_1d = boundary_scores.ndim == 1
        scores_2d = boundary_scores.unsqueeze(0) if was_1d else boundary_scores
        rate_2d = target_rate.unsqueeze(0) if was_1d else target_rate
        forced_2d = forced_boundary.unsqueeze(0) if was_1d else forced_boundary
        base_mask_2d = base_boundary_mask.unsqueeze(0) if was_1d else base_boundary_mask
        base_mask_2d = base_mask_2d.to(dtype=torch.bool, device=scores_2d.device)
        if mask is None:
            valid_2d = torch.ones_like(scores_2d, dtype=torch.bool)
        else:
            valid_2d = mask.unsqueeze(0) if mask.ndim == 1 else mask
            valid_2d = valid_2d.to(dtype=torch.bool, device=scores_2d.device)
        selected = torch.zeros_like(scores_2d, dtype=torch.bool)
        window = max(int(self.config.window_size), 1)
        min_boundaries = max(int(self.config.router_budget_min_boundaries), 0)
        max_change_fraction = min(max(float(self.config.router_budget_max_change_fraction), 0.0), 1.0)
        for batch_idx in range(scores_2d.shape[0]):
            for start in range(0, scores_2d.shape[1], window):
                end = min(start + window, scores_2d.shape[1])
                valid = valid_2d[batch_idx, start:end]
                valid_count = int(valid.sum().item())
                if valid_count == 0:
                    continue
                forced = forced_2d[batch_idx, start:end] & valid
                base = (base_mask_2d[batch_idx, start:end] & valid) | forced
                forced_count = int(forced.sum().item())
                base_count = int(base.sum().item())
                desired_rate = float(rate_2d[batch_idx, start:end][valid].mean().detach().cpu())
                target_count = int(round(desired_rate * valid_count))
                if self.config.router_budget_anchor_to_base:
                    desired = int(round((1.0 - budget_strength) * base_count + budget_strength * target_count))
                else:
                    desired = target_count
                max_delta = int(math.ceil(max_change_fraction * valid_count))
                desired = min(max(desired, base_count - max_delta), base_count + max_delta)
                if self.config.router_budget_keep_base:
                    desired = max(desired, base_count)
                desired = max(min_boundaries, desired, forced_count)
                desired = min(desired, valid_count)
                if desired >= base_count:
                    selected[batch_idx, start:end] |= base
                    remaining = desired - base_count
                    if remaining <= 0:
                        continue
                    candidates = valid & ~base
                else:
                    selected[batch_idx, start:end] |= forced
                    remaining = desired - forced_count
                    if remaining <= 0:
                        continue
                    candidates = base & ~forced
                candidate_count = int(candidates.sum().item())
                if candidate_count == 0:
                    continue
                take = min(remaining, candidate_count)
                candidate_scores = scores_2d[batch_idx, start:end].masked_fill(~candidates, float("-inf"))
                topk = torch.topk(candidate_scores, k=take).indices
                selected[batch_idx, start:end].scatter_(0, topk, True)
        return selected.squeeze(0) if was_1d else selected

    def _with_entropy_fields(
        self,
        output: Any,
        adjusted_boundary_prob: torch.Tensor,
        target_n: torch.Tensor,
        entropy: torch.Tensor,
        router_delta: torch.Tensor,
        mask: torch.Tensor | None,
        base_boundary_prob: torch.Tensor,
        use_budget: bool = True,
    ) -> Any:
        budget_strength = self._effective_budget_strength()
        soft_strength = self._effective_soft_strength()
        selected_prob_strength = self._effective_selected_prob_strength()
        argmax_mask = torch.argmax(adjusted_boundary_prob, dim=-1) == 1
        base_boundary_mask = output.boundary_mask.to(dtype=torch.bool, device=adjusted_boundary_prob.device)
        if self.config.router_soft_only:
            boundary_mask = base_boundary_mask
        elif use_budget and budget_strength > 0.0:
            budget_mask = self._budget_boundary_mask(
                adjusted_boundary_prob,
                target_n,
                base_boundary_prob,
                base_boundary_mask,
                mask,
                budget_strength,
            )
            boundary_mask = budget_mask
        else:
            boundary_mask = argmax_mask
        if mask is not None:
            boundary_mask = boundary_mask & mask
        selected_idx = boundary_mask.long()
        selected_probs = adjusted_boundary_prob.gather(dim=-1, index=selected_idx.unsqueeze(-1))
        selected_probs = self._adjust_selected_probs(
            selected_probs,
            target_n,
            boundary_mask,
            output.selected_probs,
        )
        adjusted = type(output)(
            boundary_prob=adjusted_boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=selected_probs,
        )
        adjusted.entropy_target_n = target_n
        adjusted.entropy_score = entropy
        adjusted.entropy_router_delta = router_delta
        adjusted.entropy_input_adapter_delta = torch.zeros_like(adjusted_boundary_prob)
        adjusted.entropy_base_boundary_mask = base_boundary_mask
        adjusted.entropy_base_boundary_prob = base_boundary_prob
        adjusted.entropy_base_selected_probs = output.selected_probs
        adjusted.entropy_target_boundary_rate = 1.0 / target_n
        adjusted.entropy_router_bias_strength = self.config.router_bias_strength
        adjusted.entropy_router_budget_strength = budget_strength
        adjusted.entropy_router_soft_strength = soft_strength
        adjusted.entropy_router_selected_prob_strength = selected_prob_strength
        adjusted.entropy_router_input_adapter_strength = 0.0
        adjusted.entropy_config = self.config
        return adjusted

    def _attach_entropy_fields(
        self,
        output: Any,
        target_n: torch.Tensor,
        entropy: torch.Tensor,
        router_delta: torch.Tensor,
        input_adapter_delta: torch.Tensor | None = None,
        base_output: Any | None = None,
    ) -> Any:
        base_output = base_output or output
        input_adapter_delta = input_adapter_delta if input_adapter_delta is not None else torch.zeros_like(output.boundary_prob[..., 1])
        output.entropy_target_n = target_n
        output.entropy_score = entropy
        output.entropy_router_delta = router_delta
        output.entropy_input_adapter_delta = input_adapter_delta
        output.entropy_base_boundary_mask = base_output.boundary_mask
        output.entropy_base_boundary_prob = base_output.boundary_prob
        output.entropy_base_selected_probs = base_output.selected_probs
        output.entropy_target_boundary_rate = 1.0 / target_n
        output.entropy_router_bias_strength = 0.0
        output.entropy_router_budget_strength = 0.0
        output.entropy_router_soft_strength = 0.0
        output.entropy_router_selected_prob_strength = 0.0
        output.entropy_router_input_adapter_strength = self._effective_input_adapter_strength()
        output.entropy_config = self.config
        return output

    def _with_native_soft_prob_fields(
        self,
        output: Any,
        adjusted_boundary_prob: torch.Tensor,
        target_n: torch.Tensor,
        entropy: torch.Tensor,
        router_delta: torch.Tensor,
    ) -> Any:
        adjusted = type(output)(
            boundary_prob=adjusted_boundary_prob,
            boundary_mask=output.boundary_mask,
            selected_probs=output.selected_probs,
        )
        adjusted.entropy_target_n = target_n
        adjusted.entropy_score = entropy
        adjusted.entropy_router_delta = router_delta
        adjusted.entropy_input_adapter_delta = torch.zeros_like(adjusted_boundary_prob)
        adjusted.entropy_base_boundary_mask = output.boundary_mask
        adjusted.entropy_base_boundary_prob = output.boundary_prob
        adjusted.entropy_base_selected_probs = output.selected_probs
        adjusted.entropy_target_boundary_rate = 1.0 / target_n
        adjusted.entropy_router_bias_strength = 0.0
        adjusted.entropy_router_budget_strength = 0.0
        adjusted.entropy_router_soft_strength = self._effective_soft_strength()
        adjusted.entropy_router_selected_prob_strength = 0.0
        adjusted.entropy_router_input_adapter_strength = 0.0
        adjusted.entropy_config = self.config
        return adjusted

    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        head_hidden, head_mask, was_packed = self._prepare_head_inputs(hidden_states, cu_seqlens, mask)
        target_n, entropy, router_delta, input_adapter_delta = self.entropy_head(head_hidden, mask=head_mask)
        target_n = self._flatten_if_needed(target_n, was_packed)
        entropy = self._flatten_if_needed(entropy, was_packed)
        router_delta = self._flatten_if_needed(router_delta, was_packed)
        input_adapter_delta = self._flatten_if_needed(input_adapter_delta, was_packed)
        base_output = None
        routing_hidden = hidden_states
        applied_input_delta = None
        if self._native_input_adapter_mode():
            routing_hidden, applied_input_delta = self._apply_input_adapter(hidden_states, input_adapter_delta)
            if inference_params is None:
                with torch.no_grad():
                    base_output = self.base_routing_module(
                        hidden_states,
                        cu_seqlens=cu_seqlens,
                        mask=mask,
                        inference_params=inference_params,
                    )
        output = self.base_routing_module(
            routing_hidden,
            cu_seqlens=cu_seqlens,
            mask=mask,
            inference_params=inference_params,
        )
        if self._native_ratio_mode():
            if self._native_input_adapter_mode():
                return self._attach_entropy_fields(
                    output,
                    target_n,
                    entropy,
                    router_delta,
                    input_adapter_delta=applied_input_delta,
                    base_output=base_output,
                )
            if self._native_soft_prob_mode():
                adjusted_prob = self._native_soft_boundary_prob(output.boundary_prob, target_n)
                return self._with_native_soft_prob_fields(output, adjusted_prob, target_n, entropy, router_delta)
            return self._attach_entropy_fields(output, target_n, entropy, router_delta)
        adjusted_prob = self._bias_boundary_prob(output.boundary_prob, target_n, router_delta, output.boundary_prob)
        if self.config.router_soft_only:
            adjusted_prob = self._blend_soft_boundary_prob(output.boundary_prob, adjusted_prob)
        return self._with_entropy_fields(output, adjusted_prob, target_n, entropy, router_delta, mask, output.boundary_prob)

    def step(self, hidden_states, inference_params):
        target_n, entropy, router_delta, input_adapter_delta = self.entropy_head(hidden_states, mask=None)
        target_n = target_n.squeeze(1)
        entropy = entropy.squeeze(1)
        router_delta = router_delta.squeeze(1)
        input_adapter_delta = input_adapter_delta.squeeze(1)
        routing_hidden = hidden_states
        applied_input_delta = None
        if self._native_input_adapter_mode():
            routing_hidden, applied_input_delta = self._apply_input_adapter(hidden_states, input_adapter_delta.unsqueeze(1))
            applied_input_delta = applied_input_delta.squeeze(1)
        output = self.base_routing_module.step(routing_hidden, inference_params)
        if self._native_ratio_mode():
            if self._native_input_adapter_mode():
                return self._attach_entropy_fields(
                    output,
                    target_n,
                    entropy,
                    router_delta,
                    input_adapter_delta=applied_input_delta,
                )
            if self._native_soft_prob_mode():
                adjusted_prob = self._native_soft_boundary_prob(output.boundary_prob, target_n)
                return self._with_native_soft_prob_fields(output, adjusted_prob, target_n, entropy, router_delta)
            return self._attach_entropy_fields(output, target_n, entropy, router_delta)
        adjusted_prob = self._bias_boundary_prob(output.boundary_prob, target_n, router_delta, output.boundary_prob)
        if self.config.router_soft_only:
            adjusted_prob = self._blend_soft_boundary_prob(output.boundary_prob, adjusted_prob)
        return self._with_entropy_fields(
            output,
            adjusted_prob,
            target_n,
            entropy,
            router_delta,
            mask=None,
            base_boundary_prob=output.boundary_prob,
            use_budget=False,
        )


class EntropyResidualComputeAdapter(nn.Module):
    def __init__(self, logits_dim: int, config: EntropyHeadConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.config = config
        self.current_step = 0
        factory_kwargs = {"device": device, "dtype": dtype}
        self.entropy_head = EntropyHead(logits_dim, config, device=device, dtype=dtype)
        hidden_dim = max(int(config.residual_compute_hidden_dim), 1)
        self.residual_adapter = nn.Sequential(
            nn.Linear(logits_dim, hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(hidden_dim, logits_dim, **factory_kwargs),
        )
        final = self.residual_adapter[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def set_training_step(self, step: int) -> None:
        self.current_step = max(int(step), 0)

    def effective_strength(self) -> float:
        strength = max(float(self.config.residual_compute_strength), 0.0)
        warmup_steps = max(int(self.config.residual_compute_warmup_steps), 0)
        if warmup_steps > 0:
            strength *= min(float(self.current_step) / float(warmup_steps), 1.0)
        return strength

    def compute_gate(self, target_n: torch.Tensor) -> torch.Tensor:
        denom = max(float(self.config.default_n - self.config.min_n), 1e-6)
        gate = (float(self.config.default_n) - target_n.float()) / denom
        return gate.clamp(0.0, 1.0)

    def forward(
        self,
        logits: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        detached_logits = logits.detach()
        target_n, entropy, router_delta, _ = self.entropy_head(detached_logits, mask=mask)
        raw_delta = self.residual_adapter(detached_logits.to(next(self.residual_adapter.parameters()).dtype)).to(logits.dtype)
        max_fraction = max(float(self.config.residual_compute_max_rms_fraction), 0.0)
        if max_fraction > 0.0:
            logits_rms = logits.detach().float().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta_rms = raw_delta.float().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
            max_delta_rms = logits_rms * max_fraction
            raw_delta = raw_delta * (max_delta_rms / delta_rms).clamp_max(1.0).to(raw_delta.dtype)
        gate = self.compute_gate(target_n).to(dtype=logits.dtype)
        strength = self.effective_strength()
        applied_delta = raw_delta * gate.unsqueeze(-1) * strength
        if mask is not None:
            applied_delta = torch.where(mask.unsqueeze(-1), applied_delta, torch.zeros_like(applied_delta))
        adjusted_logits = logits + applied_delta
        tensors = {
            "target_n": target_n,
            "entropy": entropy,
            "router_delta": router_delta,
            "gate": gate.float(),
            "raw_delta": raw_delta,
            "applied_delta": applied_delta,
            "strength": target_n.new_tensor(float(strength)),
        }
        return adjusted_logits, tensors


class EntropyComputeOutputWrapper:
    def __init__(self, output: Any, logits: torch.Tensor, tensors: dict[str, torch.Tensor], config: EntropyHeadConfig) -> None:
        self._output = output
        self.logits = logits
        self.entropy_compute_target_n = tensors["target_n"]
        self.entropy_compute_entropy = tensors["entropy"]
        self.entropy_compute_router_delta = tensors["router_delta"]
        self.entropy_compute_gate = tensors["gate"]
        self.entropy_compute_raw_delta = tensors["raw_delta"]
        self.entropy_compute_applied_delta = tensors["applied_delta"]
        self.entropy_compute_strength = tensors["strength"]
        self.entropy_compute_config = config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._output, name)


def install_entropy_routing(model: nn.Module, config: EntropyHeadConfig) -> int:
    if not config.enabled:
        return 0
    if config.router_intervention_mode == "residual_compute":
        return 0
    installed = 0
    for name, child in list(model.named_children()):
        if isinstance(child, EntropyRoutingModule):
            continue
        if child.__class__.__name__ == "RoutingModule" and hasattr(child, "q_proj_layer") and hasattr(child, "k_proj_layer"):
            setattr(model, name, EntropyRoutingModule(child, config))
            installed += 1
        else:
            installed += install_entropy_routing(child, config)
    return installed


def install_entropy_compute_adapter(model: nn.Module, config: EntropyHeadConfig, logits_dim: int = 256) -> int:
    if not config.enabled or config.router_intervention_mode != "residual_compute":
        return 0
    if hasattr(model, "entropy_compute_adapter"):
        return 0
    sample_param = next(model.parameters(), None)
    device = sample_param.device if sample_param is not None else None
    dtype = sample_param.dtype if sample_param is not None else None
    model.add_module("entropy_compute_adapter", EntropyResidualComputeAdapter(logits_dim, config, device=device, dtype=dtype))
    return 1


def set_entropy_routing_step(model: nn.Module, step: int) -> int:
    updated = 0
    for module in model.modules():
        if isinstance(module, EntropyRoutingModule):
            module.set_training_step(step)
            updated += 1
        elif isinstance(module, EntropyResidualComputeAdapter):
            module.set_training_step(step)
            updated += 1
    return updated


def apply_entropy_compute_adapter(model: nn.Module, output: Any, mask: torch.Tensor | None = None) -> Any:
    adapter = getattr(model, "entropy_compute_adapter", None)
    if adapter is None:
        return output
    adjusted_logits, tensors = adapter(output.logits, mask=mask)
    return EntropyComputeOutputWrapper(output, adjusted_logits, tensors, adapter.config)


def _as_batched(values: torch.Tensor) -> torch.Tensor:
    return values.unsqueeze(0) if values.ndim == 1 else values


def _window_mean(values: torch.Tensor, window_size: int) -> torch.Tensor:
    values = _as_batched(values.float())
    window = max(int(window_size), 1)
    batch, length = values.shape
    pad = (window - (length % window)) % window
    if pad:
        values = F.pad(values, (0, pad))
    return values.reshape(batch, -1, window).mean(dim=-1)


def _dynamic_hnet_ratio_loss(
    boundary_mask: torch.Tensor,
    boundary_prob: torch.Tensor,
    target_n: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    selected_fraction = _window_mean(boundary_mask.float(), window_size).detach()
    prob_fraction = _window_mean(boundary_prob[..., 1].float(), window_size)
    target_rate = _window_mean(1.0 / target_n.float().clamp_min(1.0001), window_size)
    dynamic_n = (1.0 / target_rate.clamp_min(1e-4)).clamp_min(1.0001).detach()
    ratio_loss = dynamic_n / (dynamic_n - 1.0) * (
        (dynamic_n - 1.0) * selected_fraction * prob_fraction
        + (1.0 - selected_fraction) * (1.0 - prob_fraction)
    )
    return ratio_loss.mean()


def _reshape_token_losses(token_losses: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor | None:
    if token_losses is None:
        return None
    losses = token_losses.float()
    if losses.shape == like.shape:
        return losses
    if losses.numel() == like.numel():
        return losses.reshape_as(like)
    return None


def _loss_guidance_target(window_losses: torch.Tensor) -> torch.Tensor:
    centered = window_losses - window_losses.mean(dim=-1, keepdim=True)
    scale = window_losses.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
    difficulty = torch.sigmoid(centered / scale)
    return (1.0 - difficulty).detach()


def collect_entropy_metrics(
    bpred_outputs: list[Any],
    token_losses: torch.Tensor | None = None,
) -> EntropyMetrics | None:
    entropy_outputs = [item for item in bpred_outputs if hasattr(item, "entropy_target_n")]
    if not entropy_outputs:
        return None
    ratio_losses = []
    guidance_losses = []
    lm_guidance_losses = []
    std_losses = []
    target_n_values = []
    target_rates = []
    target_rate_balance_errors = []
    selected_fractions = []
    base_selected_fractions = []
    effective_ns = []
    base_effective_ns = []
    boundary_rate_gaps = []
    routing_change_fractions = []
    routing_added_fractions = []
    routing_pruned_fractions = []
    router_budget_strengths = []
    prob_fractions = []
    base_prob_fractions = []
    selected_prob_means = []
    base_selected_prob_means = []
    boundary_prob_delta_mean_values = []
    soft_boundary_delta_abs_values = []
    selected_prob_delta_mean_values = []
    selected_prob_delta_abs_values = []
    selected_prob_up_fractions = []
    selected_prob_down_fractions = []
    router_soft_strengths = []
    router_selected_prob_strengths = []
    router_input_adapter_strengths = []
    input_adapter_delta_abs_values = []
    input_adapter_delta_l2_values = []
    router_delta_abs_values = []
    router_delta_l2_values = []
    for item in entropy_outputs:
        config = getattr(item, "entropy_config", EntropyHeadConfig())
        boundary_mask = item.boundary_mask
        base_boundary_mask = getattr(item, "entropy_base_boundary_mask", boundary_mask)
        base_boundary_prob = getattr(item, "entropy_base_boundary_prob", item.boundary_prob)
        selected_probs = item.selected_probs.float()
        base_selected_probs = getattr(item, "entropy_base_selected_probs", item.selected_probs).float()
        selected_fraction = boundary_mask.float().mean()
        base_selected_fraction = base_boundary_mask.float().mean()
        prob_fraction = item.boundary_prob[..., 1].float().mean()
        base_prob_fraction = base_boundary_prob[..., 1].float().mean()
        target_n = item.entropy_target_n.float()
        target_rate = (1.0 / target_n).mean()
        default_target_rate = target_n.new_tensor(1.0 / config.default_n)
        effective_ns.append(1.0 / selected_fraction.clamp_min(1e-4))
        base_effective_ns.append(1.0 / base_selected_fraction.clamp_min(1e-4))
        boundary_rate_gaps.append((selected_fraction - target_rate).abs())
        target_rate_balance_errors.append((target_rate - default_target_rate).abs())
        routing_change_fractions.append((boundary_mask != base_boundary_mask).float().mean())
        routing_added_fractions.append((boundary_mask & ~base_boundary_mask).float().mean())
        routing_pruned_fractions.append((base_boundary_mask & ~boundary_mask).float().mean())
        router_budget_strengths.append(target_n.new_tensor(float(getattr(item, "entropy_router_budget_strength", 0.0))))
        router_soft_strengths.append(target_n.new_tensor(float(getattr(item, "entropy_router_soft_strength", 0.0))))
        router_selected_prob_strengths.append(
            target_n.new_tensor(float(getattr(item, "entropy_router_selected_prob_strength", 0.0)))
        )
        router_input_adapter_strengths.append(
            target_n.new_tensor(float(getattr(item, "entropy_router_input_adapter_strength", 0.0)))
        )
        selected_prob_means.append(selected_probs.mean())
        base_selected_prob_means.append(base_selected_probs.mean())
        base_prob_fractions.append(base_prob_fraction)
        boundary_prob_delta = item.boundary_prob[..., 1].float() - base_boundary_prob[..., 1].float()
        selected_prob_delta = selected_probs - base_selected_probs
        boundary_prob_delta_mean_values.append(boundary_prob_delta.mean())
        soft_boundary_delta_abs_values.append(boundary_prob_delta.abs().mean())
        selected_prob_delta_mean_values.append(selected_prob_delta.mean())
        selected_prob_delta_abs_values.append(selected_prob_delta.abs().mean())
        selected_prob_up_fractions.append((selected_prob_delta > 0.0).float().mean())
        selected_prob_down_fractions.append((selected_prob_delta < 0.0).float().mean())
        if config.router_intervention_mode in {"native_ratio", "native_ratio_soft_prob", "native_ratio_input_adapter"}:
            ratio_boundary_prob = base_boundary_prob if config.router_intervention_mode == "native_ratio_soft_prob" else item.boundary_prob
            ratio_losses.append(
                _dynamic_hnet_ratio_loss(
                    item.boundary_mask,
                    ratio_boundary_prob,
                    target_n,
                    config.window_size,
                )
            )
        else:
            window_prob = _window_mean(item.boundary_prob[..., 1], config.window_size)
            window_target_rate = _window_mean(1.0 / target_n, config.window_size)
            ratio_losses.append(F.mse_loss(window_prob, window_target_rate))
        target_position = (target_n - config.min_n) / (config.max_n - config.min_n)
        entropy_score = item.entropy_score.float().clamp(0.0, 1.0)
        router_delta = getattr(item, "entropy_router_delta", torch.zeros_like(target_n)).float()
        input_adapter_delta = getattr(item, "entropy_input_adapter_delta", torch.zeros_like(target_n)).float()
        entropy_guidance_target = 1.0 - entropy_score
        guidance_losses.append(F.mse_loss(target_position, entropy_guidance_target))
        aligned_token_losses = _reshape_token_losses(token_losses, target_n)
        if aligned_token_losses is None:
            lm_guidance_losses.append(target_n.new_zeros(()))
        else:
            window_position = _window_mean(target_position, config.window_size)
            window_losses = _window_mean(aligned_token_losses, config.window_size)
            lm_guidance_losses.append(F.mse_loss(window_position, _loss_guidance_target(window_losses)))
        target_n_std = target_n.reshape(-1).std(unbiased=False)
        std_floor = target_n_std.new_tensor(config.target_n_min_std)
        std_losses.append(F.relu(std_floor - target_n_std).pow(2))
        router_delta_abs_values.append(router_delta.abs().mean())
        router_delta_l2_values.append(router_delta.pow(2).mean())
        input_adapter_delta_abs_values.append(input_adapter_delta.abs().mean())
        input_adapter_delta_l2_values.append(input_adapter_delta.pow(2).mean())
        target_n_values.append(target_n.reshape(-1))
        target_rates.append(target_rate)
        selected_fractions.append(selected_fraction)
        base_selected_fractions.append(base_selected_fraction)
        prob_fractions.append(prob_fraction)
    all_target_n = torch.cat(target_n_values)
    sample_config = getattr(entropy_outputs[0], "entropy_config", EntropyHeadConfig())
    window_ratio_loss = torch.stack(ratio_losses).mean()
    entropy_guidance_loss = torch.stack(guidance_losses).mean()
    lm_guidance_loss = torch.stack(lm_guidance_losses).mean()
    target_n_std_loss = torch.stack(std_losses).mean()
    router_delta_l2 = torch.stack(router_delta_l2_values).mean()
    adaptive_ratio_loss = (
        window_ratio_loss
        + sample_config.entropy_guidance_loss_alpha * entropy_guidance_loss
        + sample_config.lm_guidance_loss_alpha * lm_guidance_loss
        + sample_config.target_n_std_loss_alpha * target_n_std_loss
        + sample_config.router_delta_l2_alpha * router_delta_l2
    )
    return EntropyMetrics(
        adaptive_ratio_loss=adaptive_ratio_loss,
        window_ratio_loss=window_ratio_loss,
        entropy_guidance_loss=entropy_guidance_loss,
        lm_guidance_loss=lm_guidance_loss,
        target_n_std_loss=target_n_std_loss,
        target_n_mean=all_target_n.mean(),
        target_n_min=all_target_n.min(),
        target_n_max=all_target_n.max(),
        target_n_std=all_target_n.std(unbiased=False),
        target_boundary_rate=torch.stack(target_rates).mean(),
        target_rate_balance_error=torch.stack(target_rate_balance_errors).mean(),
        selected_fraction=torch.stack(selected_fractions).mean(),
        base_selected_fraction=torch.stack(base_selected_fractions).mean(),
        effective_n=torch.stack(effective_ns).mean(),
        base_effective_n=torch.stack(base_effective_ns).mean(),
        boundary_rate_gap=torch.stack(boundary_rate_gaps).mean(),
        routing_change_fraction=torch.stack(routing_change_fractions).mean(),
        routing_added_fraction=torch.stack(routing_added_fractions).mean(),
        routing_pruned_fraction=torch.stack(routing_pruned_fractions).mean(),
        router_budget_strength=torch.stack(router_budget_strengths).mean(),
        prob_fraction=torch.stack(prob_fractions).mean(),
        base_prob_fraction=torch.stack(base_prob_fractions).mean(),
        selected_prob_mean=torch.stack(selected_prob_means).mean(),
        base_selected_prob_mean=torch.stack(base_selected_prob_means).mean(),
        boundary_prob_delta_mean=torch.stack(boundary_prob_delta_mean_values).mean(),
        soft_boundary_delta_abs=torch.stack(soft_boundary_delta_abs_values).mean(),
        selected_prob_delta_mean=torch.stack(selected_prob_delta_mean_values).mean(),
        selected_prob_delta_abs=torch.stack(selected_prob_delta_abs_values).mean(),
        selected_prob_up_fraction=torch.stack(selected_prob_up_fractions).mean(),
        selected_prob_down_fraction=torch.stack(selected_prob_down_fractions).mean(),
        router_soft_strength=torch.stack(router_soft_strengths).mean(),
        router_selected_prob_strength=torch.stack(router_selected_prob_strengths).mean(),
        router_input_adapter_strength=torch.stack(router_input_adapter_strengths).mean(),
        input_adapter_delta_abs=torch.stack(input_adapter_delta_abs_values).mean(),
        input_adapter_delta_l2=torch.stack(input_adapter_delta_l2_values).mean(),
        router_delta_abs=torch.stack(router_delta_abs_values).mean(),
        router_delta_l2=router_delta_l2,
    )


def entropy_metrics_to_scalars(metrics: EntropyMetrics | None, prefix: str = "entropy") -> dict[str, float]:
    if metrics is None:
        return {}
    return {
        f"{prefix}/adaptive_ratio_loss": float(metrics.adaptive_ratio_loss.detach().cpu()),
        f"{prefix}/window_ratio_loss": float(metrics.window_ratio_loss.detach().cpu()),
        f"{prefix}/entropy_guidance_loss": float(metrics.entropy_guidance_loss.detach().cpu()),
        f"{prefix}/lm_guidance_loss": float(metrics.lm_guidance_loss.detach().cpu()),
        f"{prefix}/target_n_std_loss": float(metrics.target_n_std_loss.detach().cpu()),
        f"{prefix}/target_n_mean": float(metrics.target_n_mean.detach().cpu()),
        f"{prefix}/target_n_min": float(metrics.target_n_min.detach().cpu()),
        f"{prefix}/target_n_max": float(metrics.target_n_max.detach().cpu()),
        f"{prefix}/target_n_std": float(metrics.target_n_std.detach().cpu()),
        f"{prefix}/target_boundary_rate": float(metrics.target_boundary_rate.detach().cpu()),
        f"{prefix}/target_rate_balance_error": float(metrics.target_rate_balance_error.detach().cpu()),
        f"{prefix}/selected_fraction": float(metrics.selected_fraction.detach().cpu()),
        f"{prefix}/base_selected_fraction": float(metrics.base_selected_fraction.detach().cpu()),
        f"{prefix}/effective_n": float(metrics.effective_n.detach().cpu()),
        f"{prefix}/base_effective_n": float(metrics.base_effective_n.detach().cpu()),
        f"{prefix}/boundary_rate_gap": float(metrics.boundary_rate_gap.detach().cpu()),
        f"{prefix}/routing_change_fraction": float(metrics.routing_change_fraction.detach().cpu()),
        f"{prefix}/routing_added_fraction": float(metrics.routing_added_fraction.detach().cpu()),
        f"{prefix}/routing_pruned_fraction": float(metrics.routing_pruned_fraction.detach().cpu()),
        f"{prefix}/router_budget_strength": float(metrics.router_budget_strength.detach().cpu()),
        f"{prefix}/prob_fraction": float(metrics.prob_fraction.detach().cpu()),
        f"{prefix}/base_prob_fraction": float(metrics.base_prob_fraction.detach().cpu()),
        f"{prefix}/selected_prob_mean": float(metrics.selected_prob_mean.detach().cpu()),
        f"{prefix}/base_selected_prob_mean": float(metrics.base_selected_prob_mean.detach().cpu()),
        f"{prefix}/boundary_prob_delta_mean": float(metrics.boundary_prob_delta_mean.detach().cpu()),
        f"{prefix}/soft_boundary_delta_abs": float(metrics.soft_boundary_delta_abs.detach().cpu()),
        f"{prefix}/selected_prob_delta_mean": float(metrics.selected_prob_delta_mean.detach().cpu()),
        f"{prefix}/selected_prob_delta_abs": float(metrics.selected_prob_delta_abs.detach().cpu()),
        f"{prefix}/selected_prob_up_fraction": float(metrics.selected_prob_up_fraction.detach().cpu()),
        f"{prefix}/selected_prob_down_fraction": float(metrics.selected_prob_down_fraction.detach().cpu()),
        f"{prefix}/router_soft_strength": float(metrics.router_soft_strength.detach().cpu()),
        f"{prefix}/router_selected_prob_strength": float(metrics.router_selected_prob_strength.detach().cpu()),
        f"{prefix}/router_input_adapter_strength": float(metrics.router_input_adapter_strength.detach().cpu()),
        f"{prefix}/input_adapter_delta_abs": float(metrics.input_adapter_delta_abs.detach().cpu()),
        f"{prefix}/input_adapter_delta_l2": float(metrics.input_adapter_delta_l2.detach().cpu()),
        f"{prefix}/router_delta_abs": float(metrics.router_delta_abs.detach().cpu()),
        f"{prefix}/router_delta_l2": float(metrics.router_delta_l2.detach().cpu()),
    }


def collect_entropy_compute_metrics(
    output: Any,
    token_losses: torch.Tensor | None = None,
) -> EntropyComputeMetrics | None:
    if not hasattr(output, "entropy_compute_target_n"):
        return None
    config = getattr(output, "entropy_compute_config", EntropyHeadConfig())
    target_n = output.entropy_compute_target_n.float()
    entropy_score = output.entropy_compute_entropy.float().clamp(0.0, 1.0)
    gate = output.entropy_compute_gate.float()
    raw_delta = output.entropy_compute_raw_delta.float()
    applied_delta = output.entropy_compute_applied_delta.float()
    strength = output.entropy_compute_strength.float()
    target_position = (target_n - config.min_n) / (config.max_n - config.min_n)
    entropy_guidance_loss = F.mse_loss(target_position, 1.0 - entropy_score)
    aligned_token_losses = _reshape_token_losses(token_losses, target_n)
    if aligned_token_losses is None:
        lm_guidance_loss = target_n.new_zeros(())
    else:
        window_position = _window_mean(target_position, config.window_size)
        window_losses = _window_mean(aligned_token_losses, config.window_size)
        lm_guidance_loss = F.mse_loss(window_position, _loss_guidance_target(window_losses))
    target_n_std = target_n.reshape(-1).std(unbiased=False)
    target_n_std_loss = F.relu(target_n_std.new_tensor(config.target_n_min_std) - target_n_std).pow(2)
    residual_gate_l1_loss = gate.mean()
    adaptive_compute_loss = (
        config.entropy_guidance_loss_alpha * entropy_guidance_loss
        + config.lm_guidance_loss_alpha * lm_guidance_loss
        + config.target_n_std_loss_alpha * target_n_std_loss
        + config.residual_compute_gate_l1_alpha * residual_gate_l1_loss
    )
    logits = output.logits.detach().float()
    logits_rms = logits.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt().mean()
    applied_rms = applied_delta.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt().mean()
    return EntropyComputeMetrics(
        adaptive_compute_loss=adaptive_compute_loss,
        entropy_guidance_loss=entropy_guidance_loss,
        lm_guidance_loss=lm_guidance_loss,
        target_n_std_loss=target_n_std_loss,
        residual_gate_l1_loss=residual_gate_l1_loss,
        target_n_mean=target_n.mean(),
        target_n_min=target_n.min(),
        target_n_max=target_n.max(),
        target_n_std=target_n_std,
        residual_compute_strength=strength,
        residual_gate_mean=gate.mean(),
        residual_gate_min=gate.min(),
        residual_gate_max=gate.max(),
        residual_gate_std=gate.reshape(-1).std(unbiased=False),
        residual_delta_abs=raw_delta.abs().mean(),
        residual_delta_l2=raw_delta.pow(2).mean(),
        residual_applied_abs=applied_delta.abs().mean(),
        residual_applied_l2=applied_delta.pow(2).mean(),
        residual_applied_rms_ratio=applied_rms / logits_rms.clamp_min(1e-12),
    )


def entropy_compute_metrics_to_scalars(
    metrics: EntropyComputeMetrics | None,
    prefix: str = "entropy_compute",
) -> dict[str, float]:
    if metrics is None:
        return {}
    return {
        f"{prefix}/adaptive_compute_loss": float(metrics.adaptive_compute_loss.detach().cpu()),
        f"{prefix}/entropy_guidance_loss": float(metrics.entropy_guidance_loss.detach().cpu()),
        f"{prefix}/lm_guidance_loss": float(metrics.lm_guidance_loss.detach().cpu()),
        f"{prefix}/target_n_std_loss": float(metrics.target_n_std_loss.detach().cpu()),
        f"{prefix}/residual_gate_l1_loss": float(metrics.residual_gate_l1_loss.detach().cpu()),
        f"{prefix}/target_n_mean": float(metrics.target_n_mean.detach().cpu()),
        f"{prefix}/target_n_min": float(metrics.target_n_min.detach().cpu()),
        f"{prefix}/target_n_max": float(metrics.target_n_max.detach().cpu()),
        f"{prefix}/target_n_std": float(metrics.target_n_std.detach().cpu()),
        f"{prefix}/residual_compute_strength": float(metrics.residual_compute_strength.detach().cpu()),
        f"{prefix}/residual_gate_mean": float(metrics.residual_gate_mean.detach().cpu()),
        f"{prefix}/residual_gate_min": float(metrics.residual_gate_min.detach().cpu()),
        f"{prefix}/residual_gate_max": float(metrics.residual_gate_max.detach().cpu()),
        f"{prefix}/residual_gate_std": float(metrics.residual_gate_std.detach().cpu()),
        f"{prefix}/residual_delta_abs": float(metrics.residual_delta_abs.detach().cpu()),
        f"{prefix}/residual_delta_l2": float(metrics.residual_delta_l2.detach().cpu()),
        f"{prefix}/residual_applied_abs": float(metrics.residual_applied_abs.detach().cpu()),
        f"{prefix}/residual_applied_l2": float(metrics.residual_applied_l2.detach().cpu()),
        f"{prefix}/residual_applied_rms_ratio": float(metrics.residual_applied_rms_ratio.detach().cpu()),
    }

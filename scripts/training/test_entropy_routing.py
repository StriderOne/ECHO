#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from entropy_routing import (
    EntropyHeadConfig,
    EntropyResidualComputeAdapter,
    EntropyRoutingModule,
    apply_entropy_compute_adapter,
    collect_entropy_compute_metrics,
    collect_entropy_metrics,
    install_entropy_compute_adapter,
    set_entropy_routing_step,
)


@dataclass
class DummyRoutingOutput:
    boundary_prob: torch.Tensor
    boundary_mask: torch.Tensor
    selected_probs: torch.Tensor


@dataclass
class DummyModelOutput:
    logits: torch.Tensor
    bpred_output: list[DummyRoutingOutput]


class DummyRoutingModule(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.q_proj_layer = nn.Linear(d_model, d_model, bias=False)
        self.k_proj_layer = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        p = torch.full(hidden_states.shape[:-1], 0.2, device=hidden_states.device)
        p[:, 0] = 1.0
        boundary_prob = torch.stack((1.0 - p, p), dim=-1)
        selected_idx = torch.argmax(boundary_prob, dim=-1)
        return DummyRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=selected_idx == 1,
            selected_probs=boundary_prob.gather(dim=-1, index=selected_idx.unsqueeze(-1)),
        )

    def step(self, hidden_states, inference_params):
        p = torch.full((hidden_states.shape[0],), 0.2, device=hidden_states.device)
        boundary_prob = torch.stack((1.0 - p, p), dim=-1)
        return DummyRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_prob[..., 1] > 0.5,
            selected_probs=boundary_prob.max(dim=-1).values.unsqueeze(-1),
        )


class DenseRoutingModule(DummyRoutingModule):
    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        p = torch.full(hidden_states.shape[:-1], 0.8, device=hidden_states.device)
        p[:, 0] = 1.0
        boundary_prob = torch.stack((1.0 - p, p), dim=-1)
        selected_idx = torch.argmax(boundary_prob, dim=-1)
        return DummyRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=selected_idx == 1,
            selected_probs=boundary_prob.gather(dim=-1, index=selected_idx.unsqueeze(-1)),
        )


class TrainableRoutingModule(DummyRoutingModule):
    def forward(self, hidden_states, cu_seqlens=None, mask=None, inference_params=None):
        q = torch.nn.functional.normalize(self.q_proj_layer(hidden_states[:, :-1]), dim=-1)
        k = torch.nn.functional.normalize(self.k_proj_layer(hidden_states[:, 1:]), dim=-1)
        p = torch.clamp((1.0 - (q * k).sum(dim=-1)) / 2.0, min=0.0, max=1.0)
        p = torch.nn.functional.pad(p, (1, 0), "constant", 1.0)
        boundary_prob = torch.stack((1.0 - p, p), dim=-1)
        selected_idx = torch.argmax(boundary_prob, dim=-1)
        boundary_mask = selected_idx == 1
        if mask is not None:
            boundary_mask = boundary_mask & mask
        return DummyRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=boundary_prob.gather(dim=-1, index=selected_idx.unsqueeze(-1)),
        )


def main() -> None:
    torch.manual_seed(1337)
    config = EntropyHeadConfig(enabled=True, min_n=3.0, max_n=10.0, default_n=6.0)
    module = EntropyRoutingModule(DummyRoutingModule(d_model=16), config)
    hidden = torch.randn(2, 9, 16, requires_grad=True)
    output = module(hidden, mask=torch.ones(2, 9, dtype=torch.bool))
    assert output.entropy_score.shape == (2, 9)
    assert output.entropy_target_n.shape == (2, 9)
    assert float(output.entropy_target_n.detach().min()) >= 3.0
    assert float(output.entropy_target_n.detach().max()) <= 10.0
    assert output.boundary_mask[:, 0].all()
    metrics = collect_entropy_metrics([output])
    assert metrics is not None
    assert torch.isfinite(metrics.adaptive_ratio_loss)
    loss_guided_metrics = collect_entropy_metrics([output], token_losses=torch.rand(2, 9))
    assert loss_guided_metrics is not None
    assert torch.isfinite(loss_guided_metrics.lm_guidance_loss)
    metrics.adaptive_ratio_loss.backward()
    grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in module.entropy_head.parameters()
        if param.grad is not None
    )
    assert grad_norm > 0.0

    budget_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=4.0,
        max_n=8.0,
        default_n=4.0,
        router_budget_strength=1.0,
    )
    budget_module = EntropyRoutingModule(DummyRoutingModule(d_model=16), budget_config)
    budget_hidden = torch.randn(2, 8, 16)
    budget_output = budget_module(budget_hidden, mask=torch.ones(2, 8, dtype=torch.bool))
    window_counts = budget_output.boundary_mask.reshape(2, 2, 4).sum(dim=-1)
    assert torch.equal(window_counts, torch.ones_like(window_counts))
    budget_metrics = collect_entropy_metrics([budget_output])
    assert budget_metrics is not None
    assert float(budget_metrics.boundary_rate_gap.detach()) < 1e-3
    budget_step_output = budget_module.step(torch.randn(4, 1, 16), inference_params=None)
    assert not budget_step_output.boundary_mask.any()

    anchored_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=8.0,
        max_n=10.0,
        default_n=8.0,
        router_budget_strength=1.0,
        router_budget_anchor_to_base=True,
        router_budget_max_change_fraction=0.25,
    )
    anchored_module = EntropyRoutingModule(DenseRoutingModule(d_model=16), anchored_config)
    anchored_output = anchored_module(torch.randn(2, 8, 16), mask=torch.ones(2, 8, dtype=torch.bool))
    anchored_counts = anchored_output.boundary_mask.reshape(2, 2, 4).sum(dim=-1)
    assert torch.equal(anchored_counts, torch.full_like(anchored_counts, 3))
    anchored_metrics = collect_entropy_metrics([anchored_output])
    assert anchored_metrics is not None
    assert float(anchored_metrics.routing_pruned_fraction.detach()) > 0.0
    assert float(anchored_metrics.routing_change_fraction.detach()) <= 0.25

    additive_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=1.25,
        max_n=2.8,
        default_n=1.8,
        router_bias_strength=1.0,
        router_target_mix=0.2,
        router_budget_strength=1.0,
        router_budget_anchor_to_base=True,
        router_budget_keep_base=True,
        router_budget_max_change_fraction=0.5,
    )
    additive_module = EntropyRoutingModule(DummyRoutingModule(d_model=16), additive_config)
    additive_output = additive_module(torch.randn(2, 8, 16), mask=torch.ones(2, 8, dtype=torch.bool))
    additive_metrics = collect_entropy_metrics([additive_output])
    assert additive_metrics is not None
    assert float(additive_metrics.routing_added_fraction.detach()) > 0.0
    assert float(additive_metrics.routing_pruned_fraction.detach()) == 0.0
    assert float(additive_metrics.effective_n.detach()) < float(additive_metrics.base_effective_n.detach())

    soft_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=1.3,
        max_n=4.0,
        default_n=2.8,
        router_bias_strength=1.0,
        router_soft_only=True,
        router_soft_strength=1.0,
    )
    soft_module = EntropyRoutingModule(DummyRoutingModule(d_model=16), soft_config)
    with torch.no_grad():
        soft_module.entropy_head.proj[-1].bias.fill_(-4.0)
    soft_output = soft_module(torch.randn(2, 8, 16), mask=torch.ones(2, 8, dtype=torch.bool))
    base_mask = soft_output.entropy_base_boundary_mask
    assert torch.equal(soft_output.boundary_mask, base_mask)
    soft_metrics = collect_entropy_metrics([soft_output])
    assert soft_metrics is not None
    assert float(soft_metrics.routing_change_fraction.detach()) == 0.0
    assert float(soft_metrics.soft_boundary_delta_abs.detach()) > 0.0
    assert float(soft_metrics.selected_prob_delta_abs.detach()) > 0.0
    assert float(soft_metrics.router_selected_prob_strength.detach()) == 0.0

    selected_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=1.3,
        max_n=4.0,
        default_n=2.8,
        router_bias_strength=1.0,
        router_soft_only=True,
        router_soft_strength=0.0,
        router_selected_prob_strength=1.0,
        router_selected_prob_max_shift=0.6,
    )
    selected_module = EntropyRoutingModule(DummyRoutingModule(d_model=16), selected_config)
    with torch.no_grad():
        selected_module.entropy_head.proj[-1].bias.fill_(-4.0)
    selected_output = selected_module(torch.randn(2, 8, 16), mask=torch.ones(2, 8, dtype=torch.bool))
    assert torch.equal(selected_output.boundary_mask, selected_output.entropy_base_boundary_mask)
    assert torch.equal(selected_output.boundary_prob, selected_output.entropy_base_boundary_prob)
    selected_metrics = collect_entropy_metrics([selected_output])
    assert selected_metrics is not None
    assert float(selected_metrics.router_selected_prob_strength.detach()) == 1.0
    assert float(selected_metrics.soft_boundary_delta_abs.detach()) == 0.0
    assert float(selected_metrics.selected_prob_delta_abs.detach()) > 0.0

    native_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=2.0,
        max_n=3.2,
        default_n=2.6,
        router_intervention_mode="native_ratio",
        entropy_guidance_loss_alpha=0.3,
        lm_guidance_loss_alpha=0.7,
        target_rate_balance_strength=1.0,
    )
    trainable_base = TrainableRoutingModule(d_model=16)
    native_module = EntropyRoutingModule(trainable_base, native_config)
    native_hidden = torch.randn(2, 8, 16, requires_grad=True)
    native_mask = torch.ones(2, 8, dtype=torch.bool)
    base_output = trainable_base(native_hidden, mask=native_mask)
    native_output = native_module(native_hidden, mask=native_mask)
    assert torch.equal(native_output.boundary_mask, base_output.boundary_mask)
    assert torch.equal(native_output.boundary_prob, base_output.boundary_prob)
    assert torch.equal(native_output.selected_probs, base_output.selected_probs)
    native_metrics = collect_entropy_metrics([native_output], token_losses=torch.rand(2, 8))
    assert native_metrics is not None
    assert float(native_metrics.routing_change_fraction.detach()) == 0.0
    assert float(native_metrics.soft_boundary_delta_abs.detach()) == 0.0
    assert float(native_metrics.selected_prob_delta_abs.detach()) == 0.0
    assert float(native_metrics.target_rate_balance_error.detach()) < 1e-4
    native_metrics.window_ratio_loss.backward(retain_graph=True)
    router_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in trainable_base.parameters()
        if param.grad is not None
    )
    head_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in native_module.entropy_head.parameters()
        if param.grad is not None
    )
    assert router_grad_norm > 0.0
    assert head_grad_norm == 0.0
    native_module.zero_grad(set_to_none=True)
    native_metrics = collect_entropy_metrics([native_module(native_hidden, mask=native_mask)], token_losses=torch.rand(2, 8))
    assert native_metrics is not None
    native_metrics.adaptive_ratio_loss.backward()
    head_guidance_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in native_module.entropy_head.parameters()
        if param.grad is not None
    )
    assert head_guidance_grad_norm > 0.0

    native_soft_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=2.0,
        max_n=3.2,
        default_n=2.6,
        router_intervention_mode="native_ratio_soft_prob",
        router_soft_strength=1.0,
        router_prob_nudge_max_shift=0.35,
        entropy_guidance_loss_alpha=0.3,
        lm_guidance_loss_alpha=0.7,
        target_rate_balance_strength=0.0,
    )
    native_soft_base = TrainableRoutingModule(d_model=16)
    native_soft_module = EntropyRoutingModule(native_soft_base, native_soft_config)
    with torch.no_grad():
        native_soft_module.entropy_head.proj[-1].bias.fill_(-4.0)
    native_soft_hidden = torch.randn(2, 8, 16, requires_grad=True)
    base_soft_output = native_soft_base(native_soft_hidden, mask=native_mask)
    native_soft_output = native_soft_module(native_soft_hidden, mask=native_mask)
    assert torch.equal(native_soft_output.boundary_mask, base_soft_output.boundary_mask)
    assert not torch.equal(native_soft_output.boundary_prob, base_soft_output.boundary_prob)
    assert torch.equal(native_soft_output.selected_probs, base_soft_output.selected_probs)
    native_soft_metrics = collect_entropy_metrics([native_soft_output], token_losses=torch.rand(2, 8))
    assert native_soft_metrics is not None
    assert float(native_soft_metrics.routing_change_fraction.detach()) == 0.0
    assert float(native_soft_metrics.soft_boundary_delta_abs.detach()) > 0.0
    assert float(native_soft_metrics.selected_prob_delta_abs.detach()) == 0.0
    native_soft_metrics.window_ratio_loss.backward(retain_graph=True)
    soft_router_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in native_soft_base.parameters()
        if param.grad is not None
    )
    soft_head_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in native_soft_module.entropy_head.parameters()
        if param.grad is not None
    )
    assert soft_router_grad_norm > 0.0
    assert soft_head_grad_norm == 0.0

    input_adapter_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=2.0,
        max_n=3.2,
        default_n=2.6,
        router_intervention_mode="native_ratio_input_adapter",
        router_input_adapter_strength=1.0,
        router_input_adapter_max_rms_fraction=1.0,
        entropy_guidance_loss_alpha=0.3,
        lm_guidance_loss_alpha=0.7,
        target_rate_balance_strength=0.0,
    )
    input_adapter_base = TrainableRoutingModule(d_model=16)
    input_adapter_module = EntropyRoutingModule(input_adapter_base, input_adapter_config)
    with torch.no_grad():
        input_adapter_module.entropy_head.adapter_proj[-1].bias.fill_(0.5)
    input_adapter_hidden = torch.randn(2, 8, 16, requires_grad=True)
    input_adapter_base_output = input_adapter_base(input_adapter_hidden, mask=native_mask)
    input_adapter_output = input_adapter_module(input_adapter_hidden, mask=native_mask)
    assert torch.equal(input_adapter_output.entropy_base_boundary_prob, input_adapter_base_output.boundary_prob)
    assert not torch.equal(input_adapter_output.boundary_prob, input_adapter_base_output.boundary_prob)
    input_adapter_metrics = collect_entropy_metrics([input_adapter_output], token_losses=torch.rand(2, 8))
    assert input_adapter_metrics is not None
    assert float(input_adapter_metrics.router_input_adapter_strength.detach()) == 1.0
    assert float(input_adapter_metrics.input_adapter_delta_abs.detach()) > 0.0
    input_adapter_metrics.window_ratio_loss.backward(retain_graph=True)
    adapter_router_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in input_adapter_base.parameters()
        if param.grad is not None
    )
    adapter_head_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in input_adapter_module.entropy_head.adapter_proj.parameters()
        if param.grad is not None
    )
    assert adapter_router_grad_norm > 0.0
    assert adapter_head_grad_norm > 0.0

    zero_adapter_module = EntropyRoutingModule(TrainableRoutingModule(d_model=16), input_adapter_config)
    zero_adapter_hidden = torch.randn(2, 8, 16, requires_grad=True)
    zero_adapter_metrics = collect_entropy_metrics(
        [zero_adapter_module(zero_adapter_hidden, mask=native_mask)],
        token_losses=torch.rand(2, 8),
    )
    assert zero_adapter_metrics is not None
    zero_adapter_metrics.adaptive_ratio_loss.backward()
    finite_grad_count = 0
    for param in zero_adapter_module.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
            finite_grad_count += 1
    assert finite_grad_count > 0

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 32)

        def forward(self, hidden):
            return DummyModelOutput(logits=self.proj(hidden), bpred_output=[])

    residual_config = EntropyHeadConfig(
        enabled=True,
        window_size=4,
        min_n=1.25,
        max_n=2.8,
        default_n=1.8,
        entropy_prior_strength=0.5,
        target_residual_scale=0.5,
        router_intervention_mode="residual_compute",
        residual_compute_strength=0.25,
        residual_compute_warmup_steps=10,
        residual_compute_hidden_dim=16,
        residual_compute_max_rms_fraction=0.08,
        residual_compute_gate_l1_alpha=0.01,
        entropy_guidance_loss_alpha=0.2,
        lm_guidance_loss_alpha=0.8,
        target_n_min_std=0.1,
    )
    tiny_model = TinyModel()
    assert install_entropy_compute_adapter(tiny_model, residual_config, logits_dim=32) == 1
    set_entropy_routing_step(tiny_model, 10)
    model_output = tiny_model(torch.randn(2, 8, 16))
    adjusted_output = apply_entropy_compute_adapter(tiny_model, model_output, mask=torch.ones(2, 8, dtype=torch.bool))
    compute_metrics = collect_entropy_compute_metrics(adjusted_output, token_losses=torch.rand(2, 8))
    assert compute_metrics is not None
    assert abs(float(compute_metrics.residual_compute_strength.detach()) - 0.25) < 1e-6
    assert float(compute_metrics.residual_gate_mean.detach()) >= 0.0
    assert float(compute_metrics.residual_gate_mean.detach()) <= 1.0
    compute_loss = adjusted_output.logits.float().pow(2).mean() + compute_metrics.adaptive_compute_loss
    compute_loss.backward()
    residual_grad_norm = sum(
        float(param.grad.detach().abs().sum())
        for param in tiny_model.entropy_compute_adapter.parameters()
        if param.grad is not None
    )
    assert residual_grad_norm > 0.0
    print("entropy routing smoke ok")


if __name__ == "__main__":
    main()

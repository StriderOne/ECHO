#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hnet_finetune import (
    Batch,
    bpb_from_loss,
    clear_cuda,
    compute_lm_loss,
    get_device,
    get_dtype,
    load_model,
    load_yaml,
    make_val_corpora,
    maybe_install_entropy_routing,
    prepare_assets,
    set_entropy_routing_step,
)


@dataclass
class EvalBatch:
    domain: str
    index: int
    input_ids: torch.Tensor
    labels: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired held-out validation for two H-Net checkpoints on identical batches."
    )
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/training/hnet_baseline.yaml"))
    parser.add_argument("--candidate-config", type=Path, default=Path("configs/training/hnet_entropy.yaml"))
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--candidate-checkpoint", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batches-per-domain", type=int, default=200)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--min-effect-loss", type=float, default=1.0e-3)
    parser.add_argument("--candidate-routing-step", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def apply_runtime_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = dict(config)
    if args.device is not None:
        config["device"] = args.device
    if args.dtype is not None:
        config["dtype"] = args.dtype
    return config


def default_checkpoint(config: dict[str, Any], model_name: str) -> Path:
    return Path(config["paths"]["checkpoint_dir"]) / model_name / "best.pt"


def extract_model_state(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def load_finetuned_model(
    config: dict[str, Any],
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    routing_step: int | None = None,
) -> tuple[torch.nn.Module, int]:
    prepared = prepare_assets(config, model_name)[0]
    model = load_model(prepared["config"], prepared["checkpoint"], device, dtype)
    entropy_wrappers = maybe_install_entropy_routing(model, config)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = extract_model_state(payload)
    model.load_state_dict(state_dict)
    if entropy_wrappers:
        step = routing_step
        if step is None:
            step = int(config.get("training", {}).get("max_steps", 0))
        set_entropy_routing_step(model, step)
    model.eval()
    return model, entropy_wrappers


def make_shared_eval_batches(
    config: dict[str, Any],
    sequence_length: int,
    batch_size: int,
    batches_per_domain: int,
) -> list[EvalBatch]:
    corpora = make_val_corpora(config, sequence_length)
    shared_batches: list[EvalBatch] = []
    cpu = torch.device("cpu")
    for domain, corpus in corpora.items():
        for index in range(batches_per_domain):
            batch = corpus.next_batch(batch_size, cpu)
            shared_batches.append(
                EvalBatch(
                    domain=domain,
                    index=index,
                    input_ids=batch.input_ids,
                    labels=batch.labels,
                )
            )
    return shared_batches


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    shared_batches: list[EvalBatch],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    records: list[dict[str, Any]] = []
    entropy_values: dict[str, list[float]] = {}
    model.eval()
    for item in shared_batches:
        batch = Batch(
            input_ids=item.input_ids.to(device=device, non_blocking=True),
            labels=item.labels.to(device=device, non_blocking=True),
        )
        loss_result = compute_lm_loss(model, batch, entropy_alpha=0.0)
        loss = float(loss_result.lm_loss.detach().cpu())
        records.append(
            {
                "domain": item.domain,
                "index": item.index,
                "loss": loss,
                "bpb": bpb_from_loss(loss),
            }
        )
        for key, value in loss_result.metrics.items():
            if key.startswith("entropy/"):
                entropy_values.setdefault(key, []).append(float(value))
    entropy_means = {key: float(np.mean(values)) for key, values in entropy_values.items() if values}
    return records, entropy_means


def bootstrap_ci(
    values: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if samples <= 0:
        return float("nan"), float("nan")
    indices = rng.integers(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_diffs(
    diffs: list[float],
    bootstrap_samples: int,
    min_effect_loss: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    se = float(std / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    normal_low = mean - 1.96 * se
    normal_high = mean + 1.96 * se
    boot_low, boot_high = bootstrap_ci(arr, bootstrap_samples, rng)
    better = int(np.sum(arr < 0.0))
    worse = int(np.sum(arr > 0.0))
    tied = int(np.sum(arr == 0.0))
    if boot_high < -min_effect_loss:
        verdict = "candidate_better_beyond_margin"
    elif boot_high < 0.0:
        verdict = "candidate_statistically_lower"
    elif boot_low > min_effect_loss:
        verdict = "baseline_better_beyond_margin"
    elif boot_low > 0.0:
        verdict = "baseline_statistically_lower"
    else:
        verdict = "inconclusive"
    return {
        "n": int(arr.size),
        "mean_loss_diff_candidate_minus_baseline": mean,
        "mean_bpb_diff_candidate_minus_baseline": bpb_from_loss(mean),
        "paired_std_loss_diff": std,
        "paired_se_loss_diff": se,
        "normal_95ci_loss_diff": [float(normal_low), float(normal_high)],
        "bootstrap_95ci_loss_diff": [boot_low, boot_high],
        "min_effect_loss": float(min_effect_loss),
        "candidate_lower_batches": better,
        "baseline_lower_batches": worse,
        "tied_batches": tied,
        "candidate_lower_fraction": float(better / arr.size),
        "verdict": verdict,
    }


def pair_records(
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(baseline_records) != len(candidate_records):
        raise ValueError("Baseline and candidate produced different record counts.")
    paired: list[dict[str, Any]] = []
    for baseline, candidate in zip(baseline_records, candidate_records, strict=True):
        if baseline["domain"] != candidate["domain"] or baseline["index"] != candidate["index"]:
            raise ValueError("Baseline and candidate records are not aligned.")
        paired.append(
            {
                "domain": baseline["domain"],
                "index": baseline["index"],
                "baseline_loss": baseline["loss"],
                "candidate_loss": candidate["loss"],
                "loss_diff_candidate_minus_baseline": candidate["loss"] - baseline["loss"],
                "baseline_bpb": baseline["bpb"],
                "candidate_bpb": candidate["bpb"],
                "bpb_diff_candidate_minus_baseline": candidate["bpb"] - baseline["bpb"],
            }
        )
    return paired


def summarize_records(
    paired_records: list[dict[str, Any]],
    bootstrap_samples: int,
    min_effect_loss: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(1337)
    diffs = [float(item["loss_diff_candidate_minus_baseline"]) for item in paired_records]
    baseline_losses = [float(item["baseline_loss"]) for item in paired_records]
    candidate_losses = [float(item["candidate_loss"]) for item in paired_records]
    summary: dict[str, Any] = {
        "baseline_loss": float(np.mean(baseline_losses)),
        "candidate_loss": float(np.mean(candidate_losses)),
        "baseline_bpb": bpb_from_loss(float(np.mean(baseline_losses))),
        "candidate_bpb": bpb_from_loss(float(np.mean(candidate_losses))),
        "overall": summarize_diffs(diffs, bootstrap_samples, min_effect_loss, rng),
        "domains": {},
    }
    domains = sorted({item["domain"] for item in paired_records})
    for domain in domains:
        domain_items = [item for item in paired_records if item["domain"] == domain]
        domain_diffs = [float(item["loss_diff_candidate_minus_baseline"]) for item in domain_items]
        domain_baseline = [float(item["baseline_loss"]) for item in domain_items]
        domain_candidate = [float(item["candidate_loss"]) for item in domain_items]
        summary["domains"][domain] = {
            "baseline_loss": float(np.mean(domain_baseline)),
            "candidate_loss": float(np.mean(domain_candidate)),
            "baseline_bpb": bpb_from_loss(float(np.mean(domain_baseline))),
            "candidate_bpb": bpb_from_loss(float(np.mean(domain_candidate))),
            "diff": summarize_diffs(domain_diffs, bootstrap_samples, min_effect_loss, rng),
        }
    return summary


def default_output_path(candidate_config: dict[str, Any]) -> Path:
    return Path(candidate_config["paths"]["report_dir"]) / "checkpoint_pair_eval.json"


def main() -> None:
    args = parse_args()
    baseline_config = apply_runtime_overrides(load_yaml(args.baseline_config), args)
    candidate_config = apply_runtime_overrides(load_yaml(args.candidate_config), args)
    model_name = args.model_name or candidate_config["training"]["model_name"]
    sequence_length = args.sequence_length or int(candidate_config["training"]["sequence_length"])
    batch_size = args.batch_size or int(candidate_config["training"]["microbatch_size"])
    baseline_checkpoint = args.baseline_checkpoint or default_checkpoint(baseline_config, model_name)
    candidate_checkpoint = args.candidate_checkpoint or default_checkpoint(candidate_config, model_name)
    output_path = args.output or default_output_path(candidate_config)
    device = get_device(candidate_config)
    dtype = get_dtype(candidate_config)

    started = time.time()
    shared_batches = make_shared_eval_batches(
        baseline_config,
        sequence_length=sequence_length,
        batch_size=batch_size,
        batches_per_domain=int(args.batches_per_domain),
    )

    baseline_model, baseline_wrappers = load_finetuned_model(
        baseline_config,
        model_name=model_name,
        checkpoint_path=baseline_checkpoint,
        device=device,
        dtype=dtype,
    )
    baseline_records, baseline_entropy = evaluate_model(baseline_model, shared_batches, device)
    del baseline_model
    clear_cuda()

    candidate_model, candidate_wrappers = load_finetuned_model(
        candidate_config,
        model_name=model_name,
        checkpoint_path=candidate_checkpoint,
        device=device,
        dtype=dtype,
        routing_step=args.candidate_routing_step,
    )
    candidate_records, candidate_entropy = evaluate_model(candidate_model, shared_batches, device)
    del candidate_model
    clear_cuda()

    paired = pair_records(baseline_records, candidate_records)
    summary = summarize_records(
        paired,
        bootstrap_samples=int(args.bootstrap_samples),
        min_effect_loss=float(args.min_effect_loss),
    )
    payload = {
        "baseline": {
            "config": str(args.baseline_config),
            "checkpoint": str(baseline_checkpoint),
            "entropy_wrappers": baseline_wrappers,
            "entropy_means": baseline_entropy,
        },
        "candidate": {
            "config": str(args.candidate_config),
            "checkpoint": str(candidate_checkpoint),
            "entropy_wrappers": candidate_wrappers,
            "routing_step": args.candidate_routing_step
            if args.candidate_routing_step is not None
            else int(candidate_config.get("training", {}).get("max_steps", 0)),
            "entropy_means": candidate_entropy,
        },
        "eval": {
            "model_name": model_name,
            "sequence_length": sequence_length,
            "batch_size": batch_size,
            "batches_per_domain": int(args.batches_per_domain),
            "total_batches": len(shared_batches),
            "bootstrap_samples": int(args.bootstrap_samples),
            "device": str(device),
            "dtype": str(dtype),
            "elapsed_sec": time.time() - started,
        },
        "summary": summary,
        "paired_records": paired,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("baseline", "candidate", "eval", "summary")}, ensure_ascii=False, indent=2))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()

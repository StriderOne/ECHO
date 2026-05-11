#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import site
import time
import urllib.request
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from entropy_routing import (
    EntropyHeadConfig,
    apply_entropy_compute_adapter,
    collect_entropy_compute_metrics,
    collect_entropy_metrics,
    entropy_compute_metrics_to_scalars,
    entropy_metrics_to_scalars,
    install_entropy_compute_adapter,
    install_entropy_routing,
    set_entropy_routing_step,
)


@dataclass
class Batch:
    input_ids: torch.Tensor
    labels: torch.Tensor


@dataclass
class LossResult:
    loss: torch.Tensor
    lm_loss: torch.Tensor
    entropy_loss: torch.Tensor
    metrics: dict[str, float]


class ByteCorpus:
    def __init__(self, files: list[Path], seq_len: int, seed: int) -> None:
        self.seq_len = seq_len
        self.rng = random.Random(seed)
        chunks: list[np.ndarray] = []
        for path in files:
            data = path.read_bytes()
            if len(data) <= seq_len + 1:
                continue
            chunks.append(np.frombuffer(data, dtype=np.uint8).copy())
        if not chunks:
            raise ValueError(f"No usable data found in {files}")
        self.data = np.concatenate(chunks)
        if len(self.data) <= seq_len + 1:
            raise ValueError("Corpus is shorter than the requested sequence length.")

    def next_batch(self, batch_size: int, device: torch.device) -> Batch:
        starts = [self.rng.randrange(0, len(self.data) - self.seq_len - 1) for _ in range(batch_size)]
        rows = [self.data[start : start + self.seq_len + 1] for start in starts]
        tokens = torch.as_tensor(np.stack(rows), dtype=torch.long, device=device)
        return Batch(input_ids=tokens[:, :-1], labels=tokens[:, 1:])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune or probe Cartesia H-Net checkpoints.")
    parser.add_argument("--config", type=Path, default=Path("configs/training/hnet_finetune.yaml"))
    parser.add_argument(
        "--mode",
        choices=("check-env", "prepare", "smoke", "sweep", "train"),
        default="sweep",
    )
    parser.add_argument("--model-name", type=str, default=None)
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ("model_dir", "config_dir", "report_dir", "checkpoint_dir", "tensorboard_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def bpb_from_loss(loss: float) -> float:
    return loss / math.log(2)


def get_model_spec(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    for spec in config["models"]:
        if spec["name"] == model_name:
            return spec
    raise KeyError(f"Unknown model {model_name!r}")


def prepare_assets(config: dict[str, Any], model_name: str | None = None) -> list[dict[str, Path]]:
    from huggingface_hub import hf_hub_download

    ensure_dirs(config)
    specs = config["models"] if model_name is None else [get_model_spec(config, model_name)]
    prepared: list[dict[str, Path]] = []
    for spec in specs:
        model_root = Path(config["paths"]["model_dir"]) / spec["name"]
        model_root.mkdir(parents=True, exist_ok=True)
        ckpt_path = Path(
            hf_hub_download(
                repo_id=spec["repo_id"],
                filename=spec["checkpoint_file"],
                local_dir=model_root,
                local_dir_use_symlinks=False,
            )
        )
        config_path = Path(config["paths"]["config_dir"]) / f"{spec['name']}.json"
        if not config_path.exists():
            with urllib.request.urlopen(spec["config_url"], timeout=60) as response:
                config_path.write_bytes(response.read())
        prepared.append({"name": spec["name"], "checkpoint": ckpt_path, "config": config_path})
    return prepared


def ensure_transformers_generation_compat() -> None:
    import transformers.generation as generation

    if not hasattr(generation, "GreedySearchDecoderOnlyOutput"):
        generation.GreedySearchDecoderOnlyOutput = namedtuple(
            "GreedySearchDecoderOnlyOutput",
            ["sequences", "scores"],
        )
    if not hasattr(generation, "SampleDecoderOnlyOutput"):
        generation.SampleDecoderOnlyOutput = namedtuple(
            "SampleDecoderOnlyOutput",
            ["sequences", "scores"],
        )


def import_hnet():
    ensure_transformers_generation_compat()
    from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
    from hnet.models.mixer_seq import HNetForCausalLM

    return AttnConfig, HNetConfig, SSMConfig, HNetForCausalLM


def load_model(model_config_path: Path, checkpoint_path: Path, device: torch.device, dtype: torch.dtype):
    AttnConfig, HNetConfig, SSMConfig, HNetForCausalLM = import_hnet()
    with model_config_path.open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    attn_cfg = AttnConfig(**raw_config.pop("attn_cfg"))
    ssm_cfg = SSMConfig(**raw_config.pop("ssm_cfg"))
    hnet_cfg = HNetConfig(**raw_config, attn_cfg=attn_cfg, ssm_cfg=ssm_cfg)
    model = HNetForCausalLM(hnet_cfg, device=device, dtype=dtype)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    return model


def extract_model_state(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def state_dict_has_entropy_routing(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(
        "entropy_head" in key or "base_routing_module" in key or key.startswith("entropy_compute_adapter.")
        for key in state_dict
    )


def maybe_install_entropy_routing(model, config: dict[str, Any]) -> int:
    entropy_config = EntropyHeadConfig.from_dict(config.get("entropy_head"))
    routing_wrappers = install_entropy_routing(model, entropy_config)
    compute_adapters = install_entropy_compute_adapter(model, entropy_config)
    return routing_wrappers + compute_adapters


def load_training_model(
    prepared: dict[str, Path],
    config: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
):
    model = load_model(prepared["config"], prepared["checkpoint"], device, dtype)
    train_cfg = config.get("training", {})
    initial_checkpoint = train_cfg.get("initial_checkpoint")
    entropy_wrappers = 0
    if initial_checkpoint:
        payload = torch.load(Path(initial_checkpoint), map_location=device, weights_only=False)
        state_dict = extract_model_state(payload)
        if state_dict_has_entropy_routing(state_dict):
            entropy_wrappers = maybe_install_entropy_routing(model, config)
            model.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
            entropy_wrappers = maybe_install_entropy_routing(model, config)
    else:
        entropy_wrappers = maybe_install_entropy_routing(model, config)
    return model, entropy_wrappers


def split_training_parameters(
    model,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    entropy_params: list[torch.nn.Parameter] = []
    entropy_param_ids: set[int] = set()
    routing_params: list[torch.nn.Parameter] = []
    routing_param_ids: set[int] = set()
    for module in model.modules():
        if module.__class__.__name__ == "EntropyHead":
            for param in module.parameters():
                entropy_params.append(param)
                entropy_param_ids.add(id(param))
        elif module.__class__.__name__ == "EntropyResidualComputeAdapter":
            for param in module.residual_adapter.parameters():
                if id(param) not in entropy_param_ids:
                    entropy_params.append(param)
                    entropy_param_ids.add(id(param))
        elif module.__class__.__name__ == "EntropyRoutingModule":
            for param in module.base_routing_module.parameters():
                if id(param) not in routing_param_ids:
                    routing_params.append(param)
                    routing_param_ids.add(id(param))
    special_param_ids = entropy_param_ids | routing_param_ids
    base_params = [param for param in model.parameters() if id(param) not in special_param_ids]
    return base_params, routing_params, entropy_params


def split_entropy_parameters(model) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    base_params, routing_params, entropy_params = split_training_parameters(model)
    base_params = [*base_params, *routing_params]
    return base_params, entropy_params


def set_backbone_trainable(model, trainable: bool) -> None:
    _, routing_params, entropy_params = split_training_parameters(model)
    special_param_ids = {id(param) for param in [*routing_params, *entropy_params]}
    for param in model.parameters():
        param.requires_grad_(True if id(param) in special_param_ids else trainable)


def compute_lm_loss(model, batch: Batch, entropy_alpha: float = 0.0) -> LossResult:
    output = model(batch.input_ids, mask=torch.ones_like(batch.input_ids, dtype=torch.bool))
    output = apply_entropy_compute_adapter(model, output, mask=torch.ones_like(batch.input_ids, dtype=torch.bool))
    logits = output.logits.float()
    token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        batch.labels.reshape(-1),
        reduction="none",
    ).reshape_as(batch.labels)
    lm_loss = token_loss.mean()
    entropy_metrics = collect_entropy_metrics(output.bpred_output, token_losses=token_loss.detach())
    entropy_compute_metrics = collect_entropy_compute_metrics(output, token_losses=token_loss.detach())
    entropy_loss = lm_loss.new_zeros(())
    metrics: dict[str, float] = {}
    if entropy_metrics is not None:
        entropy_loss = entropy_loss + entropy_metrics.adaptive_ratio_loss
        metrics.update(entropy_metrics_to_scalars(entropy_metrics))
    if entropy_compute_metrics is not None:
        entropy_loss = entropy_loss + entropy_compute_metrics.adaptive_compute_loss
        metrics.update(entropy_compute_metrics_to_scalars(entropy_compute_metrics))
    loss = lm_loss + float(entropy_alpha) * entropy_loss
    metrics["loss/lm"] = float(lm_loss.detach().cpu())
    metrics["loss/total"] = float(loss.detach().cpu())
    if entropy_alpha > 0.0:
        metrics["loss/entropy_weighted"] = float((float(entropy_alpha) * entropy_loss).detach().cpu())
    return LossResult(loss=loss, lm_loss=lm_loss, entropy_loss=entropy_loss, metrics=metrics)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_device(config: dict[str, Any]) -> torch.device:
    requested = config.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def get_dtype(config: dict[str, Any]) -> torch.dtype:
    dtype_name = config.get("dtype", "bfloat16")
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def make_train_corpus(config: dict[str, Any], seq_len: int) -> ByteCorpus:
    data_dir = Path(config["paths"]["data_dir"])
    train_files = [data_dir / name for name in config["data"]["train_files"]]
    return ByteCorpus(train_files, seq_len=seq_len, seed=int(config["seed"]))


def make_val_corpora(config: dict[str, Any], seq_len: int) -> dict[str, ByteCorpus]:
    data_dir = Path(config["paths"]["data_dir"])
    return {
        domain: ByteCorpus([data_dir / filename], seq_len=seq_len, seed=int(config["seed"]) + idx + 1000)
        for idx, (domain, filename) in enumerate(config["data"]["val_files"].items())
    }


def check_env(config: dict[str, Any]) -> dict[str, Any]:
    packaged_nvcc = None
    for site_dir in site.getsitepackages():
        candidate = Path(site_dir) / "nvidia" / "cu13" / "bin" / "nvcc"
        if candidate.exists():
            packaged_nvcc = str(candidate)
            break
    result = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "nvcc": shutil.which("nvcc"),
        "packaged_nvcc": packaged_nvcc,
    }
    if torch.cuda.is_available():
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["bf16_supported"] = torch.cuda.is_bf16_supported()
    for module in ("hnet", "mamba_ssm", "flash_attn", "causal_conv1d", "tensorboard"):
        try:
            __import__(module)
            result[f"import_{module}"] = "ok"
        except Exception as exc:
            result[f"import_{module}"] = f"{type(exc).__name__}: {exc}"
    try:
        import_hnet()
        result["import_hnet_model"] = "ok"
    except Exception as exc:
        result["import_hnet_model"] = f"{type(exc).__name__}: {exc}"
    report = Path(config["paths"]["report_dir"]) / "env_check.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def smoke_once(config: dict[str, Any], model_name: str, seq_len: int, microbatch: int) -> dict[str, Any]:
    clear_cuda()
    device = get_device(config)
    dtype = get_dtype(config)
    prepared = prepare_assets(config, model_name)[0]
    started = time.time()
    result: dict[str, Any] = {
        "model": model_name,
        "seq_len": seq_len,
        "microbatch": microbatch,
        "status": "unknown",
    }
    try:
        model, entropy_wrappers = load_training_model(prepared, config, device, dtype)
        set_entropy_routing_step(
            model,
            max(
                1,
                int(config.get("entropy_head", {}).get("router_budget_warmup_steps", 0)),
                int(config.get("entropy_head", {}).get("router_soft_warmup_steps", 0)),
                int(config.get("entropy_head", {}).get("router_selected_prob_warmup_steps", 0)),
                int(config.get("entropy_head", {}).get("residual_compute_warmup_steps", 0)),
            ),
        )
        model.train()
        corpus = make_train_corpus(config, seq_len)
        batch = corpus.next_batch(microbatch, device)
        entropy_alpha = float(config.get("entropy_head", {}).get("adaptive_ratio_loss_alpha", 0.0))
        loss_result = compute_lm_loss(model, batch, entropy_alpha=entropy_alpha)
        loss_result.loss.backward()
        result.update(
            {
                "status": "pass",
                "loss": float(loss_result.loss.detach().cpu()),
                "lm_loss": float(loss_result.lm_loss.detach().cpu()),
                "bpb": bpb_from_loss(float(loss_result.lm_loss.detach().cpu())),
                "entropy_wrappers": entropy_wrappers,
                "elapsed_sec": time.time() - started,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0,
            }
        )
        result.update(loss_result.metrics)
    except torch.cuda.OutOfMemoryError as exc:
        result.update({"status": "oom", "error": str(exc), "elapsed_sec": time.time() - started})
    except Exception as exc:
        result.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "elapsed_sec": time.time() - started})
    finally:
        clear_cuda()
    return result


def run_sweep(config: dict[str, Any], model_name: str | None = None) -> list[dict[str, Any]]:
    ensure_dirs(config)
    report_path = Path(config["paths"]["report_dir"]) / "memory_sweep.jsonl"
    if report_path.exists():
        report_path.unlink()
    model_names = [model_name] if model_name else [spec["name"] for spec in config["models"]]
    results: list[dict[str, Any]] = []
    for name in model_names:
        for seq_len in config["sweep"]["sequence_lengths"]:
            for microbatch in config["sweep"]["microbatches"]:
                result = smoke_once(config, name, int(seq_len), int(microbatch))
                append_jsonl(report_path, result)
                print(json.dumps(result, ensure_ascii=False))
                results.append(result)
                if result["status"] == "oom":
                    break
    return results


@torch.no_grad()
def validate(
    model,
    corpora: dict[str, ByteCorpus],
    batch_size: int,
    device: torch.device,
    batches: int,
    entropy_alpha: float = 0.0,
) -> dict[str, float]:
    model.eval()
    metrics: dict[str, float] = {}
    losses = []
    entropy_records: list[dict[str, float]] = []
    for domain, corpus in corpora.items():
        domain_losses = []
        domain_entropy_records: list[dict[str, float]] = []
        for _ in range(batches):
            batch = corpus.next_batch(batch_size, device)
            loss_result = compute_lm_loss(model, batch, entropy_alpha=entropy_alpha)
            domain_losses.append(float(loss_result.lm_loss.detach().cpu()))
            if loss_result.metrics:
                entropy_records.append(loss_result.metrics)
                domain_entropy_records.append(loss_result.metrics)
        domain_loss = float(np.mean(domain_losses))
        metrics[f"val_loss/{domain}"] = domain_loss
        metrics[f"val_bpb/{domain}"] = bpb_from_loss(domain_loss)
        if domain_entropy_records:
            domain_entropy_keys = sorted(
                {key for record in domain_entropy_records for key in record if key.startswith("entropy/")}
            )
            for key in domain_entropy_keys:
                values = [record[key] for record in domain_entropy_records if key in record]
                metrics[f"val_{key}/{domain}"] = float(np.mean(values))
        losses.append(domain_loss)
    loss_mean = float(np.mean(losses))
    metrics["val/loss"] = loss_mean
    metrics["val/bpb"] = bpb_from_loss(loss_mean)
    if entropy_records:
        entropy_keys = sorted({key for record in entropy_records for key in record if key.startswith("entropy/")})
        for key in entropy_keys:
            values = [record[key] for record in entropy_records if key in record]
            metrics[f"val_{key}"] = float(np.mean(values))
    model.train()
    return metrics


def run_train(config: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    from torch.utils.tensorboard import SummaryWriter

    ensure_dirs(config)
    train_cfg = config["training"]
    selected_model = model_name or train_cfg["model_name"]
    seq_len = int(train_cfg["sequence_length"])
    microbatch = int(train_cfg["microbatch_size"])
    accum = int(train_cfg["gradient_accumulation_steps"])
    device = get_device(config)
    dtype = get_dtype(config)
    prepared = prepare_assets(config, selected_model)[0]
    writer = SummaryWriter(Path(config["paths"]["tensorboard_dir"]) / selected_model)
    metrics_path = Path(config["paths"]["report_dir"]) / f"{selected_model}_metrics.json"
    checkpoint_dir = Path(config["paths"]["checkpoint_dir"]) / selected_model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    clear_cuda()
    torch.manual_seed(int(config["seed"]))
    model, entropy_wrappers = load_training_model(prepared, config, device, dtype)
    model.train()
    entropy_config = EntropyHeadConfig.from_dict(config.get("entropy_head"))
    base_params, routing_params, entropy_params = split_training_parameters(model)
    optimizer_groups = []
    if base_params:
        optimizer_groups.append({"params": base_params, "lr": float(train_cfg["learning_rate"]), "name": "backbone"})
    if routing_params:
        optimizer_groups.append(
            {
                "params": routing_params,
                "lr": float(entropy_config.router_learning_rate),
                "name": "native_router",
            }
        )
    if entropy_params:
        optimizer_groups.append(
            {
                "params": entropy_params,
                "lr": float(entropy_config.head_learning_rate),
                "name": "entropy_head",
            }
        )
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=float(train_cfg["weight_decay"]))
    train_corpus = make_train_corpus(config, seq_len)
    val_corpora = make_val_corpora(config, seq_len)
    best_val_bpb = float("inf")
    checkpoint_every = int(train_cfg.get("checkpoint_every_steps", 0))
    checkpoint_save_steps = {int(step) for step in train_cfg.get("checkpoint_save_steps", [])}
    entropy_alpha = float(config.get("entropy_head", {}).get("adaptive_ratio_loss_alpha", 0.0))
    step_offset = int(train_cfg.get("step_offset", 0))
    history: list[dict[str, Any]] = []
    started = time.time()

    for local_step in range(1, int(train_cfg["max_steps"]) + 1):
        step = step_offset + local_step
        step_started = time.time()
        freeze_backbone = bool(entropy_params) and local_step <= int(entropy_config.freeze_backbone_steps)
        set_backbone_trainable(model, not freeze_backbone)
        set_entropy_routing_step(model, step)
        optimizer.zero_grad(set_to_none=True)
        accum_losses = []
        accum_lm_losses = []
        accum_metric_records: list[dict[str, float]] = []
        for _ in range(accum):
            batch = train_corpus.next_batch(microbatch, device)
            loss_result = compute_lm_loss(model, batch, entropy_alpha=entropy_alpha)
            (loss_result.loss / accum).backward()
            accum_losses.append(float(loss_result.loss.detach().cpu()))
            accum_lm_losses.append(float(loss_result.lm_loss.detach().cpu()))
            accum_metric_records.append(loss_result.metrics)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
        optimizer.step()

        train_loss = float(np.mean(accum_losses))
        train_lm_loss = float(np.mean(accum_lm_losses))
        elapsed = max(time.time() - step_started, 1e-6)
        tokens_per_second = microbatch * seq_len * accum / elapsed
        train_bpb = bpb_from_loss(train_lm_loss)
        writer.add_scalar("train/loss", train_loss, step)
        writer.add_scalar("train/lm_loss", train_lm_loss, step)
        writer.add_scalar("train/bpb", train_bpb, step)
        writer.add_scalar("system/tokens_per_second", tokens_per_second, step)
        for group in optimizer.param_groups:
            writer.add_scalar(f"system/{group.get('name', 'group')}_learning_rate", group["lr"], step)
        if optimizer.param_groups:
            writer.add_scalar("system/learning_rate", optimizer.param_groups[0]["lr"], step)
        writer.add_scalar("system/backbone_frozen", float(freeze_backbone), step)
        writer.add_scalar("system/grad_norm", float(grad_norm), step)
        if device.type == "cuda":
            writer.add_scalar("system/gpu_memory_allocated_mb", torch.cuda.memory_allocated() / (1024**2), step)
            writer.add_scalar("system/gpu_memory_reserved_mb", torch.cuda.memory_reserved() / (1024**2), step)

        record: dict[str, Any] = {
            "step": step,
            "local_step": local_step,
            "train_loss": train_loss,
            "train_lm_loss": train_lm_loss,
            "train_bpb": train_bpb,
            "tokens_per_second": tokens_per_second,
            "backbone_frozen": freeze_backbone,
        }
        metric_keys = sorted({key for item in accum_metric_records for key in item})
        for key in metric_keys:
            values = [item[key] for item in accum_metric_records if key in item]
            value = float(np.mean(values))
            writer.add_scalar(key, value, step)
            record[key] = value
        if local_step % int(train_cfg["validation_interval"]) == 0 or local_step == 1:
            val_metrics = validate(
                model,
                val_corpora,
                batch_size=microbatch,
                device=device,
                batches=int(train_cfg["validation_batches"]),
                entropy_alpha=entropy_alpha,
            )
            for key, value in val_metrics.items():
                writer.add_scalar(key, value, step)
            record.update(val_metrics)
            if val_metrics["val/bpb"] < best_val_bpb:
                best_val_bpb = val_metrics["val/bpb"]
                if train_cfg.get("save_best_checkpoint", True):
                    torch.save(model.state_dict(), checkpoint_dir / "best.pt")
        should_save_step = local_step in checkpoint_save_steps or (
            checkpoint_every > 0 and local_step % checkpoint_every == 0
        )
        if should_save_step:
            torch.save(
                {
                    "step": step,
                    "local_step": local_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_bpb": best_val_bpb,
                    "config": config,
                },
                checkpoint_dir / f"step_{step:06d}.pt",
            )
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

    summary = {
        "model": selected_model,
        "seq_len": seq_len,
        "microbatch": microbatch,
        "gradient_accumulation_steps": accum,
        "steps": int(train_cfg["max_steps"]),
        "step_offset": step_offset,
        "global_steps": step_offset + int(train_cfg["max_steps"]),
        "checkpoint_save_steps": sorted(checkpoint_save_steps),
        "best_val_bpb": best_val_bpb,
        "entropy_wrappers": entropy_wrappers,
        "entropy_head": config.get("entropy_head", {"enabled": False}),
        "elapsed_sec": time.time() - started,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0,
        "history": history,
    }
    torch.save(
        {
            "step": step_offset + int(train_cfg["max_steps"]),
            "local_step": int(train_cfg["max_steps"]),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_bpb": best_val_bpb,
            "config": config,
        },
        checkpoint_dir / "last.pt",
    )
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    writer.close()
    clear_cuda()
    return summary


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.mode == "check-env":
        check_env(config)
    elif args.mode == "prepare":
        prepared = prepare_assets(config, args.model_name)
        print(json.dumps([{k: str(v) for k, v in item.items()} for item in prepared], ensure_ascii=False, indent=2))
    elif args.mode == "smoke":
        model_name = args.model_name or config["training"]["model_name"]
        result = smoke_once(
            config,
            model_name=model_name,
            seq_len=int(config["training"]["sequence_length"]),
            microbatch=int(config["training"]["microbatch_size"]),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.mode == "sweep":
        run_sweep(config, args.model_name)
    elif args.mode == "train":
        summary = run_train(config, args.model_name)
        print(json.dumps(summary | {"history": f"{len(summary['history'])} records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

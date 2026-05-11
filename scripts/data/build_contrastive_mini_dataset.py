#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from datasets import IterableDataset, load_dataset
from huggingface_hub import HfApi
from tqdm import tqdm


TEXT_CANDIDATES = ("text", "content", "code", "story", "latex", "formula", "equation")


@dataclass
class DomainResult:
    domain_name: str
    display_name: str
    records: list[str]
    duplicates_dropped: int
    filtered_short: int
    filtered_long: int
    filtered_empty: int
    filtered_language: int
    bytes_total: int
    source_info: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the contrastive mini dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/contrastive_mini.yaml"),
        help="Path to the YAML config.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing outputs if present.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_hf_metadata(repo_id: str) -> dict[str, Any]:
    info = HfApi().dataset_info(repo_id=repo_id)
    card_data = info.card_data or {}
    tags = getattr(info, "tags", None) or []
    last_modified = getattr(info, "last_modified", None)
    if hasattr(last_modified, "isoformat"):
        last_modified = last_modified.isoformat()
    return {
        "repo_id": repo_id,
        "sha": getattr(info, "sha", None),
        "last_modified": last_modified,
        "description": getattr(info, "description", None),
        "downloads": getattr(info, "downloads", None),
        "tags": tags,
        "license": card_data.get("license"),
        "pretty_name": card_data.get("pretty_name"),
        "homepage": card_data.get("homepage"),
    }


def pick_text_field(example: dict[str, Any], candidates: Iterable[str]) -> str | None:
    for field in candidates:
        value = example.get(field)
        if isinstance(value, str) and value.strip():
            return field
    for field in TEXT_CANDIDATES:
        value = example.get(field)
        if isinstance(value, str) and value.strip():
            return field
    return None


def normalize_common(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_tinystories(text: str) -> str:
    return normalize_common(text)


def normalize_python_code(text: str) -> str:
    text = normalize_common(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def normalize_latex_math(text: str) -> str:
    text = normalize_common(text)
    text = re.sub(r"\$\$?", "", text)
    text = text.replace("\\displaystyle", "")
    text = re.sub(r"\s+", " ", text)
    text = text.replace(" ;", ";").replace(" ,", ",")
    return text.strip()


def byte_entropy(text: str) -> float:
    data = text.encode("utf-8")
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probs = counts[counts > 0] / len(data)
    return float(-(probs * np.log2(probs)).sum())


def length_summary(lengths: list[int]) -> dict[str, float]:
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def domain_display_name(domain_name: str) -> str:
    mapping = {
        "natural_language": "TinyStories",
        "python_code": "Python",
        "latex_math": "LaTeX math",
    }
    return mapping.get(domain_name, domain_name)


def filter_language(example: dict[str, Any], source_cfg: dict[str, Any]) -> bool:
    language_candidates = source_cfg.get("language_field_candidates", [])
    allowed = {item.lower() for item in source_cfg.get("allowed_languages", [])}
    if not allowed:
        return True
    for field in language_candidates:
        value = example.get(field)
        if isinstance(value, str):
            return value.lower() in allowed
    return True


def select_normalizer(domain_name: str):
    if domain_name == "natural_language":
        return normalize_tinystories
    if domain_name == "python_code":
        return normalize_python_code
    if domain_name == "latex_math":
        return normalize_latex_math
    return normalize_common


def build_domain_records(
    domain_name: str,
    source_cfg: dict[str, Any],
    normalization_cfg: dict[str, Any],
    cache_dir: Path,
    interim_dir: Path,
    seed: int,
    target_size_bytes: int,
    shuffle_buffer_size: int,
    separator: str,
) -> DomainResult:
    dataset = load_dataset(
        source_cfg["repo_id"],
        split=source_cfg.get("split", "train"),
        streaming=True,
        cache_dir=str(cache_dir),
    )
    assert isinstance(dataset, IterableDataset)
    dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

    metadata = read_hf_metadata(source_cfg["repo_id"])
    normalizer = select_normalizer(domain_name)
    min_chars = normalization_cfg["min_chars"][domain_name]
    max_chars = normalization_cfg["max_chars"][domain_name]
    separator_bytes = len(separator.encode("utf-8"))

    seen_hashes: set[str] = set()
    records: list[str] = []
    bytes_total = 0
    duplicates_dropped = 0
    filtered_short = 0
    filtered_long = 0
    filtered_empty = 0
    filtered_language = 0
    sample_preview: list[str] = []
    chosen_text_field: str | None = None

    progress = tqdm(
        desc=f"Collecting {domain_display_name(domain_name)}",
        unit="B",
        unit_scale=True,
        total=target_size_bytes,
    )

    for example in dataset:
        if not filter_language(example, source_cfg):
            filtered_language += 1
            continue

        if chosen_text_field is None:
            chosen_text_field = pick_text_field(example, source_cfg["text_fields"])
        if chosen_text_field is None:
            raise KeyError(
                f"Could not determine text field for {domain_name} from example keys {list(example.keys())}"
            )

        raw_text = example.get(chosen_text_field)
        if not isinstance(raw_text, str):
            filtered_empty += 1
            continue

        normalized = normalizer(raw_text)
        if not normalized:
            filtered_empty += 1
            continue
        if len(normalized) < min_chars:
            filtered_short += 1
            continue
        if len(normalized) > max_chars:
            filtered_long += 1
            continue

        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicates_dropped += 1
            continue
        seen_hashes.add(digest)

        record_size = len(normalized.encode("utf-8"))
        join_overhead = separator_bytes if records else 0
        projected_total = bytes_total + join_overhead + record_size
        if projected_total > target_size_bytes and records:
            break

        records.append(normalized)
        bytes_total = projected_total
        progress.update(join_overhead + record_size)

        if len(sample_preview) < 3:
            sample_preview.append(normalized[:280])
        if bytes_total >= target_size_bytes:
            break

    progress.close()

    interim_payload = {
        "domain": domain_name,
        "display_name": domain_display_name(domain_name),
        "source_repo_id": source_cfg["repo_id"],
        "source_split": source_cfg.get("split", "train"),
        "chosen_text_field": chosen_text_field,
        "records_collected": len(records),
        "bytes_total": bytes_total,
        "duplicates_dropped": duplicates_dropped,
        "filtered_short": filtered_short,
        "filtered_long": filtered_long,
        "filtered_empty": filtered_empty,
        "filtered_language": filtered_language,
        "sample_preview": sample_preview,
    }
    with (interim_dir / f"{domain_name}_collection_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(interim_payload, handle, ensure_ascii=False, indent=2)

    return DomainResult(
        domain_name=domain_name,
        display_name=domain_display_name(domain_name),
        records=records,
        duplicates_dropped=duplicates_dropped,
        filtered_short=filtered_short,
        filtered_long=filtered_long,
        filtered_empty=filtered_empty,
        filtered_language=filtered_language,
        bytes_total=bytes_total,
        source_info=metadata | {"split": source_cfg.get("split", "train"), "text_field": chosen_text_field},
    )


def split_records(records: list[str], train_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    shuffled = [records[idx] for idx in order]
    cutoff = max(1, int(len(shuffled) * train_ratio))
    return shuffled[:cutoff], shuffled[cutoff:]


def write_text_file(path: Path, records: list[str], separator: str) -> int:
    text = separator.join(records)
    if records:
        text += "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def compute_domain_stats(
    domain_name: str,
    display_name: str,
    train_records: list[str],
    val_records: list[str],
    separator: str,
) -> dict[str, Any]:
    all_records = train_records + val_records
    lengths = [len(record) for record in all_records]
    byte_lengths = [len(record.encode("utf-8")) for record in all_records]
    joined = separator.join(all_records)
    return {
        "domain": domain_name,
        "display_name": display_name,
        "records_total": len(all_records),
        "records_train": len(train_records),
        "records_val": len(val_records),
        "character_lengths": length_summary(lengths),
        "byte_lengths": length_summary(byte_lengths),
        "avg_byte_entropy": float(np.mean([byte_entropy(record) for record in all_records])),
        "corpus_byte_entropy": byte_entropy(joined),
    }


def make_report(
    report_dir: Path,
    manifest: dict[str, Any],
    stats: dict[str, Any],
    examples: dict[str, list[str]],
) -> None:
    ensure_dir(report_dir)
    lines = [
        "# Contrastive Mini Dataset",
        "",
        f"- Total size: {manifest['dataset_size_bytes'] / (1024 * 1024):.2f} MiB",
        f"- Seed: {manifest['seed']}",
        f"- Train ratio: {manifest['train_ratio']}",
        "",
        "## Domains",
        "",
    ]
    for domain in manifest["domains"]:
        domain_stats = next(item for item in stats["domains"] if item["domain"] == domain["domain"])
        lines.extend(
            [
                f"### {domain['display_name']}",
                "",
                f"- Source: `{domain['source']['repo_id']}`",
                f"- Size: {domain['size_bytes_total'] / (1024 * 1024):.2f} MiB",
                f"- Records: {domain['records_total']}",
                f"- Avg byte entropy: {domain_stats['avg_byte_entropy']:.3f}",
                "",
                "Sample preview:",
                "```text",
                examples[domain["domain"]][0] if examples[domain["domain"]] else "<empty>",
                "```",
                "",
            ]
        )
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    output_dir = Path(config["output_dir"])
    report_dir = Path(config["report_dir"])
    cache_dir = Path(config["cache_dir"])
    interim_dir = Path(config["interim_dir"])
    raw_sample_dir = Path(config["raw_sample_dir"])

    for path in (output_dir, report_dir, cache_dir, interim_dir, raw_sample_dir):
        ensure_dir(path)

    sentinel = output_dir / "manifest.json"
    if sentinel.exists() and not args.force:
        raise FileExistsError(
            f"{sentinel} already exists. Re-run with --force to overwrite the dataset outputs."
        )

    target_domain_size_bytes = int(config["target_domain_size_mb"] * 1024 * 1024)
    separator = config["normalization"]["sample_separator"]
    seed = int(config["seed"])
    domain_results: list[DomainResult] = []

    for offset, (domain_name, source_cfg) in enumerate(config["sources"].items()):
        result = build_domain_records(
            domain_name=domain_name,
            source_cfg=source_cfg,
            normalization_cfg=config["normalization"],
            cache_dir=cache_dir,
            interim_dir=interim_dir,
            seed=seed + offset,
            target_size_bytes=target_domain_size_bytes,
            shuffle_buffer_size=int(config["shuffle_buffer_size"]),
            separator=separator,
        )
        domain_results.append(result)

    manifest_domains: list[dict[str, Any]] = []
    stats_domains: list[dict[str, Any]] = []
    examples: dict[str, list[str]] = {}
    total_size = 0

    for offset, result in enumerate(domain_results):
        train_records, val_records = split_records(result.records, float(config["train_ratio"]), seed + offset)
        train_path = output_dir / f"{result.domain_name}_train.txt"
        val_path = output_dir / f"{result.domain_name}_val.txt"
        train_bytes = write_text_file(train_path, train_records, separator)
        val_bytes = write_text_file(val_path, val_records, separator)
        total_size += train_bytes + val_bytes

        stats_item = compute_domain_stats(
            domain_name=result.domain_name,
            display_name=result.display_name,
            train_records=train_records,
            val_records=val_records,
            separator=separator,
        )
        stats_domains.append(stats_item)
        examples[result.domain_name] = result.records[:3]

        manifest_domains.append(
            {
                "domain": result.domain_name,
                "display_name": result.display_name,
                "records_total": len(result.records),
                "records_train": len(train_records),
                "records_val": len(val_records),
                "size_bytes_train": train_bytes,
                "size_bytes_val": val_bytes,
                "size_bytes_total": train_bytes + val_bytes,
                "duplicates_dropped": result.duplicates_dropped,
                "filtered_short": result.filtered_short,
                "filtered_long": result.filtered_long,
                "filtered_empty": result.filtered_empty,
                "filtered_language": result.filtered_language,
                "source": result.source_info,
                "files": {
                    "train": str(train_path),
                    "val": str(val_path),
                },
            }
        )

        preview_path = raw_sample_dir / f"{result.domain_name}_preview.txt"
        preview_payload = f"\n{separator}\n".join(result.records[:5])
        preview_path.write_text(preview_payload, encoding="utf-8")

    manifest = {
        "dataset_name": "contrastive_mini",
        "seed": seed,
        "train_ratio": float(config["train_ratio"]),
        "target_total_size_mb": config["target_total_size_mb"],
        "target_domain_size_mb": config["target_domain_size_mb"],
        "dataset_size_bytes": total_size,
        "sample_separator": separator,
        "domains": manifest_domains,
    }
    stats = {
        "dataset_name": "contrastive_mini",
        "dataset_size_bytes": total_size,
        "domains": stats_domains,
    }

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    with (output_dir / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    make_report(report_dir=report_dir, manifest=manifest, stats=stats, examples=examples)
    print(json.dumps({"output_dir": str(output_dir), "dataset_size_bytes": total_size}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

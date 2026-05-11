#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPORT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPORT_ROOT / "presentation_assets"

PAIRED_V18 = REPO_ROOT / "reports/training/generated/hnet_entropy_v18_residual_compute/checkpoint_pair_eval_step_019000.json"
V12_JSON = REPO_ROOT / "reports/training/generated/hnet_entropy_v12/checkpoint_pair_eval.json"
V16_JSON = REPO_ROOT / "reports/training/generated/hnet_entropy_v16_from_original/checkpoint_pair_eval_step_015000.json"

FIGURES = REPORT_ROOT / "figures"

BG = "#fbfbfd"
INK = "#17202a"
MUTED = "#5f6b7a"
BLUE = "#2563eb"
TEAL = "#0f9f8f"
RED = "#dc2626"
ORANGE = "#f59e0b"
GREEN = "#16a34a"
PURPLE = "#7c3aed"
GRAY = "#e5e7eb"


def setup_ax(title: str):
    fig, ax = plt.subplots(figsize=(13.333, 7.5), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.7, 8.35, title, fontsize=27, fontweight="bold", color=INK, va="top")
    return fig, ax


def save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, bbox_inches="tight", facecolor=fig.get_facecolor(), pad_inches=0.15)
    plt.close(fig)


def box(ax, xy, wh, text, fc="white", ec=GRAY, color=INK, fs=17, weight="bold"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.14",
        linewidth=1.5,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight=weight)
    return patch


def arrow(ax, start, end, color=MUTED, lw=2.2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=lw, color=color))


def add_note(ax, x, y, text, color=MUTED, fs=13, ha="center"):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va="top", linespacing=1.25)


def slide_01_overview():
    fig, ax = setup_ax("Общая идея")
    box(ax, (0.8, 4.8), (2.4, 1.25), "Байты\nвхода", fc="#eff6ff", ec="#93c5fd", color=BLUE)
    box(ax, (4.1, 4.8), (2.8, 1.25), "Pretrained\nH-Net", fc="#f8fafc", ec="#cbd5e1")
    box(ax, (7.8, 6.0), (2.8, 1.1), "Entropy\nHead", fc="#ecfdf5", ec="#86efac", color=GREEN)
    box(ax, (7.8, 3.75), (2.8, 1.1), "target N", fc="#fefce8", ec="#fde68a", color=ORANGE)
    box(ax, (11.4, 4.8), (3.1, 1.25), "Residual\ncompute", fc="#f5f3ff", ec="#c4b5fd", color=PURPLE)
    box(ax, (14.9, 4.8), (0.8, 1.25), "logits", fc="#f8fafc", ec="#cbd5e1", fs=13)
    arrow(ax, (3.2, 5.43), (4.1, 5.43))
    arrow(ax, (6.9, 5.43), (11.4, 5.43))
    arrow(ax, (9.2, 6.0), (9.2, 4.85), color=ORANGE)
    arrow(ax, (10.6, 4.3), (11.4, 5.1), color=PURPLE)
    arrow(ax, (14.5, 5.43), (14.9, 5.43))
    add_note(ax, 8.8, 2.5, "N управляет силой дополнительной коррекции:\nменьше N -> больше compute, больше N -> ближе к baseline", fs=16)
    save(fig, "slide_01_overview.png")


def slide_02_domains():
    fig, ax = setup_ax("Почему нужен адаптивный compute")
    domains = [
        ("TinyStories", "обычный текст", "25.00 MiB", 4.325, "#dbeafe", BLUE),
        ("Python code", "синтаксис и структура", "24.99 MiB", 4.695, "#dcfce7", GREEN),
        ("LaTeX math", "плотные формулы", "25.00 MiB", 3.879, "#fef3c7", ORANGE),
    ]
    xs = [1.0, 6.0, 11.0]
    for x, (name, desc, size, ent, fc, color) in zip(xs, domains):
        box(ax, (x, 4.5), (4.0, 2.25), name, fc=fc, ec=color, color=color, fs=21)
        ax.text(x + 2.0, 5.15, desc, ha="center", va="center", fontsize=15, color=INK)
        ax.text(x + 2.0, 4.75, size, ha="center", va="center", fontsize=15, color=MUTED)
        ax.text(x + 2.0, 3.65, f"byte entropy: {ent:.3f}", ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
        ax.bar(x + 0.6, 2.05, 2.8, 0.27 + ent / 6.0, color=color, alpha=0.8)
    add_note(ax, 8.0, 1.1, "Разные домены имеют разную плотность информации,\nпоэтому одинаковая политика сжатия может быть неоптимальной.", fs=16)
    save(fig, "slide_02_domains.png")


def slide_03_hnet_schematic():
    fig, ax = setup_ax("Упрощенная схема H-Net")
    labels = [
        ("Bytes", "#eff6ff", BLUE),
        ("Router\nboundaries", "#fef3c7", ORANGE),
        ("Chunking\ncompression", "#ecfdf5", GREEN),
        ("Compressed\nprocessing", "#f8fafc", INK),
        ("Dechunking /\nsmoothing", "#f5f3ff", PURPLE),
        ("Byte-level\nlogits", "#eff6ff", BLUE),
    ]
    x = 0.5
    centers = []
    for text, fc, color in labels:
        box(ax, (x, 4.7), (2.2, 1.25), text, fc=fc, ec=color, color=color if color != INK else INK, fs=14)
        centers.append((x + 2.2, 5.33))
        x += 2.55
    for i in range(len(centers) - 1):
        arrow(ax, centers[i], (centers[i][0] + 0.35, centers[i][1]))
    add_note(ax, 8.0, 3.2, "Router и downstream-слои обучаются совместно.\nПоэтому post-hoc изменение boundary policy может ломать co-adaptation.", fs=16)
    save(fig, "slide_03_hnet_schematic.png")


def slide_04_hypothesis():
    fig, ax = setup_ax("Гипотеза: локальный N как сигнал сложности")
    box(ax, (1.1, 5.2), (3.4, 1.2), "Локальные признаки\nhidden/logits", fc="#eff6ff", ec="#93c5fd", color=BLUE, fs=16)
    box(ax, (6.1, 5.2), (3.0, 1.2), "Entropy Head", fc="#ecfdf5", ec="#86efac", color=GREEN, fs=18)
    box(ax, (10.7, 5.2), (3.4, 1.2), "target N", fc="#fef3c7", ec="#f59e0b", color=ORANGE, fs=21)
    arrow(ax, (4.5, 5.8), (6.1, 5.8))
    arrow(ax, (9.1, 5.8), (10.7, 5.8), color=ORANGE)
    box(ax, (1.7, 2.5), (5.2, 1.35), "Маленький N\nсложный участок -> больше compute", fc="#fff7ed", ec=ORANGE, color=ORANGE, fs=16)
    box(ax, (9.0, 2.5), (5.2, 1.35), "Большой N\nпростой участок -> ближе к baseline", fc="#f8fafc", ec="#cbd5e1", color=INK, fs=16)
    arrow(ax, (12.4, 5.2), (4.3, 3.85), color=ORANGE)
    arrow(ax, (12.4, 5.2), (11.6, 3.85), color=MUTED)
    save(fig, "slide_04_hypothesis.png")


def slide_05_setup():
    fig, ax = setup_ax("Экспериментальная постановка")
    left_rows = [
        ("Model", "cartesia-ai/hnet_1stage_L"),
        ("Sequence length", "256 bytes"),
        ("Microbatch", "1"),
        ("Grad accumulation", "8"),
        ("Baseline", "та же H-Net без Entropy Head"),
    ]
    y = 6.7
    for label, value in left_rows:
        box(ax, (0.9, y - 0.38), (5.9, 0.62), "", fc="white", ec="#e2e8f0", fs=1)
        ax.text(1.2, y - 0.08, label, fontsize=14, fontweight="bold", color=BLUE, va="center")
        ax.text(3.85, y - 0.08, value, fontsize=14, color=INK, va="center")
        y -= 0.82

    domains = [
        ("TinyStories", "25.00 MiB", "4.325"),
        ("Python code", "24.99 MiB", "4.695"),
        ("LaTeX math", "25.00 MiB", "3.879"),
    ]
    ax.text(8.0, 6.95, "Данные: 74.99 MiB, 3 домена", fontsize=17, fontweight="bold", color=INK)
    ax.text(8.0, 6.3, "Domain", fontsize=14, fontweight="bold", color=MUTED)
    ax.text(11.0, 6.3, "Size", fontsize=14, fontweight="bold", color=MUTED)
    ax.text(13.0, 6.3, "Entropy", fontsize=14, fontweight="bold", color=MUTED)
    y = 5.75
    for i, (domain, size, entropy) in enumerate(domains):
        fc = "white" if i % 2 == 0 else "#f8fafc"
        box(ax, (7.7, y - 0.36), (7.2, 0.66), "", fc=fc, ec="#e2e8f0", fs=1)
        ax.text(8.0, y - 0.05, domain, fontsize=14, fontweight="bold", color=INK, va="center")
        ax.text(11.0, y - 0.05, size, fontsize=14, color=INK, va="center")
        ax.text(13.0, y - 0.05, entropy, fontsize=14, color=INK, va="center")
        y -= 0.82
    add_note(ax, 8.0, 1.2, "Сравнение честное: baseline и v18 обучаются на одном корпусе,\nа финальная проверка делается paired eval на matched checkpoints.", fs=16)
    save(fig, "slide_05_experimental_setup.png")


def slide_06_attempts():
    fig, ax = setup_ax("Что пробовали для прямого chunking control")
    rows = [
        ("v9", "budgeted boundary mask", "routing менялся, loss хуже"),
        ("v10-v11", "baseline-anchored / add-only", "влияние есть, выигрыша нет"),
        ("v12-v13", "soft boundary / selected prob", "почти baseline или хуже"),
        ("v14-v16", "native ratio loss / input adapter", "paper-faithful, но не помогло"),
        ("v17", "add-only boundary insertion", "routing менялся, стабильного gain нет"),
    ]
    y0 = 6.6
    ax.text(1.0, y0 + 0.45, "Версия", fontsize=15, fontweight="bold", color=INK)
    ax.text(3.1, y0 + 0.45, "Механизм", fontsize=15, fontweight="bold", color=INK)
    ax.text(9.3, y0 + 0.45, "Итог", fontsize=15, fontweight="bold", color=INK)
    for i, (ver, mech, outcome) in enumerate(rows):
        y = y0 - i * 0.95
        fc = "white" if i % 2 == 0 else "#f8fafc"
        box(ax, (0.75, y - 0.33), (14.5, 0.72), "", fc=fc, ec="#e2e8f0", fs=1)
        ax.text(1.1, y, ver, fontsize=15, fontweight="bold", color=BLUE, va="center")
        ax.text(3.1, y, mech, fontsize=15, color=INK, va="center")
        ax.text(9.3, y, outcome, fontsize=15, color=MUTED, va="center")
    add_note(ax, 8.0, 1.2, "Главный паттерн: слабое вмешательство не влияет на loss,\nсильное вмешательство ломает pretrained routing policy.", fs=16)
    save(fig, "slide_06_chunking_attempts.png")


def load_overall(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["summary"]["overall"]


def slide_07_negative():
    fig, ax = setup_ax("Paired eval: прямое routing-вмешательство проиграло")
    items = [
        ("v12 soft routing", load_overall(V12_JSON), RED),
        ("v16 router-input adapter", load_overall(V16_JSON), RED),
    ]
    names = [x[0] for x in items]
    means = [x[1]["mean_loss_diff_candidate_minus_baseline"] for x in items]
    lows = [x[1]["bootstrap_95ci_loss_diff"][0] for x in items]
    highs = [x[1]["bootstrap_95ci_loss_diff"][1] for x in items]
    bx = fig.add_axes([0.13, 0.24, 0.78, 0.42], facecolor=BG)
    y = np.arange(len(names))
    bx.barh(y, means, color=RED, alpha=0.82)
    bx.errorbar(means, y, xerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)], fmt="none", ecolor=INK, capsize=5)
    bx.axvline(0, color=INK, linewidth=1)
    bx.set_yticks(y, names, fontsize=13)
    bx.set_xlabel("candidate loss - baseline loss (меньше лучше)", fontsize=13)
    bx.grid(axis="x", alpha=0.25)
    bx.invert_yaxis()
    for yi, m in zip(y, means):
        bx.text(m + 0.001, yi, f"{m:+.5f}", va="center", fontsize=13, color=INK)
    add_note(ax, 8.0, 1.0, "Оба confidence intervals полностью справа от нуля:\nbaseline статистически лучше.", fs=16)
    save(fig, "slide_07_negative_paired_eval.png")


def slide_08_v18():
    fig, ax = setup_ax("v18: N управляет residual compute")
    box(ax, (0.9, 5.1), (3.0, 1.1), "H-Net\nbaseline logits z", fc="#eff6ff", ec=BLUE, color=BLUE, fs=16)
    box(ax, (0.9, 2.9), (3.0, 1.1), "Hidden states", fc="#f8fafc", ec="#cbd5e1", fs=16)
    box(ax, (5.0, 2.9), (2.8, 1.1), "Adapter MLP\nDelta z", fc="#f5f3ff", ec=PURPLE, color=PURPLE, fs=16)
    box(ax, (5.0, 5.1), (2.8, 1.1), "Entropy Head\nN", fc="#ecfdf5", ec=GREEN, color=GREEN, fs=16)
    box(ax, (8.8, 4.0), (2.3, 1.15), "gate(N)", fc="#fef3c7", ec=ORANGE, color=ORANGE, fs=18)
    box(ax, (12.1, 4.2), (3.0, 1.4), "final logits\nz + gate(N) Delta z", fc="#fff7ed", ec=ORANGE, color=INK, fs=16)
    arrow(ax, (3.9, 3.45), (5.0, 3.45), color=PURPLE)
    arrow(ax, (3.9, 5.65), (5.0, 5.65), color=GREEN)
    arrow(ax, (7.8, 5.65), (8.8, 4.7), color=ORANGE)
    arrow(ax, (7.8, 3.45), (8.8, 4.35), color=PURPLE)
    arrow(ax, (11.1, 4.58), (12.1, 4.9), color=ORANGE)
    arrow(ax, (3.9, 5.65), (12.1, 5.25), color=BLUE)
    add_note(ax, 8.0, 1.25, "Маленький N -> gate выше -> коррекция сильнее.\nБольшой N -> gate ниже -> поведение ближе к baseline.", fs=16)
    save(fig, "slide_08_v18_residual_compute.png")


def slide_09_pivot():
    fig, ax = setup_ax("Что изменилось относительно исходной идеи")
    box(ax, (1.0, 4.6), (5.8, 2.0), "Strict dynamic chunking\n\nN -> router / boundaries\n\nРезультат: нестабильно", fc="#fef2f2", ec=RED, color=RED, fs=17)
    box(ax, (9.2, 4.6), (5.8, 2.0), "Adaptive residual compute\n\nN -> gate для Delta logits\n\nРезультат: улучшение", fc="#ecfdf5", ec=GREEN, color=GREEN, fs=17)
    arrow(ax, (6.9, 5.6), (9.1, 5.6), color=MUTED, lw=2.8)
    add_note(ax, 8.0, 3.1, "Строгая chunking-гипотеза не подтвердилась,\nно более широкая идея entropy-conditioned compute сработала.", fs=17)
    save(fig, "slide_09_pivot_comparison.png")


def slide_12_paired_overall():
    data = json.loads(PAIRED_V18.read_text(encoding="utf-8"))["summary"]
    fig, ax = setup_ax("Главный результат: paired eval на 19k")
    vals = [data["baseline_loss"], data["candidate_loss"]]
    bx = fig.add_axes([0.12, 0.23, 0.42, 0.48], facecolor=BG)
    bars = bx.bar(["Baseline", "v18"], vals, color=[MUTED, GREEN], alpha=0.9, width=0.55)
    bx.set_ylabel("Loss", fontsize=13)
    bx.set_ylim(0.90, 0.97)
    bx.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, vals):
        bx.text(bar.get_x() + bar.get_width() / 2, val + 0.002, f"{val:.5f}", ha="center", fontsize=13)
    overall = data["overall"]
    low, high = overall["bootstrap_95ci_loss_diff"]
    box(ax, (8.3, 5.8), (5.8, 0.75), f"loss diff: {overall['mean_loss_diff_candidate_minus_baseline']:+.5f}", fc="#ecfdf5", ec=GREEN, color=GREEN, fs=18)
    box(ax, (8.3, 4.75), (5.8, 0.75), f"BPB diff: {data['candidate_bpb'] - data['baseline_bpb']:+.5f}", fc="#ecfdf5", ec=GREEN, color=GREEN, fs=18)
    box(ax, (8.3, 3.7), (5.8, 0.75), f"95% CI: [{low:+.5f}, {high:+.5f}]", fc="#eff6ff", ec=BLUE, color=BLUE, fs=17)
    box(ax, (8.3, 2.65), (5.8, 0.75), "v18 лучше на 562 / 600 batches", fc="#fef3c7", ec=ORANGE, color=ORANGE, fs=17)
    save(fig, "slide_12_paired_eval_overall.png")


def slide_13_paired_domains():
    data = json.loads(PAIRED_V18.read_text(encoding="utf-8"))["summary"]["domains"]
    labels = ["LaTeX math", "Natural language", "Python code"]
    keys = ["latex_math", "natural_language", "python_code"]
    means = [data[k]["diff"]["mean_loss_diff_candidate_minus_baseline"] for k in keys]
    lows = [data[k]["diff"]["bootstrap_95ci_loss_diff"][0] for k in keys]
    highs = [data[k]["diff"]["bootstrap_95ci_loss_diff"][1] for k in keys]
    wins = [data[k]["diff"]["candidate_lower_fraction"] for k in keys]
    fig, ax = setup_ax("Paired eval по доменам")
    bx = fig.add_axes([0.16, 0.25, 0.68, 0.48], facecolor=BG)
    y = np.arange(len(labels))
    bx.barh(y, means, color=[ORANGE, BLUE, GREEN], alpha=0.82)
    bx.errorbar(means, y, xerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)], fmt="none", ecolor=INK, capsize=5)
    bx.axvline(0, color=INK, linewidth=1)
    bx.set_yticks(y, labels, fontsize=13)
    bx.set_xlabel("candidate loss - baseline loss (меньше лучше)", fontsize=13)
    bx.grid(axis="x", alpha=0.25)
    bx.invert_yaxis()
    for yi, m, w in zip(y, means, wins):
        bx.text(m - 0.001, yi, f"{m:+.5f}, win={w:.3f}", ha="right", va="center", fontsize=12, color=INK)
    add_note(ax, 8.0, 1.0, "Все confidence intervals полностью ниже нуля.", fs=16)
    save(fig, "slide_13_paired_eval_domains.png")


def slide_15_takeaways():
    fig, ax = setup_ax("Основные выводы")
    cards = [
        ("1", "Post-hoc chunking control\nне дал надежного gain", RED),
        ("2", "Predicted N оказался\nсодержательным сигналом", BLUE),
        ("3", "Residual compute дал\nстатистически подтвержденный gain", GREEN),
    ]
    xs = [0.9, 5.9, 10.9]
    for x, (num, text, color) in zip(xs, cards):
        box(ax, (x, 4.0), (4.1, 2.05), text, fc="white", ec=color, color=INK, fs=16)
        ax.text(x + 0.35, 5.65, num, fontsize=26, fontweight="bold", color=color, va="center")
    add_note(ax, 8.0, 2.25, "Финальная формулировка: entropy-conditioned adaptive compute работает,\nно это не доказательство успешного post-hoc dynamic chunking.", fs=17)
    save(fig, "slide_15_takeaways.png")


def slide_16_limitations():
    fig, ax = setup_ax("Ограничения результата")
    rows = [
        ("Не pure dynamic chunking", "v18 не меняет boundaries напрямую"),
        ("Один масштаб модели", "проверен hnet_1stage_L"),
        ("Один режим данных", "3-доменный корпус, sequence length 256"),
        ("Что нужно для strict chunking", "joint training / distillation / router regularization"),
    ]
    y = 6.55
    for i, (title, desc) in enumerate(rows):
        color = [RED, BLUE, ORANGE, PURPLE][i]
        box(ax, (1.0, y - 0.45), (14.0, 0.85), "", fc="white", ec=color, fs=1)
        ax.text(1.45, y, title, fontsize=16, fontweight="bold", color=color, va="center")
        ax.text(7.0, y, desc, fontsize=16, color=INK, va="center")
        y -= 1.25
    save(fig, "slide_16_limitations.png")


def slide_17_conclusion():
    fig, ax = setup_ax("Финальный вывод")
    box(ax, (0.9, 5.4), (4.4, 1.4), "Strict chunking\nне подтвердился", fc="#fef2f2", ec=RED, color=RED, fs=18)
    box(ax, (5.8, 5.4), (4.4, 1.4), "Predicted N\nполезен", fc="#eff6ff", ec=BLUE, color=BLUE, fs=18)
    box(ax, (10.7, 5.4), (4.4, 1.4), "Adaptive compute\nулучшил baseline", fc="#ecfdf5", ec=GREEN, color=GREEN, fs=18)
    arrow(ax, (5.3, 6.1), (5.8, 6.1), color=MUTED)
    arrow(ax, (10.2, 6.1), (10.7, 6.1), color=MUTED)
    box(ax, (2.2, 2.7), (11.6, 1.35), "v18 paired eval: loss -0.01179, BPB -0.01701,\nbootstrap CI полностью ниже нуля", fc="#fef3c7", ec=ORANGE, color=INK, fs=19)
    save(fig, "slide_17_conclusion.png")


def copy_existing():
    mapping = {
        "v18_val_loss_bpb.png": "slide_10_v18_val_loss_bpb.png",
        "v18_domain_losses.png": "slide_11_v18_domain_losses.png",
        "v18_compute_diagnostics.png": "slide_14_compute_diagnostics.png",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in mapping.items():
        shutil.copy2(FIGURES / src_name, OUT_DIR / dst_name)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slide_01_overview()
    slide_02_domains()
    slide_03_hnet_schematic()
    slide_04_hypothesis()
    slide_05_setup()
    slide_06_attempts()
    slide_07_negative()
    slide_08_v18()
    slide_09_pivot()
    slide_12_paired_overall()
    slide_13_paired_domains()
    slide_15_takeaways()
    slide_16_limitations()
    slide_17_conclusion()
    copy_existing()
    print(f"Wrote presentation assets to {OUT_DIR}")


if __name__ == "__main__":
    main()

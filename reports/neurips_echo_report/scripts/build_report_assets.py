#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REPORT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
TABLE_DIR = REPORT_ROOT / "tables"
FIGURE_DIR = REPORT_ROOT / "figures"

V18_ARCHIVE = REPO_ROOT / "reports/training/generated/hnet_entropy_v18_saved_logs_20260511_120105"
V18_CSV = V18_ARCHIVE / "v18_original_0_15k_scalars.csv"
BASELINE_CSV = V18_ARCHIVE / "baseline_scalars.csv"
SUMMARY_JSON = V18_ARCHIVE / "summary.json"
V12_JSON = REPO_ROOT / "reports/training/generated/hnet_entropy_v12/checkpoint_pair_eval.json"
V16_JSON = REPO_ROOT / "reports/training/generated/hnet_entropy_v16_from_original/checkpoint_pair_eval_step_015000.json"
V18_PAIRED_JSON = (
    REPO_ROOT
    / "reports/training/generated/hnet_entropy_v18_residual_compute/checkpoint_pair_eval_step_019000.json"
)


DOMAIN_LABELS = {
    "latex_math": "LaTeX math",
    "natural_language": "Natural language",
    "python_code": "Python code",
}


def escape_latex(value: object) -> str:
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def load_scalars(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.sort_values(["tag", "step"]).reset_index(drop=True)


def series(df: pd.DataFrame, tag: str, max_step: int | None = None) -> pd.DataFrame:
    out = df[df["tag"] == tag][["step", "value"]].copy()
    if max_step is not None:
        out = out[out["step"] <= max_step]
    return out.sort_values("step")


def value_at(df: pd.DataFrame, tag: str, step: int) -> float:
    rows = series(df, tag)
    rows = rows[rows["step"] <= step]
    if rows.empty:
        raise KeyError(f"No scalar for {tag} at or before step {step}")
    return float(rows.iloc[-1]["value"])


def write_table(name: str, body: str) -> None:
    (TABLE_DIR / name).write_text(body.strip() + "\n", encoding="utf-8")


def plot_v18_val_loss_bpb(v18: pd.DataFrame, baseline: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), constrained_layout=True)
    for ax, tag, ylabel in [
        (axes[0], "val/loss", "Validation loss"),
        (axes[1], "val/bpb", "Validation BPB"),
    ]:
        b = series(baseline, tag, max_step=15000)
        v = series(v18, tag, max_step=15000)
        ax.plot(b["step"], b["value"], label="Baseline H-Net", linewidth=1.7)
        ax.plot(v["step"], v["value"], label="ECHO v18", linewidth=1.7)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(FIGURE_DIR / "v18_val_loss_bpb.pdf")
    fig.savefig(FIGURE_DIR / "v18_val_loss_bpb.png", dpi=180)
    plt.close(fig)


def plot_domain_losses(v18: pd.DataFrame, baseline: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True, sharex=True)
    for ax, domain in zip(axes, DOMAIN_LABELS):
        tag = f"val_loss/{domain}"
        b = series(baseline, tag, max_step=15000)
        v = series(v18, tag, max_step=15000)
        ax.plot(b["step"], b["value"], label="Baseline", linewidth=1.5)
        ax.plot(v["step"], v["value"], label="ECHO v18", linewidth=1.5)
        ax.set_title(DOMAIN_LABELS[domain])
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation loss")
    axes[0].legend(frameon=False)
    fig.savefig(FIGURE_DIR / "v18_domain_losses.pdf")
    fig.savefig(FIGURE_DIR / "v18_domain_losses.png", dpi=180)
    plt.close(fig)


def plot_compute_diagnostics(v18: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6), constrained_layout=True)
    plots = [
        ("entropy_compute/target_n_mean", r"Mean predicted $N$"),
        ("entropy_compute/target_n_std", r"Std. of predicted $N$"),
        ("entropy_compute/residual_gate_mean", "Mean residual gate"),
        ("entropy_compute/residual_applied_rms_ratio", "Applied RMS / logits RMS"),
    ]
    for ax, (tag, title) in zip(axes.reshape(-1), plots):
        data = series(v18, tag, max_step=15000)
        ax.plot(data["step"], data["value"], linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
    fig.savefig(FIGURE_DIR / "v18_compute_diagnostics.pdf")
    fig.savefig(FIGURE_DIR / "v18_compute_diagnostics.png", dpi=180)
    plt.close(fig)


def write_dataset_table() -> None:
    rows = [
        ("TinyStories", r"\texttt{roneneldan/TinyStories}", "25.00 MiB", "28,910", "4.325"),
        ("Python code", r"\texttt{codeparrot/codeparrot-clean}", "24.99 MiB", "4,855", "4.695"),
        ("LaTeX math", r"\texttt{ddrg/math\_formulas}", "25.00 MiB", "340,937", "3.879"),
    ]
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Domain & Source & Size & Records & Avg. byte entropy \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(f"{row[0]} & {row[1]} & {row[2]} & {row[3]} & {row[4]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("dataset_summary.tex", "\n".join(lines))


def write_main_results_table(v18: pd.DataFrame, baseline: pd.DataFrame, summary: dict) -> None:
    domains = [
        ("Overall", "val/loss", "val/bpb", summary["val/loss"]["last_diff"], summary["val/bpb"]["last_diff"]),
        ("LaTeX math", "val_loss/latex_math", "val_bpb/latex_math", summary["val_loss/latex_math"]["last_diff"], None),
        (
            "Natural language",
            "val_loss/natural_language",
            "val_bpb/natural_language",
            summary["val_loss/natural_language"]["last_diff"],
            None,
        ),
        ("Python code", "val_loss/python_code", "val_bpb/python_code", summary["val_loss/python_code"]["last_diff"], None),
    ]
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Split & Base loss & v18 loss & $\Delta$ loss & Base BPB & v18 BPB & $\Delta$ BPB \\",
        r"\midrule",
    ]
    for label, loss_tag, bpb_tag, loss_diff, bpb_diff in domains:
        base_loss = value_at(baseline, loss_tag, 15000)
        v18_loss = value_at(v18, loss_tag, 15000)
        base_bpb = value_at(baseline, bpb_tag, 15000)
        v18_bpb = value_at(v18, bpb_tag, 15000)
        bpb_delta = v18_bpb - base_bpb if bpb_diff is None else bpb_diff
        lines.append(
            f"{label} & {base_loss:.4f} & {v18_loss:.4f} & {loss_diff:+.4f} & "
            f"{base_bpb:.4f} & {v18_bpb:.4f} & {bpb_delta:+.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("main_results_15k.tex", "\n".join(lines))


def write_chunking_attempts_table() -> None:
    rows = [
        ("v9", "Budgeted boundary-mask routing", "Strong routing effect; over-compressed and degraded loss."),
        ("v10--v11", "Baseline-anchored/add-only routing with loss guidance", "Real route changes, but no reliable quality gain."),
        ("v12--v13", "Soft boundary and selected-confidence intervention", "Too close to baseline; paired eval favored baseline."),
        ("v14--v16", "Native ratio loss and router-input adapter", "More paper-faithful, but either baseline-like or worse."),
        ("v17", "Add-only boundary insertion", "Changed routing and reduced effective N, but did not improve overall loss."),
    ]
    lines = [
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Variant & Mechanism & Outcome \\",
        r"\midrule",
    ]
    for variant, mechanism, outcome in rows:
        lines.append(f"{variant} & {escape_latex(mechanism)} & {escape_latex(outcome)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("chunking_attempts.tex", "\n".join(lines))


def write_paired_negative_table() -> None:
    rows = []
    for label, path in [("v12 soft routing", V12_JSON), ("v16 router-input adapter", V16_JSON)]:
        data = json.loads(path.read_text(encoding="utf-8"))
        overall = data["summary"]["overall"]
        rows.append(
            (
                label,
                overall["mean_loss_diff_candidate_minus_baseline"],
                overall["bootstrap_95ci_loss_diff"][0],
                overall["bootstrap_95ci_loss_diff"][1],
                overall["candidate_lower_fraction"],
                overall["verdict"],
            )
        )
    lines = [
        r"\begin{tabular}{lrrrrl}",
        r"\toprule",
        r"Candidate & Mean $\Delta$ loss & CI low & CI high & Win frac. & Verdict \\",
        r"\midrule",
    ]
    for label, mean, low, high, win, verdict in rows:
        lines.append(f"{escape_latex(label)} & {mean:+.5f} & {low:+.5f} & {high:+.5f} & {win:.3f} & {escape_latex(verdict)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("paired_negative_results.tex", "\n".join(lines))


def write_paired_v18_table() -> None:
    data = json.loads(V18_PAIRED_JSON.read_text(encoding="utf-8"))
    summary = data["summary"]
    rows = [
        (
            "Overall",
            summary["overall"],
            summary["baseline_loss"],
            summary["candidate_loss"],
            summary["baseline_bpb"],
            summary["candidate_bpb"],
        )
    ]
    for domain, domain_data in summary["domains"].items():
        rows.append(
            (
                DOMAIN_LABELS[domain],
                domain_data["diff"],
                domain_data["baseline_loss"],
                domain_data["candidate_loss"],
                domain_data["baseline_bpb"],
                domain_data["candidate_bpb"],
            )
        )

    lines = [
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Split & Base loss & v18 loss & $\Delta$ loss & 95\% CI & $\Delta$ BPB & Win frac. \\",
        r"\midrule",
    ]
    for label, diff, base_loss, v18_loss, base_bpb, v18_bpb in rows:
        low, high = diff["bootstrap_95ci_loss_diff"]
        lines.append(
            f"{escape_latex(label)} & {base_loss:.4f} & {v18_loss:.4f} & "
            f"{diff['mean_loss_diff_candidate_minus_baseline']:+.5f} & "
            f"[{low:+.5f}, {high:+.5f}] & "
            f"{(v18_bpb - base_bpb):+.5f} & {diff['candidate_lower_fraction']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("paired_v18_step_019000.tex", "\n".join(lines))


def write_compute_diagnostics_table(v18: pd.DataFrame) -> None:
    metrics = [
        ("Residual strength", "entropy_compute/residual_compute_strength"),
        ("Residual gate mean", "entropy_compute/residual_gate_mean"),
        ("Predicted N mean", "entropy_compute/target_n_mean"),
        ("Predicted N std.", "entropy_compute/target_n_std"),
        ("Applied RMS ratio", "entropy_compute/residual_applied_rms_ratio"),
    ]
    lines = [r"\begin{tabular}{lr}", r"\toprule", r"Diagnostic & Step 15k value \\", r"\midrule"]
    for label, tag in metrics:
        lines.append(f"{label} & {value_at(v18, tag, 15000):.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("compute_diagnostics.tex", "\n".join(lines))


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    v18 = load_scalars(V18_CSV)
    baseline = load_scalars(BASELINE_CSV)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    plot_v18_val_loss_bpb(v18, baseline)
    plot_domain_losses(v18, baseline)
    plot_compute_diagnostics(v18)

    write_dataset_table()
    write_main_results_table(v18, baseline, summary)
    write_compute_diagnostics_table(v18)
    write_chunking_attempts_table()
    write_paired_negative_table()
    write_paired_v18_table()
    print(f"Wrote report assets to {REPORT_ROOT}")


if __name__ == "__main__":
    main()

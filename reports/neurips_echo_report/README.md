# ECHO NeurIPS-Style Report

This directory is self-contained for Overleaf.

## Build Locally

```bash
python3 scripts/build_report_assets.py
latexmk -pdf main.tex
```

If `latexmk` is unavailable:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Upload to Overleaf

Upload the full `reports/neurips_echo_report/` directory, including:

- `main.tex`
- `references.bib`
- `neurips_2026.sty`
- `checklist.tex`
- `figures/`
- `tables/`
- `scripts/`

## Data Sources

Training-curve figures use the archived v18 run through 15k steps:

```text
reports/training/generated/hnet_entropy_v18_saved_logs_20260511_120105
```

The main statistical result uses the clean paired checkpoint evaluation at step 19k:

```text
reports/training/generated/hnet_entropy_v18_residual_compute/checkpoint_pair_eval_step_019000.json
```

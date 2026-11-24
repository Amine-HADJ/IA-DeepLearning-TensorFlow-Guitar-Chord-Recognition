"""Plot the README figures of the decoder experiments from their W&B runs.

The tables are downloaded from the W&B runs (not recomputed), checked against
the local CSV exports when they exist, then plotted with matplotlib. No model is
trained or evaluated. Run from the repository root after ``wandb login``:

    python scripts/make_decoder_figures.py
"""

import json
import os
from pathlib import Path
import tempfile

# Downloaded W&B tables go to a temporary folder, not into the repository.
os.environ.setdefault("WANDB_ARTIFACT_DIR", str(Path(tempfile.gettempdir()) / "wandb-decoder-figures"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wandb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
PROJECT = "2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition"
RUNS = {
    "architecture": ("xnutv7kn", "validation/per_run", "models/cnn_gru/architecture_temporal_results.csv"),
    "smoothing": ("l7ru5b2z", "validation/smoothing_per_run", "models/smoothing/smoothing_per_run.csv"),
    "gap_split": ("jiar7u0n", "validation/gap_split_per_run", "models/gap_split/gap_split_per_run.csv"),
}

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SPLIT_COLORS = {"end": BLUE, "middle": ORANGE, "start": AQUA}
SPLIT_LABELS = {"end": "boundary at gap end", "middle": "boundary at gap middle",
                "start": "boundary at gap start"}


def wandb_table(api, run_id, key):
    run = api.run(f"{PROJECT}/{run_id}")
    slug = key.replace("/", "")
    for artifact in run.logged_artifacts():
        if artifact.type == "run_table" and slug in artifact.name:
            return artifact.get(key).get_dataframe(), run.url
    raise LookupError(f"{key} not found in W&B run {run_id}")


def check_against_local(frame, csv_path, keys):
    path = ROOT / csv_path
    if not path.exists():
        return None
    local = pd.read_csv(path)
    columns = [c for c in frame.columns if c in local.columns and c not in keys
               and pd.api.types.is_numeric_dtype(frame[c])]
    merged = frame.merge(local, on=keys, suffixes=("_wandb", "_local"))
    if len(merged) != len(frame):
        return False
    return all(np.allclose(merged[f"{c}_wandb"], merged[f"{c}_local"]) for c in columns)


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def guardrail(ax, value, label, side="right"):
    ax.axhline(value, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    if label is None:
        return
    x, offset, align = (1.0, -2, "right") if side == "right" else (0.0, 4, "left")
    ax.annotate(label, (x, value), xycoords=("axes fraction", "data"), xytext=(offset, 4),
                textcoords="offset points", ha=align, va="bottom", fontsize=8, color=MUTED,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": SURFACE, "edgecolor": "none"}, zorder=5)


def end_labels(ax, points, dx=6):
    """Write labels at line ends, nudged apart so they never overlap."""
    low, high = ax.get_ylim()
    gap = 0.045 * (high - low)
    placed = []
    for x, y, text in sorted(points, key=lambda p: p[1]):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points",
                    va="center", fontsize=8, color=MUTED)


def new_figure(columns, width):
    figure, axes = plt.subplots(1, columns, figsize=(width, 3.6), facecolor=SURFACE)
    return figure, np.atleast_1d(axes)


def architecture_figure(frame, url, output):
    figure, axes = new_figure(3, 10.5)
    panels = [("boundary_f1", "Boundary F1 (±0.2 s)", "F1"),
              ("supported_time_accuracy", "Supported-time accuracy", "fraction of supported time"),
              ("predicted_boundaries", "Predicted changes (- - 330 real)", "changes")]
    names = [("cnn", "CNN", BLUE), ("cnn_gru", "CNN+GRU", ORANGE)]
    for ax, (metric, title, ylabel) in zip(axes, panels):
        style(ax, title, ylabel)
        for position, (arch, label, color) in enumerate(names):
            values = frame.loc[frame["architecture"] == arch, metric].to_numpy()
            ax.bar(position, values.mean(), width=0.55, color=color, zorder=2)
            ax.scatter(np.full(len(values), position), values, s=22, color=INK, zorder=3,
                       edgecolor=SURFACE, linewidth=1)
            text = f"{values.mean():.0f}" if metric == "predicted_boundaries" else f"{values.mean():.3f}"
            ax.annotate(f"mean {text}", (position, max(values.max(), values.mean())), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks([0, 1], ["CNN", "CNN+GRU"])
        if metric == "predicted_boundaries":
            ax.set_ylim(0, 1150)
            guardrail(ax, 330, None)
        else:
            ax.set_ylim(0, 1.0)
    figure.suptitle("Bars: mean of seeds 42/7/21 · dots: individual seeds · validation guitarist 03",
                    x=0.01, ha="left", fontsize=9, color=MUTED)
    figure.tight_layout()
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def smoothing_figure(frame, url, output):
    figure, axes = new_figure(2, 9.5)
    panels = [("boundary_f1", "Boundary F1 (±0.2 s)", "F1", None),
              ("supported_time_accuracy", "Supported-time accuracy", "fraction of supported time", 0.80)]
    windows = sorted(frame["smoothing_windows"].unique())
    for ax, (metric, title, ylabel, limit) in zip(axes, panels):
        style(ax, title, ylabel)
        labels = []
        for seed, group in frame.groupby("seed"):
            group = group.sort_values("smoothing_windows")
            ax.plot(group["smoothing_windows"], group[metric], color=GRAY, linewidth=1, zorder=2)
            labels.append((group["smoothing_windows"].iloc[-1], group[metric].iloc[-1], f"seed {seed}"))
        mean = frame.groupby("smoothing_windows")[metric].mean()
        ax.plot(mean.index, mean.values, color=BLUE, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label="mean of 3 seeds")
        ax.set_xticks(windows, [f"{w}\n({w * 0.2:.1f} s)" for w in windows])
        ax.set_xlabel("smoothing width (windows of the 0.2 s step)", color=MUTED, fontsize=9)
        ax.set_xlim(windows[0] - 0.5, windows[-1] + 2)
        if limit is not None:
            guardrail(ax, limit, "guardrail 0.80")
        end_labels(ax, labels, dx=4)
        ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    figure.tight_layout()
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def gap_figure(frame, url, output):
    figure, axes = new_figure(2, 10.5)
    reference = frame[frame["split"] == "reference"]
    ax = axes[0]
    style(ax, "Boundary F1 (±0.2 s), mean of 3 seeds", "F1")
    ref_f1 = reference["boundary_f1"].mean()
    for split, color in SPLIT_COLORS.items():
        part = frame[frame["split"] == split].groupby("max_gap_s")["boundary_f1"].mean()
        xs, ys = [0.0, *part.index], [ref_f1, *part.values]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=SPLIT_LABELS[split], zorder=3)
        ax.annotate(split, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    chosen = frame[(frame["split"] == "end") & (frame["max_gap_s"] == 0.2)]["boundary_f1"].mean()
    ax.scatter([0.2], [chosen], s=170, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=4)
    ax.annotate(f"chosen: end, 0.2 s ({chosen:.3f})", (0.2, chosen), xytext=(14, -4),
                textcoords="offset points", va="top", fontsize=9, color=INK)
    ax.annotate(f"no filling ({ref_f1:.3f})", (0.0, ref_f1), xytext=(6, -14),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlim(-0.05, 0.95)
    ax.set_xlabel("maximum filled unknown gap X (s)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)

    ax = axes[1]
    style(ax, "Unsupported-chord rejection, per seed", "fraction of unsupported time")
    end = pd.concat([reference, frame[frame["split"] == "end"]])
    labels = []
    for seed, group in end.groupby("seed"):
        group = group.sort_values("max_gap_s")
        ax.plot(group["max_gap_s"], group["unsupported_rejection_rate"], color=GRAY,
                linewidth=1, marker="o", markersize=4, zorder=2)
        labels.append((group["max_gap_s"].iloc[-1], group["unsupported_rejection_rate"].iloc[-1], f"seed {seed}"))
    mean = end.groupby("max_gap_s")["unsupported_rejection_rate"].mean()
    ax.plot(mean.index, mean.values, color=BLUE, linewidth=2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="mean of 3 seeds", zorder=3)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0, 0.5)
    guardrail(ax, 0.15, "guardrail 0.15", side="left")
    end_labels(ax, labels)
    ax.set_xlabel("maximum filled unknown gap X (s), same for every split position", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    figure.tight_layout()
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def main():
    api = wandb.Api()
    plots = {
        "architecture": ("decoder-cnn-vs-gru.png", architecture_figure, ["seed", "architecture"]),
        "smoothing": ("decoder-smoothing-width.png", smoothing_figure, ["seed", "smoothing_windows"]),
        "gap_split": ("decoder-gap-filling.png", gap_figure, ["seed", "split", "max_gap_s"]),
    }
    provenance_path = FIGURES / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    for name, (run_id, key, csv_path) in RUNS.items():
        filename, plot, keys = plots[name]
        frame, url = wandb_table(api, run_id, key)
        matches = check_against_local(frame, csv_path, keys)
        if matches is False:
            raise ValueError(f"W&B table {key} differs from {csv_path}")
        plot(frame, url, FIGURES / filename)
        provenance[filename] = {
            "source": url,
            "run_id": run_id,
            "table": key,
            "method": "Matplotlib plot of the table logged in the W&B run; no training or inference rerun",
            "split": "validation (guitarist 03)",
            "local_csv_matches": matches,
        }
        print(f"{filename}: {len(frame)} rows from {url} (local CSV match: {matches})")
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

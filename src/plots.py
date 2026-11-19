"""Notebook charts only: labels, splits, audio, and temporal comparisons."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import librosa.display
from IPython.display import display
from .symbolic import NOTE_NAMES


def plot_original_labels(comp_segments_df):
    """Notebook charts only: labels, splits, audio, and temporal comparisons."""
    chord_counts_df = (
        comp_segments_df.groupby(["annotation_type", "chord_label"])
        .agg(
            segment_count=("segment_index", "count"),
            total_duration_s=("duration_s", "sum"),
            recording_count=("recording_id", "nunique"),
            guitarist_count=("guitarist_id", "nunique"),
        )
        .reset_index()
        .sort_values(["annotation_type", "segment_count"], ascending=[True, False])
    )
    for annotation_type in ["instructed", "performed"]:
        subset = chord_counts_df[chord_counts_df["annotation_type"] == annotation_type]
        print(f"\nAnnotation type: {annotation_type}")
        print("Distinct original labels:", len(subset))
        display(subset.head(20).round({"total_duration_s": 2}))
    top_chords = (
        chord_counts_df[chord_counts_df["annotation_type"] == "performed"]
        .head(20)
        .sort_values("segment_count")
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top_chords["chord_label"], top_chords["segment_count"])
    ax.set_title("Most frequent performed chord labels — accompaniment")
    ax.set_xlabel("Number of annotated intervals")
    ax.set_ylabel("Original chord label")
    fig.tight_layout()
    plt.show()
    return chord_counts_df


def plot_selection_stages(candidate_segments_df, selected_segments_df):
    """Notebook charts only: labels, splits, audio, and temporal comparisons."""
    selection_counts = [
        len(candidate_segments_df),
        candidate_segments_df["target_chord"].notna().sum(),
        len(selected_segments_df),
    ]
    selection_labels = [
        "Performed accompaniment\nintervals",
        "Simple major/minor\nintervals",
        "Selected intervals\n(class coverage criteria)",
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        selection_labels, selection_counts, color=["#64748b", "#38bdf8", "#2563eb"]
    )
    ax.bar_label(bars, padding=5)
    ax.set_title("Dataset selection stages")
    ax.set_ylabel("Number of annotated intervals")
    ax.set_ylim(0, max(selection_counts) * 1.15)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()


def plot_selected_classes(selected_segments_df):
    """Notebook charts only: labels, splits, audio, and temporal comparisons."""
    selected_class_counts = (
        selected_segments_df["target_chord"].value_counts().sort_values()
    )
    colors = [
        "#2563eb" if label.endswith(":maj") else "#f59e0b"
        for label in selected_class_counts.index
    ]
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(
        selected_class_counts.index, selected_class_counts.values, color=colors
    )
    ax.bar_label(bars, padding=4)
    ax.legend(
        handles=[
            Patch(facecolor="#2563eb", label="Major"),
            Patch(facecolor="#f59e0b", label="Minor"),
        ],
        loc="lower right",
    )
    ax.set_title("Class distribution in the selected dataset")
    ax.set_xlabel("Number of annotated intervals")
    ax.set_ylabel("Target chord")
    ax.set_xlim(0, selected_class_counts.max() * 1.18)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()


def plot_guitarist_coverage(selected_segments_df):
    """Notebook charts only: labels, splits, audio, and temporal comparisons."""
    coverage_df = pd.crosstab(
        selected_segments_df["target_chord"], selected_segments_df["guitarist_id"]
    )
    class_order = selected_segments_df["target_chord"].value_counts().index
    coverage_df = coverage_df.reindex(index=class_order)
    fig, ax = plt.subplots(figsize=(9, 9))
    sns.heatmap(
        coverage_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={"label": "Number of annotated intervals"},
        ax=ax,
    )
    ax.set_title("Selected chord classes by guitarist")
    ax.set_xlabel("Guitarist ID")
    ax.set_ylabel("Target chord")
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    plt.show()


def plot_splits(split_summary_df, split_class_counts):
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [1, 2]}
    )
    bars = axes[0].bar(
        split_summary_df.index,
        split_summary_df["intervals"],
        color=["#2563eb", "#f59e0b", "#10b981"],
    )
    axes[0].bar_label(bars, padding=5)
    axes[0].set(
        title="Annotated intervals per split",
        ylabel="Number of intervals",
        ylim=(0, split_summary_df["intervals"].max() * 1.15),
    )
    sns.heatmap(
        split_class_counts,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        ax=axes[1],
    )
    axes[1].set(
        title="Class distribution across splits",
        xlabel="Dataset split",
        ylabel="Target chord",
    )
    fig.tight_layout()
    plt.show()


def plot_preprocessing(waveform, raw, normalized, label, sample_rate):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(np.arange(len(waveform)) / sample_rate, waveform, linewidth=0.7)
    axes[0].set(
        title=f"Prepared audio — {label}", xlabel="Time (s)", ylabel="Amplitude"
    )
    for ax, values, title in [
        (axes[1], raw, "Log-magnitude spectrogram"),
        (axes[2], normalized, "Standardized spectrogram"),
    ]:
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="magma")
        ax.set(title=title, xlabel="Time frame", ylabel="Frequency bin")
        fig.colorbar(image, ax=ax)
    fig.tight_layout()
    plt.show()


def plot_duration_distribution(sequence_segments_df, train_sequence):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, frame, title in [
        (axes[0], sequence_segments_df, "All accompaniment intervals"),
        (axes[1], train_sequence, "Training guitarists only"),
    ]:
        durations = frame["duration_s"]
        ax.hist(durations, bins=30, color="#2563eb", alpha=0.8)
        ax.axvline(
            durations.mean(), color="#f59e0b", label=f"Mean: {durations.mean():.2f} s"
        )
        ax.axvline(
            durations.median(),
            color="#10b981",
            linestyle="--",
            label=f"Median: {durations.median():.2f} s",
        )
        ax.set(title=title, xlabel="Annotated duration (s)", ylabel="Intervals")
        ax.legend()
    fig.tight_layout()
    plt.show()


def plot_sequence_analysis(
    waveform, features, reference, estimated, novelty, sample_rate
):
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True, layout="constrained")
    times, duration = features["times_s"], len(waveform) / sample_rate
    axes[0].plot(np.arange(len(waveform)) / sample_rate, waveform, linewidth=0.4)
    axes[0].set(
        title="Full recording: waveform and annotated changes", ylabel="Amplitude"
    )
    image = librosa.display.specshow(
        features["log_spectrogram"],
        sr=sample_rate,
        hop_length=features["hop_length"],
        x_axis="time",
        y_axis="linear",
        cmap="magma",
        ax=axes[1],
    )
    axes[1].set(ylim=(0, 2200), title="Log-magnitude spectrum", ylabel="Frequency (Hz)")
    fig.colorbar(image, ax=axes[1])
    image = axes[2].pcolormesh(
        times, np.arange(12), features["chroma"], shading="auto", cmap="magma"
    )
    axes[2].set(
        yticks=np.arange(12),
        yticklabels=NOTE_NAMES,
        title="Chroma over time",
        ylabel="Pitch class",
    )
    fig.colorbar(image, ax=axes[2])
    axes[3].plot(times, novelty, color="#2563eb", label="Chroma novelty")
    reference_boundaries = reference["start_s"].to_numpy()[1:]
    for ax in axes:
        for boundary in reference_boundaries:
            ax.axvline(boundary, color="#ef4444", linestyle="--", alpha=0.7)
        ax.set_xlim(0, duration)
    for boundary in estimated[1:-1]:
        axes[3].axvline(boundary, color="#10b981", alpha=0.8)
    axes[3].plot([], [], color="#ef4444", linestyle="--", label="Annotated change")
    axes[3].plot([], [], color="#10b981", label="Estimated change")
    axes[3].set(
        xlabel="Time (s)",
        ylabel="Novelty",
        title="Prototype change detector — not a trained CNN",
    )
    axes[3].legend()
    plt.show()


def plot_estimated_timeline(predicted, reference, duration_s):
    fig, ax = plt.subplots(figsize=(15, 3))
    labels = sorted(set(predicted["chord"]))
    colors = {label: plt.get_cmap("tab20")(i % 20) for i, label in enumerate(labels)}
    for row in predicted.itertuples():
        ax.broken_barh(
            [(row.start_s, row.end_s - row.start_s)],
            (0.2, 0.6),
            facecolors=colors[row.chord],
        )
        ax.text(
            (row.start_s + row.end_s) / 2,
            0.5,
            row.chord,
            ha="center",
            va="center",
            rotation=90,
            fontsize=7,
        )
    for boundary in reference["start_s"].to_numpy()[1:]:
        ax.axvline(boundary, color="#ef4444", linestyle="--", alpha=0.6)
    ax.set(
        xlim=(0, duration_s),
        ylim=(0, 1),
        yticks=[],
        xlabel="Time (s)",
        title="Symbolic prototype: estimated chords; dashed lines are annotated boundaries",
    )
    fig.tight_layout()
    plt.show()


def plot_training_histories(histories):
    """One row per configuration: loss and accuracy with validation curves."""
    fig, axes = plt.subplots(
        len(histories), 2, figsize=(13, 3 * len(histories)), squeeze=False
    )
    for row, (name, history) in enumerate(histories.items()):
        epochs = np.arange(1, len(history["loss"]) + 1)
        for column, metric in enumerate(["loss", "accuracy"]):
            ax = axes[row, column]
            ax.plot(epochs, history[metric], label="Training")
            ax.plot(epochs, history[f"val_{metric}"], label="Validation")
            ax.set(title=f"{name} — {metric}", xlabel="Epoch", ylabel=metric)
            ax.legend()
            ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def plot_model_comparison(comparison):
    """Horizontal groups keep scores readable when comparing many experiments."""
    ax = (
        comparison.set_index("name")[["validation_accuracy", "validation_macro_f1"]]
        .rename(
            columns={
                "validation_accuracy": "Accuracy",
                "validation_macro_f1": "Macro-F1",
            },
        )
        .plot.barh(
            figsize=(11, max(5, len(comparison) * 0.65)), color=["#2563eb", "#10b981"]
        )
    )
    ax.set(
        title="Isolated clips: validation model comparison",
        ylabel="Model",
        xlabel="Score",
        xlim=(0, 1.12),
    )
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=4, fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.figure.tight_layout()
    plt.show()


def plot_classifier_confusions(
    true_labels, predictions, class_names, split_name="validation"
):
    """Use the same class order and count scale for every model."""
    from sklearn.metrics import confusion_matrix

    matrices = {
        name: confusion_matrix(true_labels, predicted, labels=range(len(class_names)))
        for name, predicted in predictions.items()
    }
    vmax = max(matrix.max() for matrix in matrices.values())
    fig, axes = plt.subplots(
        1, len(matrices), figsize=(9 * len(matrices), 8), squeeze=False
    )
    for ax, (name, matrix) in zip(axes[0], matrices.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            ax=ax,
        )
        ax.set(
            title=f"{name} — {split_name}",
            xlabel="Predicted chord",
            ylabel="Annotated chord",
        )
        ax.tick_params(axis="x", rotation=90)
        ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    plt.show()


def plot_cnn_activations(model, example, label):
    """Display learned responses; these maps are not explanations of causality."""
    import tensorflow as tf

    activation_model = tf.keras.Model(
        model.inputs, model.get_layer("convolution_1").output
    )
    maps = activation_model.predict(example[None], verbose=0)[0]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for channel, ax in enumerate(axes.flat):
        ax.imshow(maps[..., channel], origin="lower", aspect="auto", cmap="magma")
        ax.set(
            title=f"Filter {channel + 1}",
            xlabel="Time frame",
            ylabel="Retained frequency bin",
        )
    fig.suptitle(f"First convolution responses — training example {label}")
    plt.show()


def plot_temporal_timeline(reference, timelines, duration_s, recording_id):
    """Compare annotations and predictions on one shared, complete time axis."""
    rows = list(timelines.items())
    if reference is not None:
        rows.insert(0, ("Performed annotations", reference))
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(15, 2.2 * len(rows)),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    supported = (
        []
        if reference is None
        else sorted(set(reference.loc[reference["target_supported"], "target_chord"]))
    )
    predicted_labels = set(
        label for frame in timelines.values() for label in frame["chord"]
    )
    names = sorted(set(supported) | (predicted_labels - {"unknown"}))
    colors = {name: plt.get_cmap("tab20")(i % 20) for i, name in enumerate(names)}
    colors["unknown"] = "#94a3b8"
    for ax, (name, frame) in zip(axes.flat, rows):
        for row in frame.itertuples():
            is_reference = name == "Performed annotations"
            label = (
                (row.target_chord if row.target_supported else "out of vocabulary")
                if is_reference
                else row.chord
            )
            color = colors.get(label, "#e2e8f0")
            start, end = max(0.0, row.start_s), min(duration_s, row.end_s)
            ax.broken_barh(
                [(start, end - start)],
                (0.1, 0.8),
                facecolors=color,
                edgecolors="white",
                hatch="//" if label == "out of vocabulary" else None,
            )
            if end - start >= 0.6:
                text = (
                    row.chord_label
                    if is_reference and not row.target_supported
                    else label
                )
                if (
                    len(text) <= 10
                    and (end - start) / duration_s * fig.get_figwidth() * fig.dpi * 0.85
                    < len(text) * 5
                ):
                    continue
                ax.text(
                    (start + end) / 2,
                    0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    rotation=90 if len(text) > 10 else 0,
                )
        ax.set(yticks=[], ylim=(0, 1), ylabel=name, xlim=(0, duration_s))
        if reference is not None:
            for boundary in reference["start_s"].to_numpy()[1:]:
                ax.axvline(boundary, linestyle="--", color="#334155", alpha=0.25)
    title = (
        f"Estimated chords — {recording_id}"
        if reference is None
        else f"Whole recording — {recording_id}; hatched regions are unsupported annotations"
    )
    axes.flat[0].set_title(title)
    axes.flat[-1].set_xlabel("Time (s)")
    plt.show()


def plot_temporal_summary(summary):
    """Use separate labeled panels for recognition, rejection, and boundary metrics."""
    metrics = [
        ["supported_time_accuracy", "supported_prediction_coverage"],
        [
            "reference_vocabulary_coverage",
            "prediction_coverage",
            "unsupported_rejection_rate",
        ],
        ["boundary_precision", "boundary_recall", "boundary_f1"],
    ]
    titles = [
        "Supported chords: duration-weighted scores",
        "Full audio: vocabulary, predictions, rejection",
        "All annotated changes: boundaries within ±200 ms",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, columns, title in zip(axes, metrics, titles):
        summary[columns].T.plot.bar(ax=ax, rot=30)
        ax.set(title=title, ylabel="Fraction", xlabel="", ylim=(0, 1.12))
        ax.set_xticklabels(
            [column.replace("_", "\n") for column in columns], rotation=0, fontsize=8
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)
    plt.show()


def plot_context_stability(results):
    """Show all seeds, with mean and sample standard deviation; three seeds are not a CI."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, metric in zip(axes, ["validation_accuracy", "validation_macro_f1"]):
        for seconds, group in results.groupby("context_seconds"):
            jitter = np.linspace(-0.035, 0.035, len(group))
            ax.scatter(
                seconds + jitter, group[metric], label=f"{seconds:g} s seeds", alpha=0.8
            )
            ax.errorbar(
                seconds,
                group[metric].mean(),
                yerr=group[metric].std(),
                fmt="k_",
                capsize=5,
                markersize=12,
            )
        ax.set(
            xlabel="Context duration (s)",
            ylabel=metric,
            ylim=(0, 1.04),
            xticks=sorted(results.context_seconds.unique()),
            title=f"Three seeds — {metric}",
        )
        ax.grid(alpha=0.2)
    plt.show()


def plot_temporal_grid(results):
    """Show every configuration and criterion on matching heatmap scales."""
    from matplotlib.patches import Rectangle

    modes = ["raw", "smooth", "filtered", "strict"]
    metrics = [
        "supported_time_accuracy",
        "supported_prediction_coverage",
        "unsupported_rejection_rate",
        "boundary_f1",
    ]
    titles = [
        "Supported time accuracy",
        "Supported prediction coverage",
        "Unsupported rejection rate",
        "Boundary F1 (±200 ms)",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), layout="constrained")
    eligibility = results.pivot(
        index=["context_seconds", "step_s"], columns="mode", values="eligible"
    )
    for ax, metric, title in zip(axes, metrics, titles):
        table = results.pivot(
            index=["context_seconds", "step_s"], columns="mode", values=metric
        ).reindex(columns=modes)
        sns.heatmap(
            table,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            linewidths=0.5,
            ax=ax,
        )
        ax.set(title=title, xlabel="Decoder", ylabel="Context / step")
        ax.set_yticklabels(
            [f"{seconds:g} s / {step:g} s" for seconds, step in table.index], rotation=0
        )
        for row, index in enumerate(table.index):
            for column, mode in enumerate(modes):
                if eligibility.loc[index, mode]:
                    ax.add_patch(
                        Rectangle(
                            (column, row),
                            1,
                            1,
                            fill=False,
                            edgecolor="black",
                            linewidth=2,
                        )
                    )
    fig.suptitle(
        "Temporal validation grid — black outlines meet all selection constraints"
    )
    plt.show()


def plot_hybrid_comparison(summary):
    """Keep recognition, coverage, and boundary scores visible on a common scale."""
    metrics = [
        "supported_time_accuracy",
        "supported_prediction_coverage",
        "unsupported_rejection_rate",
        "boundary_f1",
    ]
    labels = [
        "Supported time accuracy",
        "Supported coverage",
        "Unsupported rejection",
        "Boundary F1",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), layout="constrained")
    for ax, metric, label in zip(axes, metrics, labels):
        bars = ax.bar(
            summary.index,
            summary[metric],
            color=["#2563eb", "#64748b", "#0d9488", "#d97706"],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set(title=label, ylabel="Fraction", ylim=(0, 1.12))
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(
        "Same 30 complete validation recordings — neural, rule-only, and hybrid pipelines"
    )
    plt.show()

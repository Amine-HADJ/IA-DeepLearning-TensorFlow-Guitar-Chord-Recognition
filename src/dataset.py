"""Compatibility exports; implementations live in modules with specific responsibilities."""

from .downloads import download_and_verify, inspect_metadata
from .annotations import inspect_annotations, inspect_segments
from .inventory import inspect_recordings
from .labels import select_classes
from .manifests import save_manifests
from .playback import listen_to_examples
from .plots import (
    plot_original_labels,
    plot_selection_stages,
    plot_selected_classes,
    plot_guitarist_coverage,
)

__all__ = [
    "download_and_verify",
    "inspect_metadata",
    "inspect_annotations",
    "inspect_segments",
    "inspect_recordings",
    "select_classes",
    "save_manifests",
    "listen_to_examples",
    "plot_original_labels",
    "plot_selection_stages",
    "plot_selected_classes",
    "plot_guitarist_coverage",
]

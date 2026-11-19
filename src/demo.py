"""Local-file demonstration of the system frozen for the final evaluation."""

import hashlib
import json
from pathlib import Path

import tensorflow as tf

from .config import PROJECT_ROOT
from .final_evaluation import freeze_system
from .inference import predict_audio_timeline


def analyze_recording(audio_path, output_dir, project_root=PROJECT_ROOT):
    """Analyze the complete audio and export predictions; never fit or tune on this input."""
    audio_path, project_root = Path(audio_path).expanduser().resolve(), Path(
        project_root
    )
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    final_dir = project_root / "models/final_test"
    if not (final_dir / "frozen_system.json").is_file():
        raise FileNotFoundError(
            "Run part 11 first to freeze the model and its configuration."
        )
    paths, frozen = freeze_system(project_root, final_dir)
    config = json.loads(paths["model_config_path"].read_text())
    decoder = json.loads(paths["decoder_config_path"].read_text())
    model = tf.keras.models.load_model(paths["model_path"], compile=False)
    timeline = predict_audio_timeline(model, audio_path, config, **decoder)
    duration = float(timeline.end_s.iloc[-1])
    unknown = timeline.loc[timeline.chord == "unknown"]
    audio_digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    summary = {
        "source": str(audio_path),
        "audio_sha256": audio_digest,
        "duration_s": duration,
        "segments": len(timeline),
        "unknown_fraction": float((unknown.end_s - unknown.start_s).sum() / duration),
        "scope": "user-provided audio; independence from GuitarSet not verified",
        "model_sha256": frozen["files_sha256"][
            str(paths["model_path"].relative_to(project_root))
        ],
        "classes": config["classes"],
        "decoder": decoder,
        "score_meaning": "mean top softmax score; not calibrated confidence",
        "accuracy": None,
        "accuracy_note": "No reference annotations supplied.",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    basename = f"{audio_path.stem}-{audio_digest[:8]}"
    csv_path = output_dir / f"{basename}-chords.csv"
    timeline.to_csv(csv_path, index=False)
    (output_dir / f"{basename}-info.json").write_text(json.dumps(summary, indent=2))
    return timeline, summary, csv_path

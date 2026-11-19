"""Bounded notebook audio playback."""

import soundfile as sf
from IPython.display import Audio, display


def listen_to_examples(recordings_df, comp_segments_df):
    """Bounded notebook audio playback."""
    microphone_by_id = (
        recordings_df[recordings_df["capture"] == "microphone"]
        .set_index("recording_id")["audio_path"]
        .to_dict()
    )
    listening_examples = (
        comp_segments_df[
            (comp_segments_df["annotation_type"] == "performed")
            & (comp_segments_df["duration_s"] >= 1.0)
        ]
        .drop_duplicates("chord_label")
        .head(3)
    )
    for segment in listening_examples.itertuples(index=False):
        audio_path = microphone_by_id[segment.recording_id]
        info = sf.info(audio_path)
        excerpt_end_s = min(segment.end_s, segment.start_s + 2.0)
        start_frame = max(0, round(segment.start_s * info.samplerate))
        end_frame = min(info.frames, round(excerpt_end_s * info.samplerate))
        audio, sample_rate = sf.read(
            audio_path, start=start_frame, stop=end_frame, dtype="float32"
        )
        print("\nRecording:", segment.recording_id)
        print("Performed label:", segment.chord_label)
        print(f"Listening interval: {segment.start_s:.2f}–{excerpt_end_s:.2f} seconds")
        display(Audio(audio, rate=sample_rate, normalize=False))

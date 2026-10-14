"""Local dataset inventories and reproducible configuration exports."""

import json

def save_manifests(dataset_dir, chord_segments_df, candidate_segments_df, selected_segments_df, class_summary_df, class_to_id, MIN_SEGMENTS_PER_CLASS=20, MIN_RECORDINGS_PER_CLASS=6, MIN_GUITARISTS_PER_CLASS=4):
    """Local dataset inventories and reproducible configuration exports."""
    manifest_dir = dataset_dir / 'manifests'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    chord_segments_df.to_csv(manifest_dir / 'all_chord_segments.csv', index=False)
    candidate_segments_df.to_csv(manifest_dir / 'selection_decisions.csv', index=False)
    selected_segments_df.to_csv(manifest_dir / 'selected_chord_segments.csv', index=False)
    class_summary_df.to_csv(manifest_dir / 'class_summary.csv', index=False)
    selection_config = {'dataset': 'GuitarSet', 'version': '1.1.0', 'performance': 'comp', 'annotation_type': 'performed', 'scope': 'simple major/minor triads; inversion ignored', 'min_segments_per_class': MIN_SEGMENTS_PER_CLASS, 'min_recordings_per_class': MIN_RECORDINGS_PER_CLASS, 'min_guitarists_per_class': MIN_GUITARISTS_PER_CLASS, 'class_to_id': class_to_id}
    with (manifest_dir / 'selection_config.json').open('w', encoding='utf-8') as file:
        json.dump(selection_config, file, indent=2)
    print('Inventories saved in:', manifest_dir)
    print('No audio excerpts have been exported yet.')
    print('Train/validation/test split and numerical normalization are pending.')
    return manifest_dir


def save_split_manifests(manifest_dir, split_segments_df, splits, split_config):
    manifest_dir.mkdir(parents=True, exist_ok=True)
    split_segments_df.to_csv(manifest_dir / "split_chord_segments.csv", index=False)
    for name, dataframe in splits.items():
        dataframe.to_csv(manifest_dir / f"{name}_segments.csv", index=False)
    (manifest_dir / "split_config.json").write_text(json.dumps(split_config, indent=2))
    print("Split inventories saved in:", manifest_dir)


def save_preprocessing_config(models_dir, config):
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "preprocessing_config.json").write_text(json.dumps(config, indent=2))
    print("Preprocessing configuration saved.")

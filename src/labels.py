"""Chord label mapping and baseline class selection."""

import re
import pandas as pd
from IPython.display import display

natural_notes = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
pitch_class_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
simple_chord_pattern = re.compile('([A-G])([#b]?):(maj|min)(?:/([^/]+))?')

def classify_simple_chord(label):
    """Map exact major/minor triads; keep extensions outside the baseline scope."""
    if not isinstance(label, str):
        return (None, 'missing_label')
    match = simple_chord_pattern.fullmatch(label)
    if match is None:
        return (None, 'outside_simple_triad_scope')
    note, accidental, quality, bass = match.groups()
    allowed_bass = {'1', '3', '5'} if quality == 'maj' else {'1', 'b3', '5'}
    if bass is not None and bass not in allowed_bass:
        return (None, 'unsupported_bass')
    accidental_offset = {'': 0, '#': 1, 'b': -1}[accidental]
    pitch_class = (natural_notes[note] + accidental_offset) % 12
    target_chord = f'{pitch_class_names[pitch_class]}:{quality}'
    return (target_chord, 'accepted')


def select_classes(comp_segments_df, recordings_df, MIN_SEGMENTS_PER_CLASS=20, MIN_RECORDINGS_PER_CLASS=6, MIN_GUITARISTS_PER_CLASS=4):
    candidate_segments_df = comp_segments_df[comp_segments_df['annotation_type'] == 'performed'].copy()
    decisions = [classify_simple_chord(label) for label in candidate_segments_df['chord_label']]
    candidate_segments_df['target_chord'] = [decision[0] for decision in decisions]
    candidate_segments_df['selection_reason'] = [decision[1] for decision in decisions]
    print('Candidate accompaniment intervals:', len(candidate_segments_df))
    print('\nSelection decisions:')
    display(candidate_segments_df['selection_reason'].value_counts())
    print('\nExamples of label mapping:')
    display(candidate_segments_df[['chord_label', 'target_chord', 'selection_reason']].drop_duplicates().head(20))
    simple_segments_df = candidate_segments_df[candidate_segments_df['target_chord'].notna()].copy()
    class_summary_df = simple_segments_df.groupby('target_chord').agg(segment_count=('segment_index', 'count'), recording_count=('recording_id', 'nunique'), guitarist_count=('guitarist_id', 'nunique'), total_duration_s=('duration_s', 'sum'), median_duration_s=('duration_s', 'median')).reset_index().sort_values('segment_count', ascending=False)
    guitarist_coverage_df = pd.crosstab(simple_segments_df['target_chord'], simple_segments_df['guitarist_id'])
    print('Simple major/minor intervals:', len(simple_segments_df))
    print('Candidate classes:', len(class_summary_df))
    display(class_summary_df.round(2))
    print('\nNumber of intervals per class and guitarist:')
    display(guitarist_coverage_df)
    class_summary_df['selected'] = (class_summary_df['segment_count'] >= MIN_SEGMENTS_PER_CLASS) & (class_summary_df['recording_count'] >= MIN_RECORDINGS_PER_CLASS) & (class_summary_df['guitarist_count'] >= MIN_GUITARISTS_PER_CLASS)
    selected_classes = sorted(class_summary_df.loc[class_summary_df['selected'], 'target_chord'].tolist())
    if len(selected_classes) < 2:
        raise ValueError('Fewer than two classes meet the thresholds. Review class coverage before changing the criteria.')
    selected_segments_df = simple_segments_df[simple_segments_df['target_chord'].isin(selected_classes)].copy()
    class_to_id = {chord: index for index, chord in enumerate(selected_classes)}
    selected_segments_df['class_id'] = selected_segments_df['target_chord'].map(class_to_id)
    selected_segments_df['segment_id'] = selected_segments_df['recording_id'] + ':' + selected_segments_df['segment_index'].astype(str)
    if selected_segments_df['segment_id'].duplicated().any():
        raise ValueError('Duplicate segment identifiers found.')
    print('Selected classes:', len(selected_classes))
    print(selected_classes)
    print('\nSelected annotated intervals:', len(selected_segments_df))
    display(class_summary_df.round(2))
    if recordings_df.duplicated(['recording_id', 'capture']).any():
        raise ValueError('Duplicate recording/capture pairs found.')
    audio_paths_df = recordings_df.pivot(index='recording_id', columns='capture', values='audio_path').rename(columns={'microphone': 'microphone_path', 'pickup': 'pickup_path'}).reset_index()
    audio_paths_df.columns.name = None
    selected_segments_df = selected_segments_df.merge(audio_paths_df, on='recording_id', how='left', validate='many_to_one')
    if selected_segments_df[['microphone_path', 'pickup_path']].isna().any().any():
        raise ValueError('Missing audio capture for a selected segment.')
    display(selected_segments_df[['segment_id', 'guitarist_id', 'start_s', 'end_s', 'chord_label', 'target_chord', 'class_id']].head(10))
    return (candidate_segments_df, simple_segments_df, class_summary_df, guitarist_coverage_df, selected_classes, selected_segments_df, class_to_id)

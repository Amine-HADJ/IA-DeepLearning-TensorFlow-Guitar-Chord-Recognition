"""Grouped splitting and class-coverage checks."""

import pandas as pd
from IPython.display import display

def split_data(selected_segments_df, selected_classes, split_guitarists):
    split_segments_df = selected_segments_df.copy()
    split_segments_df['guitarist_id'] = split_segments_df['guitarist_id'].astype(str).str.zfill(2)
    guitarist_to_split = {guitarist: split_name for split_name, guitarists in split_guitarists.items() for guitarist in guitarists}
    assigned_guitarists = [guitarist for guitarists in split_guitarists.values() for guitarist in guitarists]
    assert len(assigned_guitarists) == len(set(assigned_guitarists))
    split_segments_df['split'] = split_segments_df['guitarist_id'].map(guitarist_to_split)
    assert split_segments_df['split'].notna().all()
    assert split_segments_df['segment_id'].is_unique
    train_df = split_segments_df.query("split == 'train'").copy()
    val_df = split_segments_df.query("split == 'validation'").copy()
    test_df = split_segments_df.query("split == 'test'").copy()
    split_summary_df = split_segments_df.groupby('split').agg(intervals=('segment_id', 'count'), recordings=('recording_id', 'nunique'), guitarists=('guitarist_id', 'nunique')).reindex(['train', 'validation', 'test'])
    display(split_summary_df)
    from itertools import combinations
    splits = {'train': train_df, 'validation': val_df, 'test': test_df}
    for first, second in combinations(splits, 2):
        for column in ['guitarist_id', 'recording_id', 'segment_id']:
            overlap = set(splits[first][column]) & set(splits[second][column])
            assert not overlap, f'Overlap in {column}: {first} / {second}'
    print('No shared guitarists, recordings, or segments between splits.')
    split_class_counts = pd.crosstab(split_segments_df['target_chord'], split_segments_df['split']).reindex(index=selected_classes, columns=['train', 'validation', 'test'], fill_value=0)
    display(split_class_counts)
    missing_classes = split_class_counts[(split_class_counts == 0).any(axis=1)]
    assert missing_classes.empty, 'Some classes are missing from a split. Review the split coverage.'
    print('All selected classes are present in every split.')
    return (split_segments_df, splits, split_summary_df, split_class_counts, guitarist_to_split)

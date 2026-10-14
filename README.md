# Guitar Chord Timeline Recognition

Recognize a succession of guitar chords and their time boundaries using TensorFlow, audio features, and symbolic musical knowledge. The main deliverable is a step-by-step Jupyter notebook with reusable Python modules in `src/`.

## Objective and current scope

The target output for a complete recording is:

```text
start_s | end_s | chord | score
```

The system should report successive estimated chords and ambiguous regions instead of returning one class for the entire audio. `unknown` regions and vocabulary limitations must remain visible.

**Current status:** dataset inspection, grouped splitting, isolated-clip preprocessing, duration analysis, sliding-window manifests, a chroma change detector, and symbolic baseline evaluation are implemented. MLP/CNN/GRU training and final held-out evaluation are still to be completed. There are no trained neural model weights or validated claims of recognizing all chords.

Two complementary paths are kept:

- **Controlled reference:** 18 sufficiently represented major/minor classes, 838 annotated intervals, and fixed two-second clips.
- **Temporal path:** all 2,160 performed accompaniment intervals remain on complete timelines, including chords outside that reference vocabulary. A symbolic prototype offers 144 explicit templates across 12 chord families; its scores are cosine similarities, not probabilities or guaranteed recognition.

The detailed GuitarSet labels include inversions, extensions, and omitted/added notes. Recognizing every detailed chord type requires additional modeling and suitable examples; detecting every change and naming every possible chord are separate goals.

## Dataset and split

[GuitarSet 1.1.0](https://zenodo.org/records/3371780), DOI `10.5281/zenodo.3371780`, is licensed under **CC BY 4.0**. Cite Xi et al., *GuitarSet: A Dataset for Guitar Transcription*, ISMIR 2018.

The notebook downloads and checks these official archives using their MD5 hashes:

- `audio_mono-mic.zip`: 656.9 MB.
- `audio_mono-pickup_mix.zip`: 683.1 MB.
- `annotation.zip`: 39.1 MB.

There are 360 interpretations by six guitarists, with microphone and pickup captures of each interpretation and time-aligned JAMS annotations. The initial experiments use microphone audio; paired captures must remain in the same split.

| Split | Guitarists | Selected reference intervals |
| --- | --- | ---: |
| Training | 00, 01, 02, 04 | 612 |
| Validation | 03 | 104 |
| Test | 05 | 122 |

Split by guitarist **before** creating overlapping windows or augmentations. Select settings on validation data and reserve the test guitarist for final evaluation. Players share musical material, so this is an interpreter-held-out evaluation, not a guarantee of unseen-song generalization.

## Processing and temporal experiments

1. Inspect audio, original labels, and interval coverage.
2. Preserve the selected 18-class reference and the complete accompaniment timelines separately.
3. Prepare two-second reference clips at 22,050 Hz; center-crop or pad within annotated intervals.
4. Compute logarithmic STFT magnitudes and standardize with **training-only** statistics.
5. Analyze interval durations, complete spectrograms, chroma, and estimated changes.
6. Compare symbolic profiles with neural models; compare 0.5/1/2-second temporal contexts on validation data.
7. Produce a complete timeline, including uncertain or unsupported regions.

The annotated average interval is about 2.54 s (median 2.14 s), but durations range from 1.20 to 14.12 s. Average duration is not a segmentation rule. These annotations inherit timing from the lead sheet, and the corpus does not demonstrate very rapid sub-second changes by itself.

The initial window manifest uses 0.5 s windows and a 0.1 s step. Transition windows, unsupported labels, and incomplete end windows are retained and marked. They are not silently converted to supported chords. A shorter-window model needs its own training feature geometry and normalization.

The chroma detector and symbolic timeline are **exploratory baselines**. An example training-recording boundary score uses one-to-one matching with a stated 200 ms tolerance; it is not a final test result.

### Observed baseline results

| Experiment | Evaluation scope | Observed result |
| --- | --- | --- |
| Symbolic chroma, 18 classes | 104 isolated clips from validation guitarist 03 | Accuracy 85.6%; macro-F1 0.850 |
| Chroma change detector | One training recording, 200 ms tolerance | 37 estimated vs 5 reference boundaries; boundary F1 0.143 |

The first result assumes isolated annotated clips. The second exposes substantial over-segmentation and motivates improved temporal modeling. Neither establishes end-to-end test performance. Score/margin thresholds are heuristics and cannot guarantee detection of every out-of-vocabulary chord.

## Repository structure

```text
guitar_chord_recognition.ipynb  # Workflow, outputs, plots, and interpretation
src/
  downloads.py                # Dataset acquisition and metadata
  inventory.py                # Recording consistency checks
  annotations.py              # JAMS and interval inspection
  labels.py                   # Explicit label mapping and baseline selection
  splits.py                   # Grouped splitting and class coverage
  manifests.py                # Local inventories and configuration exports
  audio.py                    # Audio loading, resampling, crop/pad
  features.py                 # STFT, chroma, training-only standardization
  sequences.py                # Full timelines, durations, window manifests
  segmentation.py             # Change detection, boundary metrics, grouping
  symbolic.py                 # Chord templates and musical explanations
  inference.py                # Sliding inference for a future trained CNN
  tracking.py                 # Opt-in W&B experiment tracking
  plots.py                    # Notebook figures
  playback.py                 # Bounded audio playback
  dataset.py                  # Compatibility exports only
  config.py                   # Shared paths and initial settings
tests/test_temporal.py        # Focused temporal and label-scope checks
data/                        # Local dataset; contents excluded from Git
models/                      # Local preprocessing config and future weights
```

## Setup and execution

Use Python 3.12. Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name guitar-chords --display-name "Python (Guitar Chords)"
python -m jupyterlab
```

Select **Python (Guitar Chords)** in VS Code or Jupyter and run the notebook top to bottom. Downloads and extracted files are reused. Audio metadata, selected inventories, sequence windows, and preprocessing settings are exported locally. Installation dependencies are initially unpinned; record exact versions and hardware before final experiments.

Run the focused checks:

```bash
python -m unittest discover -s tests -v
```

## Weights & Biases

```bash
wandb login
```

`src/tracking.py` records real experiments in the `guitar-chord-recognition` project. The notebook defaults to `WANDB_ENABLED = False` to run locally without uploading. Set it to `True` to sync the actual symbolic validation evaluation; use `training_callbacks(run)` for future Keras runs.

Record dataset version, class vocabulary, guitarist split, preprocessing statistics, architecture, random seed, window/stride, and smoothing settings. Compare validation macro-F1 and accuracy, time-weighted recognition, coverage, and boundary metrics. Store API keys outside notebooks and Git.

## Evaluation and next steps

- Train the MLP and CNN references with W&B tracking.
- Compare appropriate temporal contexts, overlap, and uncertainty thresholds.
- Consider a CNN + GRU if it improves measured validation performance.
- Evaluate the reserved guitarist once configurations are fixed.
- Report per-class metrics, time-weighted chord recognition, unknown coverage, and boundary precision/recall/F1.
- Test genuinely new recordings, silences, unsupported chords, and recording conditions; add data for rapid changes if necessary.
- Formalize additional musical knowledge in Prolog if useful, and measure the contribution of the hybrid system.

## Sources and contributions

See `CONTRIBUTORS.md`. Cite the dataset, course material, reused implementations, documentation, and AI assistance. Technical references: [GuitarSet annotation description](https://guitarset.weebly.com/), [librosa chroma](https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html), and [W&B Keras integration](https://docs.wandb.ai/models/integrations/keras).

## License

Original code and notebook content are licensed under MIT; see `LICENSE`. GuitarSet and other third-party materials retain their own licenses. Repository licensing does not change dataset redistribution conditions.

# Guitar Chord Timeline Recognition

Recognize a succession of guitar chords and their time boundaries using TensorFlow, audio features, and symbolic musical knowledge. The main deliverable is a step-by-step Jupyter notebook with reusable Python modules in `src/`.

## Objective and current scope

The target output for a complete recording is:

```text
start_s | end_s | chord | score
```

The system should report successive estimated chords and ambiguous regions instead of returning one class for the entire audio. `unknown` regions and vocabulary limitations must remain visible.

**Current status:** dataset inspection, grouped splitting, isolated-clip preprocessing, duration analysis, sliding-window manifests, a chroma change detector, and symbolic baseline evaluation are implemented. Four MLP and four CNN configurations have been trained and tracked in W&B. Centered CNN sliding-window inference and whole-recording temporal validation are implemented. Improved temporal training, GRU experiments, and final held-out evaluation remain to be completed. Current neural results concern isolated clips, not recognition of all chords in complete recordings.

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
| MLP, 12 mean chroma features → 64 ReLU units → 18 softmax outputs | Same 104 validation clips; learning rate 0.003, 2,002 parameters | Accuracy 89.4%; macro-F1 0.905 |
| CNN, filters 8/16, frequency-aware dense head | Same 104 validation clips; learning rate 0.001, 49,610 parameters | Accuracy 99.0% (103/104); macro-F1 0.980 |
| Chroma change detector | One training recording, 200 ms tolerance | 37 estimated vs 5 reference boundaries; boundary F1 0.143 |

The symbolic, MLP, and CNN results assume isolated annotated clips. Each neural reference is selected by validation macro-F1 among four configurations using seed 42; these results do not establish robustness across random seeds. The change detector exposes substantial over-segmentation and motivates improved temporal modeling. Neither establishes end-to-end test performance. Score/margin thresholds are heuristics and cannot guarantee detection of every out-of-vocabulary chord.

The best MLP weights are saved locally as `models/mlp/best.keras`, alongside the training-only chroma statistics and experiment configurations. [View the selected W&B run](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/7uicdbc9). The test guitarist remains reserved.

## CNN experiment and course concepts

Part 8 applies the CNN approach from the course's [practical 2, exercise 2.3](../en/practical2/practical2.md) to audio spectrograms:

- Input: globally standardized `1025 × 83 × 1` logarithmic STFT magnitudes, with statistics fitted on training clips only.
- A fixed, serialized crop retains frequencies from 0 to 4 kHz. This is an initial computation/representation tradeoff, not an experimentally proven optimum.
- Two `Conv2D → BatchNormalization → ReLU → MaxPooling2D` blocks learn local features. Time averaging retains frequency position before `Flatten → Dense(32) → Dropout(0.25) → Dense(18, softmax)`.
- Adam and sparse categorical cross-entropy train mini-batches of 32 through `tf.data` shuffle, batch, and prefetch. Validation is never shuffled or augmented.
- Training stops after 12 epochs without improving validation loss, at most 80 epochs, and restores the best validation-loss weights. Architecture selection uses validation macro-F1.

| Filters | Learning rate | Parameters | Epochs run / restored epoch | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 16 | 0.001 | 49,610 | 62 / 50 | 99.0% | 0.980 |
| 16 / 32 | 0.001 | 100,898 | 63 / 51 | 97.1% | 0.929 |
| 8 / 16 | 0.003 | 49,610 | 79 / 67 | 91.3% | 0.852 |
| 16 / 32 | 0.003 | 100,898 | 80 / 79 | 73.1% | 0.592 |

These observed runs favor the smaller CNN at learning rate 0.001. Its accuracy is 9.6 percentage points above the selected MLP on this validation set. The single error is `F:min → F:maj` on interval `03_SS2-88-F_comp:13`, with a softmax score of 0.832. High softmax scores can accompany errors and are not calibrated certainty. Only two F-minor examples are present in validation, so one error halves that class's recall.

The best model is saved as `models/cnn/best.keras`, with `best-config.json`, `normalization.json`, histories, per-class metrics, predictions, and run links. [View its W&B run](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/xoq42olt). The model artifact includes weights, normalization, and the complete inference configuration.

Dropout is active during training and disabled during evaluation, and batch normalization uses different training/evaluation behavior. These differences can contribute to validation scores exceeding training scores. More seeds and held-out musical material are needed to assess stability. The isolated-clip experiment uses one chord per annotated clip. Separate whole-recording recognition, boundary, and rejection results are reported below; they have different denominators and must not be confused with the 99.0% clip score.

## Whole-recording CNN timeline

Part 8 now produces `start_s | end_s | chord | score` for a complete audio file. It uses two-second windows centered every 0.1 s, the saved STFT geometry and training normalization, and zero padding outside the recording without shifting window centers. This is offline inference with roughly one second of future context, not a real-time or sub-100-ms recognition claim. A two-second window may contain multiple chords.

The raw decoder uses argmax. The filtered decoder averages three neighboring score vectors, requires maximum score ≥ 0.6 and top-two margin ≥ 0.1, and groups equal consecutive labels. Both mark windows with RMS ≤ 0.0001 as `unknown`. Score and silence thresholds are provisional heuristics. The segment score is a duration-weighted average of top softmax scores after smoothing, not calibrated confidence; silent windows receive score zero by convention.

Evaluation keeps all **30 validation accompaniment recordings, 360 performed intervals, 914.04 seconds, and 9,154 centered windows**. No test recordings or annotation-derived boundaries are passed to inference. The 18-class vocabulary covers only **28.5% of the annotated time**. Extensions, suspended chords, and rare excluded classes remain in the reference rather than being silently converted to major/minor.

| Temporal validation metric | Raw | Filtered |
| --- | ---: | ---: |
| Correct duration / supported chord duration | 87.6% | 84.4% |
| Prediction coverage on supported chord duration | 100.0% | 92.1% |
| Correct / accepted supported chord duration | 87.6% | 91.6% |
| Predicted known duration / full audio duration | 100.0% | 80.5% |
| `unknown` duration / unsupported chord duration | 0.0% | 24.1% |
| Boundary precision, ±200 ms | 0.237 | 0.216 |
| Boundary recall, ±200 ms | 0.470 | 0.564 |
| Boundary F1, ±200 ms | 0.315 | 0.313 |
| Matched / predicted / reference boundaries | 155 / 655 / 330 | 186 / 860 / 330 |

Durations use exact interval intersections. Aggregate ratios use summed seconds or one-to-one boundary matches, not average percentages per file. Identical successive supported labels, including grouped inversions, do not count as changes. Distinct detailed unsupported labels remain distinct reference states. Small annotation/audio rounding differences are tolerated up to 2 ms at the endpoint.

Filtering improves accuracy among retained supported predictions and rejects some unsupported regions, but reduces overall supported-time accuracy and does not improve boundary F1. The 860 predicted boundaries versus 330 annotated changes show over-segmentation. Most unsupported time still receives a known label, so `unknown` thresholds are not reliable out-of-vocabulary detection. The notebook shows the first alphabetical validation recording and a separately identified fully supported recording, both selected without looking for the best prediction score.

Results, timelines, configurations, and cached probabilities are saved under `models/cnn/temporal/`. [View the temporal W&B evaluation](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/agmkbt07). The evaluation artifact contains small CSV reports and configuration; raw audio remains local.

To apply the saved model to a local recording from the repository root:

```python
import json
import tensorflow as tf
from src.inference import predict_audio_timeline

model = tf.keras.models.load_model("models/cnn/best.keras", compile=False)
with open("models/cnn/best-config.json") as file:
    config = json.load(file)
timeline = predict_audio_timeline(model, "data/my_guitar.wav", config)
print(timeline)
timeline.to_csv("data/my_guitar_timeline.csv", index=False)
```

The function analyzes the whole file, including silence and ambiguous regions, but can name only the 18 trained chord classes. Multiple instruments or unseen recording conditions require separate validation. Shorter contexts require compatible training and normalization; changing the duration in this model's configuration is rejected if it changes the expected input shape.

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
  mlp.py                      # Compact chroma MLP architecture
  cnn.py                      # Frequency-aware spectrogram CNN architecture
  training.py                 # Shared fit, validation, selection, and persistence
  inference.py                # Centered windows and whole-audio CNN inference
  temporal_metrics.py         # Duration overlaps and boundary aggregation
  temporal_evaluation.py      # Full validation recordings and prediction cache
  tracking.py                 # Opt-in W&B experiment tracking
  plots.py                    # Notebook figures
  playback.py                 # Bounded audio playback
  dataset.py                  # Compatibility exports only
  config.py                   # Shared paths and initial settings
tests/                       # Temporal, normalization, serialization, and training checks
data/                        # Local dataset; contents excluded from Git
models/                      # Local preprocessing config and trained weights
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

Select **Python (Guitar Chords)** in VS Code or Jupyter and run the notebook top to bottom. Downloads and extracted files are reused. Audio metadata, selected inventories, sequence windows, and preprocessing settings are exported locally. Installation dependencies are initially unpinned; exact versions and execution platform from this CNN run are exported locally in `models/cnn/environment.json`. `RETRAIN_MLP = False` loads the completed local MLP reference when available; on a fresh checkout it trains it. Identical completed CNN runs are reused after checking tensor and configuration fingerprints, preventing duplicate W&B uploads.

Run the focused checks:

```bash
python -m unittest discover -s tests -v
```

## Weights & Biases

```bash
wandb login
```

`src/tracking.py` records real experiments in the `guitar-chord-recognition` project. Set `WANDB_ENABLED = False` to run locally without uploading, or `True` to sync experiments. Parts 7 and 8 use `MLP_WANDB_ENABLED` and `CNN_WANDB_ENABLED` for their Keras runs and record epoch metrics, validation results, model weights, and normalization statistics as artifacts.

The separate `TEMPORAL_WANDB_ENABLED` switch controls the whole-recording evaluation run, its metrics, per-recording table, and CSV artifact. Record dataset version, class vocabulary, guitarist split, preprocessing statistics, architecture, random seed, window/stride, and smoothing settings. Compare validation macro-F1 and accuracy, time-weighted recognition, coverage, and boundary metrics. Store API keys outside notebooks and Git.

## Evaluation and next steps

- Repeat controlled experiments across random seeds and evaluate appropriate audio augmentations.
- Compare compatible temporal contexts, overlap, and decoding; address observed over-segmentation and limited vocabulary coverage.
- Consider a CNN + GRU if it improves measured validation performance.
- Evaluate the reserved guitarist once configurations are fixed.
- Report per-class metrics, time-weighted chord recognition, unknown coverage, and boundary precision/recall/F1.
- Test genuinely new recordings, silences, unsupported chords, and recording conditions; add data for rapid changes if necessary.
- Formalize additional musical knowledge in Prolog if useful, and measure the contribution of the hybrid system.

## Sources and contributions

See `CONTRIBUTORS.md`. Cite the dataset, course material, reused implementations, documentation, and AI assistance. Technical references: [Keras Conv2D](https://keras.io/api/layers/convolution_layers/convolution2d/), [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [TensorFlow tf.data](https://www.tensorflow.org/guide/data), [GuitarSet annotation description](https://guitarset.weebly.com/), [librosa chroma](https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html), and [W&B Keras integration](https://docs.wandb.ai/models/integrations/keras).

## License

Original code and notebook content are licensed under MIT; see `LICENSE`. GuitarSet and other third-party materials retain their own licenses. Repository licensing does not change dataset redistribution conditions.

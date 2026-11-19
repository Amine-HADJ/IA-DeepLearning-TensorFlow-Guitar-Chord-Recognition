# Guitar Chord Timeline Recognition

An academic TensorFlow audio project estimating `start_s | end_s | chord | score` over a complete guitar recording. The main deliverable is [`guitar_chord_recognition.ipynb`](guitar_chord_recognition.ipynb), with reusable functions in `src/`.

The neural vocabulary contains **18 major/minor chords**. Recognizing successive supported chords is implemented; recognizing every possible guitar chord is not established. Softmax scores, musical affinities, and theoretical explanations are not calibrated certainty or acoustic note transcription.

## Current result and scope

Parts **1–10** implement data inspection, grouped splitting, preprocessing, symbolic/MLP/CNN references, whole-recording inference, controlled experiments, and a measured neural/symbolic comparison. Part **11** now evaluates the frozen system on guitarist 05. Part **12** demonstrates an external recording, and part **13** presents conclusions and limitations. Part **14** documents sources, assistance, licenses, and reproducibility.

The current selected classifier is a **49,610-parameter CNN**, trained with **one-second** clips and gain/noise augmentation. Inference uses a **0.2-second step**, three-window score smoothing, maximum score ≥ 0.6, top-two margin ≥ 0.1, and an RMS silence threshold of 0.0001. It reaches **85.4% supported-time accuracy** and **0.369 boundary F1 at ±200 ms** over all 30 complete validation accompaniment recordings. Boundary over-segmentation remains substantial: 846 predicted versus 330 annotated changes.

The figures above are validation results; the separate final test is reported below. The vocabulary covers only **28.5% of annotated time**; most complex/unsupported time is still assigned a known class by the neural model.

## Dataset, cleaning, and split

[GuitarSet 1.1.0](https://zenodo.org/records/3371780), DOI `10.5281/zenodo.3371780`, is licensed under **CC BY 4.0**. Cite Xi et al., *GuitarSet: A Dataset for Guitar Transcription*, ISMIR 2018. The official [dataset description](https://guitarset.weebly.com/) explains the recording and annotation procedure.

The notebook downloads official archives with fixed MD5 verification and checks archive extraction paths:

| Archive | Approximate size |
| --- | ---: |
| Microphone mono audio | 656.9 MB |
| Pickup mono mix audio | 683.1 MB |
| JAMS annotations | 39.1 MB |

There are 360 interpretations by six guitarists, 720 selected audio captures, and 360 JAMS files. Experiments use microphone audio. Paired captures and all segments of a recording stay in the same split. The inventory checks missing annotations, unreadable audio, capture pairs, finite timestamps, and label availability; the current files have no detected missing or invalid entries in those checks.

Performed accompaniment annotations provide 2,160 intervals. Exact simple major/minor mapping accepts 898, then class-coverage eligibility retains **838 intervals / 18 classes**. Inversions are grouped; extensions, suspended/incomplete chords, and insufficiently represented classes are excluded from the neural reference. Their original labels remain on the complete temporal reference.

| Split | Guitarists | Selected isolated intervals |
| --- | --- | ---: |
| Train | 00, 01, 02, 04 | 612 |
| Validation | 03 | 104 |
| Test | 05 | 122 |

**Protocol limitation:** class eligibility and guitarist coverage were inspected across the corpus, including test labels/metadata, before fixing the 18-class task. Test audio/features were inspected/prepared, but predictive test scores were computed only after freezing the selected system and were not used for model selection. This is a guitarist-held-out predictive evaluation, not a fully metadata-blind test. Players share musical material, so guitarist-held-out results do not establish unseen-song generalization. A new external corpus after freezing the vocabulary and parameters would provide stronger independence.

Performed chord annotations are inferred from note annotations using segmentation and root from the lead sheet. Their boundaries are references with limitations, not independently measured exact acoustic onset times.

## Processing and model design

- Mono audio is resampled to 22,050 Hz. Long isolated intervals are center-cropped, and short intervals padded within their annotation; the following chord is not borrowed.
- Logarithmic STFT magnitudes use `n_fft=2048`, `hop_length=512`, and `center=False`. Global standardization is fitted on **training clips only**. Each context duration has its own geometry/statistics; validation/test statistics are not fitted.
- The compact MLP receives 12 mean chroma values. The CNN receives the spectrogram and keeps frequencies up to 4 kHz through a crop inside the saved model.
- The CNN uses two `Conv2D → BatchNormalization → ReLU → MaxPooling2D` blocks (8/16 filters), time averaging while retaining frequency position, then `Flatten → Dense(32) → Dropout(0.25) → Dense(18, softmax)`.
- Training uses Adam, sparse categorical cross-entropy, mini-batches with `tf.data`, and early stopping on validation loss with restoration of the best weights. Macro-F1 gives equal weight to each class for reference model selection.
- Offline temporal inference centers windows over the whole audio and pads outside file boundaries without moving the centers. Window scores are smoothed, uncertain/inactive decisions become `unknown`, and equal consecutive decisions are grouped. A 0.2 s step is not a guarantee of 0.2 s boundary accuracy.

## Measured experiments

The initial two-second reference comparison uses the same 104 isolated validation clips:

| Reference | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Musical templates | 85.6% | 0.850 |
| Selected MLP | 89.4% | 0.905 |
| Selected two-second CNN | 99.0% | 0.980 |

Part 9 compares 0.5/1/2-second contexts and seeds 42/7/21, with eight new trainings and the checked original two-second/seed-42 reference. Architecture, learning rate 0.001, batch size 32, maximum 80 epochs, and patience 12 are fixed.

| Context | Mean clip accuracy ± sample SD | Mean macro-F1 ± sample SD |
| --- | ---: | ---: |
| 0.5 s | 93.9% ± 1.1 points | 0.922 ± 0.016 |
| 1 s | 98.4% ± 2.0 points | 0.985 ± 0.022 |
| 2 s | 98.1% ± 2.5 points | 0.978 ± 0.022 |

Three seeds describe training variability, not uncertainty across new guitarists. One-second and two-second means are close relative to that variation. A 24-configuration temporal grid uses seed 42 for each context, two steps and four decoding modes; it does not choose the luckiest seed per duration.

A same-size augmentation ablation compares clean+clean with clean+gain/noise: 1,224 examples but only 612 independent training intervals in both conditions. Gain is −3 to +3 dB; white-noise SNR is 25–35 dB. Duration/pitch and labels stay unchanged, silence remains silent, normalization uses clean training data, and validation stays clean. Actual early-stopping durations differ and are recorded.

The augmented candidate has 98.1% clip accuracy / 0.971 macro-F1, but those clip scores are not temporal recognition scores. Its supported-time accuracy improves from the part-8 filtered reference's 84.4% to 85.4%, and boundary F1 from 0.313 to 0.369. General robustness on genuinely noisy external recordings remains unverified.

## Part 10: explicit knowledge and hybrid comparison

`src/music_theory.py` defines pitch classes, chord intervals, and theoretical explanations: major `[0, 4, 7]`, minor `[0, 3, 7]`, for example `A:min → A, C, E`. Chroma profiles are compared to the same 18 theoretical triads using cosine similarity. A fixed-temperature softmax (0.05) produces normalized affinities, not calibrated probabilities.

Hybrid decision weights are `(1 − alpha) × neural weights + alpha × musical affinities`. Rule-assisted variants veto hypotheses with cosine support below 0.6; the unmodified neural reference does not apply that veto. The four pipelines share the same one-second model, windows, decoder, class vocabulary, 104 isolated validation intervals, and 30 complete validation files. This is a knowledge/rule implementation in Python; a separate Prolog engine is not required by the rubric.

| Pipeline | Supported-time accuracy | Supported coverage | Unsupported rejection | Boundary F1 |
| --- | ---: | ---: | ---: | ---: |
| cnn | 85.4% | 91.4% | 24.8% | 0.369 |
| symbolic | 48.9% | 50.6% | 73.7% | 0.259 |
| hybrid_025 | 71.8% | 74.2% | 63.0% | 0.321 |
| hybrid_050 | 69.1% | 71.0% | 67.1% | 0.312 |

The **CNN alone remains selected** under the declared policy: maximize boundary F1 subject to supported accuracy ≥ 80%, supported coverage ≥ 85%, and unsupported rejection ≥ 15%. Rule-assisted variants reject more unsupported material but also abstain on too many supported chords. They do not improve overall recognition in this experiment.

The symbolic contribution is inspectability and an explicit rejection/coverage tradeoff: traces record neural and musical candidates, theoretical notes, cosine support and the applied rule. Theoretical notes and relative chroma mass must not be presented as acoustically transcribed notes. The 144-profile exploratory dictionary in part 6 does not mean that the hybrid or CNN reliably recognizes 144 chords.

Duration recognition uses exact annotation/prediction overlaps; aggregates sum seconds before ratios. Prediction coverage refers to all audio, including tiny rounded annotation tails. Boundary metrics use one-to-one matching at ±200 ms, omit endpoints, and avoid false changes between identical supported labels/inversions. Unsupported detailed labels remain distinct. The whole-recording validation lasts 914.04 seconds; unsupported reference duration is never silently discarded from reporting.

[Hybrid W&B evaluation](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/y7exfwtu) · [Controlled W&B comparison](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/xzs49wut)

## Final frozen test — part 11

The model, preprocessing, decoder, and part-10 selection were fingerprinted before test inference. The final evaluator refuses silent reuse after these files change. It performs no training, normalization fitting, threshold search, or new model selection.

| Metric | Validation | Final test, guitarist 05 |
| --- | ---: | ---: |
| Isolated intervals | 104 | 122 |
| Isolated-clip accuracy | 98.1% | **94.3% (115/122)** |
| Isolated-clip macro-F1 | 0.971 | **0.918** |
| Complete accompaniment recordings | 30 | 30 |
| Supported-time accuracy | 85.4% | **85.7%** |
| Supported prediction coverage | 91.4% | 90.7% |
| Unsupported rejection | 24.8% | 32.4% |
| Vocabulary coverage of audio duration | 28.5% | 39.4% |
| Boundary precision / recall, ±200 ms | 0.257 / 0.658 | 0.273 / 0.706 |
| Boundary F1 | 0.369 | **0.394** |

Seven isolated-clip errors include major/minor confusion. Only three A-minor test examples are available, two of which are misclassified, so per-class estimates can be fragile. The final system still predicts 852 boundaries for 330 annotated changes; most unsupported time is not rejected. Test temporal scores describe a different supported-duration mix from validation and do not imply universal recognition.

Reports, per-class metrics, predictions, probabilities, timelines, and `frozen_system.json` are stored in `models/final_test/`. Rerunning the same frozen protocol reproduces the evaluation and reuses temporal predictions; it is not permission to tune using the observed test scores. A new selection/model requires a new independent evaluation dataset.

[Final test W&B run](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/ubbg97bt)

## Run and inspect

Use Python 3.12 and run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name guitar-chords --display-name "Python (Guitar Chords)"
python -m jupyterlab
```

Select that kernel in VS Code/Jupyter and **run all cells from the beginning**. Part 10 intentionally uses the previous sections' variables; running its cells in a fresh kernel without setup can raise `NameError`. Top-level dependency versions are pinned to the validated environment; this is not a complete transitive lock or a guarantee across all hardware/platforms.

`WANDB_ENABLED` is the single visible switch in section 1. Set it to `False` for a fully local execution. With it enabled, run `wandb login` first; credentials stay outside the repository. Completed neural runs are reused only after matching tensors/configuration. Explicit evaluation cells log real evaluations and may create another run on rerun. Data and generated model/cache artifacts are excluded from Git.

```bash
python -m unittest discover -s tests -v
```

Part 12 uses the frozen system directly:

```python
from src.demo import analyze_recording

timeline, summary, csv_path = analyze_recording("data/my_guitar.wav", "data/demo_outputs")
```

In the notebook, change only `NEW_AUDIO_PATH` (for example `Path("/absolute/path/my_guitar.wav")`). The cell plays the audio, displays all segments and their timeline, and saves CSV predictions plus JSON provenance. If the file is absent it prints an instruction and continues. Inputs and outputs stay local; no demo audio is uploaded to W&B. No accuracy is computed without reference labels.

The demonstration now uses [G–C–D Chord by Valentin Sosnitskiy](https://freesound.org/people/ValentinSosnitskiy/sounds/527783/) (Freesound, CC0), downloaded as `data/my_guitar.wav`. The frozen system processes 38.75 seconds into 14 segments. The principal predicted chords are G major, C major, and D major, consistent with the author's description. Abstentions total 3.95 seconds (10.2%). G minor at 36.2–37.8 seconds is a possible major/minor confusion requiring listening and independent annotation. No external accuracy is claimed without time-aligned reference labels.

A separate synthetic signal was used only for technical checks of whole-file coverage, exports, and frozen-model integrity; it is not real-guitar performance evidence.

The model, class order, preprocessing, and decoder files must remain associated. `models/hybrid/selection.json` records the part-10 choice; for this experiment it retains the unmodified CNN. `src/hybrid_inference.py` offers optional rule traces for future demonstrations. Neither path guarantees correct labels for multiple instruments or unsupported chords.

## Code map and review

| Responsibility | Main modules |
| --- | --- |
| Acquisition / inspection | `downloads`, `inventory`, `annotations` |
| Eligibility / split / exports | `labels`, `splits`, `manifests` |
| Audio / representations | `audio`, `features`, `sequences` |
| Neural architectures / experiment lifecycle | `mlp`, `cnn`, `training`, `context_experiments` |
| Temporal decisions / metrics / cache | `inference`, `segmentation`, `temporal_metrics`, `prediction_cache`, `temporal_evaluation`, `temporal_search`, `final_evaluation` |
| Explicit knowledge / hybrid | `music_theory`, `symbolic`, `hybrid`, `hybrid_inference`, `hybrid_evaluation` |
| Local-file demonstration | `demo` |
| Presentation / tracking | `plots`, `playback`, `tracking` |

The review removed obsolete `… 2.py`/README copies after backup, centralized shared musical facts and cached predictions, unified confusion matrices, and separated class/split calculations from notebook presentation. Formatting and individual function documentation were clarified. Invalid splits/file inventories raise explicit errors even when Python assertions are disabled. Tests cover leakage prevention, training normalization, serialization, window alignment, multiple regions/silence, interval metrics, augmentation, selection constraints, and rule/fusion limits.

## Assignment checklist and remaining work

| Criterion | Current evidence / remaining action |
| --- | --- |
| Problem and data — 4 pts | Source/version/license, cleaning inventory, task/split/coverage limitations documented. |
| Model and training — 6 pts | MLP/CNN references, controlled hyperparameters, seeds, augmentation, learning curves and W&B. GRU remains an optional further experiment. |
| Evaluation and analysis — 4 pts | Validation metrics, per-class reports, confusion matrices, timeline and hybrid tradeoffs. Final frozen test results are reported in part 11; new external-recording behavior remains to verify. |
| Code and report — 4 pts | Modular code, reviewed notebook/README, tests, pinned top-level environment and sources. Conclusions, documented contributions, assistance, and sources are included. |
| Demo — 2 pts | Local-file playback, timeline and export demonstrated on an external Freesound recording; the result is qualitative without independent annotations. |
| Symbolic bonus — up to 2 pts | Explicit musical knowledge, rules, explanations and measured CNN/rules/hybrid comparison. The instructor determines credit; no automatic grade is claimed. |

Further work concerns broader chord vocabulary, improved boundary modeling, and new independent evaluation data. The frozen test report records the results of the submitted system.

## Conclusions

The selected compact CNN achieves 94.3% isolated-clip accuracy (115/122) and 0.918 macro-F1 on guitarist 05. Supported-time accuracy is 85.7% and boundary F1 is 0.394 at ±200 ms. Isolated classification, duration recognition, and change localization are different tasks; their scores are not interchangeable.

The neural pipeline remains preferred under the declared policy. Musical rules improve inspectability and reject more unsupported material, but the tested hybrids lose too much supported coverage. The external demonstration supports usability and qualitative transfer, not a new accuracy claim.

The principal limits are 18-class coverage (39.4% of annotated test duration), 852 predicted versus 330 reference changes, uncalibrated scores, and limited corpus diversity. Future work should prioritize genuinely new annotated chords/recordings and temporal modeling such as CNN+GRU, evaluated independently rather than retuned against the reported test.

## Sources, contributions, and licenses

See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for documented contributions and assistance. The project follows local `project.md` and the course's practical 2, exercise 2.3. Code, experiments and prose were developed with Codex assistance, as documented in notebook part 14.

Primary references: [GuitarSet](https://guitarset.weebly.com/), [Zenodo record](https://zenodo.org/records/3371780), [Keras Conv2D](https://keras.io/api/layers/convolution_layers/convolution2d/), [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [tf.data](https://www.tensorflow.org/guide/data), [librosa chroma](https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html), [W&B Keras](https://docs.wandb.ai/models/integrations/keras).

Original code/notebook content is MIT licensed; see [`LICENSE`](LICENSE). GuitarSet and other third-party material retain their separate licenses.

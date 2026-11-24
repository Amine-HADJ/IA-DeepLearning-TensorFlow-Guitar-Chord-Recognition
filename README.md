# Guitar Chord Timeline Recognition

**Class:** 5ETI

**Module:** IA Deep Learning / Machine Learning

**Team:** Amine HADJ-HAMDRI, Simon Yang, Yassine Belbachir, Stanislas Sassolas, Mehdi Abd-Ali

An academic TensorFlow audio project estimating `start_s | end_s | chord | score` over a complete guitar recording. The main deliverable is [`guitar_chord_recognition.ipynb`](guitar_chord_recognition.ipynb), with reusable functions in `src/`.

The neural vocabulary contains **18 major/minor chords**. Recognizing successive supported chords is implemented; recognizing every possible guitar chord is not established. Softmax scores, musical affinities, and theoretical explanations are not calibrated certainty or acoustic note transcription.

## Problem statement, objectives, and scope

The objective is to identify successive guitar chords and estimate their time intervals in an audio file. This combines two different problems: classifying the harmony inside a short excerpt and locating changes throughout a recording. We therefore evaluate isolated-chord recognition and temporal recognition separately.

We chose guitar audio because it connects the course's classification and convolution concepts to a concrete signal-processing problem. Simultaneously played strings produce overlapping fundamentals and harmonics; recognizing a chord requires interpreting their combined spectral structure. Music theory also provides explicit knowledge against which neural predictions can be compared.

The implementation follows this pipeline:

```text
Audio file → mono / resampling → sliding windows → log-STFT
           → training-based standardization → TensorFlow CNN
           → smoothing / abstention → start, end, chord, score
```

The submitted implementation is organized around a runnable notebook, supported by Python modules in `src/`. This README is the experimental report; the notebook contains the step-by-step calculations, figures, listening examples, and observed outputs. The local-file demonstration accepts a new recording and exports its estimated chord timeline.

The selected classifier is a **49,610-parameter CNN**, trained with **one-second** clips and gain/noise augmentation. Inference uses a **0.2-second step**, three-window score smoothing, maximum score ≥ 0.6, top-two margin ≥ 0.1, and an RMS silence threshold of 0.0001. It reaches **85.4% supported-time accuracy** and **0.369 boundary F1 at ±200 ms** over all 30 complete validation accompaniment recordings. Boundary over-segmentation remains substantial: 846 predicted versus 330 annotated changes.

The figures above are validation results; the separate final test is reported below. The vocabulary covers only **28.5% of annotated validation time**; most complex/unsupported time is still assigned a known class by the neural model.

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

![Grouped dataset split and chord frequencies](docs/figures/dataset-split.png)

*Figure 1 — Notebook output: selected interval counts and class frequencies after the guitarist-based split. Every target class is present in the three splits, but minority-class evaluation remains limited by small counts.*

**Protocol limitation:** class eligibility and guitarist coverage were inspected across the corpus, including test labels/metadata, before fixing the 18-class task. Test audio/features were inspected/prepared, but predictive test scores were computed only after freezing the selected system and were not used for model selection. This is a guitarist-held-out predictive evaluation, not a fully metadata-blind test. Players share musical material, so guitarist-held-out results do not establish unseen-song generalization. A new external corpus after freezing the vocabulary and parameters would provide stronger independence.

Performed chord annotations are inferred from note annotations using segmentation and root from the lead sheet. Their boundaries are references with limitations, not independently measured exact acoustic onset times.

### Why these data and these labels?

GuitarSet provides real guitar recordings, timed annotations, multiple performers, and a documented license. These properties make supervised training and timestamp-based evaluation possible. The selected archives total approximately **1.38 GB**, but their storage size must not be confused with independent training diversity: microphone and pickup captures represent the same performances.

| Decision | Motivation and consequence |
| --- | --- |
| Use microphone recordings | A microphone recording is closer to the intended input of a user recording a guitar. Using one capture type also avoids mixing acquisition conditions in the initial comparison. This does not establish robustness to arbitrary microphones. |
| Keep accompaniment performances for training | The target is a simultaneously played chord. Solo performances may follow the same harmony without sounding the complete chord at each moment. They remain in the inventory but are excluded from this classifier's training set. |
| Use performed rather than instructed chord labels | Performed annotations aim to describe what was played; instructed annotations describe the intended harmony. The two can differ, particularly for extensions or missing notes. Performed annotations still inherit the dataset's annotation limitations. |
| Group inversions of a simple triad | The first task identifies the root and major/minor quality, rather than the bass voicing. Original labels are retained so this simplification remains traceable. |
| Exclude complex or incomplete labels from isolated training | Relabeling a suspended or seventh chord as an exact major/minor triad would introduce ambiguous supervision. Such intervals remain in the complete-recording evaluation to expose the vocabulary's limitations. |
| Require at least 20 intervals, six recordings, and four guitarists per class | These preliminary thresholds reduce extremely sparse classes and classes dominated by too few performances. They retain 18 of the 24 possible simple major/minor classes; they are eligibility rules, not evidence that 20 examples are sufficient for generalization. |
| Separate guitarists across splits | Randomly splitting windows could place very similar excerpts from the same recording in both training and evaluation. Holding out performers tests transfer to another player while keeping related captures together. It does not remove the shared-composition limitation described above. |

Class frequencies remain unequal. We report macro-F1 alongside accuracy so that frequent major chords cannot dominate the interpretation of classifier performance. Filtering and augmentation do not create additional independent performers.

## Preprocessing and representation choices

Each annotated training interval produces one mono excerpt, initially two seconds long. Longer intervals are center-cropped; shorter intervals are zero-padded without borrowing audio from the next chord. Fixed dimensions allow batching, while central cropping reduces exposure to annotation transitions. The tradeoff is that some attacks and resonances are lost, and padding can reveal interval duration. Context length is therefore investigated experimentally rather than assumed to be optimal.

| Processing choice | Reason for the choice | Limitation |
| --- | --- | --- |
| Mono, 22,050 Hz | A common sampling rate gives identical input geometry and reduces computation compared with the original 44,100 Hz recordings. Stereo localization is not required for this task. | High-frequency information above the new Nyquist limit is removed. |
| STFT, Hann window, `n_fft=2048`, `hop_length=512`, `center=False` | A time-frequency representation exposes harmonics and their evolution. At this sampling rate, the transform has approximately 10.8 Hz bin spacing and a 23.2 ms hop; the window spans about 92.9 ms. | This is a fixed resolution tradeoff, not a guarantee of equally precise chord boundaries. |
| `log1p` of spectral magnitude | Compress the amplitude range so strong spectral peaks do not dominate the numerical representation as much. | This is not perceptual loudness calibration. |
| Global training mean and standard deviation | Put features on a common numerical scale for optimization without fitting to validation or test data. | A global standardization does not remove recording-domain differences. |

The transformation is `X_standardized = (log1p(abs(STFT(audio))) - train_mean) / train_std`. Each tested context duration uses statistics fitted on its own **clean training clips only**, then reused unchanged for validation, test, augmented clips, and new audio. Validation and test therefore need not have mean zero or standard deviation one. The final one-second spectrogram has shape **1025 × 40 × 1** before the frequency crop inside the CNN.

![Audio waveform, logarithmic spectrogram and standardized spectrogram](docs/figures/audio-preprocessing.png)

*Figure 2 — Notebook output: the initial two-second representation, shown before the context-duration comparison. STFT exposes spectral structure; standardization changes the numerical scale, not the chord label or time-frequency geometry. The final experiment uses one-second inputs.*

## Model design and training rationale

### Establishing meaningful references

We first evaluate musical templates using chroma features and cosine similarity. This gives a non-neural reference based on explicit chord composition and tests how far pitch-class evidence alone can go.

The MLP then receives **12 time-averaged chroma values**, one per pitch class. It tests whether a small learned classifier improves on fixed templates. We compare hidden layers `[64]` and `[64, 32]`, with learning rates 0.001 and 0.003. The selected MLP has 2,002 parameters. Averaging makes this representation compact but discards temporal detail and octave-specific spectral structure.

The CNN receives the log-STFT spectrogram, retaining richer information about harmonic patterns over time. Convolution shares local filters across the representation, making it more economical than connecting every spectrogram value directly to a wide dense layer. For example, flattening the initial `1025 × 83` spectrogram into 128 dense units would require **10,889,728 parameters in that first layer alone**. This is why the MLP reference uses chroma rather than the flattened spectrogram.

The comparison evaluates **complete representation–classifier pipelines**: the CNN's gain over the MLP cannot be attributed to convolution alone because the input representations differ.

### Why this compact CNN?

```text
Log-STFT input
  → fixed frequency crop: 0–4 kHz
  → Conv2D(8, 5×3) → BatchNormalization → ReLU → MaxPool(2×2)
  → Conv2D(16, 3×3) → BatchNormalization → ReLU → MaxPool(2×2)
  → average over time, retaining frequency positions
  → Flatten → Dense(32, ReLU) → Dropout(0.25)
  → Dense(18, softmax)
```

| Component | Design rationale |
| --- | --- |
| Two convolution blocks | Learn local spectral and temporal combinations while limiting model capacity for a small dataset. A larger 16/32-filter alternative is compared rather than assumed to be better. |
| Frequency crop at 4 kHz | Concentrate computation on lower harmonics while retaining substantial harmonic information. The crop is stored inside the model so inference applies the same restriction. No separate cutoff ablation establishes that 4 kHz is optimal. |
| Batch normalization and ReLU | Normalize intermediate activations during training and introduce nonlinear decision boundaries. These are architectural choices, not independently measured gains in this study. |
| Max pooling | Reduce intermediate spatial dimensions and the size of subsequent layers. The resulting loss of detail is a tradeoff. |
| Time averaging while preserving frequency position | Reduce dependence on the exact time of a strum within the excerpt while keeping absolute frequency information relevant to chord identity. Global averaging over both axes would also discard frequency position. |
| Small dense layer and dropout | Combine extracted features into a chord decision while limiting capacity and discouraging dependence on individual hidden activations. Dropout is active during training, not during prediction. |
| 18-way softmax | Produce one score per mutually exclusive target chord. The highest score selects the class; it is not calibrated certainty. `unknown` is a downstream abstention decision, not a nineteenth trained class. |

The selected network has **49,610 total parameters**, including batch-normalization state. A modest model is appropriate to 612 source training intervals and is practical to retrain for controlled experiments. We do not claim that this architecture is universally optimal.

### Optimization and experiment control

Training uses **Adam** with sparse categorical cross-entropy: labels are integer class identifiers and each training excerpt has one target chord. Adam is a practical adaptive optimizer; no SGD-versus-Adam comparison is claimed. The CNN grid compares learning rates **0.001/0.003** and filters **8/16 versus 16/32**. The batch size stays at **32**, the maximum at **80 epochs**, and early stopping monitors validation loss with patience **12**, restoring the best weights. These fixed batch/epoch settings bound computation and make comparisons easier; they were not exhaustively optimized.

Validation loss controls when to stop fitting an individual model. **Validation macro-F1** ranks the initial classifiers, because all 18 classes should contribute equally despite imbalance. The later whole-recording selection uses temporal criteria, since the best isolated classifier need not yield the best timeline.

Training examples are shuffled through `tf.data`, then batched and prefetched; evaluation ordering remains fixed. W&B records configurations, training/validation curves, evaluation metrics, and model artifacts so comparisons remain traceable. Seeds and tensor/configuration fingerprints identify experiments and prevent accidental reuse of incompatible cached results. W&B supports comparison and provenance; it does not select a scientifically valid protocol on its own.

## Measured experiments

The initial two-second reference comparison uses the same 104 isolated validation clips:

| Reference | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Musical templates | 85.6% | 0.850 |
| Selected MLP | 89.4% | 0.905 |
| Selected two-second CNN | 99.0% | 0.980 |

The initial CNN grid explains the choice of the smaller network and learning rate:

| Filters | Learning rate | Total parameters | Validation macro-F1 |
| --- | ---: | ---: | ---: |
| 8 / 16 | 0.001 | 49,610 | **0.980** |
| 16 / 32 | 0.001 | 100,898 | 0.929 |
| 8 / 16 | 0.003 | 49,610 | 0.852 |
| 16 / 32 | 0.003 | 100,898 | 0.592 |

The smaller CNN at 0.001 obtains the best initial macro-F1 while using fewer parameters. Increasing capacity or the learning rate does not improve these runs. This observation motivates the compact reference; it does not, by itself, prove that every poorer result is caused by overfitting.

Part 9 compares 0.5/1/2-second contexts and seeds 42/7/21, with eight new trainings and the checked original two-second/seed-42 reference. Architecture, learning rate 0.001, batch size 32, maximum 80 epochs, and patience 12 are fixed.

| Context | Mean clip accuracy ± sample SD | Mean macro-F1 ± sample SD |
| --- | ---: | ---: |
| 0.5 s | 93.9% ± 1.1 points | 0.922 ± 0.016 |
| 1 s | 98.4% ± 2.0 points | 0.985 ± 0.022 |
| 2 s | 98.1% ± 2.5 points | 0.978 ± 0.022 |

The one-second context is a compromise: it provides more harmonic evidence than 0.5 seconds while mixing less surrounding audio than a two-second context near a transition. Its mean isolated macro-F1 is the highest here, but that small advantage alone is insufficient to establish superiority. The choice is also checked on complete validation recordings using the temporal selection policy below.

Three seeds describe training variability, not uncertainty across new guitarists. One-second and two-second means are close relative to that variation. A 24-configuration temporal grid uses seed 42 for each context, two steps and four decoding modes; it does not choose the luckiest seed per duration.

A same-size augmentation ablation compares clean+clean with clean+gain/noise: 1,224 examples but only 612 independent training intervals in both conditions. Gain is −3 to +3 dB; white-noise SNR is 25–35 dB. Duration/pitch and labels stay unchanged, silence remains silent, normalization uses clean training data, and validation stays clean. Actual early-stopping durations differ and are recorded.

The augmented candidate has 98.1% clip accuracy / 0.971 macro-F1, but those clip scores are not temporal recognition scores. Its supported-time accuracy improves from the part-8 filtered reference's 84.4% to 85.4%, and boundary F1 from 0.313 to 0.369. General robustness on genuinely noisy external recordings remains unverified.

![Validation accuracy and macro-F1 across context durations and seeds](docs/figures/context-comparison.png)

*Figure 3 — Notebook output: the three training seeds for each context duration. The one- and two-second results are close relative to training variability; temporal validation, rather than this plot alone, determines the deployed context.*

### Why augmentation and sliding-window decoding?

Gain and noise augmentation target variation in recording level and mild background noise without changing the chord label. Pitch shifting is not used in this experiment, avoiding an additional label-transposition pipeline. The clean+clean control keeps the number of training examples equal, so the ablation does not merely compare one copy with two copies of each source.

| One-second training condition | Clip macro-F1 | Supported-time accuracy | Boundary F1 | Unsupported rejection |
| --- | ---: | ---: | ---: | ---: |
| Clean + repeated clean | 0.925 | 81.5% | 0.365 | 32.4% |
| Clean + gain/noise | **0.971** | **85.4%** | **0.369** | 24.8% |

Augmentation improves supported-chord recognition in this controlled comparison, but reduces rejection of unsupported material. It is retained under the declared selection constraints, not presented as an improvement on every metric. The comparison concerns one seed and mild synthetic perturbations, not demonstrated robustness to all recording conditions.

At inference, the annotation boundaries are unavailable. We therefore scan the entire recording with centered one-second windows. A 0.2-second step provides overlapping observations; three-window smoothing reduces isolated fluctuations. Decisions with insufficient maximum score, top-two margin, or audio energy become `unknown`, then equal consecutive labels are merged into intervals. The classifier still emits one chord per window: rapid changes can mix several chords inside its context.

The validation grid compares two steps and four decoding modes over three context durations. Selection maximizes **boundary F1**, subject to supported-time accuracy ≥ 80%, supported coverage ≥ 85%, and unsupported rejection ≥ 15%. These constraints avoid improving change detection simply by accepting too many wrong classes or abstaining almost everywhere. The retained step and thresholds are empirical validation choices, not acoustic laws. Centered windows use future audio, so the implementation is an **offline** analyzer rather than a demonstrated real-time system.

### Final selected training run

The final classifier is `cnn-1s-gain_noise-seed42`, with one-second inputs, 8/16 convolution filters, learning rate 0.001, dropout 0.25, and batch size 32. It trains on 1,224 examples derived from **612 source intervals**; validation uses 104 clean intervals from a separate guitarist.

| Training observation | Recorded value |
| --- | ---: |
| Maximum epoch budget | 80 |
| Epochs actually completed | **58** |
| Best validation-loss epoch, counted from 1 | **46** |
| Early-stopping patience | 12 epochs |
| Measured training duration | **30.37 s** |
| Validation accuracy with restored best weights | 98.1% |
| Validation macro-F1 with restored best weights | 0.971 |

Training stops after twelve further epochs without a new best validation loss. The retained model therefore uses the weights from epoch 46, rather than the weights at epoch 58. Duration is the recorded fit time for this run on the experiment machine; it is not the time to download, preprocess, execute the complete notebook, or retrain on another machine.

![Loss and accuracy exported from the final W&B run](docs/figures/wandb-final-training.png)

*Figure 4 — Export plotted from the actual history of [W&B run 9e5y6zzs](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/9e5y6zzs), with epoch numbers converted to a one-based scale. Both loss and accuracy improve markedly early in training and then flatten. The dashed line marks the weights restored by early stopping. The W&B history was checked against the saved local Keras history; this is an export of tracked values, not a dashboard screenshot. [Exported values](docs/figures/wandb-final-training.csv).*

## Symbolic knowledge and hybrid comparison

`src/music_theory.py` defines pitch classes, chord intervals, and theoretical explanations: major `[0, 4, 7]`, minor `[0, 3, 7]`, for example `A:min → A, C, E`. Chroma profiles are compared to the same 18 theoretical triads using cosine similarity. A fixed-temperature softmax (0.05) produces normalized affinities, not calibrated probabilities.

Hybrid decision weights are `(1 − alpha) × neural weights + alpha × musical affinities`. Rule-assisted variants veto hypotheses with cosine support below 0.6; the unmodified neural reference does not apply that veto. The four pipelines share the same one-second model, windows, decoder, class vocabulary, 104 isolated validation intervals, and 30 complete validation files. The symbolic component is implemented as explicit musical facts and decision rules in Python, making the basis of a recommendation inspectable independently of the learned weights.

| Pipeline | Supported-time accuracy | Supported coverage | Unsupported rejection | Boundary F1 |
| --- | ---: | ---: | ---: | ---: |
| cnn | 85.4% | 91.4% | 24.8% | 0.369 |
| symbolic | 48.9% | 50.6% | 73.7% | 0.259 |
| hybrid_025 | 71.8% | 74.2% | 63.0% | 0.321 |
| hybrid_050 | 69.1% | 71.0% | 67.1% | 0.312 |

The **CNN alone remains selected** under the declared policy: maximize boundary F1 subject to supported accuracy ≥ 80%, supported coverage ≥ 85%, and unsupported rejection ≥ 15%. Rule-assisted variants reject more unsupported material but also abstain on too many supported chords. They do not improve overall recognition in this experiment.

The symbolic contribution is inspectability and an explicit rejection/coverage tradeoff: traces record neural and musical candidates, theoretical notes, cosine support and the applied rule. Theoretical notes and relative chroma mass must not be presented as acoustically transcribed notes. The 144-profile exploratory dictionary in part 6 does not mean that the hybrid or CNN reliably recognizes 144 chords.

## Evaluation methodology

| Metric | Question answered |
| --- | --- |
| Isolated accuracy | How many labeled excerpts receive the correct class? |
| Macro-F1 and per-class reports | Are precision and recall satisfactory across all classes, including rare ones? |
| Supported-time accuracy | What fraction of annotated duration belonging to the 18 supported classes is correctly labeled? Abstentions on that duration count as failures. |
| Supported coverage | How much supported duration receives a known-class prediction, whether correct or incorrect? |
| Unsupported rejection | How much duration outside the vocabulary is correctly left unclassified? |
| Vocabulary coverage | What fraction of annotated duration belongs to the task's 18 target classes? This is a property of the evaluation material and task scope, not classifier accuracy. |
| Boundary precision, recall, and F1 | How well do predicted chord changes match annotated changes within ±200 ms? |

Accuracy alone would hide both class imbalance and poor temporal localization. Conversely, a high boundary recall could coexist with excessive false changes. Reporting both classification and temporal metrics makes these failure modes visible. Confusion matrices, learning curves, and example timelines are available in the notebook.

Duration recognition uses exact annotation/prediction overlaps; aggregates sum seconds before ratios. Prediction coverage refers to all audio, including tiny rounded annotation tails. Boundary metrics use one-to-one matching at ±200 ms, omit endpoints, and avoid false changes between identical supported labels/inversions. Unsupported detailed labels remain distinct. The whole-recording validation lasts 914.04 seconds; unsupported reference duration is never silently discarded from reporting.

[Hybrid W&B evaluation](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/y7exfwtu) · [Controlled W&B comparison](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/xzs49wut)

## Final frozen test and error analysis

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

![Final test confusion matrix for the 18 chord classes](docs/figures/test-confusion.png)

*Figure 5 — Notebook output: confusion matrix of the frozen classifier on the 122 isolated test intervals. Rows are reference classes and columns are predictions. The matrix describes isolated classification, not whole-recording boundary detection.*

### Concrete errors and their interpretation

**Major/minor confusion.** The isolated interval `05_Rock2-142-D_comp:0` is annotated `G:min/1`, mapped to `G:min`, but the classifier predicts `G:maj` with a maximum softmax score of **0.871**. Both target classes are included in the vocabulary, so this is an actual classification error, not an unsupported-chord case. The corresponding whole-recording timeline labels 0.0–1.6 seconds as G major, while the performed reference is G minor from 0.0 to approximately 1.690 seconds.

The theoretical triads G–B–D and G–B♭–D share their root and fifth; distinguishing the third is essential. Weak or masked third-related spectral evidence, voicing differences, or recording conditions are plausible explanations, but this example alone does not establish a cause. The high score on a wrong prediction also illustrates why softmax output must not be read as a guaranteed probability of correctness. These theoretical notes explain the distinction between classes; they are not notes acoustically transcribed by this system.

**Temporal over-segmentation.** The same complete recording, `05_Rock2-142-D_comp`, lasts **27.04 seconds** and produces **26 predicted changes for 13 reference changes** under the saved evaluation protocol. Twelve changes match within ±200 ms: boundary precision is **0.462**, recall **0.923**, and F1 **0.615**. Thus most reference changes are found, but many extra predicted changes fragment the timeline. This is an illustrative test case, not the aggregate test score; across all 30 test recordings the boundary F1 is 0.394.

![Performed annotations and frozen predictions illustrating temporal errors](docs/figures/temporal-error-example.png)

*Figure 6 — Original performed annotations and saved final-test predictions for the error example. Dashed lines mark annotation starts; gray prediction intervals are abstentions. Hatched reference intervals retain complex, out-of-vocabulary labels. Counts use the evaluator's boundary definition, which excludes endpoints and repeated equivalent supported labels.*

Centered windows can mix two chords near a transition, and successive strums or changing resonance may perturb predictions even within a stable annotated chord. Score/margin filtering can then introduce short `unknown` regions and extra boundaries. These mechanisms are hypotheses consistent with the pipeline and figure; no causal ablation isolates them here. The reference boundaries themselves are sheet-informed rather than independent acoustic onset measurements. This motivates future temporal modeling and independent boundary annotations without retuning on this observed final test.

Reports, per-class metrics, predictions, probabilities, timelines, and `frozen_system.json` are stored in `models/final_test/`. The frozen protocol and cached temporal predictions make the reported evaluation reproducible. The observed test scores are not used for further selection; future model changes require a new independent evaluation dataset.

[Final test W&B run](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/9lm4c8wt)

## Post-freeze temporal decoding experiments (validation only)

> **Contribution — Stanislas Sassolas, with Claude (Anthropic).** This section documents Stanislas's work on the over-segmentation problem above. It was carried out as a dialogue with Claude, so the table below separates what came from Stanislas from what Claude suggested. Claude implemented the code and tests, ran the experiments, produced the analyses and figures, and drafted this section. Full record: [`experiments/stanislas-decoder-experiments.md`](experiments/stanislas-decoder-experiments.md).
>
> | Step | <ins>Stanislas</ins> | Claude |
> | --- | --- | --- |
> | CNN+GRU | <ins>Agreed to run it, on a separate branch</ins> | Suggested it from the README's future-work list; designed the controlled protocol |
> | Smoothing | <ins>Proposed deciding each window from its neighbours (five windows on each side); set the criteria: fewer changes while staying correct</ins> | Explained the problem beforehand; derived the 3/5/7/9/11 grid and the formal rule (best F1 with accuracy ≥ 0.80) |
> | Gap filling | <ins>Chose this direction among the options and restated it as `G G unknown G` → `G`</ins> | Suggested short-gap filling, the midpoint split and the durations X = 0.2–0.8 s |
> | Boundary position | <ins>Questioned the midpoint split; approved the three-position test</ins> | Found the end-of-gap advantage in the midpoint results; designed the start/middle/end comparison |
> | Final setting | <ins>Chose end, X = 0.2 s</ins> | Recommended it, with the per-seed robustness argument |

**Status.** These experiments were run **after** the system was frozen, on the **validation guitarist 03 only** (30 complete recordings, 330 annotated changes). The test guitarist was never used. The submitted system and the test results above are **unchanged**; the selected setting below is a validation result, not a new test claim.

The three one-second gain/noise CNNs were retrained with seeds 42/7/21 using the same configuration as the selected model. Unless stated otherwise, values are means over these three seeds with the deployment decoder (0.2 s step, three-window smoothing, score ≥ 0.6, margin ≥ 0.1). Retraining is not bit-identical: seed 42 obtains boundary F1 0.364 here, versus 0.369 for the frozen model.

**Starting point.** The decoder predicts about **860 changes for 330 annotated ones** (boundary F1 0.349, precision 0.242). The question was whether this fragmentation comes from the classifier or from the decoding of its window scores.

### 1. CNN+GRU instead of time averaging — negative result

Only the time reduction changes: instead of averaging over time, each of the 10 time frames is projected by `Dense(32)` and read in order by `GRU(32)` (`src/cnn_gru.py`). Data, augmentation, convolution trunk, optimizer and early stopping are identical.

| Mean of 3 seeds | CNN | CNN+GRU |
| --- | ---: | ---: |
| Parameters | 49,610 | 55,946 |
| Isolated-clip accuracy | 98.1% | 94.2% |
| Supported-time accuracy | **84.3%** | 74.6% |
| Unsupported rejection | 29.6% | 39.1% |
| Boundary precision / recall | 0.242 / 0.630 | 0.142 / 0.416 |
| Boundary F1 | **0.349** | 0.212 |
| Predicted changes (330 annotated) | 860 | 967 |

![CNN versus CNN+GRU on validation](docs/figures/decoder-cnn-vs-gru.png)

*Figure 7 — Plotted from the table logged in [W&B run xnutv7kn](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/xnutv7kn). Bars are seed means; dots are individual seeds.*

The GRU is worse on supported-time accuracy, coverage and every boundary metric. Its higher rejection comes with lower coverage of supported chords, not with better decisions. A plausible explanation is that the GRU only models time **inside** one one-second window, whereas the extra changes come from decisions **between** successive windows. The CNN is kept.

### 2. Wider score smoothing — no demonstrated gain

| Smoothing width | 3 (0.6 s) | 5 (1.0 s) | 7 (1.4 s) | 9 (1.8 s) | 11 (2.2 s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boundary F1 | 0.349 | 0.361 | **0.362** | 0.346 | 0.325 |
| Supported-time accuracy | **84.3%** | 79.99% | 77.1% | 75.1% | 71.9% |
| Supported coverage | 89.5% | 82.9% | 78.9% | 76.1% | 72.8% |
| Predicted changes | 860 | 746 | 623 | 531 | 448 |

![Boundary F1 and supported-time accuracy across smoothing widths](docs/figures/decoder-smoothing-width.png)

*Figure 8 — Plotted from the table logged in [W&B run l7ru5b2z](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/l7ru5b2z). Gray lines are individual seeds; the dashed line is the 0.80 accuracy guardrail.*

Wider smoothing removes changes, but the F1 gain at 5–7 windows comes mainly from seed 42, and supported-time accuracy falls below the 0.80 guardrail from five windows (79.99%). Accuracy falls mostly because coverage falls: flatter scores more often stay under the 0.6 threshold, so the model abstains more. The three-window decoder is kept.

**Key observation.** Without filling, **91.5% of predicted changes (2,360 of 2,580 over the three seeds) are transitions between a chord and `unknown`**, not confusions between two chords. Over-segmentation therefore comes mostly from short `unknown` regions around chords. As the gap-filling counts below show, the short gaps mostly sit between two different chords (`G unknown C`), so the decoder emits two changes where one is expected.

### 3. Filling short `unknown` gaps — selected on validation

`src/gap_filling.py` post-processes the decoded timeline; the model and its scores are unchanged. An `unknown` gap lasting at most X seconds between two known chords is resolved as follows:

| Situation | Decision |
| --- | --- |
| Same chord on both sides (`G unknown G`) | The gap takes that chord: no boundary at all. |
| Different chords (`G unknown C`) | One boundary inside the gap, at its **start**, **middle**, or **end** (the previous chord lasts until the next one is first decoded). |
| Gap longer than X, or touching the start/end of the recording | Stays `unknown`, so out-of-vocabulary material can still be rejected. |

This is reasonable for this corpus because no annotated GuitarSet chord lasts less than one second. The work had two steps. A first run used the midpoint split only (`scripts/run_gap_filling.py`, X = 0.2–0.8 s). Its results on the same validation data suggested trying other boundary positions. The follow-up grid (3 positions × 4 durations, plus X = 0) and the three part-9 guardrails were then fixed before the follow-up results were inspected. The end-of-gap idea was therefore found by looking at validation results.

At X = 0.2 s, the transition counts show that about **96% of the filled gaps (476 of 496 over the three seeds) lie between two different chords**. Each such gap turns two changes into one.

| Setting (mean of 3 seeds) | Boundary F1 | Precision / recall | Supported-time accuracy | Unsupported rejection | Predicted changes | Seeds passing all guardrails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No filling (X = 0) | 0.349 | 0.242 / 0.630 | 84.3% | 29.6% | 860 | 2 / 3 |
| **End, X = 0.2 s — chosen** | **0.393** | 0.291 / 0.605 | 86.6% | 25.9% | 688 | **3 / 3** |
| End, X = 0.4 s | 0.413 | 0.322 / 0.578 | 88.1% | 21.6% | 594 | 2 / 3 |
| End, X = 0.6 s | 0.425 | 0.342 / 0.561 | 89.2% | 18.2% | 542 | 1 / 3 |
| End, X = 0.8 s | 0.431 | 0.355 / 0.548 | 89.9% | 15.2% | 511 | 1 / 3 |
| Middle, X = 0.8 s | 0.384 | 0.316 / 0.489 | 89.7% | 15.2% | 511 | 1 / 3 |
| Start, X = 0.8 s | 0.282 | 0.232 / 0.360 | 87.2% | 15.2% | 511 | 1 / 3 |

![Boundary F1 by split position and unsupported rejection per seed](docs/figures/decoder-gap-filling.png)

*Figure 9 — Plotted from the table logged in [W&B run jiar7u0n](https://wandb.ai/2vzh54v4bm-cpe-lyon-formation-continue/guitar-chord-recognition/runs/jiar7u0n). Left: mean F1 for each boundary position. Right: rejection for each seed; it does not depend on the boundary position.*

- **Boundary position.** Placing the boundary at the **end** of the gap is best for every seed and every X, ahead of the middle and the start. This suggests that decoded changes tend to come early relative to the annotations; the cause (strum attack, window centring, annotation timing) is not established.
- **Gap duration.** With the boundary at the gap end, larger X raises F1, mainly through precision, but lowers rejection: filling can also turn short out-of-vocabulary passages (for example a `G:7` partly decoded as G) into a known label.
- **Decision.** The pre-declared rule (best mean F1 with guardrails on the mean) selects end, X = 0.8 s. **Following Claude's recommendation, Stanislas chose end, X = 0.2 s instead.** At 0.8 s the mean rejection clears the 0.15 guardrail by only 0.002, and two of the three seeds fall to 8.7% and 8.3%. X = 0.2 s is the only gap duration for which all three seeds meet every guardrail, and at that duration the end position gives the best F1. It already raises F1 from **0.349 to 0.393** (seed 42: 0.364 → 0.418) and reduces predicted changes from **860 to 688**. Robustness across seeds was preferred over the best mean score.

**Limits.** All results come from one validation guitarist whose 330 changes are reused by every seed, and the three seeds share one augmentation draw. Recall decreases slightly (0.630 → 0.605) while precision increases. The gap filling is not integrated into the frozen system, the notebook or the demonstration; adopting it would require a new independent evaluation rather than a rerun on the observed test set.

Reproduce: `python scripts/run_cnn_gru.py`, `python scripts/run_smoothing.py`, `python scripts/run_gap_filling.py`, `python scripts/run_gap_split.py`. Figures: `python scripts/make_decoder_figures.py` (requires `wandb login` and read access to the team's W&B project).

## Run and inspect

Use Python 3.12 and run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name guitar-chords --display-name "Python (Guitar Chords)"
python -m jupyterlab
```

Select that kernel in VS Code/Jupyter and **run all cells from the beginning**. The notebook follows a sequential execution order: later experiments reuse the validated inventory, split, and preprocessing from earlier sections. Top-level dependency versions are pinned to the validated environment; this is not a complete transitive lock or a guarantee across all hardware/platforms.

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

The demonstration uses [G–C–D Chord by Valentin Sosnitskiy](https://freesound.org/people/ValentinSosnitskiy/sounds/527783/) (Freesound, CC0), downloaded as `data/my_guitar.wav`. The frozen system processes 38.75 seconds into 14 segments. The principal predicted chords are G major, C major, and D major, consistent with the author's description. Abstentions total 3.95 seconds (10.2%). G minor at 36.2–37.8 seconds is a possible major/minor confusion requiring listening and independent annotation. No external accuracy is claimed without time-aligned reference labels.

![Predicted chord timeline for the external Freesound recording](docs/figures/external-demo.png)

*Figure 10 — Notebook output for the 38.75-second external demonstration. G major, C major, and D major dominate the estimated timeline. The gray regions are abstentions; the short G-minor prediction near the end remains unverified without independent annotation.*

A separate synthetic signal was used only for technical checks of whole-file coverage, exports, and frozen-model integrity; it is not real-guitar performance evidence.

The model, class order, preprocessing, and decoder files must remain associated. `models/hybrid/selection.json` records the part-10 choice; for this experiment it retains the unmodified CNN. `src/hybrid_inference.py` offers optional rule traces for future demonstrations. Neither path guarantees correct labels for multiple instruments or unsupported chords.

## Implementation structure and verification

| Responsibility | Main modules |
| --- | --- |
| Acquisition / inspection | `downloads`, `inventory`, `annotations` |
| Eligibility / split / exports | `labels`, `splits`, `manifests` |
| Audio / representations | `audio`, `features`, `sequences` |
| Neural architectures / experiment lifecycle | `mlp`, `cnn`, `cnn_gru`, `training`, `context_experiments` |
| Temporal decisions / metrics / cache | `inference`, `segmentation`, `gap_filling`, `temporal_metrics`, `prediction_cache`, `temporal_evaluation`, `temporal_search`, `final_evaluation` |
| Post-freeze decoder experiments (scripts) | `scripts/run_cnn_gru.py`, `run_smoothing.py`, `run_gap_filling.py`, `run_gap_split.py`, `make_decoder_figures.py` |
| Explicit knowledge / hybrid | `music_theory`, `symbolic`, `hybrid`, `hybrid_inference`, `hybrid_evaluation` |
| Local-file demonstration | `demo` |
| Presentation / tracking | `plots`, `playback`, `tracking` |

The notebook exposes the main experimental stages; modules isolate acquisition, preprocessing, training, temporal evaluation, and presentation. Shared preprocessing and saved configuration files ensure the same transformations are used during training and demonstration. The evaluator checks model/configuration fingerprints before using the frozen system.

Automated tests cover split separation, training-only normalization, serialization, temporal-window alignment, interval metrics, augmentation, selection constraints, rule/fusion behavior, the CNN+GRU geometry, and short-gap filling. Invalid file inventories and split configurations raise explicit errors rather than silently continuing. Data and generated artifacts are kept outside version control; the download and training procedure recreates them locally.

## Limitations and improvement priorities

| Observed limitation | Consequence | Motivated improvement |
| --- | --- | --- |
| Only 18 classes, covering 39.4% of annotated test time | High supported-class accuracy does not imply recognition of every chord in a complete file. | Collect independently annotated examples of missing chord families and root/quality combinations before extending the vocabulary. |
| 852 predicted changes for 330 reference changes | The timeline remains fragmented despite smoothing; boundary precision is only 0.273. On validation, a CNN+GRU did worse (F1 0.212), while filling short `unknown` gaps raised F1 from 0.349 to 0.393 (see post-freeze experiments). Confirm gap filling or other duration-aware decoding on new independent data before adopting it. |
| Only 32.4% of unsupported test duration is rejected | An unsupported chord can receive a confident but incorrect supported label. | Add representative unsupported/no-chord supervision and evaluate rejection/calibration on independent recordings. |
| Few players and shared musical material | One held-out guitarist does not establish transfer to unseen compositions, instruments, or recording environments. | Use new players, guitars, microphones, and compositions with grouped evaluation. |
| Corpus-wide label eligibility inspection | The final test is held out for predictive selection, but the task definition is not metadata-blind. | Freeze a vocabulary before collecting a separate external test corpus. |
| External demonstration has no timed ground truth | It demonstrates usability and qualitative behavior, not measurable external accuracy. | Obtain an independently annotated external recording and assess both labels and boundaries. |

## Conclusions

The selected compact CNN achieves 94.3% isolated-clip accuracy (115/122) and 0.918 macro-F1 on guitarist 05. Supported-time accuracy is 85.7% and boundary F1 is 0.394 at ±200 ms. Isolated classification, duration recognition, and change localization are different tasks; their scores are not interchangeable.

The neural pipeline remains preferred under the declared policy. Musical rules improve inspectability and reject more unsupported material, but the tested hybrids lose too much supported coverage. The external demonstration supports usability and qualitative transfer, not a new accuracy claim.

The principal limits are 18-class coverage (39.4% of annotated test duration), 852 predicted versus 330 reference changes, uncalibrated scores, and limited corpus diversity. Future work should prioritize genuinely new annotated chords/recordings and better temporal decoding, evaluated independently rather than retuned against the reported test. In post-freeze validation experiments, a within-window CNN+GRU did not help, whereas filling short `unknown` gaps between windows reduced over-segmentation; models working across windows remain untested.

## Sources, contributions, and licenses

The project team comprises **Amine HADJ-HAMDRI, Simon Yang, Yassine Belbachir, Stanislas Sassolas, and Mehdi Abd-Ali**, class **5ETI**, module **IA Deep Learning / Machine Learning**. Amine completed the largest share of the overall project work. Simon, Yassine, and Stanislas contributed at approximately comparable levels, while Mehdi contributed a slightly smaller share than those three members. This qualitative distribution is documented in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), without assigning numerical percentages or unconfirmed technical roles. The project follows the course assignment, `project.md`, and the course's practical 2, exercise 2.3. Code, experiments and prose were developed with Codex assistance, as documented in notebook part 14. Stanislas Sassolas's post-freeze decoder experiments (CNN+GRU, smoothing width, gap filling) were carried out with Claude (Anthropic). Claude wrote the code, ran the experiments, produced the figures and drafted the report section, and suggested several of the experimental options; the section's contribution table separates Stanislas's proposals and decisions from Claude's suggestions.

Primary references: [GuitarSet](https://guitarset.weebly.com/), [Zenodo record](https://zenodo.org/records/3371780), [Keras Conv2D](https://keras.io/api/layers/convolution_layers/convolution2d/), [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [tf.data](https://www.tensorflow.org/guide/data), [librosa chroma](https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html), [W&B Keras](https://docs.wandb.ai/models/integrations/keras).

Original code/notebook content is MIT licensed; see [`LICENSE`](LICENSE). GuitarSet and other third-party material retain their separate licenses.

Figure provenance is recorded in [`docs/figures/provenance.json`](docs/figures/provenance.json). Five figures are unmodified notebook PNG outputs; the W&B curve is exported from its tracked history, and the temporal error comparison is plotted from saved predictions and original JAMS annotations. No training or prediction was rerun to produce these report figures. Figures 7–9 are plotted by `scripts/make_decoder_figures.py` from tables logged in their W&B runs, checked against the local CSV exports.

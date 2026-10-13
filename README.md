# Guitar Chord Recognition

Guitar chord recognition using TensorFlow and symbolic AI. A step-by-step Jupyter notebook covering audio preprocessing, MLP/CNN comparison, evaluation, and musical explanations, with reusable Python modules in `src/`.

## Project status

Initial project scaffold. The dataset, supported chord classes, trained models, and evaluation results have not been selected or produced yet.

## Objective

Recognize an isolated chord played on a solo guitar, compare neural and symbolic approaches, and explain the predicted chord using musical knowledge. Continuous chord recognition is a possible extension.

## Repository structure

```text
guitar_chord_recognition.ipynb  # Main step-by-step deliverable
src/                          # Reusable Python modules
data/                         # Local datasets, excluded from Git
models/                       # Local trained models, excluded from Git
requirements.txt              # Python dependencies
CONTRIBUTORS.md               # Contributions and attribution
LICENSE                       # MIT license for original work
```

## Setup

Use Python 3.12 and run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name guitar-chords --display-name "Python (Guitar Chords)"
```

Open `guitar_chord_recognition.ipynb` in VS Code and select **Python (Guitar Chords)**, or run:

```bash
python -m jupyterlab
```

Run cells from top to bottom. Before sharing, restart the kernel and run all cells. The current scaffold executes setup only; later sections describe work to implement.

Dependencies are initially unpinned. After validating the training environment, record exact versions and platform details for reproducibility. TensorFlow installation and hardware acceleration depend on the platform.

## Dataset

Selection pending. Document the source URL, version, license, size, annotations, supported chord classes, and download procedure here before training. Keep raw audio out of Git.

Candidate: [GuitarSet](https://zenodo.org/records/3371780). Inspect its time-aligned annotations and class coverage before adopting it.

Split by original recording, session, or performer before creating excerpts or augmentations. Keep different captures and derived segments of the same performance in the same split.

## Planned experiments

- Symbolic chord-template baseline on chroma features.
- MLP baseline on summarized audio features.
- CNN on spectrograms, with documented hyperparameter comparisons.
- Symbolic explanations and an evaluated hybrid approach.
- Held-out evaluation using accuracy, macro-F1, per-class metrics, and a confusion matrix.
- A notebook demo on a new audio file.

Select configurations on validation data and reserve the final test set for evaluation. Report measured results and limitations; no performance claims are available yet.

## Symbolic AI

Represent chord notes and intervals as explicit knowledge. Compare rules alone, the neural model alone, and their combination. Explanations describe theoretical chord structure and do not establish that each note was detected acoustically.

If Prolog is used, document the selected interpreter and installation separately; it is not a Python dependency in `requirements.txt`.

## Contributions and sources

Complete `CONTRIBUTORS.md` throughout development. Cite datasets, course examples, documentation, reused code, and AI-assisted contributions.

## License

Original code and notebook content are licensed under the MIT License; see `LICENSE`. Datasets and third-party materials retain their respective licenses. This repository's license does not grant additional rights over those materials.

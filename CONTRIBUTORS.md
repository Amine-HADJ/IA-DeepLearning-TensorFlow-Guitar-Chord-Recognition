# Contributors

**Class:** 5ETI

**Module:** IA Deep Learning / Machine Learning

| Contributor | GitHub | Confirmed attribution |
| --- | --- | --- |
| Amine HADJ-HAMDRI | [Amine-HADJ](https://github.com/Amine-HADJ) | Main contributor, responsible for the largest share of the overall project work, including project initiation, subject selection, and scope definition. |
| Simon Yang | — | Contributed to the project at approximately the same level as Yassine Belbachir and Stanislas Sassolas. |
| Yassine Belbachir | — | Contributed to the project at approximately the same level as Simon Yang and Stanislas Sassolas. |
| Stanislas Sassolas | — | Contributed to the project at approximately the same level as Simon Yang and Yassine Belbachir. Post-freeze temporal decoding experiments on validation, carried out with Claude: CNN+GRU comparison, smoothing-width study, and short `unknown` gap filling. Stanislas proposed the neighbour-based smoothing and its criteria, chose the gap-filling direction, questioned the midpoint split, and chose the retained setting (boundary at gap end, X = 0.2 s) on Claude's recommendation. The README section *Post-freeze temporal decoding experiments* details who proposed what. |
| Mehdi Abd-Ali | — | Contributed to the project with a slightly smaller share of the work than Simon Yang, Yassine Belbachir, and Stanislas Sassolas. |

This qualitative distribution reflects the team's reported participation. No numerical percentages or unconfirmed task assignments are attributed.

## Sources and assistance

| Source | Use |
| --- | --- |
| IA-DeepLearning course, `project.md`, practical 2 exercise 2.3 | Assignment and concepts for CNN architecture, optimization, regularization, and evaluation. |
| Xi et al., *GuitarSet: A Dataset for Guitar Transcription*, ISMIR 2018 | GuitarSet 1.1.0, DOI 10.5281/zenodo.3371780, CC BY 4.0; WAV audio and JAMS annotations. |
| Valentin Sosnitskiy, *G – C – D – Chord*, Freesound | External demonstration recording, CC0: https://freesound.org/people/ValentinSosnitskiy/sounds/527783/ |
| TensorFlow / Keras, librosa, scikit-learn, W&B documentation | API and methodological references linked in notebook part 14 and the README. |
| OpenAI Codex | Assistance with repository structure, Python implementation, experiments, tests, refactoring, and notebook/report prose. |
| Claude (Anthropic) | Work with Stanislas Sassolas on the post-freeze decoder experiments: suggested several experimental options (CNN+GRU, smoothing grid, gap-filling durations and boundary positions, final recommendation); wrote the Python code and tests; ran the W&B experiments; produced the analyses and figures; drafted the report section. |

Original project code and notebook content are MIT licensed. GuitarSet and the external demonstration audio retain their separate licenses. Notebook part 14 records the source, assistance, and reproducibility context.

# Resolution-aware limits of edge face analytics

Code, results and manuscript source for a simulation study of face detection, gender and age estimation at small face sizes (faces 8-72 px wide, about 8 m from a camera), and of scale-aware fine-tuning for gender classification.

Author: Teeraphat Inta, teerapat2543jame@gmail.com

## Contents
- `paper/` manuscript (LaTeX source, figures, PDF). Build: `cd paper && pdflatex manuscript.tex` (twice).
- `code/` simulation, ablation and evaluation scripts (`sim*.py`, `quant_proxy.py`, `rep_second_dataset.py`, `selective_risk.py`, `size_aware_head.py`, `scale_aware_*.py`), fixed seeds, resumable.
- `results/` raw JSON/CSV outputs behind every table and figure.
- `scale_train_kaggle.py` the fine-tuning script as run on Kaggle (2 x T4).

## Data and models
Datasets are public and not redistributed: UTKFace, FairFace, WIDER FACE. Model weights are not included.

## Notes
- Most numbers are float-model or proxy simulation results; limits are listed in the paper (Section "Limitations and threats to validity").
- Assistance by an AI system is declared in the paper's Declarations section.
- No license has been chosen yet; add one before reuse by others.
